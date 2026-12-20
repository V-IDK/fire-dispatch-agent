"""A_v2 contract validator: strict JSON Schema, provenance, cutoff, and reference checks.

Ported and typed from the authoritative A_v2 validation boundary. Validation never
extracts facts, executes state updates, or invents missing references.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Mapping
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, validators
from jsonschema.exceptions import SchemaError

from fire_dispatch_agent.admission.errors import ContractValidationError
from fire_dispatch_agent.config import detect_project_root

VERSION = "A_v2_candidate.1"
DEFAULT_ROOT = detect_project_root()

IDENTIFIERS: dict[str, tuple[str, str]] = {
    "subject": ("subjects", "subject_id"),
    "evidence": ("evidence", "evidence_id"),
    "fact": ("facts", "fact_id"),
    "candidate": ("candidates", "candidate_id"),
    "operation": ("operations", "operation_id"),
    "state": ("states", "state_id"),
    "plan": ("plans", "plan_id"),
    "report": ("reports", "report_id"),
    "check": ("checks", "check_id"),
    "source_scan": ("scans", "scan_id"),
    "repair": ("repairs", "repair_id"),
    "prediction": ("predictions", "prediction_id"),
    "annotation": ("annotations", "annotation_id"),
}
KINDS = set(IDENTIFIERS) | {"task_input"}
FIXED_CASE = ("incident_id", "call_id", "text_version", "content_hash")

STRICT_TYPES = Draft202012Validator.TYPE_CHECKER.redefine(
    "integer", lambda checker, value: type(value) is int
).redefine(
    "number",
    lambda checker, value: (
        type(value) in (int, float) and (type(value) is int or math.isfinite(value))
    ),
)
StrictValidator = validators.extend(Draft202012Validator, type_checker=STRICT_TYPES)


def json_dumps_canonical(value: Any) -> str:
    """Serialize to deterministic UTF-8 JSON (sorted keys, compact, finite numbers only)."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_hash(value: Any) -> str:
    """Compute SHA-256 hex digest of deterministic canonical JSON."""
    return hashlib.sha256(json_dumps_canonical(value).encode("utf-8")).hexdigest()


def strict_json_loads(text: str) -> Any:
    """Parse JSON strictly: reject duplicate keys, NaN/Infinity, and non-finite floats."""

    def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = item
        return result

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-finite JSON number: {token}")

    parsed = json.loads(
        text,
        object_pairs_hook=_reject_duplicates,
        parse_constant=_reject_constant,
    )

    def _check_finite(obj: Any) -> None:
        if isinstance(obj, float) and not math.isfinite(obj):
            raise ValueError("Non-finite JSON number")
        if isinstance(obj, dict):
            for nested in obj.values():
                _check_finite(nested)
        elif isinstance(obj, list):
            for nested in obj:
                _check_finite(nested)

    _check_finite(parsed)
    return parsed


@lru_cache(maxsize=64)
def _compiled_schema(raw: bytes) -> Any:
    """Compile and cache schema by exact file bytes; allow embedded `#/` refs only."""
    schema = json.loads(raw)
    stack: list[Any] = [schema]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if "$ref" in item and (
                not isinstance(item["$ref"], str) or not item["$ref"].startswith("#/")
            ):
                raise ValueError("Only embedded schema references are supported")
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    Draft202012Validator.check_schema(schema)
    return StrictValidator(schema)


def _pointer(*parts: Any) -> str:
    if not parts:
        return ""
    return "/" + "/".join(str(part).replace("~", "~0").replace("/", "~1") for part in parts)


def _ids(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        return {k for k in value if isinstance(k, str)}
    if isinstance(value, (list, tuple, set, frozenset)):
        return {item for item in value if isinstance(item, str)}
    return set()


@contextmanager
def _nothing():
    yield


class _Validation:
    def __init__(
        self,
        document: Any,
        context: Mapping[str, Any] | None,
        root: str | Path,
    ) -> None:
        self.root = Path(root).resolve()
        self.context: Mapping[str, Any] = context if isinstance(context, Mapping) else {}
        self.errors: list[dict[str, str]] = []
        self.schemas: dict[str, Any] = {}
        self.visited: set[tuple[int, int, int | None, bool]] = set()
        self.scope = 0
        self.next_scope = 0
        self.regs: dict[str, dict[str, Mapping[str, Any]]] = {}
        self.allow_gold = (
            isinstance(document, Mapping)
            and document.get("object_type") == "annotation"
            and self.context.get("purpose") in {"annotation", "evaluation"}
        )
        self.rules = _ids(self.context.get("rule_ids")) | _ids(self.context.get("policy_refs"))
        self.gold_ids: set[str] = set()
        for kind, (registry, identity) in IDENTIFIERS.items():
            source = self.context.get(
                registry,
                self.context.get("source_scans", []) if kind == "source_scan" else [],
            )
            self.regs[kind] = self.index(source, identity, "/context/" + registry)
            for identifier, value in list(self.regs[kind].items()):
                if value.get("object_type") != kind or not self.schema(
                    value, "/context/" + registry + _pointer(identifier)
                ):
                    if value.get("object_type") != kind:
                        self.add(
                            "reference_type",
                            "/context/" + registry + _pointer(identifier),
                            "Registry object has the wrong contract type",
                        )
                    del self.regs[kind][identifier]
        for annotation in self.regs["annotation"].values():
            self._collect_gold(annotation)
        if (
            isinstance(document, Mapping)
            and isinstance(document.get("object_type"), str)
            and document["object_type"] in IDENTIFIERS
        ):
            kind = document["object_type"]
            identity = IDENTIFIERS[kind][1]
            if isinstance(document.get(identity), str):
                self.regs[kind] = {**self.regs[kind], document[identity]: document}
        self.fields: dict[str, dict[str, str]] | None = None

    def add(self, code: str, path: str, message: str) -> None:
        error = {"code": code, "path": path, "message": message}
        if error not in self.errors:
            self.errors.append(error)

    def index(self, source: Any, identity: str, path: str) -> dict[str, Mapping[str, Any]]:
        if not isinstance(source, (Mapping, list, tuple)):
            self.add("context_type", path, "Registry must be a mapping or a list")
            return {}
        entries = source.items() if isinstance(source, Mapping) else enumerate(source)
        result: dict[str, Mapping[str, Any]] = {}
        for key, value in entries:
            location = path + _pointer(key)
            if not isinstance(value, Mapping) or not isinstance(value.get(identity), str):
                self.add(
                    "context_identity", location, "Registry object lacks its declared identity"
                )
                continue
            identifier = value[identity]
            if isinstance(source, Mapping) and key != identifier:
                self.add("context_identity", location, "Registry key differs from object identity")
            if identifier in result:
                self.add("duplicate_id", location, "Duplicate identity in registry")
            else:
                result[identifier] = value
        return result

    def _collect_gold(self, item: Any) -> None:
        id_fields = {field for _, field in IDENTIFIERS.values()}
        if isinstance(item, Mapping):
            for key, value in item.items():
                if key in id_fields and isinstance(value, str):
                    self.gold_ids.add(value)
                self._collect_gold(value)
        elif isinstance(item, (list, tuple)):
            for value in item:
                self._collect_gold(value)

    def schema(self, document: Any, path: str) -> bool:
        if not isinstance(document, Mapping):
            self.add("schema_type", path, "Contract must be a JSON object")
            return False
        kind = document.get("object_type")
        if not isinstance(kind, str) or kind not in KINDS:
            self.add("object_type", path + "/object_type", "Unknown contract object type")
            return False
        if kind not in self.schemas:
            try:
                schema_path = self.root / "schemas" / "A_v2" / f"{kind}.schema.json"
                self.schemas[kind] = _compiled_schema(schema_path.read_bytes())
            except (OSError, ValueError, SchemaError) as exc:
                self.add(
                    "schema_unavailable",
                    path,
                    f"Local contract schema cannot be loaded: {type(exc).__name__}",
                )
                return False
        errors = list(self.schemas[kind].iter_errors(document))
        for error in errors:
            self.add(
                "schema_" + error.validator,
                path + _pointer(*error.absolute_path),
                "Schema constraint failed: " + error.validator,
            )
        return not errors

    def case(self, obj: Mapping[str, Any], path: str, ceiling: int | None = None) -> int:
        case = obj["case"]
        task = self.context.get("task_input")
        if isinstance(task, Mapping) and isinstance(task.get("case"), Mapping):
            self.compatible(case, task["case"], path + "/case", reference=False)
        limit = min(case["cutoff_turn"], ceiling) if ceiling is not None else case["cutoff_turn"]
        if type(obj.get("observed_turn")) is int and obj["observed_turn"] > limit:
            self.add(
                "future_observation",
                path + "/observed_turn",
                "Object was observed after its allowed boundary",
            )
        return limit

    def compatible(
        self,
        ref_case: Any,
        owner_case: Any,
        path: str,
        *,
        reference: bool = True,
    ) -> None:
        if not isinstance(ref_case, Mapping) or not isinstance(owner_case, Mapping):
            self.add("case_missing", path, "Referenced object has no valid case")
            return
        for field in FIXED_CASE:
            if ref_case.get(field) != owner_case.get(field):
                self.add(
                    "case_mismatch", path + "/" + field, "Referenced case/text identity differs"
                )
        if (
            type(ref_case.get("cutoff_turn")) is int
            and type(owner_case.get("cutoff_turn")) is int
            and ref_case["cutoff_turn"] > owner_case["cutoff_turn"]
        ):
            self.add(
                "future_reference" if reference else "future_cutoff",
                path + "/cutoff_turn",
                "Referenced cutoff exceeds the consuming boundary",
            )

    def namespace(self, identifier: str, path: str) -> None:
        if not self.allow_gold and (identifier.startswith("GOLD_") or identifier in self.gold_ids):
            self.add("gold_access", path, "Inference objects cannot use gold identities")

    def resolve(
        self,
        kind: str,
        identifier: str | None,
        path: str,
        owner: Mapping[str, Any],
        limit: int | None = None,
        *,
        visit: bool = True,
    ) -> Mapping[str, Any] | None:
        if identifier is None:
            return None
        self.namespace(identifier, path)
        value = self.regs[kind].get(identifier)
        if value is None:
            self.add(
                "reference_missing",
                path,
                "Reference is not registered for the expected object type",
            )
            return None
        if value.get("object_type") != kind or not self.schema(value, path):
            self.add(
                "reference_type",
                path,
                "Reference does not have the expected valid contract type",
            )
            return None
        self.compatible(value.get("case"), owner["case"], path)
        if (
            limit is not None
            and type(value.get("observed_turn")) is int
            and value["observed_turn"] > limit
        ):
            self.add(
                "future_reference",
                path,
                "Referenced observation is later than the consuming phase",
            )
        if visit:
            self.visit(value, path, ceiling=limit)
        return value

    def refs(
        self,
        kind: str,
        identifiers: list[str],
        path: str,
        owner: Mapping[str, Any],
        limit: int | None = None,
    ) -> list[Mapping[str, Any]]:
        result: list[Mapping[str, Any]] = []
        for index, identifier in enumerate(identifiers):
            resolved = self.resolve(kind, identifier, path + _pointer(index), owner, limit)
            if resolved is not None:
                result.append(resolved)
        return result

    def rules_refs(self, identifiers: list[str], path: str) -> None:
        for index, identifier in enumerate(identifiers):
            self.namespace(identifier, path + _pointer(index))
            if identifier not in self.rules:
                self.add(
                    "rule_reference_missing",
                    path + _pointer(index),
                    "External rule is not explicitly registered in context",
                )

    def unique(self, values: Any, identity: str, path: str) -> dict[str, Mapping[str, Any]]:
        return self.index(values, identity, path)

    @contextmanager
    def snapshot(self, state: Mapping[str, Any], path: str):
        previous = self.regs
        previous_scope = self.scope
        self.next_scope += 1
        self.scope = self.next_scope
        replacements: dict[str, dict[str, Mapping[str, Any]]] = {}
        for kind in ("subject", "evidence", "fact", "operation"):
            registry, identity = IDENTIFIERS[kind]
            replacements[kind] = self.index(state[registry], identity, path + "/" + registry)
        self.regs = {**previous, **replacements}
        try:
            yield
        finally:
            self.regs = previous
            self.scope = previous_scope

    def visit(self, document: Any, path: str = "", ceiling: int | None = None) -> None:
        key = (id(document), self.scope, ceiling, self.allow_gold)
        if key in self.visited:
            return
        self.visited.add(key)
        if not self.schema(document, path):
            return
        kind = document["object_type"]
        if kind in IDENTIFIERS:
            self.namespace(document[IDENTIFIERS[kind][1]], path + "/" + IDENTIFIERS[kind][1])
        limit = self.case(document, path, ceiling)
        getattr(self, "check_" + kind)(document, path, limit)

    def check_task_input(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        turns = obj["turns"]
        self.unique(turns, "turn_id", path + "/turns")
        indices = [turn["turn_index"] for turn in turns]
        if indices != sorted(set(indices)) or indices[-1] > limit:
            self.add(
                "turn_order",
                path + "/turns",
                "Segments must have unique increasing indices within the cutoff",
            )
        if obj["case"]["cutoff_id"] == "end" and indices[-1] != obj["case"]["cutoff_turn"]:
            self.add(
                "cutoff_boundary",
                path + "/case/cutoff_turn",
                "End cutoff must equal the last visible segment",
            )
        source_indices = [turn["source_segment_index"] for turn in turns]
        if source_indices != sorted(set(source_indices)):
            self.add(
                "source_segment_order",
                path + "/turns",
                "Source segment order must be unique and increasing",
            )
        for index, turn in enumerate(turns):
            start, end = turn["start_time"], turn["end_time"]
            if (start is None) != (end is None) or (start is not None and end < start):
                self.add(
                    "segment_time",
                    path + f"/turns/{index}",
                    "Segment times must be an ordered pair or both null",
                )
        registered = self.context.get("registered_texts")
        if registered is not None:
            record = (
                registered.get(obj["case"]["call_id"]) if isinstance(registered, Mapping) else None
            )
            if not isinstance(record, Mapping):
                self.add(
                    "registered_text_missing",
                    path + "/case",
                    "Call is absent from the registered text binding",
                )
                return
            for field in ("text_version", "content_hash"):
                if record.get(field) != obj["case"][field]:
                    self.add(
                        "registered_text_mismatch",
                        path + "/case/" + field,
                        "Input differs from the registered text version/hash",
                    )
            if "incident_id" in record and record["incident_id"] != obj["case"]["incident_id"]:
                self.add(
                    "registered_text_mismatch",
                    path + "/case/incident_id",
                    "Input event differs from the registered text",
                )
            expected = [
                turn
                for turn in record.get("turns", [])
                if turn.get("turn_index", limit + 1) <= limit
            ]
            actual = [
                {field: turn[field] for field in ("turn_id", "turn_index", "role", "text")}
                for turn in turns
            ]
            wanted = [
                {field: turn.get(field) for field in ("turn_id", "turn_index", "role", "text")}
                for turn in expected
            ]
            if actual != wanted:
                self.add(
                    "registered_text_mismatch",
                    path + "/turns",
                    "Segment text, role, identity or order differs from the registered prefix",
                )

    def check_evidence(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        task = self.context.get("task_input")
        if not isinstance(task, Mapping) or not isinstance(task.get("turns"), list):
            self.add(
                "task_input_missing",
                path,
                "Evidence requires a registered task input in context",
            )
            return
        self.compatible(obj["case"], task.get("case"), path + "/case")
        matches = [turn for turn in task["turns"] if turn.get("turn_id") == obj["turn_id"]]
        if len(matches) != 1:
            self.add(
                "turn_reference",
                path + "/turn_id",
                "Evidence segment is absent or ambiguous in task input",
            )
            return
        turn = matches[0]
        if turn.get("turn_index") != obj["turn_index"] or obj["turn_index"] > limit:
            self.add(
                "future_evidence",
                path + "/turn_index",
                "Evidence segment index is inconsistent or beyond the boundary",
            )
        if obj["observed_turn"] < obj["turn_index"]:
            self.add(
                "evidence_observed_before_source",
                path + "/observed_turn",
                "Evidence cannot be observed before its source segment",
            )
        text = turn.get("text")
        if (
            not isinstance(text, str)
            or not (0 <= obj["start"] < obj["end"] <= len(text))
            or text[obj["start"] : obj["end"]] != obj["quote"]
        ):
            self.add(
                "quote_mismatch",
                path + "/quote",
                "Evidence must exactly equal the source codepoint slice",
            )
        if (
            turn.get("role") in {"caller", "dispatcher", "third_party", "unknown"}
            and obj["source_kind"] != turn["role"]
        ):
            self.add(
                "evidence_source_kind",
                path + "/source_kind",
                "Source kind differs from the registered segment role",
            )

    def check_subject(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        if obj["parent_subject_ref"]:
            self.resolve(
                "subject", obj["parent_subject_ref"], path + "/parent_subject_ref", obj, limit
            )
            seen = {obj["subject_id"]}
            current: Mapping[str, Any] = obj
            while current.get("parent_subject_ref"):
                target = current["parent_subject_ref"]
                if target in seen:
                    self.add(
                        "subject_cycle",
                        path + "/parent_subject_ref",
                        "Subject hierarchy has a cycle",
                    )
                    break
                seen.add(target)
                current = self.regs["subject"].get(target, {})
        self.refs("evidence", obj["evidence_refs"], path + "/evidence_refs", obj, limit)

    def field_rules(self) -> dict[str, dict[str, str]]:
        if self.fields is None:
            self.fields = {}
            try:
                csv_path = self.root / "configs" / "field_definitions.csv"
                with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                    for row in csv.DictReader(stream):
                        if row["slot"] in self.fields:
                            self.add(
                                "field_dictionary",
                                "/context/field_definitions",
                                "Field dictionary has duplicate slots",
                            )
                        self.fields[row["slot"]] = row
            except (OSError, KeyError, csv.Error):
                self.add(
                    "field_dictionary",
                    "/context/field_definitions",
                    "Field dictionary cannot be loaded",
                )
        return self.fields

    def fact_data(
        self,
        data: Mapping[str, Any],
        owner: Mapping[str, Any],
        path: str,
        limit: int,
        accepted: bool,
    ) -> None:
        self.resolve("subject", data["subject_ref"], path + "/subject_ref", owner, limit)
        subject = self.regs["subject"].get(data["subject_ref"])
        rule = self.field_rules().get(data["slot"])
        if rule is None:
            self.add("slot_unknown", path + "/slot", "Slot is absent from the field dictionary")
        elif subject and subject.get("subject_type") not in rule["subject_types"].split("|"):
            self.add(
                "slot_subject_type",
                path + "/subject_ref",
                "Slot does not apply to this subject type",
            )
        value = data["normalized_value"]
        if rule and value is not None:
            kind = rule["value_type"]
            if (kind == "text" and not isinstance(value, str)) or (
                kind == "boolean" and type(value) is not bool
            ):
                self.add(
                    "slot_value_type",
                    path + "/normalized_value",
                    "Value type differs from the field definition",
                )
            if kind == "integer_or_range":
                values: list[int] = []
                if type(value) is int:
                    values = [value]
                elif (
                    isinstance(value, Mapping)
                    and value.get("kind") == "range"
                    and type(value.get("min")) is int
                    and type(value.get("max")) is int
                ):
                    values = [value["min"], value["max"]]
                    if value["min"] > value["max"]:
                        self.add(
                            "range_order",
                            path + "/normalized_value",
                            "Range minimum exceeds maximum",
                        )
                    if value.get("unit") != rule["unit"]:
                        self.add(
                            "range_unit",
                            path + "/normalized_value/unit",
                            "Range unit differs from the field definition",
                        )
                else:
                    self.add(
                        "slot_value_type",
                        path + "/normalized_value",
                        "Count/floor must be an integer or typed range; bool is not an int",
                    )
                for boundary in values:
                    if (rule["minimum"] and boundary < int(rule["minimum"])) or (
                        rule["maximum"] and boundary > int(rule["maximum"])
                    ):
                        self.add(
                            "slot_value_bounds",
                            path + "/normalized_value",
                            "Value exceeds the field bounds",
                        )
        self.rules_refs(data["normalization_refs"], path + "/normalization_refs")
        if (
            value is not None
            and (type(value) is not str or value != data["raw_value"])
            and not data["normalization_refs"]
        ):
            self.add(
                "normalization_basis",
                path + "/normalization_refs",
                "Changed or typed normalized value requires an explicit registered rule",
            )
        observed = min(limit, data["observed_turn"])
        if data["observed_turn"] > limit:
            self.add(
                "future_observation",
                path + "/observed_turn",
                "Fact proposal exceeds the consuming phase",
            )
        evidence = self.refs(
            "evidence", data["evidence_refs"], path + "/evidence_refs", owner, observed
        )
        if any(item.get("turn_index", observed + 1) > data["observed_turn"] for item in evidence):
            self.add(
                "fact_observed_before_evidence",
                path + "/observed_turn",
                "Fact cannot precede any sufficient evidence segment",
            )
        if data["context_required"] and (
            len(evidence) < 2 or len({item.get("turn_index") for item in evidence}) < 2
        ):
            self.add(
                "answer_context_missing",
                path + "/evidence_refs",
                "Contextual answer requires evidence from distinct context and answer segments",
            )
        if accepted and data["speech_act"] not in {"statement", "answer"}:
            self.add(
                "nonfactual_speech_act",
                path + "/speech_act",
                "Questions, instructions and hypotheses cannot enter the accepted fact registry",
            )
        if (
            data["valid_time_status"] == "explicit_text"
            and evidence
            and not any(data["valid_time_text"] in item["quote"] for item in evidence)
        ):
            self.add(
                "time_expression_source",
                path + "/valid_time_text",
                "Declared time expression is absent from its quoted sources",
            )

    def check_fact(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        self.fact_data(obj, obj, path, limit, True)
        if obj["origin_candidate_ref"]:
            candidate = self.resolve(
                "candidate",
                obj["origin_candidate_ref"],
                path + "/origin_candidate_ref",
                obj,
                obj["observed_turn"],
            )
            if candidate and candidate.get("admission_status") != "accepted":
                self.add(
                    "candidate_not_accepted",
                    path + "/origin_candidate_ref",
                    "Registered fact refers to an unaccepted candidate",
                )

    def check_candidate(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        self.fact_data(
            obj["proposed_fact"],
            obj,
            path + "/proposed_fact",
            limit,
            obj["admission_status"] == "accepted",
        )

    def check_operation(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        at = min(limit, obj["observed_turn"])
        self.refs("evidence", obj["evidence_refs"], path + "/evidence_refs", obj, at)
        dependencies = self.refs("operation", obj["depends_on"], path + "/depends_on", obj, at)
        if any(item.get("status") != "accepted" for item in dependencies):
            self.add(
                "operation_dependency_status",
                path + "/depends_on",
                "Operation depends on an unaccepted operation",
            )
        seen: set[str] = set()
        active: set[str] = set()

        def walk(identifier: str) -> None:
            if identifier in active:
                self.add(
                    "operation_cycle",
                    path + "/depends_on",
                    "Operation dependency graph has a cycle",
                )
                return
            if identifier in seen:
                return
            seen.add(identifier)
            active.add(identifier)
            item = self.regs["operation"].get(identifier, {})
            for dependency in item.get("depends_on", []):
                walk(dependency)
            active.remove(identifier)

        walk(obj["operation_id"])
        targets = self.refs("fact", obj["target_fact_ids"], path + "/target_fact_ids", obj, at)
        new = (
            self.resolve("fact", obj["new_fact_id"], path + "/new_fact_id", obj, at)
            if obj["new_fact_id"]
            else None
        )
        prior = _ids(self.context.get("existing_fact_ids"))
        creators = [
            item
            for item in self.regs["operation"].values()
            if item.get("status") == "accepted" and item.get("new_fact_id")
        ]
        if new:
            if obj["new_fact_id"] in prior:
                self.add(
                    "fact_id_reuse",
                    path + "/new_fact_id",
                    "New operation would overwrite a prior fact identity",
                )
            if any(
                item.get("operation_id") != obj["operation_id"]
                and item.get("new_fact_id") == obj["new_fact_id"]
                for item in creators
            ):
                self.add(
                    "fact_id_reuse",
                    path + "/new_fact_id",
                    "New fact identity is consumed by more than one accepted operation",
                )
            origin = new.get("origin_candidate_ref")
            if origin and any(
                item.get("operation_id") != obj["operation_id"]
                and self.regs["fact"]
                .get(item.get("new_fact_id", ""), {})
                .get("origin_candidate_ref")
                == origin
                for item in creators
            ):
                self.add(
                    "candidate_consumed_twice",
                    path + "/new_fact_id",
                    "Candidate is consumed by multiple accepted operations",
                )
        for target in targets:
            for creator in creators:
                if (
                    creator["new_fact_id"] == target["fact_id"]
                    and creator["operation_id"] != obj["operation_id"]
                    and creator.get("observed_turn", at + 1) >= at
                    and creator["operation_id"] not in seen - {obj["operation_id"]}
                ):
                    self.add(
                        "target_not_prior",
                        path + "/target_fact_ids",
                        "Same-phase target requires a preceding dependency",
                    )
        group = targets + ([new] if new else [])
        if obj["operation_type"] in {"CORRECT", "UPDATE_EVENT_STATE", "LINK_CONFLICT"} and group:
            first = group[0]
            if any(
                any(
                    item.get(field) != first.get(field)
                    for field in ("subject_ref", "slot", "scope")
                )
                for item in group[1:]
            ):
                self.add(
                    "operation_scope",
                    path + "/target_fact_ids",
                    "Operation must preserve subject, slot and compatible declared scope",
                )
        if obj["new_fact_id"] in obj["target_fact_ids"]:
            self.add(
                "fact_id_reuse",
                path + "/new_fact_id",
                "Replacement cannot reuse the target fact ID",
            )
        if (
            obj["operation_type"] == "UPDATE_EVENT_STATE"
            and new
            and new.get("valid_time_status") != "explicit_text"
        ):
            self.add(
                "state_update_time",
                path + "/new_fact_id",
                "Reality-state update requires an explicitly sourced time expression",
            )

    def check_state(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        body = {key: value for key, value in obj.items() if key != "state_hash"}
        if canonical_hash(body) != obj["state_hash"]:
            self.add(
                "state_hash",
                path + "/state_hash",
                "State hash differs from the entire immutable snapshot",
            )
        at = min(limit, obj["observed_turn"])
        previous = (
            self.resolve("state", obj["previous_state_ref"], path + "/previous_state_ref", obj, at)
            if obj["previous_state_ref"]
            else None
        )
        if previous and previous.get("state_version", obj["state_version"]) >= obj["state_version"]:
            self.add(
                "state_version",
                path + "/state_version",
                "State version must follow its predecessor",
            )
        with self.snapshot(obj, path):
            for kind in ("subject", "evidence", "fact", "operation"):
                registry = IDENTIFIERS[kind][0]
                for index, item in enumerate(obj[registry]):
                    self.compatible(item["case"], obj["case"], path + f"/{registry}/{index}/case")
                    self.visit(item, path + f"/{registry}/{index}", at)
            active = self.refs("fact", obj["active_fact_refs"], path + "/active_fact_refs", obj, at)
            if any(item["lifecycle"] != "active" for item in active):
                self.add(
                    "inactive_fact",
                    path + "/active_fact_refs",
                    "Current view contains a superseded or retracted fact",
                )
            self.unique(obj["relations"], "relation_id", path + "/relations")
            relation_types = {
                "CORRECT": "correction",
                "RETRACT": "retraction",
                "UPDATE_EVENT_STATE": "state_update",
                "CONFIRM": "confirmation",
                "LINK_CONFLICT": "conflict",
            }
            for index, relation in enumerate(obj["relations"]):
                location = path + f"/relations/{index}"
                self.refs("fact", relation["fact_refs"], location + "/fact_refs", obj, at)
                operation = self.resolve(
                    "operation", relation["operation_ref"], location + "/operation_ref", obj, at
                )
                if (
                    operation
                    and relation_types.get(operation["operation_type"]) != relation["relation_type"]
                ):
                    self.add(
                        "relation_type",
                        location,
                        "Relation differs from the explicit operation type",
                    )
                if operation and set(relation["fact_refs"]) != set(
                    operation["target_fact_ids"]
                    + ([operation["new_fact_id"]] if operation["new_fact_id"] else [])
                ):
                    self.add(
                        "relation_facts",
                        location,
                        "Relation facts differ from the operation targets/replacement",
                    )
            coverage_keys: set[tuple[str, str]] = set()
            for index, item in enumerate(obj["slot_coverage"]):
                location = path + f"/slot_coverage/{index}"
                key = (item["subject_ref"], item["slot"])
                if key in coverage_keys:
                    self.add(
                        "duplicate_coverage",
                        location,
                        "Subject/slot coverage is declared twice",
                    )
                coverage_keys.add(key)
                self.resolve("subject", item["subject_ref"], location + "/subject_ref", obj, at)
                facts = self.refs("fact", item["fact_refs"], location + "/fact_refs", obj, at)
                if any((fact["subject_ref"], fact["slot"]) != key for fact in facts):
                    self.add(
                        "coverage_scope",
                        location,
                        "Coverage facts belong to a different subject/slot",
                    )
                if item["status"] == "explicit_unknown" and any(
                    fact["epistemic"] != "explicit_unknown" for fact in facts
                ):
                    self.add(
                        "coverage_epistemic",
                        location,
                        "Explicit-unknown coverage requires explicit-unknown facts",
                    )
            if previous:
                old = {fact["fact_id"]: fact for fact in previous["facts"]}
                immutable = (
                    "subject_ref",
                    "slot",
                    "scope",
                    "raw_value",
                    "normalized_value",
                    "polarity",
                    "epistemic",
                    "speech_act",
                    "source_kind",
                    "observed_turn",
                    "valid_time_status",
                    "valid_time_text",
                )
                for fact in obj["facts"]:
                    if fact["fact_id"] in old and any(
                        fact[field] != old[fact["fact_id"]][field] for field in immutable
                    ):
                        self.add(
                            "fact_rewritten",
                            path + "/facts",
                            "Existing fact content was rewritten instead of typed replacement",
                        )

    def bound_state(
        self, obj: Mapping[str, Any], path: str, limit: int
    ) -> Mapping[str, Any] | None:
        state = self.resolve("state", obj["state_ref"], path + "/state_ref", obj, limit)
        if state and (
            state["state_version"] != obj["state_version"]
            or state["state_hash"] != obj["state_hash"]
        ):
            self.add(
                "state_binding",
                path + "/state_ref",
                "State ID, version and hash do not identify the same snapshot",
            )
        return state

    def check_plan(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        state = self.bound_state(obj, path, limit)
        self.unique(obj["items"], "item_id", path + "/items")
        if not state:
            return
        with self.snapshot(state, path + "/state_ref"):
            for index, item in enumerate(obj["items"]):
                location = path + f"/items/{index}"
                if item["item_kind"] == "requirement":
                    self.rules_refs([item["requirement_ref"]], location + "/requirement_ref")
                    continue
                facts = self.refs("fact", item["fact_refs"], location + "/fact_refs", obj, limit)
                self.refs(
                    "evidence", item["evidence_refs"], location + "/evidence_refs", obj, limit
                )
                if not set(item["fact_refs"]) <= set(state["active_fact_refs"]):
                    self.add(
                        "plan_inactive_fact",
                        location + "/fact_refs",
                        "Plan facts must belong to the bound state's active view",
                    )
                related = {ref for fact in facts for ref in fact["evidence_refs"]}
                if not set(item["evidence_refs"]) <= related or any(
                    not set(fact["evidence_refs"]) & set(item["evidence_refs"]) for fact in facts
                ):
                    self.add(
                        "plan_evidence_binding",
                        location + "/evidence_refs",
                        "Plan evidence must support its linked facts",
                    )
                needed = {"preserve_source"}
                for fact in facts:
                    needed.update(
                        {
                            "uncertain": {"preserve_uncertainty"},
                            "estimated": {"preserve_estimate"},
                            "explicit_unknown": {"preserve_unknown"},
                        }.get(fact["epistemic"], set())
                    )
                    if fact["polarity"] == "negative":
                        needed.add("preserve_negation")
                    if fact["context_required"] and not set(fact["evidence_refs"]) <= set(
                        item["evidence_refs"]
                    ):
                        self.add(
                            "answer_context_missing",
                            location + "/evidence_refs",
                            "Plan dropped declared necessary answer context",
                        )
                if any(
                    relation["relation_type"] == "conflict"
                    and set(relation["fact_refs"]) & set(item["fact_refs"])
                    for relation in state["relations"]
                ):
                    needed.add("preserve_conflict")
                if not needed <= set(item["required_properties"]):
                    self.add(
                        "plan_required_properties",
                        location + "/required_properties",
                        "Plan omits required source, epistemic, polarity or conflict metadata",
                    )

    def check_report(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        state = self.bound_state(obj, path, limit)
        plan = self.resolve("plan", obj["plan_ref"], path + "/plan_ref", obj, limit)
        self.unique(obj["claims"], "claim_id", path + "/claims")
        if plan and any(
            obj[field] != plan[field] for field in ("state_ref", "state_version", "state_hash")
        ):
            self.add(
                "report_plan_state",
                path + "/plan_ref",
                "Report and plan refer to different state versions",
            )
        if state and plan:
            with self.snapshot(state, path + "/state_ref"):
                items = {item["item_id"]: item for item in plan["items"]}
                for index, claim in enumerate(obj["claims"]):
                    location = path + f"/claims/{index}"
                    if (
                        not 0 <= claim["start"] < claim["end"] <= len(obj["body"])
                        or obj["body"][claim["start"] : claim["end"]] != claim["text"]
                    ):
                        self.add(
                            "claim_slice",
                            location,
                            "Claim text must equal its report-body codepoint slice",
                        )
                    selected = [items[ref] for ref in claim["plan_item_refs"] if ref in items]
                    if len(selected) != len(claim["plan_item_refs"]):
                        self.add(
                            "plan_item_reference",
                            location + "/plan_item_refs",
                            "Claim refers to an unknown plan item",
                        )
                    if any(item["item_kind"] != claim["claim_kind"] for item in selected):
                        self.add("claim_kind", location, "Claim and linked plan item kinds differ")
                    if not set(claim["fact_refs"]) <= {
                        ref for item in selected for ref in item["fact_refs"]
                    } or not set(claim["evidence_refs"]) <= {
                        ref for item in selected for ref in item["evidence_refs"]
                    }:
                        self.add(
                            "claim_plan_binding",
                            location,
                            "Claim facts/evidence are outside its linked plan items",
                        )
                    self.refs("fact", claim["fact_refs"], location + "/fact_refs", obj, limit)
                    self.refs(
                        "evidence", claim["evidence_refs"], location + "/evidence_refs", obj, limit
                    )
        if obj["previous_report_ref"]:
            previous = self.resolve(
                "report", obj["previous_report_ref"], path + "/previous_report_ref", obj, limit
            )
            if previous and previous["report_version"] >= obj["report_version"]:
                self.add(
                    "report_version",
                    path + "/report_version",
                    "Report version must follow its predecessor",
                )
        if obj["check_ref"]:
            check = self.resolve("check", obj["check_ref"], path + "/check_ref", obj, limit)
            if check and (
                check["report_ref"] != obj["report_id"]
                or check["report_version"] != obj["report_version"]
            ):
                self.add(
                    "report_check_version",
                    path + "/check_ref",
                    "Check does not cover this report ID/version",
                )
            if (
                obj["status"] == "succeeded"
                and check
                and (check["overall_status"] != "passed" or not check["checked_entire_body"])
            ):
                self.add(
                    "report_unchecked",
                    path + "/check_ref",
                    "Successful report requires a passing full-body check",
                )

    def check_check(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        report = self.resolve("report", obj["report_ref"], path + "/report_ref", obj, limit)
        scan = (
            self.resolve("source_scan", obj["scan_ref"], path + "/scan_ref", obj, limit)
            if obj["scan_ref"]
            else None
        )
        if not report:
            return
        if obj["report_version"] != report["report_version"]:
            self.add(
                "check_report_version",
                path + "/report_version",
                "Check refers to a different report version",
            )
        self.unique(obj["findings"], "finding_id", path + "/findings")
        self.unique(obj["coverage_gaps"], "gap_id", path + "/coverage_gaps")
        claims = {claim["claim_id"]: claim for claim in report["claims"]}
        plan = self.regs["plan"].get(report["plan_ref"], {})
        item_ids = {item["item_id"] for item in plan.get("items", [])}
        state = self.regs["state"].get(report["state_ref"])
        manager = self.snapshot(state, path + "/state_ref") if state else _nothing()
        with manager:
            for index, finding in enumerate(obj["findings"]):
                location = path + f"/findings/{index}"
                if finding["claim_ref"] and finding["claim_ref"] not in claims:
                    self.add(
                        "claim_reference",
                        location + "/claim_ref",
                        "Finding refers to an unknown claim of this report",
                    )
                if not set(finding["plan_item_refs"]) <= item_ids:
                    self.add(
                        "plan_item_reference",
                        location + "/plan_item_refs",
                        "Finding refers to another or missing plan",
                    )
                self.refs("fact", finding["fact_refs"], location + "/fact_refs", obj, limit)
                self.refs(
                    "evidence", finding["evidence_refs"], location + "/evidence_refs", obj, limit
                )
                if finding["status"] == "supported" and finding["check_level"] != "semantic":
                    self.add(
                        "semantic_support_level",
                        location,
                        "Nonsemantic checks cannot claim semantic support",
                    )
            self.check_gaps(obj["coverage_gaps"], obj, path + "/coverage_gaps", limit)
        if obj["overall_status"] == "passed":
            if (
                not obj["checked_entire_body"]
                or not scan
                or obj["coverage_gaps"]
                or any(
                    finding["status"]
                    in {"contradicted", "insufficient_evidence", "missing", "not_evaluated"}
                    for finding in obj["findings"]
                )
            ):
                self.add(
                    "check_not_passable",
                    path + "/overall_status",
                    "Passing check requires full-body & scan coverage without unresolved gaps",
                )
            for claim in report["claims"]:
                findings = [f for f in obj["findings"] if f["claim_ref"] == claim["claim_id"]]
                if claim["claim_kind"] == "fact" and not any(
                    f["check_level"] == "semantic" and f["status"] == "supported" for f in findings
                ):
                    self.add(
                        "unchecked_claim",
                        path + "/findings",
                        "A report fact claim lacks a declared semantic support finding",
                    )

    def check_gaps(
        self,
        gaps: list[Mapping[str, Any]],
        owner: Mapping[str, Any],
        path: str,
        limit: int,
    ) -> None:
        self.unique(gaps, "gap_id", path)
        for index, gap in enumerate(gaps):
            self.refs("fact", gap["fact_refs"], path + f"/{index}/fact_refs", owner, limit)
            self.rules_refs(gap["rule_refs"], path + f"/{index}/rule_refs")

    def check_source_scan(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        self.rules_refs(obj["policy_refs"], path + "/policy_refs")
        self.unique(obj["candidates"], "candidate_id", path + "/candidates")
        for index, candidate in enumerate(obj["candidates"]):
            self.compatible(candidate["case"], obj["case"], path + f"/candidates/{index}/case")
            self.visit(candidate, path + f"/candidates/{index}", limit)
        self.check_gaps(obj["requirement_gaps"], obj, path + "/requirement_gaps", limit)

    def check_repair(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        before = self.resolve(
            "report", obj["before_report_ref"], path + "/before_report_ref", obj, limit
        )
        after = (
            self.resolve("report", obj["after_report_ref"], path + "/after_report_ref", obj, limit)
            if obj["after_report_ref"]
            else None
        )
        recheck = (
            self.resolve("check", obj["recheck_ref"], path + "/recheck_ref", obj, limit)
            if obj["recheck_ref"]
            else None
        )
        self.refs("operation", obj["operation_refs"], path + "/operation_refs", obj, limit)
        attempts = {
            item["repair_id"]
            for item in self.regs["repair"].values()
            if item.get("case") == obj["case"] and item.get("semantic_attempt_consumed")
        }
        if len(attempts) > 1:
            self.add(
                "repair_budget",
                path + "/semantic_attempt_consumed",
                "Case has consumed more than one semantic repair attempt",
            )
        issues = _ids(self.context.get("issues"))
        for check in self.regs["check"].values():
            if (
                before
                and check.get("report_ref") == before["report_id"]
                and check.get("report_version") == before["report_version"]
            ):
                issues.update(f["finding_id"] for f in check.get("findings", []))
                issues.update(g["gap_id"] for g in check.get("coverage_gaps", []))
        if before:
            issues.update(item["issue_id"] for item in before["unresolved_items"])
        for index, identifier in enumerate(obj["issue_refs"]):
            if identifier not in issues:
                self.add(
                    "repair_issue_reference",
                    path + f"/issue_refs/{index}",
                    "Repair issue is not registered for the before-report version",
                )
        if obj["status"] == "not_needed" and any(
            obj[key]
            for key in (
                "issue_refs",
                "operation_refs",
                "changed_claim_refs",
                "after_report_ref",
                "recheck_ref",
            )
        ):
            self.add(
                "repair_not_needed_changes",
                path,
                "Not-needed repair cannot contain changes or consumed issues",
            )
        if before and after:
            if (
                after["report_version"] != before["report_version"] + 1
                or after["semantic_revision_count"] != before["semantic_revision_count"] + 1
                or after["previous_report_ref"] != before["report_id"]
            ):
                self.add(
                    "repair_report_version",
                    path + "/after_report_ref",
                    "Repair must produce the next linked report version/revision",
                )
            old = {claim["claim_id"]: claim for claim in before["claims"]}
            new = {claim["claim_id"]: claim for claim in after["claims"]}
            changed = {
                identifier
                for identifier in set(old) | set(new)
                if old.get(identifier) != new.get(identifier)
            }
            if not changed <= set(obj["changed_claim_refs"]) or not set(
                obj["changed_claim_refs"]
            ) <= set(old) | set(new):
                self.add(
                    "repair_changed_claims",
                    path + "/changed_claim_refs",
                    "Changed claims are unregistered or missing from the change record",
                )
        if (
            recheck
            and after
            and (
                recheck["report_ref"] != after["report_id"]
                or recheck["report_version"] != after["report_version"]
                or not recheck["checked_entire_body"]
            )
        ):
            self.add(
                "repair_recheck_version",
                path + "/recheck_ref",
                "Recheck must cover the entire after-report version",
            )

    def check_prediction(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        state = (
            self.resolve("state", obj["state_ref"], path + "/state_ref", obj, limit)
            if obj["state_ref"]
            else None
        )
        report = (
            self.resolve("report", obj["report_ref"], path + "/report_ref", obj, limit)
            if obj["report_ref"]
            else None
        )
        check = (
            self.resolve("check", obj["check_ref"], path + "/check_ref", obj, limit)
            if obj["check_ref"]
            else None
        )
        if (
            report
            and state
            and (
                report["state_ref"] != state["state_id"]
                or report["state_hash"] != state["state_hash"]
                or report["state_version"] != state["state_version"]
            )
        ):
            self.add(
                "prediction_state_binding",
                path,
                "Prediction report and state versions differ",
            )
        if (
            check
            and report
            and (
                check["report_ref"] != report["report_id"]
                or check["report_version"] != report["report_version"]
            )
        ):
            self.add(
                "prediction_check_binding",
                path,
                "Prediction check and report versions differ",
            )
        if obj["status"] == "succeeded" and (
            not report
            or report["status"] != "succeeded"
            or not check
            or check["overall_status"] != "passed"
        ):
            self.add(
                "prediction_unchecked",
                path + "/status",
                "Successful prediction requires a successful report and passing matching check",
            )

    def check_annotation(self, obj: Mapping[str, Any], path: str, limit: int) -> None:
        if self.context.get("purpose") not in {"annotation", "evaluation"}:
            self.add(
                "annotation_access",
                path,
                "Annotation is allowed only in explicit annotation/evaluation context",
            )
            return
        with self.snapshot(obj, path):
            for kind in ("subject", "evidence", "fact", "operation"):
                registry = IDENTIFIERS[kind][0]
                for index, item in enumerate(obj[registry]):
                    self.compatible(item["case"], obj["case"], path + f"/{registry}/{index}/case")
                    self.visit(item, path + f"/{registry}/{index}", limit)


def validate_document(
    document: Any,
    *,
    context: Mapping[str, Any] | None = None,
    project_root: str | Path = DEFAULT_ROOT,
) -> list[dict[str, str]]:
    """Return sorted deterministic validation errors without mutating inputs."""
    validation = _Validation(document, context, project_root)
    if context is not None and not isinstance(context, Mapping):
        validation.add("context_type", "/context", "Context must be an object")
    validation.visit(document)
    return sorted(validation.errors, key=lambda item: (item["path"], item["code"], item["message"]))


def assert_valid(
    document: Any,
    *,
    context: Mapping[str, Any] | None = None,
    project_root: str | Path = DEFAULT_ROOT,
) -> Any:
    """Validate an A_v2 contract document or raise `ContractValidationError`."""
    errors = validate_document(document, context=context, project_root=project_root)
    if errors:
        raise ContractValidationError(errors)
    return document
