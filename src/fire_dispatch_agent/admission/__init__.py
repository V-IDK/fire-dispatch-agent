"""Evidence verification, A_v2 contract validation, 23-slot rules, and 7-op DAG engine."""

from fire_dispatch_agent.admission.contracts import (
    assert_valid,
    canonical_hash,
    json_dumps_canonical,
    strict_json_loads,
    validate_document,
)
from fire_dispatch_agent.admission.engine import (
    ADVISORY_ISSUES,
    OPERATION_TYPES,
    admit_proposal,
    build_reportable_view,
    execute_admission,
    topological_order,
    validate_admission_inputs,
)
from fire_dispatch_agent.admission.errors import (
    AdmissionError,
    ContractValidationError,
    StateConflictError,
)
from fire_dispatch_agent.admission.evidence import (
    materialize_for_admission,
    use_turn_ids,
    verify_case_identity,
    verify_evidence_slices,
)
from fire_dispatch_agent.admission.slots import (
    INITIAL_RELATION_SLOT_MAP,
    SlotRule,
    load_field_definitions,
    resolve_slot_name,
    validate_slot_redlines,
)

__all__ = [
    "ADVISORY_ISSUES",
    "AdmissionError",
    "ContractValidationError",
    "INITIAL_RELATION_SLOT_MAP",
    "OPERATION_TYPES",
    "SlotRule",
    "StateConflictError",
    "admit_proposal",
    "assert_valid",
    "build_reportable_view",
    "canonical_hash",
    "execute_admission",
    "json_dumps_canonical",
    "load_field_definitions",
    "materialize_for_admission",
    "resolve_slot_name",
    "strict_json_loads",
    "topological_order",
    "use_turn_ids",
    "validate_admission_inputs",
    "validate_document",
    "validate_slot_redlines",
    "verify_case_identity",
    "verify_evidence_slices",
]
