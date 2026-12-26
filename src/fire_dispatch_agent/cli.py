"""Unified CLI entrypoint for Fire Dispatch Agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from fire_dispatch_agent import __version__
from fire_dispatch_agent.command.agent import CommandAgent
from fire_dispatch_agent.config import Settings, detect_project_root, get_settings
from fire_dispatch_agent.intake.audio import transcribe_audio_to_task_input
from fire_dispatch_agent.intake.pipeline import run_intake_pipeline
from fire_dispatch_agent.observability import configure_tracer
from fire_dispatch_agent.storage.sandbox import seed_sandbox

DEFAULT_REPLAY_FIXTURE = detect_project_root() / "data" / "fixtures" / "call_fire_residential.json"
DEFAULT_REPLAY_QUERIES = (
    "这起警情现在被困人数核实了吗？报警人原话怎么说的？",
    "这起警情周边500米有哪些消火栓和最近的消防站？",
    "近三年明湖市火灾警情总体趋势如何？",
)


def _resolve_runtime(
    *,
    db_arg: str | None,
    mode_arg: str | None,
    default_mode: str | None = None,
) -> tuple[Settings, Path]:
    base = get_settings()
    effective_mode = mode_arg or default_mode or base.mode
    if db_arg:
        db_path = Path(db_arg).resolve()
    else:
        db_path = base.resolve_path(base.sandbox_db)
    settings = Settings.model_validate(
        {**base.model_dump(), "mode": effective_mode, "sandbox_db": db_path}
    )
    configure_tracer(settings)
    return settings, db_path


def _extract_report_summary(report: dict[str, Any] | None) -> dict[str, Any]:
    if not report:
        return {
            "template_id": None,
            "category_name": None,
            "district": None,
            "review_checks": [],
            "markdown": None,
        }
    routing = report.get("routing")
    if routing is None and isinstance(report.get("fact_plan"), dict):
        routing = report["fact_plan"].get("routing")
    routing = routing if isinstance(routing, dict) else {}
    return {
        "template_id": report.get("template_id") or routing.get("template_id"),
        "category_name": report.get("category_name") or routing.get("category_name"),
        "district": report.get("district") or routing.get("district"),
        "review_checks": list(report.get("review_checks") or []),
        "markdown": report.get("markdown"),
    }


def _cmd_seed(args: argparse.Namespace) -> int:
    _, db_path = _resolve_runtime(db_arg=args.db, mode_arg=None)
    seeded = seed_sandbox(db_path)
    payload = {"status": "ok", "db_path": str(seeded)}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"[seed] Synthetic firefighting sandbox ready: {seeded}")
    return 0


def _cmd_intake(args: argparse.Namespace) -> int:
    input_path = Path(args.task_input).resolve()
    if not input_path.is_file():
        print(f"Error: task input file not found: {input_path}", file=sys.stderr)
        return 1

    settings, db_path = _resolve_runtime(db_arg=args.db, mode_arg=args.mode)
    if input_path.suffix.lower() == ".wav":
        stem = input_path.stem
        incident_id = (args.incident_id or f"INC_AUDIO_{stem}").strip()
        call_id = (args.call_id or f"CALL_AUDIO_{stem}").strip()
        try:
            task_input = transcribe_audio_to_task_input(
                input_path,
                incident_id=incident_id,
                call_id=call_id,
                asr_backend=settings.asr_backend,
                whisper_model=settings.whisper_model,
            )
        except (RuntimeError, ValueError) as exc:
            print(f"Error: audio intake failed: {exc}", file=sys.stderr)
            return 1
    else:
        task_input = json.loads(input_path.read_text(encoding="utf-8"))
    result = run_intake_pipeline(
        task_input,
        close=args.close,
        call_label=args.call_label,
        settings=settings,
        db_path=db_path,
    )
    view = result.get("view") or {}
    rpt = _extract_report_summary(result.get("report"))
    summary = {
        "incident_id": result["incident_id"],
        "call_id": result["call_id"],
        "status": result["status"],
        "handoff_status": result.get("handoff_status"),
        "reused_closed": bool(result.get("reused_closed", False)),
        "current_facts": len(view.get("current_facts", [])),
        "unresolved_facts": len(view.get("unresolved_facts", [])),
        "disputed_facts": len(view.get("disputed_facts", [])),
        "pending_candidates": len(view.get("pending_candidates", [])),
        "evidence_count": len(view.get("evidence", [])),
        "report": rpt,
        "db_path": str(db_path),
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    print(
        f"[intake] incident_id={summary['incident_id']} call_id={summary['call_id']} "
        f"status={summary['status']} handoff={summary['handoff_status']}"
    )
    print(
        f"  facts: current={summary['current_facts']} unresolved={summary['unresolved_facts']} "
        f"disputed={summary['disputed_facts']} pending={summary['pending_candidates']} "
        f"evidence={summary['evidence_count']}"
    )
    if rpt["markdown"]:
        print("\n" + rpt["markdown"])
    return 0


def _print_command_answer(query: str, res: Any) -> None:
    print(f"\nQ: {query}")
    print(
        f"   [route={res.route_tier} scenario={res.scenario_id or '-'} "
        f"tables={len(res.result_sets)} charts={len(res.charts)}]"
    )
    print(f"A: {res.answer}")
    if res.charts:
        titles = ", ".join(f"{c['title']}({c['type']})" for c in res.charts)
        print(f"   [charts]: {titles}")
    if res.group_messages and res.group_messages.get("message_count"):
        print(
            f"   [group_chat]: {res.group_messages['message_count']} unretracted messages "
            f"(media={res.group_messages.get('media_count', 0)})"
        )


def _cmd_chat(args: argparse.Namespace) -> int:
    settings, db_path = _resolve_runtime(db_arg=args.db, mode_arg=args.mode)
    if not db_path.exists():
        seed_sandbox(db_path)

    agent = CommandAgent(settings=settings, db_path=db_path)
    try:
        if args.query:
            res = agent.ask(
                args.query,
                incident_id=args.incident_id,
                conversation_id=args.conversation_id,
                user_id=args.user_id,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "conversation_id": res.conversation_id,
                            "incident_id": res.incident_id,
                            "leaf_entry_id": res.leaf_entry_id,
                            "compaction": res.compaction,
                            "route_tier": res.route_tier,
                            "scenario_id": res.scenario_id,
                            "answer": res.answer,
                            "thinking": res.thinking,
                            "result_sets": res.result_sets,
                            "charts": res.charts,
                            "group_messages": res.group_messages,
                            "upstream_context": res.upstream_context,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                _print_command_answer(args.query, res)
            return 0

        conv_id = args.conversation_id
        print(
            f"Fire Dispatch Agent interactive chat (mode={settings.mode}, "
            f"incident_id={args.incident_id or 'none'}). "
            "Commands: /compact [focus], /tree, /branch <entry_id>, exit."
        )
        while True:
            try:
                line = input("\nfda> ").strip()
            except EOFError:
                break
            if not line or line.lower() in {"exit", "quit", "q"}:
                break
            if line.startswith("/compact"):
                if not conv_id:
                    print("[compact] 当前暂无活动会话。")
                    continue
                extra = line[len("/compact") :].strip() or None
                cmp_res = agent.compact_conversation(
                    conv_id, custom_instructions=extra, trigger="manual", force=True
                )
                if cmp_res.get("compacted"):
                    print(
                        f"[compact] 已生成压缩节点 {cmp_res['compaction_entry_id']}："
                        f"折叠 {cmp_res['compacted_count']} 条历史记录，"
                        f"first_kept_entry_id={cmp_res['first_kept_entry_id']}，"
                        f"估算 token {cmp_res['tokens_before']} -> {cmp_res['tokens_after']}"
                    )
                else:
                    print(f"[compact] 未执行压缩：{cmp_res.get('reason')}")
                continue
            if line == "/tree":
                if not conv_id:
                    print("[tree] 当前暂无活动会话。")
                    continue
                tree = agent.repo.get_session_tree(conv_id)
                print(
                    f"[tree] conversation={conv_id} active_leaf={tree['active_leaf_id']} "
                    f"entries={tree['entry_count']} compactions={tree['compaction_count']} "
                    f"leaves={tree['leaves']}"
                )
                for entry in tree["entries"]:
                    mark = "*" if entry["entry_id"] == tree["active_leaf_id"] else " "
                    preview = " ".join(str(entry["content"]).split())[:50]
                    print(
                        f"  {mark} {entry['entry_id']} <- {entry['parent_id'] or 'ROOT'} "
                        f"[{entry['entry_type']}/{entry['role'] or '-'}] {preview}"
                    )
                continue
            if line.startswith("/branch "):
                if not conv_id:
                    print("[branch] 当前暂无活动会话。")
                    continue
                target_leaf = line[len("/branch ") :].strip()
                try:
                    switched = agent.repo.switch_conversation_leaf(conv_id, target_leaf)
                    print(
                        f"[branch] 活动叶节点已切换：{switched['previous_leaf_id']} -> "
                        f"{switched['active_leaf_id']}"
                        f"（当前分支深度 {switched['active_path_length']}）"
                    )
                except ValueError as exc:
                    print(f"[branch] 切换失败：{exc}")
                continue
            res = agent.ask(
                line,
                incident_id=args.incident_id,
                conversation_id=conv_id,
                user_id=args.user_id,
            )
            conv_id = res.conversation_id
            _print_command_answer(line, res)
        return 0
    finally:
        agent.close()


def _cmd_replay(args: argparse.Namespace) -> int:
    fixture_path = Path(args.fixture).resolve() if args.fixture else DEFAULT_REPLAY_FIXTURE
    if not fixture_path.is_file():
        print(f"Error: fixture file not found: {fixture_path}", file=sys.stderr)
        return 1

    settings, db_path = _resolve_runtime(
        db_arg=args.db,
        mode_arg=args.mode,
        default_mode="offline",
    )
    seed_sandbox(db_path)
    task_input = json.loads(fixture_path.read_text(encoding="utf-8"))
    agent = CommandAgent(settings=settings, db_path=db_path)
    try:
        intake_res = run_intake_pipeline(
            task_input,
            close=True,
            settings=settings,
            llm_client=agent.llm_client,
            retriever=agent.retriever,
            db_path=db_path,
        )
        incident_id = str(intake_res["incident_id"])
        rpt = _extract_report_summary(intake_res.get("report"))
        view = intake_res.get("view") or {}

        qa_outputs: list[dict[str, Any]] = []
        conv_id: str | None = None
        for idx, question in enumerate(DEFAULT_REPLAY_QUERIES):
            q_incident = incident_id if idx < 2 else None
            res = agent.ask(question, incident_id=q_incident, conversation_id=conv_id)
            conv_id = res.conversation_id
            qa_outputs.append(
                {
                    "query": question,
                    "incident_id": q_incident,
                    "route_tier": res.route_tier,
                    "scenario_id": res.scenario_id,
                    "answer": res.answer,
                    "result_set_count": len(res.result_sets),
                    "charts": res.charts,
                    "group_message_count": (
                        res.group_messages.get("message_count", 0) if res.group_messages else 0
                    ),
                    "has_upstream_context": bool(
                        res.upstream_context and res.upstream_context.get("has_upstream_view")
                    ),
                }
            )
    finally:
        agent.close()

    payload = {
        "mode": settings.mode,
        "db_path": str(db_path),
        "fixture": str(fixture_path),
        "upstream": {
            "incident_id": incident_id,
            "call_id": intake_res["call_id"],
            "status": intake_res["status"],
            "handoff_status": intake_res.get("handoff_status"),
            "current_facts": len(view.get("current_facts", [])),
            "unresolved_facts": len(view.get("unresolved_facts", [])),
            "evidence_count": len(view.get("evidence", [])),
            "report": rpt,
        },
        "downstream_qa": qa_outputs,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print("=== Fire Dispatch Agent — End-to-End Offline Replay ===")
    print(f"DB: {db_path} | Fixture: {fixture_path.name} | Mode: {settings.mode}")
    print(
        f"\n[1/2 Upstream Intake] incident_id={incident_id} status={intake_res['status']} "
        f"handoff={intake_res.get('handoff_status')} template={rpt['template_id']}"
    )
    if rpt["markdown"]:
        print("\n" + rpt["markdown"])
    print("[2/2 Downstream Command Q&A (Coupled via incident_id)]")
    for item in qa_outputs:
        print(f"\nQ: {item['query']}")
        print(
            f"   [route={item['route_tier']} scenario={item['scenario_id'] or '-'} "
            f"tables={item['result_set_count']} charts={len(item['charts'])} "
            f"upstream_bridge={item['has_upstream_context']} "
            f"group_msgs={item['group_message_count']}]"
        )
        print(f"A: {item['answer']}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - optional extra
        print(
            "Error: uvicorn/fastapi not installed. Install with `pip install -e '.[api]'`.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    from fire_dispatch_agent.api.app import create_app

    settings, db_path = _resolve_runtime(db_arg=args.db, mode_arg=args.mode)
    app = create_app(settings=settings, db_path=db_path, auto_seed=True)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fda",
        description="Fire Dispatch Agent — evidence-grounded dispatch intake & command Q&A CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command")

    p_seed = sub.add_parser("seed", help="Initialize and seed the synthetic SQLite sandbox.")
    p_seed.add_argument("--db", default=None, help="Path to unified SQLite database.")
    p_seed.add_argument("--json", action="store_true", help="Output structured JSON.")
    p_seed.set_defaults(handler=_cmd_seed)

    p_replay = sub.add_parser(
        "replay",
        help="Run zero-API-key end-to-end upstream intake + downstream Q&A demo.",
    )
    p_replay.add_argument("--fixture", default=None, help="Path to A_v2 task_input JSON fixture.")
    p_replay.add_argument("--db", default=None, help="Path to unified SQLite database.")
    p_replay.add_argument("--mode", choices=["offline", "live"], default=None)
    p_replay.add_argument("--json", action="store_true", help="Output structured JSON.")
    p_replay.set_defaults(handler=_cmd_replay)

    p_intake = sub.add_parser(
        "intake",
        help="Process an A_v2 task_input JSON (or optional 16kHz WAV with ASR) through admission.",
    )
    p_intake.add_argument("task_input", help="Path to A_v2 task_input JSON or 16kHz PCM WAV file.")
    p_intake.add_argument(
        "--incident-id",
        default=None,
        help="Incident ID to bind when ingesting a `.wav` audio file.",
    )
    p_intake.add_argument(
        "--call-id",
        default=None,
        help="Call ID to bind when ingesting a `.wav` audio file.",
    )
    p_intake.add_argument(
        "--close",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Close call and generate T001/T005 initial report (default: true).",
    )
    p_intake.add_argument("--call-label", default=None, help="Optional label for report header.")
    p_intake.add_argument("--db", default=None, help="Path to unified SQLite database.")
    p_intake.add_argument("--mode", choices=["offline", "live"], default=None)
    p_intake.add_argument("--json", action="store_true", help="Output structured JSON.")
    p_intake.set_defaults(handler=_cmd_intake)

    p_chat = sub.add_parser(
        "chat",
        help="Ask the downstream Command Q&A agent (one-shot or interactive REPL).",
    )
    p_chat.add_argument("query", nargs="?", default=None, help="Question text (omit for REPL).")
    p_chat.add_argument("--incident-id", default=None, help="Active incident_id for coupled Q&A.")
    p_chat.add_argument("--conversation-id", default=None, help="Conversation ID to resume.")
    p_chat.add_argument("--user-id", default="commander", help="Operator/commander identifier.")
    p_chat.add_argument("--db", default=None, help="Path to unified SQLite database.")
    p_chat.add_argument("--mode", choices=["offline", "live"], default=None)
    p_chat.add_argument("--json", action="store_true", help="Output structured JSON.")
    p_chat.set_defaults(handler=_cmd_chat)

    p_serve = sub.add_parser("serve", help="Start the unified FastAPI + SSE HTTP server.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    p_serve.add_argument("--db", default=None, help="Path to unified SQLite database.")
    p_serve.add_argument("--mode", choices=["offline", "live"], default=None)
    p_serve.set_defaults(handler=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    return int(handler(args))


if __name__ == "__main__":
    sys.exit(main())
