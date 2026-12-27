import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Code2,
  FileCheck2,
  HelpCircle,
  Loader2,
  Play,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { EvidenceItem, FactItem, IntakeResponse, TaskInput } from "../api/types";
import { Pill, RoleBadge } from "../components/Badges";
import { MarkdownView } from "../components/MarkdownView";
import { useAppStore } from "../store/useAppStore";

/** Slice by Unicode codepoints so offsets match Python `turn.text[start:end]` identically. */
function renderCodepointHighlight(text: string, start: number, end: number) {
  const chars = Array.from(text);
  const safeStart = Math.max(0, Math.min(start, chars.length));
  const safeEnd = Math.max(safeStart, Math.min(end, chars.length));
  return (
    <>
      <span>{chars.slice(0, safeStart).join("")}</span>
      <mark className="rounded bg-amber-400/30 px-0.5 text-amber-100 ring-1 ring-amber-400/70">
        {chars.slice(safeStart, safeEnd).join("")}
      </mark>
      <span>{chars.slice(safeEnd).join("")}</span>
    </>
  );
}

type FactTab = "current" | "unresolved" | "disputed" | "pending";

export function IntakeWorkbench() {
  const qc = useQueryClient();
  const { selectedCitation, setSelectedCitation, jumpToIncidentCommand, openTrace } = useAppStore();

  const [selectedFixture, setSelectedFixture] = useState<string>("call_fire_residential.json");
  const [taskInput, setTaskInput] = useState<TaskInput | null>(null);
  const [rawJson, setRawJson] = useState<string>("");
  const [showJsonEditor, setShowJsonEditor] = useState(false);
  const [closeCall, setCloseCall] = useState(true);
  const [factTab, setFactTab] = useState<FactTab>("current");
  const [result, setResult] = useState<IntakeResponse | null>(null);
  const [jsonErr, setJsonErr] = useState<string | null>(null);

  const turnRefs = useRef<Record<string, HTMLDivElement | null>>({});

  const fixturesQuery = useQuery({
    queryKey: ["fixtures"],
    queryFn: api.listFixtures,
  });

  const fixtureDetailQuery = useQuery({
    queryKey: ["fixture-detail", selectedFixture],
    queryFn: () => api.getFixture(selectedFixture),
    enabled: Boolean(selectedFixture),
  });

  useEffect(() => {
    if (fixtureDetailQuery.data) {
      const ti = fixtureDetailQuery.data.task_input;
      setTaskInput(ti);
      setRawJson(JSON.stringify(ti, null, 2));
      setCloseCall(ti.case.cutoff_id === "end");
      setResult(null);
      setSelectedCitation(null);
      setJsonErr(null);
    }
  }, [fixtureDetailQuery.data, setSelectedCitation]);

  const intakeMutation = useMutation({
    mutationFn: (payload: { task_input: TaskInput; close: boolean }) => api.runIntake(payload),
    onSuccess: (res) => {
      setResult(res);
      if (res.task_input) setTaskInput(res.task_input);
      setSelectedCitation(null);
      qc.invalidateQueries({ queryKey: ["incidents"] });
      qc.invalidateQueries({ queryKey: ["incident-dossier", res.incident_id] });
      qc.invalidateQueries({ queryKey: ["traces"] });
    },
  });

  const evidenceById = useMemo(() => {
    const map: Record<string, EvidenceItem> = {};
    for (const ev of result?.view?.evidence ?? []) {
      map[ev.evidence_id] = ev;
    }
    return map;
  }, [result]);

  const handleRun = () => {
    let payloadToRun = taskInput;
    if (showJsonEditor) {
      try {
        payloadToRun = JSON.parse(rawJson) as TaskInput;
        setTaskInput(payloadToRun);
        setJsonErr(null);
      } catch (e) {
        setJsonErr(`JSON 格式错误：${(e as Error).message}`);
        return;
      }
    }
    if (!payloadToRun) return;
    intakeMutation.mutate({ task_input: payloadToRun, close: closeCall });
  };

  const focusEvidence = (ev: EvidenceItem | undefined, label?: string) => {
    if (!ev) return;
    setSelectedCitation({
      turn_id: ev.turn_id,
      start: ev.start,
      end: ev.end,
      quote: ev.quote,
      factLabel: label,
    });
    const el = turnRefs.current[ev.turn_id];
    el?.scrollIntoView({ behavior: "smooth", block: "center" });
  };

  const renderFactCard = (fact: FactItem, idx: number, bucket: FactTab) => {
    const firstEv = fact.evidence_refs?.map((r) => evidenceById[r]).find(Boolean);
    const active =
      selectedCitation &&
      firstEv &&
      selectedCitation.turn_id === firstEv.turn_id &&
      selectedCitation.start === firstEv.start &&
      selectedCitation.end === firstEv.end;

    return (
      <button
        key={fact.fact_id || fact.temp_id || idx}
        type="button"
        onClick={() => focusEvidence(firstEv, fact.relation)}
        className={`w-full rounded-xl border p-3 text-left text-xs transition ${
          active
            ? "border-amber-400 bg-amber-500/15 ring-1 ring-amber-400/50"
            : bucket === "disputed"
              ? "border-rose-500/35 bg-rose-950/15 hover:border-rose-400/60"
              : bucket === "unresolved"
                ? "border-amber-500/35 bg-amber-950/15 hover:border-amber-400/60"
                : "border-slate-800 bg-slate-900/75 hover:border-emerald-500/45"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-1">
          <span className="font-mono text-[11px] font-semibold text-sky-300">{fact.relation}</span>
          <div className="flex gap-1">
            {fact.epistemic && (
              <Pill tone={fact.epistemic === "asserted" ? "emerald" : "amber"}>
                {fact.epistemic}
              </Pill>
            )}
            {firstEv && (
              <Pill tone="slate">
                {firstEv.turn_id}[{firstEv.start}:{firstEv.end}]
              </Pill>
            )}
          </div>
        </div>
        <div className="mt-1.5 text-sm font-medium text-slate-100">
          {fact.proposed_value === null || fact.proposed_value === undefined ? (
            <span className="italic text-amber-300">NULL（显式未知 / 待核）</span>
          ) : (
            String(
              typeof fact.proposed_value === "object"
                ? JSON.stringify(fact.proposed_value)
                : fact.proposed_value,
            )
          )}
          {fact.unit ? <span className="ml-1 text-xs text-slate-400">{fact.unit}</span> : null}
        </div>
        {fact.unresolved_reasons && fact.unresolved_reasons.length > 0 && (
          <div className="mt-1.5 flex flex-wrap gap-1">
            {fact.unresolved_reasons.map((r) => (
              <Pill key={r} tone="amber">
                {r}
              </Pill>
            ))}
          </div>
        )}
        {firstEv && (
          <p className="mt-1.5 line-clamp-2 border-l-2 border-slate-700 pl-2 text-[11px] text-slate-400">
            「{firstEv.quote}」
          </p>
        )}
      </button>
    );
  };

  const view = result?.view;
  const displayTurns = result?.task_input?.turns ?? taskInput?.turns ?? [];

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden bg-slate-950">
      {/* Control Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/90 bg-slate-900/50 px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-slate-300">合成 119 样例：</span>
          <div className="flex flex-wrap gap-1.5">
            {fixturesQuery.data?.fixtures.map((f) => (
              <button
                key={f.name}
                type="button"
                onClick={() => setSelectedFixture(f.name)}
                className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                  selectedFixture === f.name
                    ? "border-amber-500/60 bg-amber-500/15 font-semibold text-amber-200"
                    : "border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                }`}
              >
                {f.name.replace(".json", "")}
                <span className="ml-1 text-[10px] opacity-70">({f.turn_count}段)</span>
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={closeCall}
              onChange={(e) => setCloseCall(e.target.checked)}
              className="rounded border-slate-700 bg-slate-900 accent-amber-500"
            />
            封板生成初报 (`close=true`)
          </label>
          <button
            type="button"
            onClick={() => setShowJsonEditor((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs transition ${
              showJsonEditor
                ? "border-sky-500/60 bg-sky-500/15 text-sky-200"
                : "border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-600"
            }`}
          >
            <Code2 className="h-3.5 w-3.5" />
            JSON 输入
          </button>
          <button
            type="button"
            disabled={intakeMutation.isPending || !taskInput}
            onClick={handleRun}
            className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-amber-400 disabled:opacity-50"
          >
            {intakeMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5 fill-current" />
            )}
            {intakeMutation.isPending ? "准入引擎运行中..." : "执行接警准入"}
          </button>
        </div>
      </div>

      {/* Optional Error Banner */}
      {(jsonErr || intakeMutation.isError) && (
        <div className="border-b border-rose-500/30 bg-rose-950/30 px-4 py-2 text-xs text-rose-300">
          {jsonErr || `准入执行失败：${(intakeMutation.error as Error).message}`}
        </div>
      )}

      {/* Optional Raw JSON Editor */}
      {showJsonEditor && (
        <div className="border-b border-slate-800 bg-slate-900/80 px-4 py-3">
          <div className="mb-1 flex items-center justify-between text-[11px] text-slate-400">
            <span>A_v2 `task_input` JSON（支持直接修改后执行准入测试红线与前缀校验）</span>
          </div>
          <textarea
            rows={8}
            value={rawJson}
            onChange={(e) => setRawJson(e.target.value)}
            className="w-full rounded-xl border border-slate-700 bg-slate-950 p-3 font-mono text-[11px] text-slate-200 focus:border-sky-500/60 focus:outline-none"
          />
        </div>
      )}

      {/* 3-Column Evidence-Grounded Workbench */}
      <div className="grid min-h-0 flex-1 grid-cols-1 divide-y divide-slate-800/90 overflow-hidden lg:grid-cols-12 lg:divide-x lg:divide-y-0">
        {/* Col 1: Transcript & Character-Level Citation Highlighting */}
        <section className="flex min-h-0 flex-col lg:col-span-4">
          <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-2.5">
            <div>
              <h3 className="text-xs font-semibold text-slate-100">
                1. 通话转写与字符级证据高亮
              </h3>
              <p className="text-[11px] text-slate-500">
                点击中间任意事实卡片，自动定位 `turn.text[start:end]` 逐字切片
              </p>
            </div>
            {selectedCitation && (
              <Pill tone="amber">
                {selectedCitation.turn_id}[{selectedCitation.start}:{selectedCitation.end}]
              </Pill>
            )}
          </div>
          <div className="flex-1 space-y-2.5 overflow-y-auto p-4">
            {displayTurns.map((turn) => {
              const isHighlighted = selectedCitation?.turn_id === turn.turn_id;
              return (
                <div
                  key={turn.turn_id}
                  ref={(el) => {
                    turnRefs.current[turn.turn_id] = el;
                  }}
                  className={`rounded-xl border p-3 transition ${
                    isHighlighted
                      ? "border-amber-400 bg-amber-500/10 shadow-md shadow-amber-500/10"
                      : "border-slate-800 bg-slate-900/65"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-[11px] font-semibold text-slate-300">
                        #{turn.turn_index} {turn.turn_id}
                      </span>
                      <RoleBadge role={turn.role} />
                    </div>
                    <div className="flex items-center gap-1.5 font-mono text-[10px] text-slate-500">
                      {turn.speaker_id && <span>{turn.speaker_id}</span>}
                      {turn.start_time !== null && turn.end_time !== null && (
                        <span>
                          {turn.start_time}s–{turn.end_time}s
                        </span>
                      )}
                    </div>
                  </div>
                  <p className="mt-2 text-xs leading-relaxed text-slate-200">
                    {isHighlighted && selectedCitation
                      ? renderCodepointHighlight(
                          turn.text,
                          selectedCitation.start,
                          selectedCitation.end,
                        )
                      : turn.text}
                  </p>
                </div>
              );
            })}

            {result?.role_audit?.groups && Object.keys(result.role_audit.groups).length > 0 && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
                <div className="mb-1.5 text-[11px] font-semibold text-slate-300">
                  同簇说话人角色裁决（Role Guard）
                </div>
                <div className="space-y-1 text-[11px]">
                  {Object.entries(result.role_audit.groups).map(([spk, info]) => (
                    <div key={spk} className="flex items-center justify-between">
                      <span className="font-mono text-slate-400">{spk}</span>
                      <div className="flex items-center gap-1.5">
                        <RoleBadge role={info.role} />
                        <span className="text-[10px] text-slate-500">{info.reason}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>

        {/* Col 2: 3-Column Reportable View + Redline Intercepts */}
        <section className="flex min-h-0 flex-col lg:col-span-4">
          <div className="border-b border-slate-800/80 px-4 py-2.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-xs font-semibold text-slate-100">2. 三栏准入视图与 23 槽位红线</h3>
              {result && (
                <div className="flex items-center gap-1.5">
                  <Pill tone={result.status === "applied" ? "emerald" : "amber"}>
                    {result.status}
                  </Pill>
                  {result.reused_closed && <Pill tone="sky">复用已封板</Pill>}
                  {result.trace_id && (
                    <button
                      type="button"
                      onClick={() => openTrace(result.trace_id!)}
                      className="font-mono text-[10px] text-amber-400 hover:underline"
                    >
                      Trace
                    </button>
                  )}
                </div>
              )}
            </div>

            <div className="mt-2 grid grid-cols-4 gap-1 rounded-lg bg-slate-900 p-1 text-[11px]">
              {(
                [
                  ["current", `已确认 (${result?.current_fact_count ?? 0})`, CheckCircle2],
                  ["unresolved", `未决 (${result?.unresolved_fact_count ?? 0})`, HelpCircle],
                  ["disputed", `争议 (${result?.disputed_fact_count ?? 0})`, AlertTriangle],
                  ["pending", `拦截 (${result?.pending_candidate_count ?? 0})`, ShieldAlert],
                ] as const
              ).map(([id, label, Icon]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setFactTab(id)}
                  className={`flex items-center justify-center gap-1 rounded-md py-1.5 font-medium transition ${
                    factTab === id
                      ? "bg-slate-800 text-amber-300"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Icon className="h-3 w-3 shrink-0" />
                  <span className="truncate">{label}</span>
                </button>
              ))}
            </div>
          </div>

          <div className="flex-1 space-y-2.5 overflow-y-auto p-4">
            {!result ? (
              <div className="flex h-full flex-col items-center justify-center text-center text-xs text-slate-500">
                <ShieldCheck className="mb-2 h-8 w-8 text-slate-700" />
                点击右上角「执行接警准入」运行角色裁决、RAG 抽取、字符切片核验与 7-Op DAG 准入。
              </div>
            ) : !view ? (
              <div className="py-8 text-center text-xs text-slate-500">未返回准入视图</div>
            ) : factTab === "current" ? (
              view.current_facts.length > 0 ? (
                view.current_facts.map((f, idx) => renderFactCard(f, idx, "current"))
              ) : (
                <div className="py-8 text-center text-xs text-slate-500">当前无已确认事实</div>
              )
            ) : factTab === "unresolved" ? (
              view.unresolved_facts.length > 0 ? (
                view.unresolved_facts.map((f, idx) => renderFactCard(f, idx, "unresolved"))
              ) : (
                <div className="py-8 text-center text-xs text-slate-500">无未决事实</div>
              )
            ) : factTab === "disputed" ? (
              view.disputed_facts.length > 0 ? (
                view.disputed_facts.map((f, idx) => renderFactCard(f, idx, "disputed"))
              ) : (
                <div className="py-8 text-center text-xs text-slate-500">无冲突争议事实</div>
              )
            ) : view.pending_candidates.length > 0 ? (
              view.pending_candidates.map((pc, idx) => (
                <div
                  key={idx}
                  className="rounded-xl border border-rose-500/35 bg-rose-950/20 p-3 text-xs"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono font-semibold text-rose-300">
                      {pc.candidate.relation}
                    </span>
                    <Pill tone="rose">{pc.decision}</Pill>
                  </div>
                  <div className="mt-1 text-slate-200">
                    提议值：{String(pc.candidate.proposed_value ?? "NULL")}
                  </div>
                  <div className="mt-1.5 flex flex-wrap gap-1">
                    {pc.reasons.map((r) => (
                      <Pill key={r} tone="rose">
                        {r}
                      </Pill>
                    ))}
                  </div>
                </div>
              ))
            ) : (
              <div className="py-8 text-center text-xs text-emerald-400/80">
                全部候选均通过 23 槽位防幻觉红线校验（0 拦截）
              </div>
            )}
          </div>
        </section>

        {/* Col 3: Verified Initial Report & Handoff */}
        <section className="flex min-h-0 flex-col lg:col-span-4">
          <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-2.5">
            <h3 className="text-xs font-semibold text-slate-100">
              3. 已核验初报底稿与《重点待核》
            </h3>
            {result && (
              <button
                type="button"
                onClick={() => jumpToIncidentCommand(result.incident_id)}
                className="inline-flex items-center gap-1 rounded-lg bg-emerald-500/20 px-2.5 py-1 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/40 transition hover:bg-emerald-500/30"
              >
                转入指挥研判
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          <div className="flex-1 space-y-3 overflow-y-auto p-4">
            {!result ? (
              <div className="flex h-full flex-col items-center justify-center text-center text-xs text-slate-500">
                <FileCheck2 className="mb-2 h-8 w-8 text-slate-700" />
                封板后自动执行中/阿拉伯数字校验与行政区包含校验，输出 T001 / T005 初报底稿。
              </div>
            ) : !result.report_markdown ? (
              <div className="rounded-xl border border-amber-500/35 bg-amber-950/20 p-4 text-xs text-amber-200">
                当前通话处于增量未封板状态（`close=false`），已落库事件账本与准入视图，待后续片段到齐并封板后生成初报。
              </div>
            ) : (
              <>
                <div className="flex flex-wrap gap-1.5">
                  {result.report_template_id && (
                    <Pill tone="amber">模板 {result.report_template_id}</Pill>
                  )}
                  {result.routing?.category_name && (
                    <Pill tone="sky">
                      {result.routing.category_code} · {result.routing.category_name}
                    </Pill>
                  )}
                  <Pill tone="slate">{result.routing?.district || "行政区待核"}</Pill>
                  {result.handoff_status && (
                    <Pill
                      tone={result.handoff_status === "ready_for_report" ? "emerald" : "rose"}
                    >
                      {result.handoff_status}
                    </Pill>
                  )}
                </div>

                {result.review_checks.length > 0 && (
                  <div className="rounded-xl border border-rose-500/40 bg-rose-950/25 p-3">
                    <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-rose-300">
                      <AlertTriangle className="h-3.5 w-3.5" />
                      重点待核清单（严格遵守 null ≠ 0）
                    </div>
                    <ul className="space-y-1 text-xs text-rose-100/90">
                      {result.review_checks.map((c, idx) => (
                        <li key={idx}>• {c}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
                  <MarkdownView content={result.report_markdown} />
                </div>
              </>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
