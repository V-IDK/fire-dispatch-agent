import { useQuery } from "@tanstack/react-query";
import { Activity, AlertCircle, CheckCircle2, ChevronDown, ChevronRight, RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { SpanNode } from "../api/types";
import { Pill } from "../components/Badges";
import { useAppStore } from "../store/useAppStore";

const KIND_COLOR: Record<string, string> = {
  llm: "bg-amber-400",
  tool: "bg-sky-400",
  retrieval: "bg-violet-400",
  db: "bg-emerald-400",
  internal: "bg-slate-400",
  server: "bg-cyan-400",
};

function SpanRow({
  node,
  depth,
  traceStartMs,
  traceTotalMs,
}: {
  node: SpanNode;
  depth: number;
  traceStartMs: number;
  traceTotalMs: number;
}) {
  const [expanded, setExpanded] = useState(depth < 2 || node.status === "error");
  const [showAttrs, setShowAttrs] = useState(node.status === "error");

  const startMs = Date.parse(node.start_time);
  const offsetPct =
    traceTotalMs > 0 && !Number.isNaN(startMs)
      ? Math.max(0, Math.min(98, ((startMs - traceStartMs) / traceTotalMs) * 100))
      : 0;
  const widthPct =
    traceTotalMs > 0
      ? Math.max(1.5, Math.min(100 - offsetPct, (node.duration_ms / traceTotalMs) * 100))
      : 100;

  return (
    <div>
      <div className="group border-b border-slate-800/70 py-1.5 hover:bg-slate-900/60">
        <div className="grid grid-cols-12 items-center gap-2 px-3 text-xs">
          <div
            className="col-span-5 flex items-center gap-1.5 overflow-hidden"
            style={{ paddingLeft: `${depth * 14}px` }}
          >
            {node.children.length > 0 ? (
              <button
                type="button"
                onClick={() => setExpanded((v) => !v)}
                className="text-slate-500 hover:text-slate-200"
              >
                {expanded ? (
                  <ChevronDown className="h-3.5 w-3.5" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5" />
                )}
              </button>
            ) : (
              <span className="inline-block w-3.5" />
            )}
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                node.status === "error" ? "bg-rose-500" : KIND_COLOR[node.kind] || "bg-slate-400"
              }`}
            />
            <button
              type="button"
              onClick={() => setShowAttrs((v) => !v)}
              className="truncate text-left font-mono text-[11px] text-slate-200 hover:text-amber-300"
              title={node.name}
            >
              {node.name}
            </button>
          </div>

          <div className="col-span-1">
            <Pill tone={node.status === "error" ? "rose" : "slate"}>{node.kind}</Pill>
          </div>

          <div className="col-span-4">
            <div className="relative h-4 w-full overflow-hidden rounded bg-slate-900">
              <div
                className={`absolute top-0.5 h-3 rounded ${
                  node.status === "error"
                    ? "bg-rose-500/80"
                    : KIND_COLOR[node.kind] || "bg-slate-500"
                }`}
                style={{ left: `${offsetPct}%`, width: `${widthPct}%` }}
              />
            </div>
          </div>

          <div className="col-span-2 text-right font-mono text-[11px] text-slate-400">
            {node.duration_ms.toFixed(1)} ms
          </div>
        </div>

        {showAttrs && (
          <div className="mx-3 mt-1.5 rounded-lg border border-slate-800 bg-slate-950 p-2.5 font-mono text-[11px] text-slate-300">
            {node.error_message && (
              <div className="mb-2 rounded border border-rose-500/35 bg-rose-950/30 p-2 text-rose-300">
                {node.error_type}: {node.error_message}
              </div>
            )}
            <pre className="max-h-40 overflow-auto whitespace-pre-wrap text-[10px] text-slate-400">
              {JSON.stringify(
                { attributes: node.attributes, events: node.events },
                null,
                2,
              )}
            </pre>
          </div>
        )}
      </div>

      {expanded &&
        node.children.map((ch) => (
          <SpanRow
            key={ch.span_id}
            node={ch}
            depth={depth + 1}
            traceStartMs={traceStartMs}
            traceTotalMs={traceTotalMs}
          />
        ))}
    </div>
  );
}

export function TraceInspector() {
  const { activeIncidentId, selectedTraceId, openTrace } = useAppStore();
  const [filterByIncident, setFilterByIncident] = useState(false);

  const listQuery = useQuery({
    queryKey: ["traces", filterByIncident ? activeIncidentId : null],
    queryFn: () => api.listTraces(filterByIncident ? activeIncidentId : null, 80),
  });

  useEffect(() => {
    if (!selectedTraceId && listQuery.data?.traces.length) {
      openTrace(listQuery.data.traces[0].trace_id);
    }
  }, [selectedTraceId, listQuery.data, openTrace]);

  const detailQuery = useQuery({
    queryKey: ["trace-detail", selectedTraceId],
    queryFn: () => api.getTraceDetail(selectedTraceId!),
    enabled: Boolean(selectedTraceId),
  });

  const detail = detailQuery.data;
  const traceStartMs = detail ? Date.parse(detail.summary.start_time) : 0;
  const traceTotalMs = detail ? Math.max(1, detail.summary.duration_ms) : 1;

  return (
    <div className="flex min-h-0 flex-1 overflow-hidden bg-slate-950">
      {/* Left List */}
      <aside className="flex h-full w-80 shrink-0 flex-col border-r border-slate-800/90 bg-slate-950/80">
        <div className="flex items-center justify-between border-b border-slate-800/90 px-3.5 py-3">
          <div>
            <h3 className="text-xs font-semibold text-slate-100">
              执行链路列表 ({listQuery.data?.count ?? 0})
            </h3>
            {activeIncidentId && (
              <label className="mt-1 inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-400">
                <input
                  type="checkbox"
                  checked={filterByIncident}
                  onChange={(e) => setFilterByIncident(e.target.checked)}
                  className="accent-amber-500"
                />
                仅看 {activeIncidentId}
              </label>
            )}
          </div>
          <button
            type="button"
            onClick={() => listQuery.refetch()}
            className="rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:text-slate-100"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${listQuery.isFetching ? "animate-spin" : ""}`} />
          </button>
        </div>

        <div className="flex-1 space-y-1.5 overflow-y-auto p-2.5">
          {listQuery.data?.traces.map((t) => {
            const selected = t.trace_id === selectedTraceId;
            return (
              <button
                key={t.trace_id}
                type="button"
                onClick={() => openTrace(t.trace_id)}
                className={`w-full rounded-xl border p-2.5 text-left text-xs transition ${
                  selected
                    ? "border-amber-500/60 bg-amber-500/10"
                    : "border-slate-800/80 bg-slate-900/50 hover:border-slate-700"
                }`}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <span className="inline-flex items-center gap-1 truncate font-mono text-[11px] font-semibold text-slate-100">
                    {t.status === "ok" ? (
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                    ) : (
                      <AlertCircle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
                    )}
                    {t.root_name}
                  </span>
                  <span className="font-mono text-[10px] text-amber-300">
                    {t.duration_ms.toFixed(0)}ms
                  </span>
                </div>
                <div className="mt-1.5 flex flex-wrap gap-1.5 text-[10px] text-slate-400">
                  <span>LLM {t.llm_call_count}</span>
                  <span>· Tool {t.tool_call_count}</span>
                  <span>· Tok {t.total_tokens}</span>
                  {t.reasoning_tokens > 0 && (
                    <span className="text-amber-300">(推理 {t.reasoning_tokens})</span>
                  )}
                </div>
                <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-slate-500">
                  <span>{t.incident_id || "global"}</span>
                  <span>{t.trace_id.slice(0, 10)}</span>
                </div>
              </button>
            );
          })}
          {listQuery.data?.count === 0 && (
            <div className="py-12 text-center text-xs text-slate-500">
              暂无链路记录，先执行一次接警准入或指挥问答
            </div>
          )}
        </div>
      </aside>

      {/* Right Span Waterfall */}
      <main className="flex min-w-0 flex-1 flex-col overflow-hidden">
        {!detail ? (
          <div className="flex h-full flex-col items-center justify-center text-xs text-slate-500">
            <Activity className="mb-2 h-8 w-8 text-slate-700" />
            在左侧选择一条 Trace 查看父子 Span 耗时瀑布与 Token 明细
          </div>
        ) : (
          <>
            <div className="border-b border-slate-800/90 bg-slate-900/40 px-5 py-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="font-mono text-sm font-bold text-slate-100">
                      {detail.summary.root_name}
                    </h2>
                    <Pill tone={detail.summary.status === "ok" ? "emerald" : "rose"}>
                      {detail.summary.status}
                    </Pill>
                    {detail.summary.incident_id && (
                      <Pill tone="amber">{detail.summary.incident_id}</Pill>
                    )}
                  </div>
                  <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                    trace_id: {detail.trace_id}
                  </p>
                </div>
                <div className="flex flex-wrap gap-2 text-xs">
                  <Pill tone="slate">耗时 {detail.summary.duration_ms.toFixed(1)} ms</Pill>
                  <Pill tone="amber">LLM {detail.summary.llm_call_count} 次</Pill>
                  <Pill tone="sky">Tool {detail.summary.tool_call_count} 次</Pill>
                  <Pill tone="violet">
                    Tokens {detail.summary.total_tokens} (in {detail.summary.input_tokens} / out{" "}
                    {detail.summary.output_tokens} / reason {detail.summary.reasoning_tokens})
                  </Pill>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-12 border-b border-slate-800 bg-slate-900/70 px-3 py-2 text-[11px] font-semibold text-slate-400">
              <div className="col-span-5">Span 节点（点击展开属性）</div>
              <div className="col-span-1">类型</div>
              <div className="col-span-4">相对时间瀑布</div>
              <div className="col-span-2 text-right">耗时</div>
            </div>

            <div className="flex-1 overflow-y-auto">
              {detail.roots.map((root) => (
                <SpanRow
                  key={root.span_id}
                  node={root}
                  depth={0}
                  traceStartMs={traceStartMs}
                  traceTotalMs={traceTotalMs}
                />
              ))}
            </div>
          </>
        )}
      </main>
    </div>
  );
}
