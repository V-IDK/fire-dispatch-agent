import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Flame,
  GitBranch,
  Globe2,
  Loader2,
  MessageSquarePlus,
  PanelRightClose,
  PanelRightOpen,
  Send,
  Sparkles,
  Square,
  Trash2,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, streamCommandChat } from "../api/client";
import type { ChatHistoryMessage, ChartPayload, ResultSetPayload } from "../api/types";
import { IncidentStatusBadge, Pill } from "../components/Badges";
import { EChartCard } from "../components/EChartCard";
import { MarkdownView } from "../components/MarkdownView";
import { ResultTableCard } from "../components/ResultTableCard";
import { useAppStore } from "../store/useAppStore";
import { DossierPanel } from "./DossierPanel";
import { SessionTreeDrawer } from "./SessionTreeDrawer";

interface LiveTurnDraft {
  query: string;
  thinking: string;
  steps: string[];
  progress: number;
  answer: string;
  error: string | null;
}

const PRESET_QUERIES = [
  {
    label: "被困核实与报警原话",
    query: "这起警情现在被困人数核实了吗？报警人原话怎么说的？现场最新反馈是什么？",
    needsIncident: true,
  },
  {
    label: "周边500米消火栓/消防站",
    query: "这起警情周边500米有哪些消火栓和最近的消防站？",
    needsIncident: true,
  },
  {
    label: "已调派力量与到场评估",
    query: "目前已调派和到场了哪些消防力量？带队指挥员是谁？",
    needsIncident: true,
  },
  {
    label: "近三年火灾高发趋势图",
    query: "近三年明湖市火灾警情高发区域和高发时段分别是什么？请给出柱状图和折线图。",
    needsIncident: false,
  },
  {
    label: "应急响应分级与高层处置",
    query: "消防应急响应分几级？高层建筑火灾处置要点有哪些？",
    needsIncident: false,
  },
];

function ThinkingBox({ text, streaming = false }: { text: string; streaming?: boolean }) {
  const [open, setOpen] = useState(streaming);
  if (!text.trim()) return null;
  return (
    <div className="mb-2.5 overflow-hidden rounded-lg border border-slate-800 bg-slate-950/70">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-3 py-1.5 text-[11px] font-medium text-slate-400 hover:text-slate-200"
      >
        <span className="inline-flex items-center gap-1.5">
          <Sparkles className={`h-3 w-3 text-amber-400 ${streaming ? "animate-pulse" : ""}`} />
          {streaming ? "正在推理与调用工具..." : "思考链与工具路由轨迹"}
        </span>
        {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
      </button>
      {open && (
        <pre className="max-h-48 overflow-auto whitespace-pre-wrap border-t border-slate-800/80 px-3 py-2 font-mono text-[11px] leading-relaxed text-slate-400">
          {text}
        </pre>
      )}
    </div>
  );
}

export function CommandConsole() {
  const qc = useQueryClient();
  const {
    activeIncidentId,
    activeConversationId,
    activeLeafId,
    dossierOpen,
    setActiveIncidentId,
    setActiveConversation,
    setActiveLeafId,
    openTrace,
    toggleDossier,
  } = useAppStore();

  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatHistoryMessage[]>([]);
  const [liveDraft, setLiveDraft] = useState<LiveTurnDraft | null>(null);
  const [treeOpen, setTreeOpen] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);

  const incidentsQuery = useQuery({
    queryKey: ["incidents"],
    queryFn: api.listIncidents,
  });

  const convsQuery = useQuery({
    queryKey: ["conversations"],
    queryFn: api.listConversations,
  });

  const historyQuery = useQuery({
    queryKey: ["conversation-messages", activeConversationId, activeLeafId],
    queryFn: () => api.getConversationMessages(activeConversationId!, activeLeafId),
    enabled: Boolean(activeConversationId),
  });

  useEffect(() => {
    if (!activeConversationId) {
      setMessages([]);
      return;
    }
    if (historyQuery.data && !liveDraft) {
      setMessages(historyQuery.data.messages);
    }
  }, [activeConversationId, historyQuery.data, liveDraft]);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, liveDraft?.answer, liveDraft?.thinking]);

  const deleteConvMutation = useMutation({
    mutationFn: api.deleteConversation,
    onSuccess: (_, deletedId) => {
      if (deletedId === activeConversationId) {
        setActiveConversation(null, null);
        setMessages([]);
      }
      qc.invalidateQueries({ queryKey: ["conversations"] });
    },
  });

  const handleStop = () => {
    abortRef.current?.abort();
    abortRef.current = null;
  };

  const handleSend = async (overrideQuery?: string, forceGlobal = false) => {
    const query = (overrideQuery ?? input).trim();
    if (!query || liveDraft) return;
    setInput("");

    const effectiveIncident = forceGlobal ? null : activeIncidentId;
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    setLiveDraft({
      query,
      thinking: "",
      steps: [],
      progress: 5,
      answer: "",
      error: null,
    });

    let accThinking = "";
    let accAnswer = "";
    let completed = false;

    try {
      await streamCommandChat(
        {
          query,
          incident_id: effectiveIncident,
          conversation_id: activeConversationId,
          leaf_id: activeLeafId,
          user_id: "commander",
        },
        {
          onThinking: (d) => {
            if (d.delta) {
              accThinking += d.text;
            } else {
              accThinking = accThinking ? `${accThinking}\n${d.text}` : d.text;
            }
            setLiveDraft((prev) =>
              prev
                ? {
                    ...prev,
                    thinking: accThinking,
                    progress: Math.max(prev.progress, d.progress ?? prev.progress),
                  }
                : null,
            );
          },
          onProgress: (d) => {
            const label = d.step ? String(d.step) : "processing";
            setLiveDraft((prev) =>
              prev
                ? {
                    ...prev,
                    steps: prev.steps.includes(label) ? prev.steps : [...prev.steps, label],
                    progress: Math.max(prev.progress, d.progress ?? prev.progress),
                  }
                : null,
            );
          },
          onAnswer: (d) => {
            accAnswer = d.delta ? accAnswer + d.text : d.text;
            setLiveDraft((prev) =>
              prev
                ? {
                    ...prev,
                    answer: accAnswer,
                    progress: Math.max(prev.progress, d.progress ?? 95),
                  }
                : null,
            );
          },
          onComplete: (comp) => {
            completed = true;
            setMessages((prev) => [
              ...prev,
              { role: "user", content: query, incident_id: effectiveIncident },
              {
                role: "assistant",
                content: comp.answer,
                thinking: comp.thinking,
                tableDataList: comp.result_sets as ResultSetPayload[],
                chartList: comp.charts as ChartPayload[],
                incident_id: comp.incident_id,
                entry_id: comp.leaf_entry_id ?? undefined,
                route_tier: comp.route_tier,
                scenario_id: comp.scenario_id,
                trace_id: comp.trace_id,
              },
            ]);
            setActiveConversation(comp.conversation_id, comp.leaf_entry_id);
            setLiveDraft(null);
            qc.invalidateQueries({ queryKey: ["conversations"] });
            qc.invalidateQueries({ queryKey: ["traces"] });
            if (effectiveIncident) {
              qc.invalidateQueries({ queryKey: ["incident-dossier", effectiveIncident] });
            }
          },
          onError: (errMsg) => {
            setLiveDraft((prev) => (prev ? { ...prev, error: errMsg } : null));
          },
        },
        ctrl.signal,
      );

      if (!completed) {
        setLiveDraft((prev) =>
          prev && !prev.error ? { ...prev, error: "流式连接意外提前结束" } : prev,
        );
      }
    } catch (err) {
      if ((err as Error).name === "AbortError") {
        setLiveDraft(null);
      } else {
        setLiveDraft((prev) =>
          prev ? { ...prev, error: (err as Error).message || "请求失败" } : null,
        );
      }
    } finally {
      abortRef.current = null;
    }
  };

  const activeIncident = incidentsQuery.data?.incidents.find(
    (i) => i.incident_id === activeIncidentId,
  );

  return (
    <div className="flex min-h-0 flex-1 overflow-hidden">
      {/* Left Rail: Incidents + Conversations */}
      <aside className="flex h-full w-68 shrink-0 flex-col border-r border-slate-800/90 bg-slate-950/75">
        {/* Incidents Selector */}
        <div className="flex max-h-[52%] flex-col border-b border-slate-800/90">
          <div className="flex items-center justify-between px-3 py-2.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              警情上下文 ({incidentsQuery.data?.count ?? 0})
            </span>
          </div>
          <div className="flex-1 space-y-1 overflow-y-auto px-2 pb-2.5">
            <button
              type="button"
              onClick={() => setActiveIncidentId(null)}
              className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs transition ${
                activeIncidentId === null
                  ? "border border-amber-500/40 bg-amber-500/10 text-amber-200"
                  : "border border-transparent text-slate-300 hover:bg-slate-900"
              }`}
            >
              <Globe2 className="h-3.5 w-3.5 shrink-0 text-sky-400" />
              <div className="min-w-0">
                <div className="font-medium">全局研判 / 战备统计</div>
                <div className="text-[10px] text-slate-500">不绑定单起警情</div>
              </div>
            </button>

            {incidentsQuery.data?.incidents.map((inc) => {
              const selected = inc.incident_id === activeIncidentId;
              return (
                <button
                  key={inc.incident_id}
                  type="button"
                  onClick={() => setActiveIncidentId(inc.incident_id)}
                  className={`w-full rounded-lg border px-2.5 py-2 text-left transition ${
                    selected
                      ? "border-amber-500/50 bg-amber-500/10"
                      : "border-transparent hover:border-slate-800 hover:bg-slate-900/80"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="truncate font-mono text-[10px] text-amber-400/90">
                      {inc.incident_id}
                    </span>
                    <IncidentStatusBadge status={inc.status} />
                  </div>
                  <div className="mt-1 line-clamp-1 text-xs font-medium text-slate-100">
                    {inc.incident_name}
                  </div>
                  <div className="mt-1 flex flex-wrap gap-1.5 text-[10px] text-slate-400">
                    <span>{inc.district}</span>
                    <span>· {inc.alarm_level}级</span>
                    {inc.upstream_view_count > 0 && (
                      <span className="text-amber-300">· 上游{inc.upstream_view_count}通</span>
                    )}
                    {inc.group_message_count > 0 && (
                      <span className="text-sky-300">· 群{inc.group_message_count}</span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Conversations List */}
        <div className="flex min-h-0 flex-1 flex-col">
          <div className="flex items-center justify-between px-3 py-2.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              指挥会话 ({convsQuery.data?.count ?? 0})
            </span>
            <button
              type="button"
              onClick={() => {
                setActiveConversation(null, null);
                setMessages([]);
                setLiveDraft(null);
              }}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2 py-0.5 text-[11px] text-slate-300 hover:border-amber-500/50 hover:text-amber-300"
            >
              <MessageSquarePlus className="h-3 w-3" />
              新会话
            </button>
          </div>
          <div className="flex-1 space-y-1 overflow-y-auto px-2 pb-3">
            {convsQuery.data?.conversations.map((c) => {
              const selected = c.conversation_id === activeConversationId;
              return (
                <div
                  key={c.conversation_id}
                  className={`group flex items-center gap-1 rounded-lg border px-2.5 py-2 transition ${
                    selected
                      ? "border-sky-500/45 bg-sky-500/10"
                      : "border-transparent hover:bg-slate-900/80"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => {
                      setActiveConversation(c.conversation_id, c.active_leaf_id);
                      if (c.incident_id) setActiveIncidentId(c.incident_id);
                    }}
                    className="min-w-0 flex-1 text-left"
                  >
                    <div className="truncate text-xs font-medium text-slate-200">{c.title}</div>
                    <div className="mt-0.5 truncate font-mono text-[10px] text-slate-500">
                      {c.incident_id || "全局"} · {c.updated_at.slice(5, 16)}
                    </div>
                  </button>
                  <button
                    type="button"
                    title="删除会话"
                    onClick={() => deleteConvMutation.mutate(c.conversation_id)}
                    className="rounded p-1 text-slate-600 opacity-0 transition hover:bg-rose-500/15 hover:text-rose-400 group-hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })}
            {convsQuery.data?.count === 0 && (
              <div className="px-2 py-6 text-center text-[11px] text-slate-500">
                暂无历史会话，直接提问开始
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Center Stage: Streaming Command Chat */}
      <main className="flex min-w-0 flex-1 flex-col bg-slate-950">
        {/* Context Subheader */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/90 bg-slate-900/40 px-4 py-2.5">
          <div className="flex min-w-0 items-center gap-2">
            <Flame className="h-4 w-4 shrink-0 text-amber-400" />
            {activeIncident ? (
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="truncate text-xs font-semibold text-slate-100">
                    {activeIncident.incident_name}
                  </span>
                  <Pill tone="amber">{activeIncident.incident_id}</Pill>
                </div>
              </div>
            ) : (
              <span className="text-xs font-semibold text-slate-200">
                全局指挥研判 · 历史趋势 / 战备统计 / SOP 规范
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            {activeConversationId && (
              <button
                type="button"
                onClick={() => setTreeOpen(true)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 transition hover:border-amber-500/50 hover:text-amber-300"
              >
                <GitBranch className="h-3.5 w-3.5 text-amber-400" />
                会话树 / 压缩
              </button>
            )}
            <button
              type="button"
              onClick={toggleDossier}
              title={dossierOpen ? "收起警情侧栏" : "展开警情侧栏"}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-xs text-slate-400 hover:border-slate-700 hover:text-slate-100"
            >
              {dossierOpen ? (
                <PanelRightClose className="h-3.5 w-3.5" />
              ) : (
                <PanelRightOpen className="h-3.5 w-3.5" />
              )}
              档案
            </button>
          </div>
        </div>

        {/* Messages Feed */}
        <div className="flex-1 overflow-y-auto px-4 py-4">
          {messages.length === 0 && !liveDraft ? (
            <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center text-center">
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-amber-500/30 bg-amber-500/10">
                <Flame className="h-6 w-6 text-amber-400" />
              </div>
              <h2 className="text-base font-bold text-slate-100">消防多源指挥研判智能体</h2>
              <p className="mt-1.5 max-w-lg text-xs leading-relaxed text-slate-400">
                基于 <code className="text-amber-300">incident_id</code> 贯通上游接警字符级证据、
                AST 强校验只读 SQL 与实时未撤回群消息。点击下方典型指挥指令快速体验：
              </p>
              <div className="mt-5 grid w-full grid-cols-1 gap-2 sm:grid-cols-2">
                {PRESET_QUERIES.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => {
                      if (p.needsIncident && !activeIncidentId) {
                        setActiveIncidentId("INC_SYN_2026_0001");
                      }
                      handleSend(p.query, !p.needsIncident);
                    }}
                    className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 text-left transition hover:border-amber-500/45 hover:bg-slate-900"
                  >
                    <div className="text-xs font-semibold text-amber-300">{p.label}</div>
                    <div className="mt-1 line-clamp-2 text-[11px] text-slate-400">{p.query}</div>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-4xl space-y-5">
              {messages.map((msg, idx) => (
                <div
                  key={msg.entry_id || idx}
                  className={msg.role === "user" ? "flex justify-end" : "flex justify-start"}
                >
                  {msg.role === "user" ? (
                    <div className="max-w-[82%] rounded-2xl rounded-tr-sm border border-sky-500/30 bg-sky-500/15 px-4 py-2.5 text-sm text-slate-100">
                      {msg.content}
                    </div>
                  ) : (
                    <div className="w-full rounded-2xl border border-slate-800/90 bg-slate-900/60 p-4">
                      {msg.thinking && <ThinkingBox text={msg.thinking} />}
                      <MarkdownView content={msg.content} />

                      {msg.chartList && msg.chartList.length > 0 && (
                        <div className="mt-4 grid grid-cols-1 gap-3 lg:grid-cols-2">
                          {msg.chartList.map((ch, cIdx) => (
                            <EChartCard key={cIdx} chart={ch} />
                          ))}
                        </div>
                      )}

                      {msg.tableDataList && msg.tableDataList.length > 0 && (
                        <div className="mt-4 space-y-3">
                          {msg.tableDataList.map((tbl, tIdx) => (
                            <ResultTableCard key={tIdx} table={tbl} />
                          ))}
                        </div>
                      )}

                      {(msg.route_tier || msg.trace_id) && (
                        <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-2.5 text-[11px]">
                          {msg.route_tier && <Pill tone="slate">路由: {msg.route_tier}</Pill>}
                          {msg.scenario_id && <Pill tone="sky">{msg.scenario_id}</Pill>}
                          {msg.trace_id && (
                            <button
                              type="button"
                              onClick={() => openTrace(msg.trace_id!)}
                              className="inline-flex items-center gap-1 rounded-full border border-slate-700 px-2 py-0.5 font-mono text-[10px] text-slate-400 hover:border-amber-500/50 hover:text-amber-300"
                            >
                              <Activity className="h-3 w-3" />
                              Trace: {msg.trace_id.slice(0, 10)}
                            </button>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ))}

              {/* Active Streaming Draft */}
              {liveDraft && (
                <div className="space-y-4">
                  <div className="flex justify-end">
                    <div className="max-w-[82%] rounded-2xl rounded-tr-sm border border-sky-500/30 bg-sky-500/15 px-4 py-2.5 text-sm text-slate-100">
                      {liveDraft.query}
                    </div>
                  </div>
                  <div className="w-full rounded-2xl border border-amber-500/35 bg-slate-900/75 p-4">
                    <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
                        <span className="text-xs font-medium text-amber-300">
                          SSE 实时执行中 ({liveDraft.progress}%)
                        </span>
                        {liveDraft.steps.map((st) => (
                          <Pill key={st} tone="sky">
                            {st}
                          </Pill>
                        ))}
                      </div>
                    </div>
                    <ThinkingBox text={liveDraft.thinking} streaming />
                    {liveDraft.answer ? (
                      <MarkdownView content={liveDraft.answer} />
                    ) : !liveDraft.error ? (
                      <div className="text-xs text-slate-500">等待工具返回并组织研判结论...</div>
                    ) : null}
                    {liveDraft.error && (
                      <div className="mt-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
                        错误：{liveDraft.error}
                        <button
                          type="button"
                          onClick={() => setLiveDraft(null)}
                          className="ml-3 underline hover:text-rose-100"
                        >
                          关闭
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              )}
              <div ref={scrollEndRef} />
            </div>
          )}
        </div>

        {/* Composer */}
        <div className="border-t border-slate-800/90 bg-slate-900/50 px-4 py-3">
          <div className="mx-auto max-w-4xl">
            <div className="mb-2 flex flex-wrap gap-1.5">
              {PRESET_QUERIES.slice(0, 4).map((p) => (
                <button
                  key={p.label}
                  type="button"
                  disabled={Boolean(liveDraft)}
                  onClick={() => handleSend(p.query, !p.needsIncident)}
                  className="rounded-full border border-slate-800 bg-slate-900 px-2.5 py-0.5 text-[11px] text-slate-400 transition hover:border-amber-500/40 hover:text-amber-300 disabled:opacity-40"
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div className="flex items-end gap-2">
              <textarea
                rows={2}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleSend();
                  }
                }}
                placeholder={
                  activeIncidentId
                    ? `针对警情 ${activeIncidentId} 提问（Enter 发送，Shift+Enter 换行）...`
                    : "输入全市战备、火灾趋势或处置预案问题（Enter 发送）..."
                }
                className="flex-1 resize-none rounded-xl border border-slate-700/90 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-amber-500/60 focus:outline-none"
              />
              {liveDraft ? (
                <button
                  type="button"
                  onClick={handleStop}
                  className="inline-flex h-11 items-center gap-1.5 rounded-xl bg-rose-600 px-4 text-xs font-semibold text-white transition hover:bg-rose-500"
                >
                  <Square className="h-3.5 w-3.5 fill-current" />
                  停止
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!input.trim()}
                  onClick={() => handleSend()}
                  className="inline-flex h-11 items-center gap-1.5 rounded-xl bg-amber-500 px-4 text-xs font-semibold text-slate-950 transition hover:bg-amber-400 disabled:opacity-40"
                >
                  <Send className="h-3.5 w-3.5" />
                  发送
                </button>
              )}
            </div>
          </div>
        </div>
      </main>

      {/* Right Dossier Panel */}
      {dossierOpen && <DossierPanel incidentId={activeIncidentId} />}

      {/* Pi Session Tree Drawer */}
      {treeOpen && activeConversationId && (
        <SessionTreeDrawer
          conversationId={activeConversationId}
          onClose={() => setTreeOpen(false)}
          onBranchSwitched={(leafId) => setActiveLeafId(leafId)}
        />
      )}
    </div>
  );
}
