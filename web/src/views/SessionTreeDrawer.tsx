import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { GitBranch, Minimize2, Sparkles, X } from "lucide-react";
import { useState } from "react";
import { api } from "../api/client";
import { Pill } from "../components/Badges";

export function SessionTreeDrawer({
  conversationId,
  onClose,
  onBranchSwitched,
}: {
  conversationId: string;
  onClose: () => void;
  onBranchSwitched: (leafId: string | null) => void;
}) {
  const qc = useQueryClient();
  const [focusText, setFocusText] = useState("");
  const [notice, setNotice] = useState<string | null>(null);

  const treeQuery = useQuery({
    queryKey: ["session-tree", conversationId],
    queryFn: () => api.getConversationTree(conversationId),
  });

  const compactMutation = useMutation({
    mutationFn: () =>
      api.compactConversation(conversationId, {
        force: true,
        custom_instructions: focusText.trim() || undefined,
      }),
    onSuccess: (res) => {
      if (res.compacted) {
        setNotice(
          `压缩完成（${res.mode}）：折叠 ${res.compacted_count} 条记录，估算 Token ${res.tokens_before} → ${res.tokens_after}`,
        );
        onBranchSwitched(res.active_leaf_id ?? null);
      } else {
        setNotice(res.reason || "当前轮次不足，无需压缩。");
      }
      qc.invalidateQueries({ queryKey: ["session-tree", conversationId] });
      qc.invalidateQueries({ queryKey: ["conversations"] });
    },
    onError: (err: Error) => setNotice(`压缩失败：${err.message}`),
  });

  const branchMutation = useMutation({
    mutationFn: (leafId: string) => api.switchBranch(conversationId, leafId),
    onSuccess: (res) => {
      setNotice(`已切换活动叶节点至 ${res.active_leaf_id}（分支深度 ${res.active_path_length}）`);
      onBranchSwitched(res.active_leaf_id);
      qc.invalidateQueries({ queryKey: ["session-tree", conversationId] });
      qc.invalidateQueries({ queryKey: ["conversation-messages", conversationId] });
      qc.invalidateQueries({ queryKey: ["conversations"] });
    },
    onError: (err: Error) => setNotice(`切换分支失败：${err.message}`),
  });

  const tree = treeQuery.data;
  const activeSet = new Set(tree?.active_path_entry_ids ?? []);

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-slate-950/70 backdrop-blur-xs" onClick={onClose}>
      <div
        className="flex h-full w-full max-w-xl flex-col border-l border-slate-800 bg-slate-950 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
          <div className="flex items-center gap-2">
            <GitBranch className="h-4 w-4 text-amber-400" />
            <div>
              <h3 className="text-sm font-semibold text-slate-100">Pi 会话树与无损上下文压缩</h3>
              <p className="font-mono text-[11px] text-slate-500">{conversationId}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="border-b border-slate-800/80 bg-slate-900/50 p-4">
          <div className="flex flex-wrap gap-2">
            <Pill tone="slate">节点 {tree?.entry_count ?? 0}</Pill>
            <Pill tone="violet">压缩检查点 {tree?.compaction_count ?? 0}</Pill>
            <Pill tone="amber">
              投影估算 {tree?.projected_context?.estimated_tokens ?? 0} tokens
            </Pill>
            <Pill tone="sky">叶节点 {tree?.leaves.length ?? 0}</Pill>
          </div>

          <div className="mt-3 flex gap-2">
            <input
              type="text"
              value={focusText}
              onChange={(e) => setFocusText(e.target.value)}
              placeholder="可选：压缩附加重点（如：保留被困核实状态与水源）"
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-amber-500/60 focus:outline-none"
            />
            <button
              type="button"
              disabled={compactMutation.isPending}
              onClick={() => compactMutation.mutate()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-amber-400 disabled:opacity-50"
            >
              <Minimize2 className="h-3.5 w-3.5" />
              {compactMutation.isPending ? "压缩中..." : "手动 /compact"}
            </button>
          </div>
          {notice && (
            <div className="mt-2.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
              {notice}
            </div>
          )}
        </div>

        <div className="flex-1 overflow-y-auto p-4">
          {treeQuery.isLoading ? (
            <div className="py-12 text-center text-xs text-slate-500">正在加载会话树...</div>
          ) : !tree || tree.entries.length === 0 ? (
            <div className="py-12 text-center text-xs text-slate-500">暂无会话树节点</div>
          ) : (
            <div className="space-y-2">
              {tree.entries.map((entry) => {
                const isActiveLeaf = entry.entry_id === tree.active_leaf_id;
                const onActivePath = activeSet.has(entry.entry_id);
                const isCompaction = entry.entry_type === "compaction";
                return (
                  <div
                    key={entry.entry_id}
                    className={`rounded-xl border p-3 text-xs transition ${
                      isActiveLeaf
                        ? "border-amber-500/70 bg-amber-500/10"
                        : onActivePath
                          ? "border-slate-700 bg-slate-900/90"
                          : "border-slate-800/80 bg-slate-900/35 opacity-75"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-mono text-[11px] font-semibold text-slate-200">
                          {entry.entry_id}
                        </span>
                        {isCompaction ? (
                          <Pill tone="violet">
                            <Sparkles className="h-2.5 w-2.5" />
                            compaction
                          </Pill>
                        ) : (
                          <Pill
                            tone={
                              entry.role === "user"
                                ? "sky"
                                : entry.role === "tool"
                                  ? "slate"
                                  : "emerald"
                            }
                          >
                            {entry.role || entry.entry_type}
                          </Pill>
                        )}
                        {isActiveLeaf && <Pill tone="amber">当前活动叶节点</Pill>}
                        <span className="font-mono text-[10px] text-slate-500">
                          ← {entry.parent_id || "ROOT"}
                        </span>
                      </div>
                      {!isActiveLeaf && (
                        <button
                          type="button"
                          disabled={branchMutation.isPending}
                          onClick={() => branchMutation.mutate(entry.entry_id)}
                          className="rounded-md border border-slate-700 px-2 py-0.5 text-[11px] text-slate-300 hover:border-amber-500/60 hover:text-amber-300"
                        >
                          回溯到此分支
                        </button>
                      )}
                    </div>
                    <p className="mt-1.5 line-clamp-3 whitespace-pre-wrap text-[11px] leading-relaxed text-slate-300">
                      {entry.content ||
                        (entry.payload?.tool_calls
                          ? `[调用工具: ${JSON.stringify(entry.payload.tool_calls).slice(0, 120)}]`
                          : "(空内容)")}
                    </p>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
