import { useQuery } from "@tanstack/react-query";
import { Activity, Cpu, FileSearch, Flame, MessageSquareText, Radio } from "lucide-react";
import { api } from "./api/client";
import { Pill } from "./components/Badges";
import { useAppStore, type WorkspaceTab } from "./store/useAppStore";
import { CommandConsole } from "./views/CommandConsole";
import { IntakeWorkbench } from "./views/IntakeWorkbench";
import { TraceInspector } from "./views/TraceInspector";

const TABS: Array<{ id: WorkspaceTab; label: string; icon: typeof MessageSquareText }> = [
  { id: "command", label: "指挥研判主控台", icon: MessageSquareText },
  { id: "intake", label: "接警准入与初报", icon: FileSearch },
  { id: "traces", label: "链路追踪审计", icon: Activity },
];

export function App() {
  const { activeTab, setActiveTab } = useAppStore();
  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: api.getHealth,
    refetchInterval: 30_000,
  });

  const health = healthQuery.data;

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-slate-950 text-slate-100">
      {/* Top Tactical Navigation Bar */}
      <header className="flex h-13 shrink-0 items-center justify-between gap-4 border-b border-slate-800/90 bg-slate-950 px-4">
        <div className="flex items-center gap-5">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-amber-500 to-rose-600 shadow-lg shadow-amber-500/20">
              <Flame className="h-4.5 w-4.5 text-slate-950" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-slate-100">
                Fire Dispatch Agent
              </div>
              <div className="text-[10px] leading-none text-slate-500">
                消防接处警与指挥研判工作台
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-1 rounded-xl border border-slate-800/90 bg-slate-900/70 p-1">
            {TABS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  activeTab === id
                    ? "bg-amber-500 text-slate-950 shadow-sm"
                    : "text-slate-400 hover:text-slate-100"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{label}</span>
              </button>
            ))}
          </nav>
        </div>

        <div className="hidden items-center gap-2 md:flex">
          {healthQuery.isError ? (
            <Pill tone="rose">API 未连接</Pill>
          ) : health ? (
            <>
              <Pill tone={health.mode === "live" ? "emerald" : "amber"}>
                <Radio className="h-3 w-3" />
                {health.mode.toUpperCase()} · {health.llm_model}
              </Pill>
              {health.embeddings_enabled && (
                <Pill tone="sky">
                  <Cpu className="h-3 w-3" />
                  向量混合检索
                </Pill>
              )}
              <Pill tone="slate">v{health.version}</Pill>
            </>
          ) : (
            <Pill tone="slate">连接中...</Pill>
          )}
        </div>
      </header>

      {/* Active Workspace */}
      {activeTab === "command" && <CommandConsole />}
      {activeTab === "intake" && <IntakeWorkbench />}
      {activeTab === "traces" && <TraceInspector />}
    </div>
  );
}

export default App;
