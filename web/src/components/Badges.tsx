import type { ReactNode } from "react";

export function Pill({
  children,
  tone = "slate",
  className = "",
}: {
  children: ReactNode;
  tone?: "slate" | "amber" | "emerald" | "sky" | "rose" | "violet";
  className?: string;
}) {
  const styles: Record<string, string> = {
    slate: "bg-slate-800/90 text-slate-300 border-slate-700",
    amber: "bg-amber-500/15 text-amber-300 border-amber-500/35",
    emerald: "bg-emerald-500/15 text-emerald-300 border-emerald-500/35",
    sky: "bg-sky-500/15 text-sky-300 border-sky-500/35",
    rose: "bg-rose-500/15 text-rose-300 border-rose-500/35",
    violet: "bg-violet-500/15 text-violet-300 border-violet-500/35",
  };
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium leading-tight ${styles[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

export function VerificationBadge({ level }: { level: string }) {
  if (level === "field_confirmed") {
    return <Pill tone="emerald">现场正式反馈 · field_confirmed</Pill>;
  }
  if (level === "group_live") {
    return <Pill tone="sky">群聊实时动态 · group_live</Pill>;
  }
  return <Pill tone="amber">群众来电目击 · caller_unverified</Pill>;
}

export function IncidentStatusBadge({ status }: { status: string }) {
  if (status.includes("处置")) return <Pill tone="rose">{status}</Pill>;
  if (status.includes("待到场") || status.includes("待核")) return <Pill tone="amber">{status}</Pill>;
  if (status.includes("控制")) return <Pill tone="sky">{status}</Pill>;
  return <Pill tone="emerald">{status}</Pill>;
}

export function RoleBadge({ role }: { role: string }) {
  if (role === "caller") return <Pill tone="amber">报警人 caller</Pill>;
  if (role === "dispatcher") return <Pill tone="sky">接警员 dispatcher</Pill>;
  if (role === "third_party") return <Pill tone="violet">第三方 third_party</Pill>;
  return <Pill tone="slate">未归属 unknown</Pill>;
}
