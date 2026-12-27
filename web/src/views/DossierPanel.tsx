import { useQuery } from "@tanstack/react-query";
import {
  AlertTriangle,
  Clock,
  FileText,
  Image as ImageIcon,
  MessageSquare,
  RefreshCw,
  ShieldAlert,
  Truck,
  X,
} from "lucide-react";
import { useState } from "react";
import { api } from "../api/client";
import type { GroupMediaEntry } from "../api/types";
import { IncidentStatusBadge, Pill, VerificationBadge } from "../components/Badges";
import { MarkdownView } from "../components/MarkdownView";

type DossierTab = "timeline" | "forces" | "group" | "report";

function formatMs(ms: number | null | undefined): string {
  if (!ms) return "时间未知";
  return new Date(ms).toLocaleString("zh-CN", {
    hour12: false,
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function fmtNullableCount(val: number | null | undefined): string {
  return val === null || val === undefined ? "待核实 (NULL)" : `${val} 人`;
}

export function DossierPanel({ incidentId }: { incidentId: string | null }) {
  const [tab, setTab] = useState<DossierTab>("timeline");
  const [previewMedia, setPreviewMedia] = useState<GroupMediaEntry | null>(null);

  const dossierQuery = useQuery({
    queryKey: ["incident-dossier", incidentId],
    queryFn: () => api.getIncidentDossier(incidentId!),
    enabled: Boolean(incidentId),
  });

  if (!incidentId) {
    return (
      <aside className="flex h-full w-80 shrink-0 flex-col items-center justify-center border-l border-slate-800/90 bg-slate-950/60 p-6 text-center text-xs text-slate-500 xl:w-96">
        <ShieldAlert className="mb-2 h-8 w-8 text-slate-700" />
        <p className="font-medium text-slate-400">当前处于「全局研判」模式</p>
        <p className="mt-1">在左侧选择一起警情即可联动查看上游原话、出动力量、现场反馈与群聊动态。</p>
      </aside>
    );
  }

  const d = dossierQuery.data;
  const inc = d?.sandbox_incident;

  return (
    <aside className="flex h-full w-80 shrink-0 flex-col border-l border-slate-800/90 bg-slate-950/70 xl:w-96">
      <div className="border-b border-slate-800/90 px-3.5 py-3">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              <span className="truncate font-mono text-[11px] font-semibold text-amber-400">
                {incidentId}
              </span>
              {inc?.status ? <IncidentStatusBadge status={String(inc.status)} /> : null}
            </div>
            <h3 className="mt-1 truncate text-xs font-semibold text-slate-100">
              {String(inc?.incident_name || "警情全景档案")}
            </h3>
            {inc?.address ? (
              <p className="mt-0.5 truncate text-[11px] text-slate-400">{String(inc.address)}</p>
            ) : null}
          </div>
          <button
            type="button"
            onClick={() => dossierQuery.refetch()}
            title="刷新警情档案"
            className="rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:border-slate-700 hover:text-slate-100"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${dossierQuery.isFetching ? "animate-spin" : ""}`} />
          </button>
        </div>

        <div className="mt-2.5 grid grid-cols-4 gap-1 rounded-lg bg-slate-900 p-1 text-[11px]">
          {(
            [
              ["timeline", "时间线", Clock],
              ["forces", "力量/反馈", Truck],
              ["group", "群消息", MessageSquare],
              ["report", "初报", FileText],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`flex items-center justify-center gap-1 rounded-md py-1.5 font-medium transition ${
                tab === id
                  ? "bg-slate-800 text-amber-300 shadow-sm"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Icon className="h-3 w-3" />
              <span>{label}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-3.5">
        {dossierQuery.isLoading ? (
          <div className="py-12 text-center text-xs text-slate-500">正在加载多源警情档案...</div>
        ) : dossierQuery.isError ? (
          <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-300">
            加载警情档案失败：{(dossierQuery.error as Error).message}
          </div>
        ) : !d ? null : (
          <>
            {tab === "timeline" && (
              <div className="space-y-3">
                <div className="flex flex-wrap gap-1.5 text-[11px]">
                  <Pill tone="amber">来电 {d.situation_timeline.source_counts.caller_intake}</Pill>
                  <Pill tone="sky">群聊 {d.situation_timeline.source_counts.group_message}</Pill>
                  <Pill tone="emerald">
                    现场反馈 {d.situation_timeline.source_counts.field_update}
                  </Pill>
                  <Pill tone="slate">初报 {d.situation_timeline.source_counts.initial_reports}</Pill>
                </div>

                {d.situation_timeline.timeline.length === 0 ? (
                  <div className="py-8 text-center text-xs text-slate-500">暂无时间线事件</div>
                ) : (
                  <div className="space-y-2.5">
                    {[...d.situation_timeline.timeline].reverse().map((ev) => (
                      <div
                        key={ev.event_id}
                        className={`rounded-xl border p-3 text-xs ${
                          ev.verification_level === "field_confirmed"
                            ? "border-emerald-500/35 bg-emerald-950/20"
                            : ev.verification_level === "group_live"
                              ? "border-sky-500/30 bg-sky-950/20"
                              : "border-dashed border-amber-500/35 bg-amber-950/15"
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-1">
                          <VerificationBadge level={ev.verification_level} />
                          <span className="font-mono text-[10px] text-slate-400">
                            {ev.timestamp_utc || "时间待核"}
                          </span>
                        </div>
                        <div className="mt-1.5 font-medium text-slate-200">{ev.actor}</div>
                        <p className="mt-1 leading-relaxed text-slate-300">{ev.summary}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {tab === "forces" && (
              <div className="space-y-4">
                <div>
                  <h4 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    已调派力量 ({d.dispatched_units.length})
                  </h4>
                  {d.dispatched_units.length === 0 ? (
                    <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3 text-xs text-slate-500">
                      暂无出动力量记录
                    </div>
                  ) : (
                    <div className="space-y-2">
                      {d.dispatched_units.map((u) => (
                        <div
                          key={u.dispatch_id}
                          className="rounded-lg border border-slate-800 bg-slate-900/70 p-2.5 text-xs"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-semibold text-slate-200">{u.station_name}</span>
                            <Pill tone={u.unit_status === "已到场" ? "emerald" : "amber"}>
                              {u.unit_status}
                            </Pill>
                          </div>
                          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] text-slate-400">
                            <span>{u.vehicle_plate}</span>
                            <span>{u.vehicle_type}</span>
                            <span>{u.personnel_count} 人</span>
                            {u.commander && <span>带队：{u.commander}</span>}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div>
                  <h4 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    现场正式反馈 ({d.field_updates.length})
                  </h4>
                  {d.field_updates.length === 0 ? (
                    <div className="rounded-lg border border-dashed border-amber-500/30 bg-amber-950/15 p-3 text-xs text-amber-200/80">
                      暂无消防员到场正式反馈（当前以上游来电目击为最新情报）
                    </div>
                  ) : (
                    <div className="space-y-2">
                      {d.field_updates.map((fu) => (
                        <div
                          key={fu.update_id}
                          className="rounded-lg border border-emerald-500/30 bg-emerald-950/15 p-3 text-xs"
                        >
                          <div className="flex items-center justify-between text-[11px] text-slate-400">
                            <span className="font-medium text-emerald-300">
                              {fu.reporter_name} · {fu.reporter_unit}
                            </span>
                            <span className="font-mono">{fu.reported_at}</span>
                          </div>
                          <div className="mt-2 grid grid-cols-2 gap-1.5 text-[11px]">
                            <div className="rounded bg-slate-900/80 px-2 py-1">
                              <span className="text-slate-400">核实被困：</span>
                              <span
                                className={
                                  fu.trapped_count === null
                                    ? "font-semibold text-amber-300"
                                    : "font-semibold text-slate-100"
                                }
                              >
                                {fmtNullableCount(fu.trapped_count)}
                              </span>
                            </div>
                            <div className="rounded bg-slate-900/80 px-2 py-1">
                              <span className="text-slate-400">已疏散：</span>
                              <span className="font-semibold text-slate-100">
                                {fmtNullableCount(fu.evacuated_count)}
                              </span>
                            </div>
                          </div>
                          {fu.fire_status && (
                            <p className="mt-2 text-slate-200">
                              <span className="text-slate-400">火势态势：</span>
                              {fu.fire_status}
                            </p>
                          )}
                          <p className="mt-1 leading-relaxed text-slate-300">{fu.notes}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}

            {tab === "group" && (
              <div className="space-y-2.5">
                <div className="flex items-center justify-between text-[11px] text-slate-400">
                  <span>仅展示未撤回群消息（已自动过滤撤回误报）</span>
                  <Pill tone="sky">{d.group_messages.message_count} 条</Pill>
                </div>
                {d.group_messages.messages.length === 0 ? (
                  <div className="py-8 text-center text-xs text-slate-500">暂无关联群聊消息</div>
                ) : (
                  d.group_messages.messages.map((m) => (
                    <div
                      key={m.message_id}
                      className="rounded-xl border border-slate-800 bg-slate-900/75 p-3 text-xs"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-sky-300">
                          {m.sender_name}
                          <span className="ml-1.5 font-normal text-slate-400">({m.role_name})</span>
                        </span>
                        <span className="font-mono text-[10px] text-slate-500">
                          {formatMs(m.send_time_ms)}
                        </span>
                      </div>
                      {m.media && m.media.length > 0 ? (
                        <div className="mt-2 space-y-1.5">
                          {m.media.map((med) => (
                            <button
                              key={med.media_id}
                              type="button"
                              onClick={() => setPreviewMedia(med)}
                              className="flex w-full items-center gap-2 rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-2 text-left text-sky-200 transition hover:bg-sky-500/20"
                            >
                              <ImageIcon className="h-4 w-4 shrink-0 text-sky-400" />
                              <div className="min-w-0 flex-1">
                                <div className="truncate font-medium">
                                  {med.filename || med.media_id}
                                </div>
                                <div className="text-[10px] text-sky-300/75">
                                  点击预览媒体 · {med.media_id}
                                </div>
                              </div>
                            </button>
                          ))}
                        </div>
                      ) : (
                        <p className="mt-1.5 leading-relaxed text-slate-200">{m.content}</p>
                      )}
                    </div>
                  ))
                )}
              </div>
            )}

            {tab === "report" && (
              <div className="space-y-3">
                {!d.initial_report ? (
                  <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/50 p-4 text-center text-xs text-slate-400">
                    该警情尚未经上游接警封板生成初报，可前往「接警准入工作台」运行样例生成。
                  </div>
                ) : (
                  <>
                    <div className="flex flex-wrap gap-1.5">
                      <Pill tone="amber">{d.initial_report.template_id}</Pill>
                      <Pill tone="sky">{d.initial_report.category_name}</Pill>
                      <Pill tone="slate">{d.initial_report.district || "行政区待核"}</Pill>
                      <Pill
                        tone={
                          d.initial_report.handoff_status === "ready_for_report"
                            ? "emerald"
                            : "rose"
                        }
                      >
                        {d.initial_report.handoff_status}
                      </Pill>
                    </div>
                    {d.initial_report.review_checks.length > 0 && (
                      <div className="rounded-xl border border-rose-500/35 bg-rose-950/20 p-3">
                        <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-rose-300">
                          <AlertTriangle className="h-3.5 w-3.5" />
                          重点待核 ({d.initial_report.review_checks.length})
                        </div>
                        <ul className="space-y-1 text-[11px] text-rose-100/90">
                          {d.initial_report.review_checks.map((chk, idx) => (
                            <li key={idx}>• {chk}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
                      <MarkdownView content={d.initial_report.markdown} />
                    </div>
                  </>
                )}
              </div>
            )}
          </>
        )}
      </div>

      {previewMedia && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
          onClick={() => setPreviewMedia(null)}
        >
          <div
            className="w-full max-w-2xl overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
              <div className="text-sm font-semibold text-slate-100">
                {previewMedia.filename || previewMedia.media_id}
              </div>
              <button
                type="button"
                onClick={() => setPreviewMedia(null)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="bg-slate-950 p-4">
              <img
                src={previewMedia.url}
                alt={previewMedia.filename || previewMedia.media_id}
                className="mx-auto max-h-[65vh] w-full rounded-xl object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </aside>
  );
}
