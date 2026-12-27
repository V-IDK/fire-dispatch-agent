import * as echarts from "echarts";
import { Download } from "lucide-react";
import { useEffect, useRef } from "react";
import type { ChartPayload } from "../api/types";

const PALETTE = ["#f59e0b", "#38bdf8", "#10b981", "#f43f5e", "#a78bfa", "#fb923c"];

function buildOption(chart: ChartPayload): echarts.EChartsOption {
  if (chart.type === "pie") {
    const firstSeries = chart.series[0];
    const data = chart.categories.map((name, idx) => ({
      name,
      value: firstSeries?.data[idx] ?? 0,
    }));
    return {
      color: PALETTE,
      backgroundColor: "transparent",
      tooltip: {
        trigger: "item",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 12 },
      },
      legend: {
        bottom: 4,
        textStyle: { color: "#94a3b8", fontSize: 11 },
      },
      series: [
        {
          name: firstSeries?.name || chart.title,
          type: "pie",
          radius: ["38%", "68%"],
          center: ["50%", "44%"],
          itemStyle: { borderColor: "#0f172a", borderWidth: 2 },
          label: { color: "#cbd5e1", fontSize: 11, formatter: "{b}: {d}%" },
          data,
        },
      ],
    };
  }

  return {
    color: PALETTE,
    backgroundColor: "transparent",
    tooltip: {
      trigger: "axis",
      backgroundColor: "#0f172a",
      borderColor: "#334155",
      textStyle: { color: "#f8fafc", fontSize: 12 },
    },
    legend:
      chart.series.length > 1
        ? { top: 0, textStyle: { color: "#94a3b8", fontSize: 11 } }
        : undefined,
    grid: {
      left: 14,
      right: 16,
      top: chart.series.length > 1 ? 32 : 16,
      bottom: 24,
      containLabel: true,
    },
    xAxis: {
      type: "category",
      data: chart.categories,
      axisLine: { lineStyle: { color: "#334155" } },
      axisLabel: {
        color: "#94a3b8",
        fontSize: 11,
        rotate: chart.categories.length > 6 ? 25 : 0,
      },
    },
    yAxis: {
      type: "value",
      axisLabel: { color: "#94a3b8", fontSize: 11 },
      splitLine: { lineStyle: { color: "rgba(148,163,184,0.12)" } },
    },
    series: chart.series.map((s) => ({
      name: s.name,
      type: chart.type,
      data: s.data,
      smooth: chart.type === "line",
      barMaxWidth: 34,
      symbolSize: 7,
      itemStyle: chart.type === "bar" ? { borderRadius: [4, 4, 0, 0] } : undefined,
      areaStyle:
        chart.type === "line"
          ? {
              color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                { offset: 0, color: "rgba(245, 158, 11, 0.28)" },
                { offset: 1, color: "rgba(245, 158, 11, 0.02)" },
              ]),
            }
          : undefined,
    })),
  };
}

export function EChartCard({ chart }: { chart: ChartPayload }) {
  const boxRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = boxRef.current;
    if (!el) return;
    const instance = echarts.init(el, undefined, { renderer: "canvas" });
    instanceRef.current = instance;
    instance.setOption(buildOption(chart));

    const observer = new ResizeObserver(() => {
      instance.resize();
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      instance.dispose();
      instanceRef.current = null;
    };
  }, [chart]);

  const handleDownload = () => {
    const inst = instanceRef.current;
    if (!inst) return;
    const url = inst.getDataURL({ type: "png", backgroundColor: "#0f172a", pixelRatio: 2 });
    const link = document.createElement("a");
    link.href = url;
    link.download = `${chart.title.replace(/[^\w\u4e00-\u9fa5-]+/g, "_")}.png`;
    link.click();
  };

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3">
      <div className="mb-1 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-amber-400" />
          <span className="text-xs font-semibold text-slate-200">{chart.title}</span>
        </div>
        <button
          type="button"
          onClick={handleDownload}
          title="导出 PNG 图表"
          className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 px-2 py-0.5 text-[11px] text-slate-400 transition hover:border-amber-500/50 hover:text-amber-300"
        >
          <Download className="h-3 w-3" />
          PNG
        </button>
      </div>
      <div ref={boxRef} className="h-56 w-full" />
    </div>
  );
}
