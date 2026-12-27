import { ArrowUpDown, Download, Table2 } from "lucide-react";
import { useMemo, useState } from "react";
import type { ResultSetPayload } from "../api/types";
import { Pill } from "./Badges";

function escapeCsvCell(val: unknown): string {
  const s = val === null || val === undefined ? "" : String(val);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function ResultTableCard({ table }: { table: ResultSetPayload }) {
  const [sortCol, setSortCol] = useState<string | null>(null);
  const [sortAsc, setSortAsc] = useState(true);

  const sortedRows = useMemo(() => {
    if (!sortCol) return table.results;
    return [...table.results].sort((a, b) => {
      const va = a[sortCol];
      const vb = b[sortCol];
      if (va === vb) return 0;
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      if (typeof va === "number" && typeof vb === "number") {
        return sortAsc ? va - vb : vb - va;
      }
      return sortAsc
        ? String(va).localeCompare(String(vb), "zh-CN")
        : String(vb).localeCompare(String(va), "zh-CN");
    });
  }, [table.results, sortCol, sortAsc]);

  const toggleSort = (col: string) => {
    if (sortCol === col) {
      setSortAsc(!sortAsc);
    } else {
      setSortCol(col);
      setSortAsc(true);
    }
  };

  const exportCsv = () => {
    const header = table.columns.map(escapeCsvCell).join(",");
    const body = sortedRows
      .map((row) => table.columns.map((c) => escapeCsvCell(row[c])).join(","))
      .join("\n");
    const blob = new Blob(["\ufeff" + header + "\n" + body], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${table.name.replace(/[^\w\u4e00-\u9fa5-]+/g, "_")}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/80">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900 px-3 py-2">
        <div className="flex items-center gap-2">
          <Table2 className="h-3.5 w-3.5 text-sky-400" />
          <span className="text-xs font-semibold text-slate-200">{table.name}</span>
          <Pill tone="slate">{table.record_count} 条</Pill>
          {table.sql_id && <Pill tone="sky">sqlId: {table.sql_id}</Pill>}
          {table.truncated && <Pill tone="amber">已截断</Pill>}
        </div>
        {table.results.length > 0 && (
          <button
            type="button"
            onClick={exportCsv}
            className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 px-2 py-0.5 text-[11px] text-slate-400 transition hover:border-sky-500/50 hover:text-sky-300"
          >
            <Download className="h-3 w-3" />
            CSV
          </button>
        )}
      </div>
      {table.results.length === 0 ? (
        <div className="px-3 py-4 text-center text-xs text-slate-500">查询无匹配记录</div>
      ) : (
        <div className="max-h-64 overflow-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="sticky top-0 bg-slate-950/95 text-slate-400">
              <tr>
                {table.columns.map((col) => (
                  <th
                    key={col}
                    onClick={() => toggleSort(col)}
                    className="cursor-pointer select-none whitespace-nowrap border-b border-slate-800 px-3 py-2 font-medium hover:text-slate-100"
                  >
                    <span className="inline-flex items-center gap-1">
                      {col}
                      <ArrowUpDown className="h-3 w-3 opacity-50" />
                    </span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {sortedRows.map((row, rIdx) => (
                <tr key={rIdx} className="hover:bg-slate-800/40">
                  {table.columns.map((col) => {
                    const val = row[col];
                    return (
                      <td
                        key={col}
                        className="max-w-xs truncate whitespace-nowrap px-3 py-1.5 text-slate-200"
                        title={val === null || val === undefined ? "NULL" : String(val)}
                      >
                        {val === null || val === undefined ? (
                          <span className="italic text-amber-400/80">待核 / NULL</span>
                        ) : (
                          String(val)
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
