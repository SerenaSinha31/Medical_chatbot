import { CheckCircle2, Edit3, Plus, Trash2 } from "lucide-react";
import type { ActiveReport, LabFlag, LabValueItem } from "../types/api";

interface ReportConfirmationCardProps {
  report: ActiveReport;
  onUpdateValues: (values: LabValueItem[]) => void;
  onToggleConfirm: (confirmed: boolean) => void;
  onDeleteReport: () => void;
}

export function ReportConfirmationCard({
  report,
  onUpdateValues,
  onToggleConfirm,
  onDeleteReport,
}: ReportConfirmationCardProps) {
  const updateCell = (idx: number, field: keyof LabValueItem, value: string) => {
    const next = report.values.map((row, i) =>
      i === idx ? { ...row, [field]: value } : row,
    );
    onUpdateValues(next);
  };

  const removeRow = (idx: number) => {
    onUpdateValues(report.values.filter((_, i) => i !== idx));
  };

  const addRow = () => {
    onUpdateValues([
      ...report.values,
      { analyte: "", value: "", unit: "", reference_range: "", flag: "unknown", notes: "" },
    ]);
  };

  return (
    <div className="mx-auto mb-2.5 max-w-3xl rounded-2xl border border-line bg-card p-3.5 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-2.5">
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-xs font-semibold text-ink">
            <span>Extracted Report: {report.filename}</span>
            {report.confirmed ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-brand-soft px-2 py-0.5 text-[11px] text-brand">
                <CheckCircle2 className="h-3 w-3" />
                Confirmed
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] text-amber-600 dark:text-amber-400">
                Review Required
              </span>
            )}
          </div>
          <p className="mt-0.5 text-[11px] text-muted">
            Verify every number and unit before asking a question — a misread decimal or unit can change safety checks.
          </p>
        </div>

        <div className="flex items-center gap-1.5">
          {report.confirmed ? (
            <button
              type="button"
              onClick={() => onToggleConfirm(false)}
              className="inline-flex items-center gap-1 rounded-lg border border-line bg-subtle px-2.5 py-1 text-xs font-medium text-ink hover:border-brand cursor-pointer"
            >
              <Edit3 className="h-3 w-3" />
              <span>Edit</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={() => onToggleConfirm(true)}
              className="inline-flex items-center gap-1 rounded-lg bg-brand px-3 py-1 text-xs font-semibold text-brand-ink hover:bg-brand-strong cursor-pointer"
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              <span>Confirm Values</span>
            </button>
          )}
          <button
            type="button"
            onClick={onDeleteReport}
            className="inline-flex items-center gap-1 rounded-lg bg-danger-soft px-2.5 py-1 text-xs font-medium text-danger hover:opacity-90 cursor-pointer"
            title="Delete extracted report from server memory"
          >
            <Trash2 className="h-3 w-3" />
            <span>Delete Report</span>
          </button>
        </div>
      </div>

      <div className="mt-2.5 max-h-48 overflow-auto">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-line text-[11px] text-muted">
              <th className="py-1 pr-2 font-semibold">Analyte</th>
              <th className="py-1 pr-2 font-semibold">Value</th>
              <th className="py-1 pr-2 font-semibold">Unit</th>
              <th className="py-1 pr-2 font-semibold">Ref Range</th>
              <th className="py-1 pr-2 font-semibold">Flag</th>
              {!report.confirmed && <th className="py-1 w-6" />}
            </tr>
          </thead>
          <tbody>
            {report.values.map((row, idx) => (
              <tr key={`lab-${idx}`} className="border-b border-line/60 last:border-0">
                <td className="py-1 pr-2">
                  <input
                    type="text"
                    value={row.analyte}
                    disabled={report.confirmed}
                    onChange={(e) => updateCell(idx, "analyte", e.target.value)}
                    className="w-full rounded border border-line bg-subtle px-1.5 py-0.5 text-xs disabled:border-transparent disabled:bg-transparent"
                  />
                </td>
                <td className="py-1 pr-2">
                  <input
                    type="text"
                    value={row.value}
                    disabled={report.confirmed}
                    onChange={(e) => updateCell(idx, "value", e.target.value)}
                    className="w-20 rounded border border-line bg-subtle px-1.5 py-0.5 text-xs font-mono disabled:border-transparent disabled:bg-transparent"
                  />
                </td>
                <td className="py-1 pr-2">
                  <input
                    type="text"
                    value={row.unit}
                    disabled={report.confirmed}
                    onChange={(e) => updateCell(idx, "unit", e.target.value)}
                    className="w-20 rounded border border-line bg-subtle px-1.5 py-0.5 text-xs disabled:border-transparent disabled:bg-transparent"
                  />
                </td>
                <td className="py-1 pr-2">
                  <input
                    type="text"
                    value={row.reference_range}
                    disabled={report.confirmed}
                    onChange={(e) => updateCell(idx, "reference_range", e.target.value)}
                    className="w-24 rounded border border-line bg-subtle px-1.5 py-0.5 text-xs disabled:border-transparent disabled:bg-transparent"
                  />
                </td>
                <td className="py-1 pr-2">
                  <select
                    value={row.flag}
                    disabled={report.confirmed}
                    onChange={(e) => updateCell(idx, "flag", e.target.value as LabFlag)}
                    className="rounded border border-line bg-subtle px-1 py-0.5 text-xs disabled:border-transparent disabled:bg-transparent"
                  >
                    <option value="normal">normal</option>
                    <option value="high">high</option>
                    <option value="low">low</option>
                    <option value="critical">critical</option>
                    <option value="unknown">unknown</option>
                  </select>
                </td>
                {!report.confirmed && (
                  <td className="py-1 text-right">
                    <button
                      type="button"
                      onClick={() => removeRow(idx)}
                      className="rounded p-1 text-muted hover:bg-danger-soft hover:text-danger cursor-pointer"
                      aria-label="Remove row"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {!report.confirmed && (
        <button
          type="button"
          onClick={addRow}
          className="mt-2 inline-flex items-center gap-1 text-[11px] font-medium text-brand hover:underline cursor-pointer"
        >
          <Plus className="h-3 w-3" />
          <span>Add missing value</span>
        </button>
      )}
    </div>
  );
}
