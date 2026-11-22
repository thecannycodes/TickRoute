import React from "react";
import type { AblationRun, ConfusionMatrixData, ModelMetricReport } from "../types";

export const CATEGORY_COLOR_MAP: Record<string, string> = {
  network: "#3b82f6",
  access_and_accounts: "#a855f7",
  software: "#22c55e",
  hardware: "#eab308",
  email: "#06b6d4",
  other: "#6c7788",
};

export const PRIORITY_COLOR_MAP: Record<string, string> = {
  low: "#6c7788",
  medium: "#3b82f6",
  high: "#eab308",
  critical: "#ef4444",
};

export function FlatComparisonSvg({ models }: { models: ModelMetricReport[] }) {
  if (!models.length) return null;

  const width = 720;
  const height = 270;
  const padL = 48;
  const padR = 20;
  const padT = 28;
  const padB = 54;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const groups = models.length;
  const groupW = plotW / groups;
  const barW = Math.min(34, groupW / 4.2);

  const metrics = [
    { key: "category_macro_f1" as const, label: "Category Macro-F1", color: "#3b82f6" },
    { key: "priority_macro_f1" as const, label: "Priority Macro-F1", color: "#22c55e" },
    { key: "parse_success_rate" as const, label: "JSON Parse Rate", color: "#eab308" },
  ];

  const ticks = [0, 25, 50, 75, 100];

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", maxWidth: "720px", height: "auto", display: "block" }}
        role="img"
        aria-label="Comparison bar chart"
      >
        <rect x={0} y={0} width={width} height={height} fill="#11141b" />
        {ticks.map((t) => {
          const y = padT + plotH - (t / 100) * plotH;
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#252d3a" strokeWidth={1} />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontSize={10} fill="#9aa5b5" fontFamily="monospace">
                {t}%
              </text>
            </g>
          );
        })}

        {models.map((m, idx) => {
          const cx = padL + idx * groupW + groupW / 2;
          return (
            <g key={m.tag}>
              {metrics.map((metric, mIdx) => {
                const val = m[metric.key] * 100;
                const bh = (val / 100) * plotH;
                const bx = cx + (mIdx - 1) * (barW + 4) - barW / 2;
                const by = padT + plotH - bh;
                return (
                  <g key={metric.key}>
                    <rect x={bx} y={by} width={barW} height={bh} fill={metric.color} stroke="#090b0f" strokeWidth={1} />
                    <text
                      x={bx + barW / 2}
                      y={by - 5}
                      textAnchor="middle"
                      fontSize={9.5}
                      fontWeight={700}
                      fill="#e8edf4"
                      fontFamily="monospace"
                    >
                      {val.toFixed(1)}
                    </text>
                  </g>
                );
              })}
              <text x={cx} y={height - 20} textAnchor="middle" fontSize={11} fontWeight={600} fill="#e8edf4">
                {m.label}
              </text>
            </g>
          );
        })}
      </svg>

      <div style={{ display: "flex", gap: "16px", flexWrap: "wrap", marginTop: "8px" }}>
        {metrics.map((m) => (
          <div key={m.key} style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "12px", color: "#9aa5b5" }}>
            <span style={{ width: 10, height: 10, backgroundColor: m.color, display: "inline-block" }} />
            <span>{m.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function FlatAblationSvg({ runs }: { runs: AblationRun[] }) {
  if (!runs.length) return null;
  const sorted = [...runs].sort((a, b) => a.rank - b.rank);

  const width = 720;
  const height = 270;
  const padL = 50;
  const padR = 26;
  const padT = 26;
  const padB = 50;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const allScores = sorted.flatMap((r) => [
    r.val_category_accuracy * 100,
    r.val_category_macro_f1 * 100,
    r.val_priority_accuracy * 100,
    r.val_priority_macro_f1 * 100,
  ]);
  const minVal = Math.max(0, Math.floor(Math.min(...allScores) / 10) * 10 - 5);
  const maxVal = 100;
  const span = Math.max(maxVal - minVal, 10);

  const xPos = (i: number) =>
    sorted.length === 1 ? padL + plotW / 2 : padL + (i / (sorted.length - 1)) * plotW;
  const yPos = (pct: number) => padT + plotH - ((pct - minVal) / span) * plotH;

  const series = [
    { key: "val_category_accuracy" as const, label: "Category Accuracy", color: "#3b82f6" },
    { key: "val_category_macro_f1" as const, label: "Category Macro-F1", color: "#a855f7" },
    { key: "val_priority_accuracy" as const, label: "Priority Accuracy", color: "#22c55e" },
    { key: "val_priority_macro_f1" as const, label: "Priority Macro-F1", color: "#eab308" },
  ];

  const yTicks = [0, 1, 2, 3, 4].map((i) => Math.round(minVal + (span * i) / 4));

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", maxWidth: "720px", height: "auto", display: "block" }}
        role="img"
        aria-label="LoRA rank ablation chart"
      >
        <rect x={0} y={0} width={width} height={height} fill="#11141b" />
        {yTicks.map((t) => {
          const y = yPos(t);
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#252d3a" strokeWidth={1} />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontSize={10} fill="#9aa5b5" fontFamily="monospace">
                {t}%
              </text>
            </g>
          );
        })}

        {series.map((s) => {
          const pts = sorted.map((r, i) => `${xPos(i)},${yPos(r[s.key] * 100)}`).join(" ");
          return (
            <g key={s.key}>
              <polyline fill="none" stroke={s.color} strokeWidth={2.2} points={pts} />
              {sorted.map((r, i) => {
                const val = r[s.key] * 100;
                return (
                  <circle
                    key={`${s.key}-${r.rank}`}
                    cx={xPos(i)}
                    cy={yPos(val)}
                    r={4.2}
                    fill={s.color}
                    stroke="#090b0f"
                    strokeWidth={1.2}
                  />
                );
              })}
            </g>
          );
        })}

        {sorted.map((r, i) => (
          <g key={r.rank}>
            <text x={xPos(i)} y={height - 22} textAnchor="middle" fontSize={11} fontWeight={700} fill="#e8edf4">
              r={r.rank}
            </text>
            <text x={xPos(i)} y={height - 8} textAnchor="middle" fontSize={9.5} fill="#9aa5b5" fontFamily="monospace">
              {(r.trainable_params / 1_000_000).toFixed(2)}M params
            </text>
          </g>
        ))}
      </svg>

      <div style={{ display: "flex", gap: "16px", flexWrap: "wrap", marginTop: "8px" }}>
        {series.map((s) => (
          <div key={s.key} style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "12px", color: "#9aa5b5" }}>
            <span style={{ width: 10, height: 10, backgroundColor: s.color, display: "inline-block" }} />
            <span>{s.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function FlatConfusionTable({ data, title }: { data: ConfusionMatrixData; title: string }) {
  return (
    <div>
      <div style={{ fontSize: "13px", fontWeight: 700, marginBottom: "10px", color: "#e8edf4" }}>{title}</div>
      <div className="table-wrap">
        <table className="cm-table">
          <thead>
            <tr>
              <th style={{ textAlign: "left" }}>True \ Pred</th>
              {data.labels.map((lbl) => (
                <th key={lbl}>{lbl.replace("access_and_accounts", "access & accts")}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.matrix.map((row, rIdx) => {
              const rowTotal = Math.max(
                row.reduce((acc, v) => acc + v, 0),
                1
              );
              return (
                <tr key={data.labels[rIdx]}>
                  <td style={{ textAlign: "left", fontWeight: 600, backgroundColor: "#171c25" }}>
                    {data.labels[rIdx].replace("access_and_accounts", "access & accts")}
                  </td>
                  {row.map((val, cIdx) => {
                    const cls = rIdx === cIdx ? "cm-cell-diag" : val > 0 ? "cm-cell-err" : "cm-cell-zero";
                    const pct = Math.round((val / rowTotal) * 100);
                    return (
                      <td key={cIdx} className={cls}>
                        <div className="mono">{val}</div>
                        <div style={{ fontSize: "10px", color: "#9aa5b5" }}>{pct}%</div>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
