import React, { useEffect, useMemo, useState } from "react";
import {
  CATEGORY_COLOR_MAP,
  FlatAblationSvg,
  FlatComparisonSvg,
  FlatConfusionTable,
  PRIORITY_COLOR_MAP,
} from "./components/Charts";
import type { DashboardBundle, LiveClassifyResult, SampleTicketItem } from "./types";

type TabId = "overview" | "ablation" | "confusion" | "errors" | "playground";

const PRIORITY_BADGE_CLASS: Record<string, string> = {
  low: "pill",
  medium: "pill pill-blue",
  high: "pill pill-amber",
  critical: "pill pill-red",
};

const CAUSE_BADGE_CLASS: Record<string, string> = {
  ambiguous_text: "pill pill-amber",
  label_noise: "pill pill-red",
  missing_context: "pill pill-purple",
};

function fmtPct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

export default function App() {
  const [bundle, setBundle] = useState<DashboardBundle | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [apiLive, setApiLive] = useState<boolean>(false);

  // Confusion matrix viewer state
  const [selectedModelIdx, setSelectedModelIdx] = useState<number>(1);
  const [cmDimension, setCmDimension] = useState<"category" | "priority">("category");

  // Error analysis filter
  const [causeFilter, setCauseFilter] = useState<string>("all");

  // Playground state
  const [ticketText, setTicketText] = useState<string>(
    "VPN keeps dropping every 20 minutes since this morning, I can't reach the file server."
  );
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [isClassifying, setIsClassifying] = useState<boolean>(false);
  const [liveResults, setLiveResults] = useState<{
    baseline?: LiveClassifyResult;
    lora?: LiveClassifyResult;
  } | null>(null);
  const [classifyError, setClassifyError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/data/dashboard_bundle.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data: DashboardBundle) => {
        setBundle(data);
        if (data.comparison.length > 0) {
          setSelectedModelIdx(data.comparison.length - 1);
        }
        if (data.sample_tickets.length > 0) {
          setSelectedPresetId(data.sample_tickets[0].id);
        }
      })
      .catch((err) => setLoadError(String(err)));

    fetch("/api/health")
      .then((res) => setApiLive(res.ok))
      .catch(() => setApiLive(false));
  }, []);

  const baselineModel = bundle?.comparison[0];
  const bestModel = bundle?.comparison[bundle.comparison.length - 1];

  const selectedCmModel = useMemo(() => {
    if (!bundle?.comparison.length) return undefined;
    return bundle.comparison[Math.min(selectedModelIdx, bundle.comparison.length - 1)];
  }, [bundle, selectedModelIdx]);

  const filteredErrors = useMemo(() => {
    if (!bundle?.error_analysis?.cases) return [];
    if (causeFilter === "all") return bundle.error_analysis.cases;
    return bundle.error_analysis.cases.filter((c) => c.cause === causeFilter);
  }, [bundle, causeFilter]);

  const handleSelectPreset = (sample: SampleTicketItem) => {
    setSelectedPresetId(sample.id);
    setTicketText(sample.text);
    setClassifyError(null);
    if (!apiLive && sample.lora_pred_category) {
      setLiveResults({
        baseline: {
          mode: "baseline",
          category: sample.baseline_pred_category ?? null,
          priority: sample.baseline_pred_priority ?? null,
          parse_ok: Boolean(sample.baseline_pred_category && sample.baseline_pred_priority),
          strict_json_ok: true,
          error_reason: null,
          raw_output: sample.baseline_raw ?? "",
          latency_ms: sample.baseline_latency_ms ?? 0,
          device: "precomputed_test_snapshot",
        },
        lora: {
          mode: "lora",
          category: sample.lora_pred_category ?? null,
          priority: sample.lora_pred_priority ?? null,
          parse_ok: Boolean(sample.lora_pred_category && sample.lora_pred_priority),
          strict_json_ok: true,
          error_reason: null,
          raw_output: sample.lora_raw ?? "",
          latency_ms: sample.lora_latency_ms ?? 0,
          device: "precomputed_test_snapshot",
        },
      });
    } else {
      setLiveResults(null);
    }
  };

  const handleClassify = async () => {
    setClassifyError(null);
    if (!ticketText.trim()) return;

    if (!apiLive) {
      const matched = bundle?.sample_tickets.find((s) => s.text.trim() === ticketText.trim());
      if (matched) {
        handleSelectPreset(matched);
        return;
      }
      setClassifyError(
        "Live backend API is offline. Start `uvicorn server:app --port 8000` to run real-time Qwen2.5-0.5B inference on custom text, or pick a precomputed test sample below."
      );
      return;
    }

    setIsClassifying(true);
    try {
      const res = await fetch("/api/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: ticketText, compare_baseline: true }),
      });
      if (!res.ok) {
        throw new Error(await res.text());
      }
      const data = await res.json();
      setLiveResults(data);
    } catch (err) {
      setClassifyError(String(err));
    } finally {
      setIsClassifying(false);
    }
  };

  if (loadError) {
    return (
      <div className="app-shell">
        <div className="main-content">
          <div className="card">
            <h2 className="section-title">Failed to load evaluation bundle</h2>
            <p className="section-desc">{loadError}</p>
          </div>
        </div>
      </div>
    );
  }

  if (!bundle) {
    return (
      <div className="app-shell">
        <div className="main-content">
          <div className="card">
            <p className="section-desc">Loading TickRoute benchmark bundle...</p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-group">
            <div className="brand-mark">TR</div>
            <div>
              <h1 className="brand-title">TickRoute</h1>
              <p className="brand-subtitle">
                LoRA Fine-Tuning of {bundle.base_model} for Support Ticket Routing
              </p>
            </div>
          </div>

          <div className="meta-pills">
            <span className="pill">{bundle.dataset_stats.total_records.toLocaleString()} Tickets · CC-BY-NC-4.0</span>
            <span className="pill pill-blue">Best Rank: r={bundle.ablation.best_rank}</span>
            <span className={`pill ${apiLive ? "pill-green" : "pill-amber"}`}>
              <span className={`dot ${apiLive ? "dot-green" : "dot-amber"}`} />
              {apiLive ? "Live Inference API" : "Static Snapshot Mode"}
            </span>
          </div>
        </div>
      </header>

      <nav className="nav-bar" aria-label="Primary Navigation">
        <div className="nav-inner">
          {(
            [
              ["overview", "Overview & Comparison"],
              ["ablation", "Rank Ablation"],
              ["confusion", "Confusion Matrices"],
              ["errors", `Error Analysis (${bundle.error_analysis.total_inspected})`],
              ["playground", "Live Classifier"],
            ] as [TabId, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`nav-tab ${activeTab === id ? "active" : ""}`}
              onClick={() => setActiveTab(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </nav>

      <main className="main-content">
        {activeTab === "overview" && (
          <>
            <div className="kpi-grid">
              <div className="card">
                <div className="kpi-label">Category Macro-F1 (Held-Out Test)</div>
                <div className="kpi-value">
                  {bestModel ? fmtPct(bestModel.category_macro_f1) : "—"}
                </div>
                <div className="kpi-sub">
                  Baseline: {baselineModel ? fmtPct(baselineModel.category_macro_f1) : "—"} (
                  {bestModel && baselineModel
                    ? `+${((bestModel.category_macro_f1 - baselineModel.category_macro_f1) * 100).toFixed(1)} pts`
                    : ""}
                  )
                </div>
              </div>

              <div className="card">
                <div className="kpi-label">Priority Macro-F1 (Held-Out Test)</div>
                <div className="kpi-value">
                  {bestModel ? fmtPct(bestModel.priority_macro_f1) : "—"}
                </div>
                <div className="kpi-sub">
                  Baseline: {baselineModel ? fmtPct(baselineModel.priority_macro_f1) : "—"} (
                  {bestModel && baselineModel
                    ? `+${((bestModel.priority_macro_f1 - baselineModel.priority_macro_f1) * 100).toFixed(1)} pts`
                    : ""}
                  )
                </div>
              </div>

              <div className="card">
                <div className="kpi-label">JSON Parse Success Rate</div>
                <div className="kpi-value">
                  {bestModel ? fmtPct(bestModel.parse_success_rate) : "—"}
                </div>
                <div className="kpi-sub">
                  Baseline: {baselineModel ? fmtPct(baselineModel.parse_success_rate) : "—"} · Strict JSON:{" "}
                  {bestModel ? fmtPct(bestModel.strict_json_rate) : "—"}
                </div>
              </div>

              <div className="card">
                <div className="kpi-label">Single-Ticket Latency (Best LoRA)</div>
                <div className="kpi-value">
                  {bestModel?.single_ticket_latency_gpu
                    ? `${bestModel.single_ticket_latency_gpu.mean_ms.toFixed(0)} ms`
                    : "—"}
                </div>
                <div className="kpi-sub">
                  {bestModel?.single_ticket_latency_gpu?.device ?? "gpu"} · CPU:{" "}
                  {bestModel?.single_ticket_latency_cpu
                    ? `${bestModel.single_ticket_latency_cpu.mean_ms.toFixed(0)} ms`
                    : "n/a"}
                </div>
              </div>
            </div>

            <div className="card">
              <div className="section-header">
                <div>
                  <h2 className="section-title">Held-Out Test Comparison</h2>
                  <p className="section-desc">
                    Evaluated on {bestModel?.num_examples ?? 0} untouched test tickets (seed=42; parse failures counted as errors).
                  </p>
                </div>
              </div>

              <div className="table-wrap" style={{ marginBottom: "18px" }}>
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Category Acc</th>
                      <th>Category F1</th>
                      <th>Priority Acc</th>
                      <th>Priority F1</th>
                      <th>Parse Rate</th>
                      <th>GPU Latency</th>
                      <th>CPU Latency</th>
                      <th>Trainable Params</th>
                    </tr>
                  </thead>
                  <tbody>
                    {bundle.comparison.map((m) => (
                      <tr key={m.tag}>
                        <td style={{ fontWeight: 600 }}>{m.label}</td>
                        <td className="mono">{fmtPct(m.category_accuracy)}</td>
                        <td className="mono" style={{ color: "#60a5fa", fontWeight: 700 }}>
                          {fmtPct(m.category_macro_f1)}
                        </td>
                        <td className="mono">{fmtPct(m.priority_accuracy)}</td>
                        <td className="mono" style={{ color: "#22c55e", fontWeight: 700 }}>
                          {fmtPct(m.priority_macro_f1)}
                        </td>
                        <td className="mono">{fmtPct(m.parse_success_rate)}</td>
                        <td className="mono">
                          {m.single_ticket_latency_gpu
                            ? `${m.single_ticket_latency_gpu.mean_ms.toFixed(1)} ms`
                            : "—"}
                        </td>
                        <td className="mono">
                          {m.single_ticket_latency_cpu
                            ? `${m.single_ticket_latency_cpu.mean_ms.toFixed(1)} ms`
                            : "—"}
                        </td>
                        <td className="mono">
                          {m.params.trainable_params.toLocaleString()} ({m.params.trainable_pct.toFixed(2)}%)
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <FlatComparisonSvg models={bundle.comparison} />
            </div>

            <div className="grid-2">
              <div className="card">
                <div className="section-header">
                  <div>
                    <h2 className="section-title">Dataset Category Balance (All Splits)</h2>
                    <p className="section-desc">
                      Seed: {bundle.dataset_stats.seed_dataset} ({bundle.dataset_stats.seed_license}) + cluster-isolated paraphrases.
                    </p>
                  </div>
                </div>
                {Object.entries(bundle.dataset_stats.splits.train?.categories ?? {}).map(([cat]) => {
                  const totalCat =
                    (bundle.dataset_stats.splits.train?.categories[cat] ?? 0) +
                    (bundle.dataset_stats.splits.val?.categories[cat] ?? 0) +
                    (bundle.dataset_stats.splits.test?.categories[cat] ?? 0);
                  const pct = (totalCat / Math.max(bundle.dataset_stats.total_records, 1)) * 100;
                  return (
                    <div className="bar-row" key={cat}>
                      <div className="bar-label mono">{cat}</div>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{
                            width: `${pct}%`,
                            backgroundColor: CATEGORY_COLOR_MAP[cat] ?? "#3b82f6",
                          }}
                        />
                      </div>
                      <div className="bar-count">{totalCat}</div>
                    </div>
                  );
                })}
              </div>

              <div className="card">
                <div className="section-header">
                  <div>
                    <h2 className="section-title">Priority Balance & Leakage Audit</h2>
                    <p className="section-desc">
                      70 / 15 / 15 split stratified by category & cluster-disjoint prior to evaluation.
                    </p>
                  </div>
                </div>
                {Object.entries(bundle.dataset_stats.splits.train?.priorities ?? {}).map(([pri]) => {
                  const totalPri =
                    (bundle.dataset_stats.splits.train?.priorities[pri] ?? 0) +
                    (bundle.dataset_stats.splits.val?.priorities[pri] ?? 0) +
                    (bundle.dataset_stats.splits.test?.priorities[pri] ?? 0);
                  const pct = (totalPri / Math.max(bundle.dataset_stats.total_records, 1)) * 100;
                  return (
                    <div className="bar-row" key={pri}>
                      <div className="bar-label mono">{pri}</div>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{
                            width: `${pct}%`,
                            backgroundColor: PRIORITY_COLOR_MAP[pri] ?? "#3b82f6",
                          }}
                        />
                      </div>
                      <div className="bar-count">{totalPri}</div>
                    </div>
                  );
                })}
                <div className="code-block" style={{ marginTop: "12px" }}>
                  {`Splits: train=${bundle.dataset_stats.splits.train?.count} | val=${bundle.dataset_stats.splits.val?.count} | test=${bundle.dataset_stats.splits.test?.count}\n` +
                    `Exact cross-split overlaps: 0 | Seed near-dups removed (>=0.85): ${bundle.dataset_stats.seed_near_duplicates_removed}\n` +
                    `Max post-prune TF-IDF cosine (test vs train): ${bundle.dataset_stats.leakage_audit.post_prune_max_sim_test_train}`}
                </div>
              </div>
            </div>
          </>
        )}

