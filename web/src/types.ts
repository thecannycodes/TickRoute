export interface PerClassMetric {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ConfusionMatrixData {
  labels: string[];
  matrix: number[][];
}

export interface ModelMetricReport {
  tag: string;
  label: string;
  base_model: string;
  split: string;
  device: string;
  lora_r?: number | null;
  lora_alpha?: number | null;
  num_examples: number;
  parse_success_count: number;
  parse_success_rate: number;
  strict_json_rate: number;
  parse_error_reasons: Record<string, number>;
  category_accuracy: number;
  category_macro_f1: number;
  priority_accuracy: number;
  priority_macro_f1: number;
  joint_exact_accuracy: number;
  category_per_class: Record<string, PerClassMetric>;
  priority_per_class: Record<string, PerClassMetric>;
  category_confusion_matrix: ConfusionMatrixData;
  priority_confusion_matrix: ConfusionMatrixData;
  params: {
    total_params: number;
    trainable_params: number;
    trainable_pct: number;
  };
  single_ticket_latency_gpu?: {
    n_samples: number;
    device: string;
    mean_ms: number;
    median_ms: number;
    p95_ms: number;
  };
  single_ticket_latency_cpu?: {
    n_samples: number;
    device: string;
    mean_ms: number;
    median_ms: number;
    p95_ms: number;
  };
}

export interface AblationRun {
  rank: number;
  lora_alpha: number;
  total_params: number;
  trainable_params: number;
  trainable_pct: number;
  train_seconds: number;
  best_val_loss: number;
  val_category_accuracy: number;
  val_category_macro_f1: number;
  val_priority_accuracy: number;
  val_priority_macro_f1: number;
  val_joint_exact_accuracy: number;
  val_combined_macro_f1: number;
  val_parse_success_rate: number;
  adapter_dir: string;
}

export interface ErrorCaseItem {
  id: string;
  text: string;
  source?: string;
  gold_category: string;
  gold_priority: string;
  pred_category: string | null;
  pred_priority: string | null;
  parse_ok: boolean;
  raw_output: string;
  cause: "ambiguous_text" | "label_noise" | "missing_context" | string;
  explanation: string;
}

export interface SampleTicketItem {
  id: string;
  text: string;
  gold_category: string;
  gold_priority: string;
  baseline_pred_category?: string | null;
  baseline_pred_priority?: string | null;
  baseline_raw?: string;
  baseline_latency_ms?: number;
  lora_pred_category?: string | null;
  lora_pred_priority?: string | null;
  lora_raw?: string;
  lora_latency_ms?: number;
}

export interface DashboardBundle {
  generated_at: string;
  base_model: string;
  dataset_stats: {
    seed: number;
    seed_dataset: string;
    seed_license: string;
    seed_near_duplicates_removed: number;
    total_records: number;
    leakage_audit: Record<string, number>;
    audit_sample_size: number;
    splits: Record<
      string,
      {
        count: number;
        categories: Record<string, number>;
        priorities: Record<string, number>;
        sources: Record<string, number>;
        avg_char_length: number;
      }
    >;
  };
  comparison: ModelMetricReport[];
  ablation: {
    base_model: string;
    selection_metric: string;
    best_rank: number;
    runs: AblationRun[];
  };
  error_analysis: {
    model_tag: string;
    total_inspected: number;
    cause_counts: Record<string, number>;
    cases: ErrorCaseItem[];
  };
  sample_tickets: SampleTicketItem[];
}

export interface LiveClassifyResult {
  mode: string;
  category: string | null;
  priority: string | null;
  parse_ok: boolean;
  strict_json_ok: boolean;
  error_reason: string | null;
  raw_output: string;
  latency_ms: number;
  device: string;
}
