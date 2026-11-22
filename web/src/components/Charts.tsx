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

