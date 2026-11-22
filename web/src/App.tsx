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

