import React, { useEffect, useMemo, useRef, useState } from "react";
import Tip from "./components/Tooltip";
import FactsFormWizard from "./components/FactsFormWizard";

// Use a relative API base by default so it works in:
// - Vite dev mode (proxy in vite.config.js forwards /api -> 8000)
// - Production build served by the FastAPI backend
const API_BASE = import.meta.env.VITE_API_BASE || "";

function formatMaybe(x, digits = 3) {
  if (x === null || x === undefined) return "—";
  const n = Number(x);
  if (Number.isNaN(n)) return String(x);
  return n.toFixed(digits);
}

function formatPctMaybe(x, digits = 1) {
  if (x === null || x === undefined) return "—";
  const n = Number(x);
  if (!Number.isFinite(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

function formatRatioMaybe(x, digits = 3) {
  if (x === null || x === undefined) return "—";
  const n = Number(x);
  if (!Number.isFinite(n)) return "—";
  return `${n.toFixed(digits)}x`;
}

// Many metrics are naturally 0..1 rates/scores (F1, precision, recall, error rates, etc.).
// We display them as percentages for readability, but sometimes it is useful to show the raw
// 0..1 value in tooltips.
function isPercentLikeMetricKey(key) {
  if (!key) return false;
  const k = String(key).toLowerCase();
  return (
    k.endsWith("_rate") ||
    k.includes("_f1") ||
    k.includes("_precision") ||
    k.includes("_recall") ||
    k.includes("neg_flip") ||
    k.includes("keyword_accuracy") ||
    k.includes("wer") ||
    k.includes("cer")
  );
}

function formatMetricWithRaw(key, value, formatted) {
  const n = Number(value);
  if (!Number.isFinite(n)) return formatted;
  if (!isPercentLikeMetricKey(key)) return formatted;
  // For percent-like metrics we show the natural 0..1 (or error-rate) value as well.
  return `${formatted} (raw ${n.toFixed(3)})`;
}

function fmtTs(ts) {
  if (!ts) return "";
  try {
    return new Date(ts).toISOString().replace("T", " ").slice(0, 19);
  } catch {
    return String(ts);
  }
}

function buildCmd(p) {
  const args = [];
  args.push("python -m stt_eval.transcribe_folder");
  args.push(`--audio_dir ${p.audio_dir}`);
  args.push(`--out_dir ${p.out_dir}`);
  args.push(`--ext ${p.ext}`);
  args.push(`--ref_dir ${p.ref_dir}`);
  if (p.keyword_dir?.trim()) args.push(`--keyword_dir ${p.keyword_dir.trim()}`);
  if (p.force) args.push("--force");
  if (p.no_normalize) args.push("--no_normalize");
  if (p.realtime) {
    args.push("--realtime");
    args.push(`--rt_chunk_ms ${p.rt_chunk_ms}`);
    args.push(`--rt_session_sec ${p.rt_session_sec}`);
    args.push(`--rt_sample_rate ${p.rt_sample_rate}`);
  }
  return args.join(" \\\n  ");
}


const BASE_METRICS = [
  {
    key: "mean_wer",
    label: "Mean WER",
    better: "lower",
    help: "Lower is better.",
    // Display as a percent for readability (WER is an error rate).
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_kw_f1",
    label: "Mean KW F1",
    better: "higher",
    help: "Higher is better. Keyword detection F1 relative to the reference transcript. N/A for audios where none of the keyword items appear in the reference transcript.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_ttft_p50_ms",
    label: "Mean TTFT p50 (ms)",
    better: "lower",
    help: "Lower is better.",
    fmt: (v) => (v == null ? "—" : formatMaybe(v, 0)),
  },
  {
    key: "mean_ttfinal_p50_ms",
    label: "Mean TTFINAL p50 (ms)",
    better: "lower",
    help: "Lower is better.",
    fmt: (v) => (v == null ? "—" : formatMaybe(v, 0)),
  },
  {
    key: "mean_rtf",
    label: "Mean RTF",
    better: "lower",
    help: "< 1 is faster than realtime. Lower is better.",
    fmt: (v) => formatRatioMaybe(v, 3),
  },
];

const EXTRA_METRICS = [
  {
    key: "transcribe_nonempty_rate",
    label: "Non-empty transcript rate",
    better: "higher",
    help: "Higher is better. Fraction of audios that produce a non-empty transcript (no exception, non-whitespace).",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "transcribe_error_rate",
    label: "Transcribe error rate",
    better: "lower",
    help: "Lower is better. Fraction of audios that failed due to exceptions.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "transcribe_timeout_rate",
    label: "Timeout rate",
    better: "lower",
    help: "Lower is better. Fraction of audios that failed due to timeouts (subset of transcribe errors).",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "transcribe_empty_rate",
    label: "Empty transcript rate",
    better: "lower",
    help: "Lower is better. Fraction of audios where transcription succeeded but transcript was empty/whitespace.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "transcribe_trunc_suspected_rate",
    label: "Suspected truncation rate",
    better: "lower",
    help: "Lower is better. Fraction of audios flagged by a heuristic truncation detector (hypothesis is much shorter than reference).",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "transcribe_ok_rate",
    label: "STT OK rate",
    better: "higher",
    help: "Higher is better. Fraction of audios where the STT request completed without exception (cached counts as OK).",
    fmt: (v) => formatPctMaybe(v, 1),
  },

  {
    key: "mean_kw_precision",
    label: "Mean KW precision",
    better: "higher",
    help: "Higher is better. Precision of keyword detections relative to the reference transcript.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_kw_recall",
    label: "Mean KW recall",
    better: "higher",
    help: "Higher is better. Recall of keyword detections relative to the reference transcript.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_num_precision",
    label: "Mean Num precision",
    better: "higher",
    help: "Higher is better. Precision of numeric mention detections (numbers + units) relative to the reference transcript.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_num_recall",
    label: "Mean Num recall",
    better: "higher",
    help: "Higher is better. Recall of numeric mention detections (numbers + units) relative to the reference transcript.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_num_f1",
    label: "Mean Num F1",
    better: "higher",
    help: "Higher is better. F1 of numeric mention detections (numbers + units) relative to the reference transcript.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_fact_precision",
    label: "Mean Fact precision",
    better: "higher",
    help: "Higher is better. Clinical fact extraction precision from transcript vs <stem>.facts.json.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_fact_recall",
    label: "Mean Fact recall",
    better: "higher",
    help: "Higher is better. Clinical fact extraction recall from transcript vs <stem>.facts.json.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_fact_f1",
    label: "Mean Fact F1",
    better: "higher",
    help: "Higher is better. Clinical fact extraction F1 from transcript vs <stem>.facts.json.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_neg_flip_rate",
    label: "Mean Negation flip rate",
    better: "lower",
    help: "Lower is better. Rate of polarity flips for boolean facts when the concept is mentioned.",
    fmt: (v) => formatPctMaybe(v, 2),
  },
  {
    key: "mean_keyword_accuracy",
    label: "Mean KW presence (legacy)",
    better: "higher",
    help: "Legacy: fraction of keyword items that appear in the hypothesis transcript, regardless of whether they are present in the reference.",
    fmt: (v) => formatPctMaybe(v, 1),
  },

  // Tail / distribution metrics (useful for spotting worst-case behavior)
  {
    key: "wer_p90",
    label: "WER p90",
    better: "lower",
    help: "Lower is better. 90th percentile WER across audios in this run.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "wer_p95",
    label: "WER p95",
    better: "lower",
    help: "Lower is better. 95th percentile WER across audios in this run.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_cer",
    label: "Mean CER",
    better: "lower",
    help: "Lower is better. Character Error Rate (spaces removed after normalization).",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "cer_p90",
    label: "CER p90",
    better: "lower",
    help: "Lower is better. 90th percentile CER across audios in this run.",
    fmt: (v) => formatPctMaybe(v, 1),
  },
  {
    key: "mean_ttft_p90_ms",
    label: "Mean TTFT p90 (ms)",
    better: "lower",
    help: "Lower is better. Per-audio TTFT p90 averaged across audios.",
    fmt: (v) => (v == null ? "—" : formatMaybe(v, 0)),
  },
  {
    key: "mean_ttfinal_p90_ms",
    label: "Mean TTFINAL p90 (ms)",
    better: "lower",
    help: "Lower is better. Per-audio TTFINAL p90 averaged across audios.",
    fmt: (v) => (v == null ? "—" : formatMaybe(v, 0)),
  },
  {
    key: "mean_rtf_p90",
    label: "Mean RTF p90",
    better: "lower",
    help: "Lower is better. Per-audio RTF p90 (across streaming sessions) averaged across audios.",
    fmt: (v) => formatRatioMaybe(v, 3),
  },

];


// Overall scoring (dashboard)
// - We compare services within the *current run* using per-metric min–max normalization (higher=better),
//   then apply an ε-floor so the worst service doesn't collapse to 0 visually.
// - We compute a weighted average (points out of 100).
// - Missing metrics for a service are ignored and weights re-normalize over the remaining metrics.

// Overall groups are used for visualization (grouped contributions).
const OVERALL_GROUPS = [
  { key: "safety", label: "Safety", help: "Clinical safety: facts, numbers, negation." },
  { key: "coverage", label: "Coverage", help: "Transcription quality and clinical keyword coverage." },
  { key: "ops", label: "Ops", help: "Operational & realtime: reliability and latency." },
];

// Metrics included in overall scoring (union for all presets).
// Each metric is assigned to a group so we can show grouped contributions.
const OVERALL_SCORING_SPECS = [
  // Safety
  { key: "mean_fact_f1", group: "safety" },
  { key: "mean_num_f1", group: "safety" },
  { key: "mean_neg_flip_rate", group: "safety" },

  // Coverage
  { key: "mean_kw_f1", group: "coverage" },
  { key: "mean_wer", group: "coverage" },
  { key: "wer_p90", group: "coverage" },

  // Ops
  { key: "transcribe_nonempty_rate", group: "ops" },
  { key: "mean_ttft_p90_ms", group: "ops" },
  { key: "mean_ttfinal_p90_ms", group: "ops" },
  { key: "mean_rtf_p90", group: "ops" },
];

// Default healthcare weights (sum=100).
const HC_BALANCED_WEIGHTS = {
  mean_fact_f1: 35,
  mean_num_f1: 20,
  mean_neg_flip_rate: 10,

  mean_kw_f1: 10,
  mean_wer: 10,
  wer_p90: 5,

  transcribe_nonempty_rate: 5,
  mean_ttft_p90_ms: 2,
  mean_ttfinal_p90_ms: 2,
  mean_rtf_p90: 1,
};

// General-purpose baseline (useful when facts.json are missing / not applicable).
const GEN_BALANCED_WEIGHTS = {
  mean_wer: 45,
  mean_kw_f1: 25,
  wer_p90: 10,
  transcribe_nonempty_rate: 10,
  mean_ttft_p90_ms: 5,
  mean_ttfinal_p90_ms: 3,
  mean_rtf_p90: 2,
};

// Default weights used when opening the dashboard.
const DEFAULT_OVERALL_WEIGHTS = { ...HC_BALANCED_WEIGHTS };

// Overall scoring presets (weights in %). Select a preset, then fine-tune if needed.
const OVERALL_PRESET_GROUPS = [
  {
    label: "Healthcare",
    presets: [
      {
        key: "hc_balanced",
        label: "Balanced (healthcare)",
        weights: { ...HC_BALANCED_WEIGHTS },
        note: "Safety-first overall score for eldercare documentation.",
      },
      {
        key: "hc_safety",
        label: "Safety-first",
        weights: {
          mean_fact_f1: 40,
          mean_num_f1: 25,
          mean_neg_flip_rate: 15,
          mean_kw_f1: 8,
          mean_wer: 5,
          wer_p90: 2,
          transcribe_nonempty_rate: 3,
          mean_ttft_p90_ms: 1,
          mean_ttfinal_p90_ms: 1,
          mean_rtf_p90: 0,
        },
        note: "Maximize clinical safety (facts + numbers + negation), minimal focus on latency.",
      },
      {
        key: "hc_realtime",
        label: "Realtime-first (healthcare)",
        weights: {
          mean_fact_f1: 30,
          mean_num_f1: 15,
          mean_neg_flip_rate: 10,
          mean_kw_f1: 5,
          mean_wer: 10,
          wer_p90: 5,
          transcribe_nonempty_rate: 10,
          mean_ttft_p90_ms: 8,
          mean_ttfinal_p90_ms: 5,
          mean_rtf_p90: 2,
        },
        note: "Realtime UX while still prioritizing safety-critical correctness.",
      },
      {
        key: "hc_batch",
        label: "Batch documentation",
        weights: {
          mean_fact_f1: 40,
          mean_num_f1: 25,
          mean_neg_flip_rate: 15,
          mean_kw_f1: 10,
          mean_wer: 10,
          wer_p90: 0,
          transcribe_nonempty_rate: 0,
          mean_ttft_p90_ms: 0,
          mean_ttfinal_p90_ms: 0,
          mean_rtf_p90: 0,
        },
        note: "For offline documentation: focus on safety + coverage; ignore realtime metrics.",
      },
    ],
  },
  {
    label: "General",
    presets: [
      {
        key: "gen_balanced",
        label: "Balanced (general)",
        weights: { ...GEN_BALANCED_WEIGHTS },
        note: "Fallback when facts.json are missing; balances WER/KW and ops.",
      },
      {
        key: "gen_accuracy",
        label: "Accuracy-first (general)",
        weights: {
          mean_wer: 60,
          mean_kw_f1: 20,
          wer_p90: 15,
          transcribe_nonempty_rate: 5,
          mean_ttft_p90_ms: 0,
          mean_ttfinal_p90_ms: 0,
          mean_rtf_p90: 0,
        },
        note: "Prioritize transcription accuracy (WER + KW), ignore latency.",
      },
      {
        key: "gen_realtime",
        label: "Realtime-first (general)",
        weights: {
          mean_wer: 25,
          mean_kw_f1: 15,
          wer_p90: 10,
          transcribe_nonempty_rate: 20,
          mean_ttft_p90_ms: 15,
          mean_ttfinal_p90_ms: 10,
          mean_rtf_p90: 5,
        },
        note: "Prioritize realtime experience and reliability.",
      },
    ],
  },
];

function clamp01(x) {
  return Math.max(0, Math.min(1, x));
}

// When we do per-run min–max normalization, the worst service for a metric becomes 0.
// That makes some contribution segments disappear in the stacked bar, which is hard to read.
// We "lift" min–max scores into [EPS, 1] so nobody is exactly 0.
const MINMAX_EPS = 0.05;

function liftMinMaxScore(x, eps = MINMAX_EPS) {
  const n = clamp01(x);
  const e = Number.isFinite(Number(eps)) ? Math.max(0, Math.min(0.25, Number(eps))) : MINMAX_EPS;
  // Map [0,1] -> [e, 1]
  return e + (1 - e) * n;
}

function SummaryCharts({ summary }) {
  // Metric defs used for drilldown + formatting.
  const metricDefs = useMemo(
    () => [
      // Derived overall metrics (points out of 100)
      {
        key: "overall_score",
        label: "Overall score (weighted)",
        better: "higher",
        help: `Higher is better. Scores are relative within this run (min–max, with ε=${MINMAX_EPS} floor).`,
        fmt: (v) => (v == null ? "—" : formatMaybe(v, 1)),
      },
      {
        key: "overall_safety",
        label: "Safety score",
        better: "higher",
        help: "Contribution points from Safety group metrics (facts, numbers, negation).",
        fmt: (v) => (v == null ? "—" : formatMaybe(v, 1)),
      },
      {
        key: "overall_coverage",
        label: "Coverage score",
        better: "higher",
        help: "Contribution points from Coverage group metrics (WER + keywords).",
        fmt: (v) => (v == null ? "—" : formatMaybe(v, 1)),
      },
      {
        key: "overall_ops",
        label: "Ops score",
        better: "higher",
        help: "Contribution points from Ops group metrics (reliability + latency).",
        fmt: (v) => (v == null ? "—" : formatMaybe(v, 1)),
      },

      ...BASE_METRICS,
      ...EXTRA_METRICS,
    ],
    []
  );

  const metricByKey = useMemo(() => {
    const out = {};
    for (const m of metricDefs) out[m.key] = m;
    return out;
  }, [metricDefs]);

  const [metricKey, setMetricKey] = useState("overall_score");
  const [metricGroup, setMetricGroup] = useState("overall"); // filter for drilldown dropdown
  const [drillScale, setDrillScale] = useState("absolute"); // for metric drilldown bars
  const [weights, setWeights] = useState(() => ({ ...DEFAULT_OVERALL_WEIGHTS }));
  const [presetKey, setPresetKey] = useState("hc_balanced");
  const [weightsOpen, setWeightsOpen] = useState(false);
  const [selectedService, setSelectedService] = useState(null);

  function findPreset(key) {
    for (const g of OVERALL_PRESET_GROUPS) {
      const p = (g.presets || []).find((x) => x.key === key);
      if (p) return p;
    }
    return null;
  }

  function applyPreset(key) {
    const p = findPreset(key);
    if (!p) return;
    setPresetKey(key);
    setWeights({ ...p.weights });
  }

  function updateWeight(key, next) {
    const v = Math.max(0, Math.min(100, Number(next)));
    setPresetKey("custom");
    setWeights((w) => ({ ...w, [key]: Number.isFinite(v) ? v : 0 }));
  }

  const weightSum = useMemo(() => {
    let s = 0;
    for (const spec of OVERALL_SCORING_SPECS) s += Number(weights?.[spec.key] ?? 0) || 0;
    return s;
  }, [weights]);

  // Compute min/max per metric (across services), then per-service:
  // - normalized metric (0..1, higher=better)
  // - contribution points (0..100)
  // - overall points (sum)
  // - group points (Safety/Coverage/Ops)
  const overallData = useMemo(() => {
    const entries = Object.entries(summary || {});
    if (entries.length === 0) {
      return { rows: [], minMax: {}, availability: {}, bestService: null, bestPoints: null };
    }

    const minMax = {};
    const availability = {};
    for (const spec of OVERALL_SCORING_SPECS) {
      const key = spec.key;
      const vals = entries
        .map(([, obj]) => Number(obj?.[key]))
        .filter((v) => Number.isFinite(v));
      availability[key] = vals.length;
      if (vals.length === 0) minMax[key] = null;
      else minMax[key] = { min: Math.min(...vals), max: Math.max(...vals) };
    }

    const rows = entries.map(([svc, obj]) => {
      const raw = {};
      const norm = {};
      const contribPoints = {};
      const groupPoints = { safety: 0, coverage: 0, ops: 0 };

      let sumWUsed = 0;

      // Normalize metrics (min–max within run, direction-aware)
      for (const spec of OVERALL_SCORING_SPECS) {
        const key = spec.key;
        const def = metricByKey[key] || { better: "higher" };
        const w = Number(weights?.[key] ?? 0);
        const v = Number(obj?.[key]);
        const mm = minMax[key];

        raw[key] = obj?.[key];

        if (!Number.isFinite(w) || w <= 0) {
          norm[key] = null;
          continue;
        }
        if (!Number.isFinite(v) || !mm) {
          norm[key] = null;
          continue;
        }

        const mn = Number(mm.min);
        const mx = Number(mm.max);
        let n = 1;
        if (mx !== mn) {
          n = def.better === "higher" ? (v - mn) / (mx - mn) : (mx - v) / (mx - mn);
        }
        n = liftMinMaxScore(n);
        norm[key] = n;
        sumWUsed += w;
      }

      // Contributions
      let overallPoints = 0;
      for (const spec of OVERALL_SCORING_SPECS) {
        const key = spec.key;
        const w = Number(weights?.[key] ?? 0);
        const n = norm[key];
        if (!Number.isFinite(w) || w <= 0 || n == null || !Number.isFinite(Number(n)) || !(sumWUsed > 0)) {
          contribPoints[key] = 0;
          continue;
        }
        const pts = (w / sumWUsed) * Number(n) * 100;
        contribPoints[key] = pts;
        overallPoints += pts;

        const g = spec.group;
        if (groupPoints[g] != null) groupPoints[g] += pts;
      }

      return { service: svc, raw, norm, contribPoints, groupPoints, overallPoints, sumWUsed };
    });

    rows.sort((a, b) => Number(b.overallPoints) - Number(a.overallPoints));

    const bestPoints = rows[0]?.overallPoints ?? null;
    const bestService = rows[0]?.service ?? null;

    rows.forEach((r, i) => {
      r.rank = i + 1;
      r.deltaPoints = bestPoints == null ? null : Number(bestPoints) - Number(r.overallPoints);
    });

    return { rows, minMax, availability, bestService, bestPoints };
  }, [summary, weights, metricByKey]);

  const overallByService = useMemo(() => {
    const out = { overall: {}, safety: {}, coverage: {}, ops: {} };
    for (const r of overallData.rows) {
      out.overall[r.service] = r.overallPoints;
      out.safety[r.service] = r.groupPoints?.safety ?? null;
      out.coverage[r.service] = r.groupPoints?.coverage ?? null;
      out.ops[r.service] = r.groupPoints?.ops ?? null;
    }
    return out;
  }, [overallData.rows]);

  // Ensure we have a selected service for highlighting
  useEffect(() => {
    const svcs = Object.keys(summary || {});
    if (svcs.length === 0) {
      setSelectedService(null);
      return;
    }
    if (!selectedService || !svcs.includes(selectedService)) {
      setSelectedService(overallData.bestService || svcs[0]);
    }
  }, [summary, overallData.bestService, selectedService]);

  function inferMetricGroup(key) {
    if (key.startsWith("overall_")) return "overall";
    if (key.includes("fact") || key.includes("num_") || key.includes("neg_")) return "clinical";
    if (key.includes("wer") || key.includes("cer")) return "transcription";
    if (key.includes("kw_") || key.includes("keyword")) return "keywords";
    if (key.includes("ttft") || key.includes("ttfinal") || key.includes("rtf")) return "latency";
    if (key.startsWith("transcribe_")) return "reliability";
    return "other";
  }

  const metricOptions = useMemo(() => {
    const all = metricDefs || [];
    if (metricGroup === "all") return all;
    return all.filter((m) => inferMetricGroup(m.key) === metricGroup);
  }, [metricDefs, metricGroup]);

  // If the current metric is not available under the current group filter, fall back to the first option.
  useEffect(() => {
    if (!metricOptions || metricOptions.length === 0) return;
    if (metricOptions.find((m) => m.key === metricKey)) return;
    setMetricKey(metricOptions[0].key);
  }, [metricOptions, metricKey]);

  const currentMetric = useMemo(
    () => metricDefs.find((m) => m.key === metricKey) || metricDefs[0],
    [metricDefs, metricKey]
  );

  // Some metrics are already on a "score-like" scale (0..1 or 0..100) where users
  // expect the bar length to correspond to the displayed value. For other metrics
  // (WER, latency, etc.), relative min–max scaling is more informative.
  function isScoreLikeMetricKey(key) {
    if (!key) return false;
    if (key.startsWith("overall_")) return true; // contribution points /100
    const k = String(key).toLowerCase();
    if (k.includes("wer") || k.includes("cer")) return false;
    // 0..1-style scores
    return (
      k.endsWith("_rate") ||
      k.includes("_f1") ||
      k.includes("_precision") ||
      k.includes("_recall") ||
      k.includes("keyword_accuracy")
    );
  }

  const defaultDrillScale = useMemo(() => {
    // Overall points should be displayed on an absolute 0..100 scale by default.
    if (metricKey.startsWith("overall_")) return "absolute";
    // For higher-is-better score-like metrics (F1/precision/recall/rates), absolute scaling
    // is usually what people expect.
    if (currentMetric?.better === "higher" && isScoreLikeMetricKey(metricKey)) return "absolute";
    return "relative";
  }, [metricKey, currentMetric?.better]);

  // Reset the drilldown scale when metric changes (to the most sensible default).
  useEffect(() => {
    setDrillScale(defaultDrillScale);
  }, [defaultDrillScale]);

  function buildChartFromRows(rows, better) {
    const clean = (rows || [])
      .map((r) => ({ service: r.service, value: r.value }))
      .filter((r) => r.value !== null && r.value !== undefined && Number.isFinite(Number(r.value)));

    if (clean.length === 0) return { rows: [], min: null, max: null, bestService: null };

    const vals = clean.map((r) => Number(r.value));
    const min = Math.min(...vals);
    const max = Math.max(...vals);

    clean.sort((a, b) =>
      better === "higher" ? Number(b.value) - Number(a.value) : Number(a.value) - Number(b.value)
    );

    return { rows: clean, min, max, bestService: clean[0]?.service || null };
  }

  function pctFor(val, min, max, better, scale, key) {
    const v = Number(val);
    if (!Number.isFinite(v)) return 0;

    // Absolute scale: bar length matches the displayed value on a known range.
    // - overall_* are points (0..100)
    // - score-like metrics are typically 0..1
    if (scale === "absolute") {
      const denom = key && String(key).startsWith("overall_") ? 100 : 1;
      const frac = denom === 0 ? 0 : v / denom;
      const score = better === "higher" ? frac : 1 - frac;
      return Math.max(0, Math.min(1, score)) * 100;
    }

    // Relative scale: normalize within this run to highlight differences.
    if (min == null || max == null) return 0;
    const mn = Number(min);
    const mx = Number(max);
    if (mx === mn) return 100;
    const raw = better === "higher" ? (v - mn) / (mx - mn) : (mx - v) / (mx - mn);
    return liftMinMaxScore(raw) * 100;
  }

  function renderBarList(chart, metric) {
    if (!chart || chart.rows.length === 0) return <div className="small">No summary values for this metric.</div>;
    return (
      <div className="barList">
        {chart.rows.map((r) => (
          <div
            key={r.service}
            className={`barRow ${chart.bestService === r.service ? "best" : ""} ${selectedService === r.service ? "selected" : ""
              }`}
            onClick={() => setSelectedService(r.service)}
            title="Click to highlight this service"
          >
            <div className="barSvc mono" title={r.service}>
              {r.service}
            </div>
            <div
              className="barTrack"
              title={`${r.service}: ${formatMetricWithRaw(metric.key, r.value, metric.fmt(r.value))}`}
            >
              <div
                className="barFill"
                style={{
                  width: `${pctFor(r.value, chart.min, chart.max, metric.better, drillScale, metric.key)}%`,
                }}
              />
            </div>
            <div className="barVal">{metric.fmt(r.value)}</div>
          </div>
        ))}
      </div>
    );
  }

  const currentChart = useMemo(() => {
    const entries = Object.entries(summary || {});
    const rows = entries.map(([svc, obj]) => {
      let v = obj?.[metricKey];
      if (metricKey === "overall_score") v = overallByService.overall?.[svc];
      else if (metricKey === "overall_safety") v = overallByService.safety?.[svc];
      else if (metricKey === "overall_coverage") v = overallByService.coverage?.[svc];
      else if (metricKey === "overall_ops") v = overallByService.ops?.[svc];
      return { service: svc, value: v };
    });
    return buildChartFromRows(rows, currentMetric.better);
  }, [summary, metricKey, currentMetric.better, overallByService]);

  const CARD_KEYS = [
    "overall_score",
    "overall_safety",
    "overall_coverage",
    "overall_ops",
    "mean_fact_f1",
    "mean_num_f1",
    "mean_neg_flip_rate",
    "mean_kw_f1",
    "mean_wer",
    "wer_p90",
    "transcribe_nonempty_rate",
    "mean_ttft_p90_ms",
    "mean_ttfinal_p90_ms",
    "mean_rtf_p90",
  ];

  // Mini-cards: best per key metrics
  const bestByMetric = useMemo(() => {
    const out = [];
    const entries = Object.entries(summary || {});
    for (const key of CARD_KEYS) {
      const m = metricByKey[key];
      if (!m) continue;

      const rows = entries
        .map(([svc, obj]) => {
          let v = obj?.[key];
          if (key === "overall_score") v = overallByService.overall?.[svc];
          else if (key === "overall_safety") v = overallByService.safety?.[svc];
          else if (key === "overall_coverage") v = overallByService.coverage?.[svc];
          else if (key === "overall_ops") v = overallByService.ops?.[svc];
          return { svc, v };
        })
        .filter((x) => x.v !== null && x.v !== undefined && Number.isFinite(Number(x.v)));

      if (rows.length === 0) continue;
      rows.sort((a, b) => (m.better === "higher" ? Number(b.v) - Number(a.v) : Number(a.v) - Number(b.v)));
      out.push({ metric: m, best: rows[0] });
    }
    return out;
  }, [summary, metricByKey, overallByService]);

  function weightsSummaryText() {
    const groupParts = [];
    for (const g of OVERALL_GROUPS) {
      const specs = OVERALL_SCORING_SPECS.filter((s) => s.group === g.key);
      const parts = [];
      for (const s of specs) {
        const def = metricByKey[s.key];
        const w = Number(weights?.[s.key] ?? 0) || 0;
        if (w <= 0) continue;
        parts.push(`${def?.label || s.key}: ${w}`);
      }
      if (parts.length > 0) groupParts.push(`${g.label}: ${parts.join(", ")}`);
    }
    return groupParts.join(" · ");
  }

  function groupTooltipLabel(groupKey) {
    const g = OVERALL_GROUPS.find((x) => x.key === groupKey);
    const specs = OVERALL_SCORING_SPECS.filter((s) => s.group === groupKey);
    const items = specs
      .map((s) => {
        const def = metricByKey[s.key];
        const w = Number(weights?.[s.key] ?? 0) || 0;
        return `${def?.label || s.key} (w=${w})`;
      })
      .join("\n");
    return (
      <div style={{ display: "grid", gap: 6 }}>
        <div style={{ fontWeight: 900 }}>{g?.label || groupKey}</div>
        <div className="small">{g?.help || ""}</div>
        <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>{items}</pre>
      </div>
    );
  }

  const missingWeightedMetrics = useMemo(() => {
    const out = [];
    for (const spec of OVERALL_SCORING_SPECS) {
      const w = Number(weights?.[spec.key] ?? 0) || 0;
      if (w <= 0) continue;
      const n = Number(overallData.availability?.[spec.key] ?? 0) || 0;
      if (n === 0) out.push(spec.key);
    }
    return out;
  }, [weights, overallData.availability]);

  function computeFlags(obj) {
    const flags = [];

    const neg = Number(obj?.mean_neg_flip_rate);
    if (Number.isFinite(neg) && neg > 0.05) {
      flags.push({ label: "NEG", level: "danger", tip: `Negation flip rate is high (${formatPctMaybe(neg, 2)}).` });
    }

    const numf = Number(obj?.mean_num_f1);
    if (Number.isFinite(numf) && numf < 0.85) {
      flags.push({ label: "NUM", level: "warn", tip: `Numeric F1 is low (${formatPctMaybe(numf, 1)}).` });
    }

    const fact = Number(obj?.mean_fact_f1);
    if (Number.isFinite(fact) && fact < 0.85) {
      flags.push({ label: "FACT", level: "warn", tip: `Fact F1 is low (${formatPctMaybe(fact, 1)}).` });
    }

    const ne = Number(obj?.transcribe_nonempty_rate);
    if (Number.isFinite(ne) && ne < 0.98) {
      flags.push({ label: "REL", level: "warn", tip: `Non-empty transcript rate is low (${formatPctMaybe(ne, 1)}).` });
    }

    return flags.slice(0, 4);
  }

  function renderOverallTooltip(row) {
    const headStyle = {
      display: "grid",
      gridTemplateColumns: "1fr auto auto auto auto auto",
      gap: 8,
      fontWeight: 800,
      marginTop: 6,
    };
    const rowStyle = { display: "grid", gridTemplateColumns: "1fr auto auto auto auto auto", gap: 8, alignItems: "baseline" };
    const mono = {
      fontFamily:
        "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', 'Courier New', monospace",
    };

    return (
      <div style={{ display: "grid", gap: 8 }}>
        <div>
          <div style={{ fontWeight: 900 }}>
            <span style={mono}>{row.service}</span> · Overall{" "}
            <span style={mono}>{formatMaybe(row.overallPoints, 1)}/100</span>
          </div>
          <div className="small" style={{ marginTop: 4 }}>
            Group pts: Safety <span className="mono">{formatMaybe(row.groupPoints?.safety ?? 0, 1)}</span> · Coverage{" "}
            <span className="mono">{formatMaybe(row.groupPoints?.coverage ?? 0, 1)}</span> · Ops{" "}
            <span className="mono">{formatMaybe(row.groupPoints?.ops ?? 0, 1)}</span>
          </div>
          <div style={{ fontSize: 11, opacity: 0.85, marginTop: 4 }}>
            Scores are relative within this run (min–max, ε-floor={MINMAX_EPS}). Pts = normalizedWeight × normalizedMetric ×
            100. Missing metrics are ignored and weights re-normalize over the rest for each service.
          </div>
        </div>

        <div style={headStyle}>
          <div>Metric</div>
          <div style={mono}>Group</div>
          <div style={mono}>Raw</div>
          <div style={mono}>Norm</div>
          <div style={mono}>W</div>
          <div style={mono}>Pts</div>
        </div>

        {OVERALL_SCORING_SPECS.map((s) => {
          const def = metricByKey[s.key] || { label: s.key, fmt: (v) => String(v), better: "higher" };
          const rawV = row.raw?.[s.key];
          const n = row.norm?.[s.key];
          const w = Number(weights?.[s.key] ?? 0) || 0;
          const pts = Number(row.contribPoints?.[s.key] ?? 0) || 0;

          const rawStr = rawV == null ? "—" : formatMetricWithRaw(s.key, rawV, def.fmt(rawV));
          const normStr = n == null ? "—" : formatMaybe(n, 2);

          return (
            <div key={s.key} style={rowStyle}>
              <div>{def.label}</div>
              <div style={mono}>{s.group}</div>
              <div style={mono}>{rawStr}</div>
              <div style={mono}>{normStr}</div>
              <div style={mono}>{w}</div>
              <div style={mono}>{formatMaybe(pts, 1)}</div>
            </div>
          );
        })}
      </div>
    );
  }

  const metricsByGroup = useMemo(() => {
    const out = { safety: [], coverage: [], ops: [] };
    for (const s of OVERALL_SCORING_SPECS) {
      if (!out[s.group]) out[s.group] = [];
      out[s.group].push(s.key);
    }
    return out;
  }, []);

  return (
    <div className="summaryViz">
      <div className="summaryCards">
        {bestByMetric.map((x) => (
          <div key={x.metric.key} className="summaryCard">
            <div className="summaryCardLabel">{x.metric.label}</div>
            <div className="summaryCardValue">
              <span className="mono" title={x.best.svc}>
                {x.best.svc}
              </span>
              <span className="summaryCardNum">{x.metric.fmt(x.best.v)}</span>
            </div>
            <div className="small">Best ({x.metric.better === "higher" ? "higher" : "lower"} is better)</div>
          </div>
        ))}
      </div>

      <div className="overallBox">
        <div className="overallHeader">
          <div style={{ minWidth: 0 }}>
            <div className="chartTitle">Healthcare overall dashboard</div>
            <div className="small">
              Overall score = weighted average of per-metric min–max normalized values within this run (ε-floor={MINMAX_EPS}).
              Missing metrics are ignored per service.
            </div>

            {missingWeightedMetrics.length > 0 && (
              <div className="warnBox small" style={{ marginTop: 10 }}>
                Some weighted metrics are not available in this run and will be ignored:{" "}
                <span className="mono">{missingWeightedMetrics.join(", ")}</span>
              </div>
            )}

            <div className="small" style={{ marginTop: 8 }}>
              Weights: <span className="mono">{weightsSummaryText()}</span> (sum=
              {Number.isFinite(weightSum) ? weightSum : 0})
            </div>
          </div>

          <div className="overallActions">
            <label className="small" style={{ display: "flex", gap: 8, alignItems: "center" }}>
              Preset
              <select
                value={presetKey}
                onChange={(e) => {
                  const k = e.target.value;
                  setPresetKey(k);
                  if (k !== "custom") applyPreset(k);
                }}
              >
                {OVERALL_PRESET_GROUPS.map((g) => (
                  <optgroup key={g.label} label={g.label}>
                    {(g.presets || []).map((p) => (
                      <option key={p.key} value={p.key}>
                        {p.label}
                      </option>
                    ))}
                  </optgroup>
                ))}
                <option value="custom">Custom</option>
              </select>
            </label>

            <button className="secondary" onClick={() => setWeightsOpen(true)}>
              Edit weights
            </button>
          </div>
        </div>

        <div className="overallLegend">
          {OVERALL_GROUPS.map((g) => (
            <Tip key={g.key} label={groupTooltipLabel(g.key)}>
              <div className="legendItem">
                <span className={`legendDot dot-${g.key}`} />
                <span>{g.label}</span>
              </div>
            </Tip>
          ))}
        </div>

        <div className="overallLeaderboard">
          {overallData.rows.length === 0 ? (
            <div className="small">No overall score (need at least 1 service in summary).</div>
          ) : (
            overallData.rows.map((r) => {
              const svcSummary = summary?.[r.service] || {};
              const flags = computeFlags(svcSummary);

              return (
                <div
                  key={r.service}
                  className={`overallRow ${r.rank === 1 ? "best" : ""} ${selectedService === r.service ? "selected" : ""}`}
                  onClick={() => setSelectedService(r.service)}
                >
                  <div className="overallRowTop">
                    <div className="overallSvcLine">
                      <span className="overallRank">#{r.rank}</span>
                      <span className="mono overallSvc" title={r.service}>
                        {r.service}
                      </span>
                      {r.rank === 1 && <span className="winnerBadge">Winner</span>}
                      {flags.length > 0 && (
                        <div className="flagWrap">
                          {flags.map((f, idx) => (
                            <Tip key={`${f.label}-${idx}`} label={f.tip}>
                              <span className={`flagBadge ${f.level}`}>{f.label}</span>
                            </Tip>
                          ))}
                        </div>
                      )}
                    </div>

                    <div className="overallNums">
                      <div className="overallScore">
                        <span className="overallScoreNum">{formatMaybe(r.overallPoints, 1)}</span>
                        <span className="overallScoreDen">/100</span>
                      </div>
                      <div className="overallDelta small">
                        {r.rank === 1 || r.deltaPoints == null ? "Δ —" : `Δ −${formatMaybe(r.deltaPoints, 1)}`}
                      </div>
                    </div>
                  </div>

                  <Tip label={renderOverallTooltip(r)} side="top">
                    <div className="contribTrack groupTrack" title="Hover to see breakdown.">
                      <div
                        className="contribSeg seg-safety"
                        style={{ width: `${Math.max(0, Math.min(100, Number(r.groupPoints?.safety ?? 0)))}%` }}
                      />
                      <div
                        className="contribSeg seg-coverage"
                        style={{ width: `${Math.max(0, Math.min(100, Number(r.groupPoints?.coverage ?? 0)))}%` }}
                      />
                      <div
                        className="contribSeg seg-ops"
                        style={{ width: `${Math.max(0, Math.min(100, Number(r.groupPoints?.ops ?? 0)))}%` }}
                      />
                    </div>
                  </Tip>
                </div>
              );
            })
          )}
        </div>
      </div>

      {weightsOpen && (
        <div className="modalOverlay" onMouseDown={() => setWeightsOpen(false)}>
          <div className="modalPanel" onMouseDown={(e) => e.stopPropagation()}>
            <div className="card">
              <div className="cardHeader">
                <h2 style={{ margin: 0 }}>Overall weights</h2>
                <button className="secondary" onClick={() => setWeightsOpen(false)}>
                  Close
                </button>
              </div>

              <div className="form">
                <div className="row">
                  <label>Preset</label>
                  <div style={{ display: "grid", gap: 6 }}>
                    <select
                      value={presetKey}
                      onChange={(e) => {
                        const k = e.target.value;
                        setPresetKey(k);
                        if (k !== "custom") applyPreset(k);
                      }}
                    >
                      {OVERALL_PRESET_GROUPS.map((g) => (
                        <optgroup key={g.label} label={g.label}>
                          {(g.presets || []).map((p) => (
                            <option key={p.key} value={p.key}>
                              {p.label}
                            </option>
                          ))}
                        </optgroup>
                      ))}
                      <option value="custom">Custom</option>
                    </select>

                    <div className="small">
                      {presetKey === "custom"
                        ? "Custom weights (editing)."
                        : findPreset(presetKey)?.note || ""}
                    </div>
                  </div>
                </div>

                <div className="row">
                  <label>Weights</label>
                  <div className="weightsRows">
                    {OVERALL_GROUPS.map((g) => (
                      <div key={g.key} className="weightsGroup">
                        <div className="weightsGroupTitle">
                          <span className={`legendDot dot-${g.key}`} />
                          <span style={{ fontWeight: 900 }}>{g.label}</span>
                          <span className="small" style={{ marginLeft: 10 }}>
                            {g.help}
                          </span>
                        </div>

                        {(metricsByGroup[g.key] || []).map((key) => {
                          const def = metricByKey[key] || { label: key };
                          const avail = Number(overallData.availability?.[key] ?? 0) || 0;
                          const w = Number(weights?.[key] ?? 0) || 0;

                          return (
                            <div key={key} className="weightsRow">
                              <div className="weightsLabel" title={def.help || ""}>
                                {def.label}
                                {avail === 0 && <span className="naBadge">N/A</span>}
                              </div>
                              <input
                                type="range"
                                min="0"
                                max="100"
                                step="1"
                                value={w}
                                onChange={(e) => updateWeight(key, e.target.value)}
                              />
                              <input
                                className="weightsNumber"
                                type="number"
                                min="0"
                                max="100"
                                step="1"
                                value={w}
                                onChange={(e) => updateWeight(key, e.target.value)}
                              />
                            </div>
                          );
                        })}
                      </div>
                    ))}

                    <div className="weightsSum">
                      Total weight: <span className="mono">{Number.isFinite(weightSum) ? weightSum : 0}</span> (weights auto-normalize by sum for each service).
                    </div>
                  </div>
                </div>

                <div className="actions">
                  <button
                    className="secondary"
                    onClick={() => {
                      applyPreset("hc_balanced");
                    }}
                  >
                    Reset to Healthcare Balanced
                  </button>
                  <button className="primary" onClick={() => setWeightsOpen(false)}>
                    Done
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="chartHeaderRow">
        <div>
          <div className="chartTitle">Metric drilldown</div>
          <div className="small">
            Longer bar = better (
            {drillScale === "absolute"
              ? metricKey.startsWith("overall_")
                ? "absolute scale: points/100"
                : "absolute scale: score×100 (0..1)"
              : `relative scale: min–max within this run (ε-floor=${MINMAX_EPS})`}
            ). {currentMetric?.help}
          </div>
        </div>
        <div className="drillControls">
          <div className="drillRow">
            <div className="drillLabel">Group</div>
            <select value={metricGroup} onChange={(e) => setMetricGroup(e.target.value)}>
              <option value="overall">Overall</option>
              <option value="clinical">Clinical</option>
              <option value="transcription">Transcription</option>
              <option value="keywords">Keywords</option>
              <option value="latency">Latency</option>
              <option value="reliability">Reliability</option>
              <option value="other">Other</option>
              <option value="all">All</option>
            </select>
          </div>

          <div className="drillRow">
            <div className="drillLabel">Metric</div>
            <select value={metricKey} onChange={(e) => setMetricKey(e.target.value)}>
              {metricOptions.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>

          <div className="drillRow">
            <div className="drillLabel">Scale</div>
            <select value={drillScale} onChange={(e) => setDrillScale(e.target.value)}>
              <option value="absolute">Absolute</option>
              <option value="relative">Relative (min–max)</option>
            </select>
          </div>
        </div>
      </div>

      <div className="chartBox">{renderBarList(currentChart, currentMetric)}</div>
    </div>
  );
}


export default function App() {
  // Paths (in modal)
  const [audioDir, setAudioDir] = useState("audio");
  const [refDir, setRefDir] = useState("reference");
  const [outDir, setOutDir] = useState("results");
  const [ext, setExt] = useState(".mp3");
  const [keywordDir, setKeywordDir] = useState("");

  // Run options (shown immediately)
  const [realtime, setRealtime] = useState(true);
  const [rtChunkMs, setRtChunkMs] = useState(100);
  const [rtSessionSec, setRtSessionSec] = useState(240);
  const [rtSampleRate, setRtSampleRate] = useState(16000);
  const [force, setForce] = useState(false);
  const [noNormalize, setNoNormalize] = useState(false);

  // UI
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [addAudioOpen, setAddAudioOpen] = useState(false);
  const [deleteAudioOpen, setDeleteAudioOpen] = useState(false);
  const [health, setHealth] = useState({ ok: false, msg: "API..." });

  // Mode (used for dataset management UX; evaluation metrics will use this later)
  const [healthcareMode, setHealthcareMode] = useState(false);

  const [jobId, setJobId] = useState("");
  const [jobDetail, setJobDetail] = useState(null);
  const [logs, setLogs] = useState("");
  const [autoScroll, setAutoScroll] = useState(true);
  const [report, setReport] = useState(null);
  const logRef = useRef(null);

  // Normalize summary for UI.
  // - New report schema (v2+) writes service_summary as structured stats and also includes service_summary_flat.
  // - Older reports may have service_summary already flat (mean_wer, etc.).
  const summaryFlat = useMemo(() => {
    const rep = report;
    if (!rep) return null;

    // Preferred: explicit flat summary
    if (rep.service_summary_flat && typeof rep.service_summary_flat === "object") {
      return rep.service_summary_flat;
    }

    const s = rep.service_summary;
    if (!s || typeof s !== "object") return null;

    // Legacy flat summary shape
    const first = Object.values(s)[0];
    if (first && (first.mean_wer !== undefined || first.mean_keyword_accuracy !== undefined)) {
      return s;
    }

    // v2 structured summary: { service: { metrics: { wer: {mean,n,...}, ... } } }
    const out = {};
    for (const [svc, obj] of Object.entries(s)) {
      const m = obj?.metrics || {};
      const rel = obj?.reliability || {};
      const nLatency =
        Math.max(
          Number(m?.ttft_p50_ms?.n ?? 0),
          Number(m?.ttfinal_p50_ms?.n ?? 0),
          Number(m?.rtf_mean?.n ?? 0)
        ) || 0;

      out[svc] = {
        // reliability (rates)
        n_attempts: rel?.n_attempts ?? null,
        transcribe_ok_rate: rel?.ok_rate ?? null,
        transcribe_nonempty_rate: rel?.nonempty_rate ?? null,
        transcribe_error_rate: rel?.error_rate ?? null,
        transcribe_timeout_rate: rel?.timeout_rate ?? null,
        transcribe_empty_rate: rel?.empty_rate ?? null,
        transcribe_trunc_suspected_rate: rel?.trunc_suspected_rate ?? null,

        mean_wer: m?.wer?.mean ?? null,
        n_wer: m?.wer?.n ?? null,
        n: m?.wer?.n ?? null,

        mean_keyword_accuracy: m?.keyword_accuracy?.mean ?? null,
        n_kw: m?.keyword_accuracy?.n ?? null,

        mean_kw_precision: m?.kw_precision?.mean ?? null,
        mean_kw_recall: m?.kw_recall?.mean ?? null,
        mean_kw_f1: m?.kw_f1?.mean ?? null,
        n_kw_prf: m?.kw_f1?.n ?? null,

        mean_num_precision: m?.num_precision?.mean ?? null,
        mean_num_recall: m?.num_recall?.mean ?? null,
        mean_num_f1: m?.num_f1?.mean ?? null,
        n_num_prf: m?.num_f1?.n ?? null,

        mean_ttft_p50_ms: m?.ttft_p50_ms?.mean ?? null,
        mean_ttfinal_p50_ms: m?.ttfinal_p50_ms?.mean ?? null,
        mean_rtf: m?.rtf_mean?.mean ?? null,
        n_latency: nLatency || null,
      };
    }
    return out;
  }, [report]);
  // Dataset (audio list)
  const [audios, setAudios] = useState([]);
  const [audiosLoading, setAudiosLoading] = useState(false);
  const [audiosErr, setAudiosErr] = useState("");
  const [selectedAudio, setSelectedAudio] = useState(null);

  // Delete-audio
  const [delReference, setDelReference] = useState(true);
  const [delKeywords, setDelKeywords] = useState(true);
  const [delFacts, setDelFacts] = useState(true);
  const [deleting, setDeleting] = useState(false);
  const [deleteErr, setDeleteErr] = useState("");

  // Add-audio form
  const [uploadFile, setUploadFile] = useState(null);
  const [uploadFilename, setUploadFilename] = useState("");
  const [uploadTranscript, setUploadTranscript] = useState("");
  const [uploadKeywords, setUploadKeywords] = useState("");
  const [uploadFacts, setUploadFacts] = useState("");
  const [generatingFacts, setGeneratingFacts] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadErr, setUploadErr] = useState("");

  // Preview content modal (for ref, kw, facts pills)
  const [previewOpen, setPreviewOpen] = useState(false);
  const [previewTitle, setPreviewTitle] = useState("");
  const [previewContent, setPreviewContent] = useState("");
  const [previewLoading, setPreviewLoading] = useState(false);

  const isRunning = jobDetail?.status === "running";

  const payload = useMemo(
    () => ({
      audio_dir: audioDir,
      ref_dir: refDir,
      out_dir: outDir,
      ext,
      keyword_dir: keywordDir?.trim() ? keywordDir.trim() : null,
      realtime: !!realtime,
      rt_chunk_ms: Number(rtChunkMs) || 0,
      rt_session_sec: Number(rtSessionSec) || 0,
      rt_sample_rate: Number(rtSampleRate) || 0,
      force: !!force,
      no_normalize: !!noNormalize,
    }),
    [audioDir, refDir, outDir, ext, keywordDir, realtime, rtChunkMs, rtSessionSec, rtSampleRate, force, noNormalize]
  );

  const cmdPreview = useMemo(() => buildCmd(payload), [payload]);

  async function apiJson(path, init) {
    const r = await fetch(`${API_BASE}${path}`, init);
    if (!r.ok) {
      const t = await r.text().catch(() => "");
      throw new Error(`${r.status} ${r.statusText}${t ? `: ${t}` : ""}`);
    }
    return await r.json();
  }

  async function apiText(path, init) {
    const r = await fetch(`${API_BASE}${path}`, init);
    if (!r.ok) {
      const t = await r.text().catch(() => "");
      throw new Error(`${r.status} ${r.statusText}${t ? `: ${t}` : ""}`);
    }
    return await r.text();
  }

  async function checkHealth() {
    try {
      const j = await apiJson("/api/health");
      setHealth({ ok: !!j.ok, msg: j.ok ? `API OK (python ${j.python || "?"})` : "API not ready" });
    } catch {
      setHealth({ ok: false, msg: "API down" });
    }
  }

  async function loadAudios({ keepSelection = true } = {}) {
    setAudiosLoading(true);
    setAudiosErr("");
    try {
      const qs = new URLSearchParams();
      qs.set("audio_dir", audioDir);
      qs.set("ref_dir", refDir);
      if (keywordDir?.trim()) qs.set("keyword_dir", keywordDir.trim());
      if (ext?.trim()) qs.set("ext", ext.trim());

      const data = await apiJson(`/api/audios?${qs.toString()}`);
      const items = data.items || [];
      setAudios(items);

      if (!keepSelection) {
        setSelectedAudio(null);
      } else if (selectedAudio?.rel_path) {
        const found = items.find((x) => x.rel_path === selectedAudio.rel_path);
        setSelectedAudio(found || null);
      }

      return items;
    } catch (e) {
      setAudiosErr(String(e.message || e));
      setAudios([]);
      if (!keepSelection) setSelectedAudio(null);
      return [];
    } finally {
      setAudiosLoading(false);
    }
  }

  useEffect(() => {
    checkHealth();
    const t = setInterval(checkHealth, 5000);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    // Reload dataset list when paths/filters change.
    loadAudios({ keepSelection: false });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [audioDir, refDir, keywordDir, ext]);

  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;

    const poll = async () => {
      try {
        const d = await apiJson(`/api/jobs/${jobId}`);
        if (cancelled) return;
        setJobDetail(d);

        const l = await apiText(`/api/jobs/${jobId}/log`);
        if (cancelled) return;
        setLogs(l || "");

        if (d?.status === "done") {
          const od = d.params?.out_dir || outDir;
          try {
            const rep = await apiJson(`/api/read_report?out_dir=${encodeURIComponent(od)}`);
            if (!cancelled) setReport(rep);
          } catch {
            // ignore
          }
        }
      } catch {
        // ignore transient
      }
    };

    poll();
    const t = setInterval(poll, 1200);
    return () => {
      cancelled = true;
      clearInterval(t);
    };
  }, [jobId, outDir]);

  useEffect(() => {
    if (!autoScroll) return;
    if (!logRef.current) return;
    logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [logs, autoScroll]);

  async function runNow() {
    try {
      setReport(null);
      setLogs("");
      setJobDetail(null);
      const d = await apiJson("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      setJobId(d.jobId || "");
    } catch (e) {
      alert(String(e.message || e));
    }
  }

  async function stopNow() {
    if (!jobId) return;
    try {
      await apiJson(`/api/jobs/${jobId}/stop`, { method: "POST" });
    } catch (e) {
      alert(String(e.message || e));
    }
  }

  function resetUI() {
    setJobId("");
    setJobDetail(null);
    setLogs("");
    setReport(null);
  }


  // Fetch and show file content in preview modal
  async function fetchPreviewContent(relPath, title) {
    if (!relPath) return;
    setPreviewTitle(title);
    setPreviewContent("");
    setPreviewLoading(true);
    setPreviewOpen(true);
    try {
      const resp = await fetch(`${API_BASE}/api/download?path=${encodeURIComponent(relPath)}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const text = await resp.text();
      setPreviewContent(text);
    } catch (err) {
      setPreviewContent(`Error loading file: ${String(err.message || err)}`);
    } finally {
      setPreviewLoading(false);
    }
  }

  async function generateFactsFromTranscript() {
    setUploadErr("");
    const transcript = (uploadTranscript || "").trim();
    if (!transcript) {
      setUploadErr("Please enter transcript before generating facts.");
      return;
    }
    setGeneratingFacts(true);
    try {
      const resp = await fetch(`${API_BASE}/api/facts/template`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transcript, domain: "healthcare_eldercare" }),
      });
      if (!resp.ok) {
        const t = await resp.text();
        throw new Error(t || `HTTP ${resp.status}`);
      }
      const data = await resp.json();
      const template = data?.template ?? data;
      setUploadFacts(JSON.stringify(template, null, 2));
    } catch (err) {
      setUploadErr(`Failed to generate facts template: ${String(err?.message || err)}`);
    } finally {
      setGeneratingFacts(false);
    }
  }

  async function submitUpload() {
    setUploadErr("");
    if (!uploadFile) {
      setUploadErr("Please select an audio file to upload.");
      return;
    }
    if (!uploadTranscript.trim()) {
      setUploadErr("Reference transcript is required.");
      return;
    }
    if (!uploadKeywords.trim()) {
      setUploadErr("Keywords are required.");
      return;
    }

    const factsRaw = (uploadFacts || "").trim();
    if (healthcareMode && !factsRaw) {
      setUploadErr("Healthcare mode: Facts JSON is required (reference/<stem>.facts.json).");
      return;
    }
    if (factsRaw) {
      try {
        const obj = JSON.parse(factsRaw);
        if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
          setUploadErr("Facts must be a JSON object (top-level dict), not a list/string.");
          return;
        }
      } catch (e) {
        setUploadErr(`Invalid Facts JSON: ${String(e.message || e)}`);
        return;
      }
    }

    try {
      setUploading(true);

      const fd = new FormData();
      fd.append("file", uploadFile);
      fd.append("audio_dir", audioDir);
      fd.append("ref_dir", refDir);
      if (keywordDir?.trim()) fd.append("keyword_dir", keywordDir.trim());
      fd.append("transcript", uploadTranscript);
      fd.append("keywords", uploadKeywords);
      if ((uploadFacts || "").trim()) fd.append("facts", (uploadFacts || "").trim());
      if (uploadFilename.trim()) fd.append("filename", uploadFilename.trim());

      const r = await fetch(`${API_BASE}/api/audios/upload`, { method: "POST", body: fd });
      if (!r.ok) {
        const t = await r.text().catch(() => "");
        throw new Error(`${r.status} ${r.statusText}${t ? `: ${t}` : ""}`);
      }
      const resp = await r.json();
      const savedFile = resp?.audio?.file;

      // Refresh list and auto-select the newly uploaded file.
      const items = await loadAudios({ keepSelection: false });
      if (savedFile) {
        const found = items.find((x) => x.file === savedFile);
        setSelectedAudio(found || null);
      }

      setAddAudioOpen(false);
      setUploadFile(null);
      setUploadFilename("");
      setUploadTranscript("");
      setUploadKeywords("");
      setUploadFacts("");
    } catch (e) {
      setUploadErr(String(e.message || e));
    } finally {
      setUploading(false);
    }
  }

  async function submitDelete() {
    setDeleteErr("");
    if (!selectedAudio?.rel_path) return;

    const msg =
      `Xoá audio: ${selectedAudio.file}\n` +
      (delReference ? `- Xoá transcript: ${refDir}/${selectedAudio.stem}.txt\n` : "") +
      (delKeywords
        ? `- Xoá keywords: ${(keywordDir?.trim() ? keywordDir.trim() : refDir)}/${selectedAudio.stem}.keyword(s).json\n`
        : "") +
      (delFacts ? `- Xoá facts: ${refDir}/${selectedAudio.stem}.facts.json\n` : "") +
      "\nThao tác này không thể hoàn tác. Bạn chắc chắn chứ?";

    if (!window.confirm(msg)) return;

    try {
      setDeleting(true);
      const qs = new URLSearchParams();
      qs.set("rel_path", selectedAudio.rel_path);
      qs.set("audio_dir", audioDir);
      qs.set("ref_dir", refDir);
      if (keywordDir?.trim()) qs.set("keyword_dir", keywordDir.trim());
      qs.set("delete_reference", delReference ? "true" : "false");
      qs.set("delete_keywords", delKeywords ? "true" : "false");
      qs.set("delete_facts", delFacts ? "true" : "false");

      const r = await fetch(`${API_BASE}/api/audios?${qs.toString()}`, { method: "DELETE" });
      if (!r.ok) {
        const t = await r.text().catch(() => "");
        throw new Error(`${r.status} ${r.statusText}${t ? `: ${t}` : ""}`);
      }
      await r.json().catch(() => ({}));

      await loadAudios({ keepSelection: false });
      setSelectedAudio(null);
      setDeleteAudioOpen(false);
    } catch (e) {
      setDeleteErr(String(e.message || e));
    } finally {
      setDeleting(false);
    }
  }

  return (
    <>
      <div className="container">
        <div className="header">
          <h1>STT Evaluation UI</h1>
          <div className="badges">
            <span className={`badge ${isRunning ? "warn" : "idle"}`}>Status: {jobDetail?.status || "idle"}</span>
            <span className={`badge ${health.ok ? "ok" : "err"}`}>{health.msg}</span>
          </div>
        </div>

        <div className="grid">
          <div className="card controlsCard">
            <div className="cardHeader">
              <h2 style={{ margin: 0 }}>Controls</h2>
              <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
                <label className="small" style={{ display: "flex", gap: 8, alignItems: "center" }} title="Healthcare mode: require facts.json when adding new audio">
                  <input type="checkbox" checked={healthcareMode} onChange={(e) => setHealthcareMode(e.target.checked)} />
                  Healthcare mode
                </label>
                <button className="secondary" onClick={() => setAddAudioOpen(true)} title="Add audio">＋ Add audio</button>
                <button className="secondary" onClick={() => setSettingsOpen(true)}>Paths</button>
              </div>
            </div>

            <div className="menuSection">
              <div className="menuTitle">Dataset</div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 }}>
                <div className="small">
                  {audiosLoading ? "Loading..." : `${audios.length} files`}
                </div>
                <button className="secondary" onClick={() => loadAudios({ keepSelection: true })} disabled={audiosLoading}>
                  Refresh
                </button>
              </div>

              {audiosErr && <div className="small" style={{ color: "#b91c1c" }}>{audiosErr}</div>}

              <div className="audioListBox" style={{ marginTop: 10 }}>
                {audios.length === 0 && !audiosLoading ? (
                  <div className="small">No audio files found in <code className="inline">{audioDir}</code>.</div>
                ) : (
                  <ul className="audioList">
                    {audios.map((a) => (
                      <li
                        key={a.rel_path}
                        className={`audioItem ${selectedAudio?.rel_path === a.rel_path ? "selected" : ""}`}
                        onClick={() => setSelectedAudio(a)}
                        title="Click to select"
                      >
                        <div className="audioItemTop">
                          <span className="mono" style={{ wordBreak: "break-word" }}>{a.file}</span>
                          <span className="audioPills" onClick={(e) => e.stopPropagation()}>
                            <button
                              type="button"
                              className={`pill ${a.has_reference ? "ok" : "err"}`}
                              onClick={() => a.reference_rel_path && fetchPreviewContent(a.reference_rel_path, `Reference: ${a.file}`)}
                              disabled={!a.has_reference}
                              title={a.has_reference ? "Click to view transcript" : "No reference file"}
                            >
                              ref
                            </button>
                            <button
                              type="button"
                              className={`pill ${a.has_keywords ? "ok" : "err"}`}
                              onClick={() => a.keywords_rel_path && fetchPreviewContent(a.keywords_rel_path, `Keywords: ${a.file}`)}
                              disabled={!a.has_keywords}
                              title={a.has_keywords ? "Click to view keywords" : "No keywords file"}
                            >
                              kw
                            </button>
                            <button
                              type="button"
                              className={`pill ${a.has_facts ? "ok" : "err"}`}
                              onClick={() => a.facts_rel_path && fetchPreviewContent(a.facts_rel_path, `Facts: ${a.file}`)}
                              disabled={!a.has_facts}
                              title={a.has_facts ? "Click to view facts" : "No facts file"}
                            >
                              facts
                            </button>
                          </span>
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              {selectedAudio && (
                <div style={{ marginTop: 10 }}>
                  <div className="small">Selected: <code className="inline">{selectedAudio.file}</code></div>
                  <audio controls style={{ width: "100%", marginTop: 6 }} src={`${API_BASE}/api/download?path=${encodeURIComponent(selectedAudio.rel_path)}`} />
                  <div className="small" style={{ marginTop: 6 }}>
                    <a href={`${API_BASE}/api/download?path=${encodeURIComponent(selectedAudio.rel_path)}`} target="_blank" rel="noreferrer">Download audio</a>
                    {selectedAudio.reference_rel_path ? (
                      <>
                        {" · "}
                        <a href={`${API_BASE}/api/download?path=${encodeURIComponent(selectedAudio.reference_rel_path)}`} target="_blank" rel="noreferrer">Transcript</a>
                      </>
                    ) : null}
                    {selectedAudio.keywords_rel_path ? (
                      <>
                        {" · "}
                        <a href={`${API_BASE}/api/download?path=${encodeURIComponent(selectedAudio.keywords_rel_path)}`} target="_blank" rel="noreferrer">Keywords</a>
                      </>
                    ) : null}

                    {selectedAudio.facts_rel_path ? (
                      <>
                        {" · "}
                        <a href={`${API_BASE}/api/download?path=${encodeURIComponent(selectedAudio.facts_rel_path)}`} target="_blank" rel="noreferrer">Facts</a>
                      </>
                    ) : null}
                  </div>

                  <div style={{ display: "flex", gap: 10, marginTop: 10, flexWrap: "wrap" }}>
                    <button
                      className="danger"
                      onClick={() => {
                        setDeleteErr("");
                        setDelReference(true);
                        setDelKeywords(true);
                        setDelFacts(true);
                        setDeleteAudioOpen(true);
                      }}
                      disabled={deleting || isRunning}
                      title={isRunning ? "Stop evaluation before deleting files" : "Delete audio"}
                    >
                      🗑️ Delete
                    </button>
                    {isRunning && <div className="small">(Disable while evaluation is running)</div>}
                  </div>
                </div>
              )}
            </div>

            <div className="menuSection">
              <div className="menuTitle">Run options</div>

              <div className="menuGrid">
                <div className="menuRow">
                  <label className="menuLabel" htmlFor="opt_realtime">
                    <Tip label="Enable streaming-mode evaluation to measure latency metrics (TTFT/TTFINAL/RTF). Equivalent to CLI flag --realtime.">
                      <span className="tipTrigger">Streaming mode (realtime)</span>
                    </Tip>
                  </label>
                  <input id="opt_realtime" type="checkbox" checked={realtime} onChange={(e) => setRealtime(e.target.checked)} />
                </div>

                <div className="menuRow">
                  <label className="menuLabel" htmlFor="opt_chunk">
                    <Tip label="Streaming chunk size in milliseconds (used only when realtime=true).">
                      <span className="tipTrigger">Chunk size (ms)</span>
                    </Tip>
                  </label>
                  <input id="opt_chunk" type="number" value={rtChunkMs} onChange={(e) => setRtChunkMs(e.target.value)} />
                </div>

                <div className="menuRow">
                  <label className="menuLabel" htmlFor="opt_sess">
                    <Tip label="Max streaming session length in seconds (used only when realtime=true).">
                      <span className="tipTrigger">Session limit (sec)</span>
                    </Tip>
                  </label>
                  <input id="opt_sess" type="number" value={rtSessionSec} onChange={(e) => setRtSessionSec(e.target.value)} />
                </div>

                {/* Sample rate hidden - using default 16000 */}

                <div className="menuRow">
                  <label className="menuLabel" htmlFor="opt_force">
                    <Tip label="Force rerun and ignore existing cached outputs (equivalent to --force).">
                      <span className="tipTrigger">Force rerun</span>
                    </Tip>
                  </label>
                  <input id="opt_force" type="checkbox" checked={force} onChange={(e) => setForce(e.target.checked)} />
                </div>

                <div className="menuRow">
                  <label className="menuLabel" htmlFor="opt_nonorm">
                    <Tip label="Disable text normalization when computing WER (equivalent to --no_normalize).">
                      <span className="tipTrigger">Disable normalization</span>
                    </Tip>
                  </label>
                  <input id="opt_nonorm" type="checkbox" checked={noNormalize} onChange={(e) => setNoNormalize(e.target.checked)} />
                </div>
              </div>
            </div>

            <div className="actions" style={{ marginTop: 12 }}>
              <button className="primary" onClick={runNow} disabled={isRunning}>
                Run evaluation
              </button>
              <button className="secondary" onClick={resetUI}>Reset</button>
              <button className="danger" onClick={stopNow} disabled={!jobId || !isRunning}>
                Stop
              </button>
            </div>

            {/* Equivalent command section hidden */}
          </div>

          <div className="card resultsCard">
            <h2 style={{ marginTop: 0 }}>Logs & Results</h2>

            {jobId ? (
              <div className="kv">
                <div className="kvRow"><div className="k">jobId</div><div className="v">{jobId}</div></div>
                <div className="kvRow"><div className="k">started</div><div className="v">{fmtTs(jobDetail?.started_at)}</div></div>
                <div className="kvRow"><div className="k">finished</div><div className="v">{fmtTs(jobDetail?.finished_at)}</div></div>
                <div className="kvRow"><div className="k">exit_code</div><div className="v">{jobDetail?.exit_code ?? ""}</div></div>
                <div className="kvRow"><div className="k">out_dir</div><div className="v"><code className="inline">{jobDetail?.params?.out_dir || outDir}</code></div></div>
              </div>
            ) : (
              <div className="footerNote">No job yet. Click <strong>Run evaluation</strong> to start.</div>
            )}

            <div className="logHeader">
              <div className="hint">Logs (tail 2000 lines)</div>
              <label className="hint" style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <input type="checkbox" checked={autoScroll} onChange={(e) => setAutoScroll(e.target.checked)} />
                Auto-scroll
              </label>
            </div>

            <div className="logBox" ref={logRef}>
              <pre className="logPre">{logs || "(no logs yet)"}</pre>
            </div>

            {summaryFlat && (
              <>
                <h2 style={{ marginTop: 16 }}>Summary</h2>
                <div className="tableWrap summaryTableWrap">
                  <table className="table summaryTable">
                    <thead>
                      <tr>
                        <th><Tip label="STT engine/service name."><span className="tipTrigger">Service</span></Tip></th>
                        <th><Tip label="Number of audio samples attempted in this run. (WER n may be smaller if some samples failed or are missing reference.)"><span className="tipTrigger">n (attempts)</span></Tip></th>
                        <th><Tip label="Fraction of audios that produced a non-empty transcript."><span className="tipTrigger">NonEmpty%</span></Tip></th>
                        <th><Tip label="Fraction of audios that failed due to transcription errors."><span className="tipTrigger">Error%</span></Tip></th>
                        <th><Tip label="Fraction of audios that failed due to timeouts (subset of errors)."><span className="tipTrigger">Timeout%</span></Tip></th>
                        <th><Tip label="Fraction of audios where transcription succeeded but transcript was empty."><span className="tipTrigger">Empty%</span></Tip></th>
                        <th><Tip label="Fraction of audios flagged as suspected truncation (heuristic)."><span className="tipTrigger">Trunc%</span></Tip></th>
                        <th><Tip label="Mean WER (Word Error Rate). Lower is better."><span className="tipTrigger">Mean WER</span></Tip></th>
                        <th><Tip label="WER p90 across audios. Lower is better."><span className="tipTrigger">WER p90</span></Tip></th>
                        <th><Tip label="WER p95 across audios. Lower is better."><span className="tipTrigger">WER p95</span></Tip></th>
                        <th><Tip label="Mean CER (Character Error Rate). Lower is better."><span className="tipTrigger">Mean CER</span></Tip></th>
                        <th><Tip label="CER p90 across audios. Lower is better."><span className="tipTrigger">CER p90</span></Tip></th>

                        <th><Tip label="Mean keyword precision relative to the reference transcript. Higher is better."><span className="tipTrigger">Mean KW P</span></Tip></th>
                        <th><Tip label="Mean keyword recall relative to the reference transcript. Higher is better."><span className="tipTrigger">Mean KW R</span></Tip></th>
                        <th><Tip label="Mean keyword F1 relative to the reference transcript. Higher is better."><span className="tipTrigger">Mean KW F1</span></Tip></th>
                        <th><Tip label="Mean numeric precision (numbers + units) relative to the reference transcript. Higher is better."><span className="tipTrigger">Mean Num P</span></Tip></th>
                        <th><Tip label="Mean numeric recall (numbers + units) relative to the reference transcript. Higher is better."><span className="tipTrigger">Mean Num R</span></Tip></th>
                        <th><Tip label="Mean numeric F1 (numbers + units) relative to the reference transcript. Higher is better."><span className="tipTrigger">Mean Num F1</span></Tip></th>

                        <th><Tip label="Mean clinical fact precision (facts.json). Higher is better."><span className="tipTrigger">Mean Fact P</span></Tip></th>
                        <th><Tip label="Mean clinical fact recall (facts.json). Higher is better."><span className="tipTrigger">Mean Fact R</span></Tip></th>
                        <th><Tip label="Mean clinical fact F1 (facts.json). Higher is better."><span className="tipTrigger">Mean Fact F1</span></Tip></th>
                        <th><Tip label="Mean negation flip rate for boolean facts when the concept is mentioned. Lower is better."><span className="tipTrigger">Mean Neg Flip</span></Tip></th>

                        <th><Tip label="Mean TTFT p50 (ms). Lower is better."><span className="tipTrigger">Mean TTFT p50 (ms)</span></Tip></th>
                        <th><Tip label="Mean TTFT p90 (ms). Lower is better."><span className="tipTrigger">Mean TTFT p90 (ms)</span></Tip></th>
                        <th><Tip label="Mean TTFINAL p50 (ms). Lower is better."><span className="tipTrigger">Mean TTFINAL p50 (ms)</span></Tip></th>
                        <th><Tip label="Mean TTFINAL p90 (ms). Lower is better."><span className="tipTrigger">Mean TTFINAL p90 (ms)</span></Tip></th>

                        <th><Tip label="Mean RTF. < 1 is faster than realtime. Lower is better."><span className="tipTrigger">Mean RTF</span></Tip></th>
                        <th><Tip label="Mean RTF p90 across streaming sessions. Lower is better."><span className="tipTrigger">Mean RTF p90</span></Tip></th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(summaryFlat || {}).map(([svc, s]) => (
                        <tr key={svc}>
                          <td className="mono">{svc}</td>
                          <td>{s.n_attempts ?? s.n_wer ?? s.n ?? "—"}</td>
                          <td>{formatPctMaybe(s.transcribe_nonempty_rate, 1)}</td>
                          <td>{formatPctMaybe(s.transcribe_error_rate, 1)}</td>
                          <td>{formatPctMaybe(s.transcribe_timeout_rate, 1)}</td>
                          <td>{formatPctMaybe(s.transcribe_empty_rate, 1)}</td>
                          <td>{formatPctMaybe(s.transcribe_trunc_suspected_rate, 1)}</td>
                          <td>{formatPctMaybe(s.mean_wer, 1)}</td>
                          <td>{formatPctMaybe(s.wer_p90, 1)}</td>
                          <td>{formatPctMaybe(s.wer_p95, 1)}</td>
                          <td>{formatPctMaybe(s.mean_cer, 1)}</td>
                          <td>{formatPctMaybe(s.cer_p90, 1)}</td>

                          <td>{formatPctMaybe(s.mean_kw_precision, 1)}</td>
                          <td>{formatPctMaybe(s.mean_kw_recall, 1)}</td>
                          <td>{formatPctMaybe(s.mean_kw_f1, 1)}</td>
                          <td>{formatPctMaybe(s.mean_num_precision, 1)}</td>
                          <td>{formatPctMaybe(s.mean_num_recall, 1)}</td>
                          <td>{formatPctMaybe(s.mean_num_f1, 1)}</td>

                          <td>{formatPctMaybe(s.mean_fact_precision, 1)}</td>
                          <td>{formatPctMaybe(s.mean_fact_recall, 1)}</td>
                          <td>{formatPctMaybe(s.mean_fact_f1, 1)}</td>
                          <td>{formatPctMaybe(s.mean_neg_flip_rate, 2)}</td>

                          <td>{s.mean_ttft_p50_ms == null ? "—" : formatMaybe(s.mean_ttft_p50_ms, 0)}</td>
                          <td>{s.mean_ttft_p90_ms == null ? "—" : formatMaybe(s.mean_ttft_p90_ms, 0)}</td>
                          <td>{s.mean_ttfinal_p50_ms == null ? "—" : formatMaybe(s.mean_ttfinal_p50_ms, 0)}</td>
                          <td>{s.mean_ttfinal_p90_ms == null ? "—" : formatMaybe(s.mean_ttfinal_p90_ms, 0)}</td>

                          <td>{formatRatioMaybe(s.mean_rtf, 3)}</td>
                          <td>{formatRatioMaybe(s.mean_rtf_p90, 3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <h2 style={{ marginTop: 16 }}>Visualization</h2>
                <SummaryCharts summary={summaryFlat} />
              </>
            )}
          </div>
        </div>
      </div>

      {settingsOpen && (
        <div className="modalOverlay" onMouseDown={() => setSettingsOpen(false)}>
          <div className="modalPanel" onMouseDown={(e) => e.stopPropagation()}>
            <div className="card">
              <div className="cardHeader">
                <h2 style={{ margin: 0 }}>Paths</h2>
                <button className="secondary" onClick={() => setSettingsOpen(false)}>Close</button>
              </div>

              <div className="form">
                <div className="row">
                  <label>audio_dir</label>
                  <input type="text" value={audioDir} onChange={(e) => setAudioDir(e.target.value)} />
                  <div className="hint">Folder containing audio files (relative to the project root).</div>
                </div>

                <div className="row">
                  <label>ref_dir</label>
                  <input type="text" value={refDir} onChange={(e) => setRefDir(e.target.value)} />
                  <div className="hint">Folder containing ground-truth .txt files.</div>
                </div>

                <div className="row">
                  <label>out_dir</label>
                  <input type="text" value={outDir} onChange={(e) => setOutDir(e.target.value)} />
                  <div className="hint">Output folder (report.json, scores.csv, transcripts, ...).</div>
                </div>

                <div className="row">
                  <label>ext</label>
                  <input type="text" value={ext} onChange={(e) => setExt(e.target.value)} />
                  <div className="hint">Examples: <code className="inline">.mp3</code>, <code className="inline">.wav</code></div>
                </div>

                <div className="row">
                  <label>keyword_dir</label>
                  <input type="text" value={keywordDir} onChange={(e) => setKeywordDir(e.target.value)} placeholder="(optional)" />
                  <div className="hint">(Optional) folder containing &lt;stem&gt;.keyword(s).json</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {addAudioOpen && (
        <div className="modalOverlay" onMouseDown={() => setAddAudioOpen(false)}>
          <div className="modalPanel" onMouseDown={(e) => e.stopPropagation()}>
            <div className="card">
              <div className="cardHeader">
                <h2 style={{ margin: 0 }}>Add audio</h2>
                <button className="secondary" onClick={() => setAddAudioOpen(false)}>Close</button>
              </div>

              <div className="form">
                <div className="row">
                  <label>Save to</label>
                  <div>
                    <div className="small">audio_dir: <code className="inline">{audioDir}</code></div>
                    <div className="small">ref_dir: <code className="inline">{refDir}</code></div>
                    <div className="small">facts: <code className="inline">{refDir}/&lt;stem&gt;.facts.json</code></div>
                    <div className="small">keyword_dir: <code className="inline">{keywordDir?.trim() ? keywordDir.trim() : "(ref_dir)"}</code></div>
                  </div>
                </div>

                <div className="row">
                  <label>Audio file *</label>
                  <input
                    type="file"
                    accept="audio/*"
                    onChange={(e) => {
                      const f = e.target.files?.[0] || null;
                      setUploadFile(f);
                      setUploadErr("");
                      if (f && !uploadFilename.trim()) setUploadFilename("");
                    }}
                  />
                  <div className="hint">Upload from device (.mp3, .wav, ...). The filename will be used by default.</div>
                </div>

                <div className="row">
                  <label>Filename (optional)</label>
                  <input
                    type="text"
                    value={uploadFilename}
                    onChange={(e) => setUploadFilename(e.target.value)}
                    placeholder={uploadFile?.name || "(use uploaded filename)"}
                  />
                  <div className="hint">If left empty, the uploaded file name will be used. If conflict, backend will append <code className="inline">_1</code>, <code className="inline">_2</code>, ...</div>
                </div>

                <div className="row" style={{ alignItems: "start" }}>
                  <label>Transcript *</label>
                  <textarea
                    className="textarea"
                    rows={6}
                    value={uploadTranscript}
                    onChange={(e) => setUploadTranscript(e.target.value)}
                    placeholder="Paste the ground-truth transcript here"
                  />
                  <div className="hint">This will be saved as <code className="inline">&lt;stem&gt;.txt</code> in <code className="inline">{refDir}</code>.</div>
                </div>

                <div className="row" style={{ alignItems: "start" }}>
                  <label>Keywords *</label>
                  <textarea
                    className="textarea"
                    rows={5}
                    value={uploadKeywords}
                    onChange={(e) => setUploadKeywords(e.target.value)}
                    placeholder={`Enter keywords (one per line)\nOr comma-separated\nOr JSON: ["term1", "term2"]`}
                  />
                  <div className="hint">Saved as <code className="inline">&lt;stem&gt;.keywords.json</code>.</div>
                </div>

                <div className="row" style={{ alignItems: "start" }}>
                  <label>Facts {healthcareMode ? "*" : "(optional)"}</label>
                  <div style={{ display: "grid", gap: 8 }}>
                    <FactsFormWizard
                      value={uploadFacts}
                      onChange={setUploadFacts}
                      disabled={uploading}
                    />
                    <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
                      <input
                        type="file"
                        accept="application/json,.json"
                        onChange={async (e) => {
                          const f = e.target.files?.[0] || null;
                          if (!f) return;
                          try {
                            const t = await f.text();
                            setUploadFacts(t);
                            setUploadErr("");
                          } catch (err) {
                            setUploadErr(`Failed to read facts.json file: ${String(err.message || err)}`);
                          }
                        }}
                      />
                      <button
                        className="secondary"
                        type="button"
                        onClick={generateFactsFromTranscript}
                        disabled={generatingFacts || uploading || !uploadTranscript.trim()}
                        title={!uploadTranscript.trim() ? "Enter transcript first" : "Auto-fill facts from transcript (AI)"}
                      >
                        {generatingFacts ? "Generating..." : "🤖 Auto-fill from transcript"}
                      </button>
                    </div>
                    <div className="hint">
                      Saved as <code className="inline">&lt;stem&gt;.facts.json</code> in <code className="inline">{refDir}</code>.
                      {healthcareMode ? " Required in Healthcare mode." : " Optional for now."}
                    </div>
                  </div>
                </div>

                {uploadErr && (
                  <div className="small" style={{ color: "#b91c1c" }}>{uploadErr}</div>
                )}

                <div className="actions">
                  <button className="primary" onClick={submitUpload} disabled={uploading}>
                    {uploading ? "Uploading..." : "Upload"}
                  </button>
                  <button
                    className="secondary"
                    onClick={() => {
                      setUploadFile(null);
                      setUploadFilename("");
                      setUploadTranscript("");
                      setUploadKeywords("");
                      setUploadFacts("");
                      setUploadErr("");
                    }}
                    disabled={uploading}
                  >
                    Clear
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {deleteAudioOpen && selectedAudio && (
        <div className="modalOverlay" onMouseDown={() => setDeleteAudioOpen(false)}>
          <div className="modalPanel" onMouseDown={(e) => e.stopPropagation()}>
            <div className="card">
              <div className="cardHeader">
                <h2 style={{ margin: 0 }}>Delete audio</h2>
                <button className="secondary" onClick={() => setDeleteAudioOpen(false)} disabled={deleting}>
                  Close
                </button>
              </div>

              <div className="form">
                <div className="row">
                  <label>Audio</label>
                  <div>
                    <div className="mono" style={{ wordBreak: "break-word" }}>{selectedAudio.file}</div>
                    <div className="small">Path: <code className="inline">{selectedAudio.rel_path}</code></div>
                  </div>
                </div>

                <div className="row">
                  <label>Also delete</label>
                  <div style={{ display: "grid", gap: 8 }}>
                    <label className="small" style={{ display: "flex", gap: 10, alignItems: "center" }}>
                      <input type="checkbox" checked={delReference} onChange={(e) => setDelReference(e.target.checked)} />
                      Transcript (<code className="inline">{refDir}/{selectedAudio.stem}.txt</code>)
                    </label>
                    <label className="small" style={{ display: "flex", gap: 10, alignItems: "center" }}>
                      <input type="checkbox" checked={delKeywords} onChange={(e) => setDelKeywords(e.target.checked)} />
                      Keywords (<code className="inline">{(keywordDir?.trim() ? keywordDir.trim() : refDir)}/{selectedAudio.stem}.keyword(s).json</code>)
                    </label>
                    <label className="small" style={{ display: "flex", gap: 10, alignItems: "center" }}>
                      <input type="checkbox" checked={delFacts} onChange={(e) => setDelFacts(e.target.checked)} />
                      Facts (<code className="inline">{refDir}/{selectedAudio.stem}.facts.json</code>)
                    </label>
                    <div className="small">
                      Note: Transcript/keywords might be shared by multiple audios (e.g. <code className="inline">*_noisy</code>). Uncheck if you only want to remove the audio file.
                    </div>
                  </div>
                </div>

                {deleteErr && <div className="small" style={{ color: "#b91c1c" }}>{deleteErr}</div>}

                <div className="actions">
                  <button className="danger" onClick={submitDelete} disabled={deleting}>
                    {deleting ? "Deleting..." : "Delete"}
                  </button>
                  <button className="secondary" onClick={() => setDeleteAudioOpen(false)} disabled={deleting}>
                    Cancel
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Preview content modal (for ref, kw, facts pills) */}
      {previewOpen && (
        <div className="modalOverlay" onMouseDown={() => setPreviewOpen(false)}>
          <div className="modalPanel" onMouseDown={(e) => e.stopPropagation()} style={{ maxWidth: 700, maxHeight: "80vh", display: "flex", flexDirection: "column" }}>
            <h3>{previewTitle}</h3>
            {previewLoading ? (
              <div className="small">Loading...</div>
            ) : (
              <pre style={{ flex: 1, overflow: "auto", background: "#1a1a2e", color: "#e0e0e0", padding: 12, borderRadius: 6, fontSize: 13, lineHeight: 1.5, whiteSpace: "pre-wrap", wordBreak: "break-word" }}>
                {previewContent}
              </pre>
            )}
            <div className="actions" style={{ marginTop: 12 }}>
              <button className="secondary" onClick={() => setPreviewOpen(false)}>Close</button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
