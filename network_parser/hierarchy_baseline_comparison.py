#!/usr/bin/env python3
"""Paired held-out comparison of hierarchical and flat NetworkParser models."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


METRICS = (
    "accuracy",
    "accuracy_end_to_end_all_truth",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "matthews_corrcoef",
    "coverage_call_rate",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _resolve_evaluation_dir(value: str | Path) -> Path:
    path = Path(value)
    if path.is_file():
        if path.name != "evaluation_summary.json":
            raise ValueError(
                f"Expected an evaluation directory or evaluation_summary.json: {path}"
            )
        path = path.parent
    summary = path / "evaluation_summary.json"
    if not summary.is_file():
        raise FileNotFoundError(f"Evaluation summary not found: {summary}")
    return path


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _level_dir(evaluation_dir: Path, level_number: int, label: str) -> Path:
    return evaluation_dir / f"level{level_number}_{label}"


def _load_level_summary(
    evaluation_dir: Path, level_number: int, label: str
) -> Dict[str, Any]:
    path = (
        _level_dir(evaluation_dir, level_number, label)
        / "model_performance_summary.json"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Per-level evaluation summary not found: {path}")
    return _load_json(path)


def _load_level_audit(
    evaluation_dir: Path, level_number: int, label: str
) -> pd.DataFrame:
    path = (
        _level_dir(evaluation_dir, level_number, label)
        / "evaluated_sample_predictions.tsv"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Per-level evaluated predictions not found: {path}")
    frame = pd.read_csv(path, sep="\t", dtype=str)
    required = {"sample_id", "true_label", "predicted_label", "prediction_status"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Evaluation audit {path} is missing columns: {missing}")
    frame = frame.copy()
    frame["sample_id"] = frame["sample_id"].astype(str)
    if frame["sample_id"].duplicated().any():
        duplicates = frame.loc[frame["sample_id"].duplicated(), "sample_id"].tolist()
        raise ValueError(f"Duplicate sample IDs in {path}: {duplicates[:20]}")
    return frame.set_index("sample_id", drop=False)


def _as_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _exact_mcnemar_pvalue(hierarchy_only: int, flat_only: int) -> float:
    """Two-sided exact McNemar test using the discordant-pair binomial."""
    discordant = int(hierarchy_only + flat_only)
    if discordant == 0:
        return 1.0
    smaller = min(int(hierarchy_only), int(flat_only))
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / (2**discordant)
    return float(min(1.0, 2.0 * tail))


def _paired_bootstrap_interval(
    differences: np.ndarray,
    *,
    n_bootstrap: int,
    random_state: int,
) -> Dict[str, Any]:
    values = np.asarray(differences, dtype=float)
    n = int(values.size)
    if n == 0:
        return {
            "low": None,
            "high": None,
            "n_samples": 0,
            "n_bootstrap": int(n_bootstrap),
        }
    rng = np.random.default_rng(int(random_state))
    estimates = np.empty(max(1, int(n_bootstrap)), dtype=float)
    for index in range(estimates.size):
        draw = rng.integers(0, n, size=n)
        estimates[index] = float(values[draw].mean())
    return {
        "low": float(np.quantile(estimates, 0.025)),
        "high": float(np.quantile(estimates, 0.975)),
        "n_samples": n,
        "n_bootstrap": int(estimates.size),
        "method": "paired sample bootstrap (95% percentile interval)",
    }


def _outcome_frame(
    hierarchy: pd.DataFrame,
    flat: pd.DataFrame,
    *,
    comparison_name: str,
) -> pd.DataFrame:
    sample_ids = sorted(set(hierarchy.index).union(flat.index))
    rows: List[Dict[str, Any]] = []
    for sample_id in sample_ids:
        h = hierarchy.loc[sample_id] if sample_id in hierarchy.index else None
        f = flat.loc[sample_id] if sample_id in flat.index else None
        h_truth = str(h["true_label"]) if h is not None else None
        f_truth = str(f["true_label"]) if f is not None else None
        if h_truth is not None and f_truth is not None and h_truth != f_truth:
            raise ValueError(
                f"Truth mismatch for {comparison_name}, sample {sample_id}: "
                f"hierarchy={h_truth!r}, flat={f_truth!r}"
            )
        truth = h_truth if h_truth is not None else f_truth
        h_called = bool(h is not None and str(h["prediction_status"]) == "called")
        f_called = bool(f is not None and str(f["prediction_status"]) == "called")
        h_pred = str(h["predicted_label"]) if h is not None else None
        f_pred = str(f["predicted_label"]) if f is not None else None
        h_correct = bool(h_called and h_pred == truth)
        f_correct = bool(f_called and f_pred == truth)
        rows.append(
            {
                "comparison": comparison_name,
                "sample_id": sample_id,
                "true_label_or_path": truth,
                "hierarchy_prediction_or_path": h_pred,
                "flat_prediction_or_path": f_pred,
                "hierarchy_called": h_called,
                "flat_called": f_called,
                "hierarchy_correct": h_correct,
                "flat_correct": f_correct,
                "correctness_difference_hierarchy_minus_flat": int(h_correct)
                - int(f_correct),
            }
        )
    return pd.DataFrame(rows)


def _paired_summary(
    outcomes: pd.DataFrame,
    *,
    n_bootstrap: int,
    random_state: int,
) -> Dict[str, Any]:
    if outcomes.empty:
        return {"status": "skipped", "reason": "no_samples"}
    h = outcomes["hierarchy_correct"].astype(bool)
    f = outcomes["flat_correct"].astype(bool)
    hierarchy_only = int((h & ~f).sum())
    flat_only = int((~h & f).sum())
    both_correct = int((h & f).sum())
    neither_correct = int((~h & ~f).sum())
    difference = h.astype(int).to_numpy() - f.astype(int).to_numpy()
    ci = _paired_bootstrap_interval(
        difference,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    delta = float(difference.mean())
    if ci["low"] is not None and float(ci["low"]) > 0:
        interpretation = "hierarchy_better"
    elif ci["high"] is not None and float(ci["high"]) < 0:
        interpretation = "flat_better"
    else:
        interpretation = "uncertain_or_similar"
    return {
        "status": "success",
        "n_paired_samples": int(len(outcomes)),
        "hierarchy_accuracy_all_paired_truth": float(h.mean()),
        "flat_accuracy_all_paired_truth": float(f.mean()),
        "accuracy_delta_hierarchy_minus_flat": delta,
        "accuracy_delta_ci95": ci,
        "both_correct": both_correct,
        "hierarchy_only_correct": hierarchy_only,
        "flat_only_correct": flat_only,
        "neither_correct": neither_correct,
        "mcnemar_exact_pvalue": _exact_mcnemar_pvalue(hierarchy_only, flat_only),
        "interpretation": interpretation,
        "method_note": (
            "Abstentions and missing predictions count as incorrect. The effect is paired "
            "within held-out samples; McNemar uses only discordant correctness pairs."
        ),
    }


def _path_audit(evaluation_dir: Path, labels: Sequence[str]) -> pd.DataFrame:
    merged: Optional[pd.DataFrame] = None
    for level_number, label in enumerate(labels, start=1):
        audit = _load_level_audit(evaluation_dir, level_number, label)
        part = (
            audit.loc[
                :, ["sample_id", "true_label", "predicted_label", "prediction_status"]
            ]
            .reset_index(drop=True)
            .rename(
                columns={
                    "true_label": f"true_{level_number}",
                    "predicted_label": f"pred_{level_number}",
                    "prediction_status": f"status_{level_number}",
                }
            )
        )
        merged = (
            part if merged is None else merged.merge(part, on="sample_id", how="outer")
        )
    if merged is None:
        return pd.DataFrame(
            columns=["sample_id", "true_label", "predicted_label", "prediction_status"]
        )

    truth_columns = [f"true_{i}" for i in range(1, len(labels) + 1)]
    pred_columns = [f"pred_{i}" for i in range(1, len(labels) + 1)]
    status_columns = [f"status_{i}" for i in range(1, len(labels) + 1)]
    merged["true_label"] = merged[truth_columns].apply(
        lambda row: " | ".join(str(value) for value in row.tolist()), axis=1
    )
    merged["predicted_label"] = merged[pred_columns].apply(
        lambda row: " | ".join(str(value) for value in row.tolist()), axis=1
    )
    merged["prediction_status"] = np.where(
        merged[status_columns].eq("called").all(axis=1), "called", "abstention"
    )
    return merged.set_index("sample_id", drop=False)


def _metric_delta_rows(
    *,
    level_name: str,
    hierarchy_summary: Dict[str, Any],
    flat_summary: Dict[str, Any],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for metric in METRICS:
        h_value = _as_float(hierarchy_summary.get(metric))
        f_value = _as_float(flat_summary.get(metric))
        rows.append(
            {
                "level": level_name,
                "metric": metric,
                "hierarchical": h_value,
                "non_hierarchical_flat": f_value,
                "delta_hierarchy_minus_flat": (
                    h_value - f_value
                    if h_value is not None and f_value is not None
                    else None
                ),
            }
        )
    return rows


def compare_hierarchy_with_flat_baseline(
    *,
    hierarchical_evaluation: str,
    flat_evaluation: str,
    output_dir: str,
    hierarchy_labels: Optional[Sequence[str]] = None,
    n_bootstrap: int = 2000,
    random_state: int = 42,
) -> Dict[str, Any]:
    hierarchy_dir = _resolve_evaluation_dir(hierarchical_evaluation)
    flat_dir = _resolve_evaluation_dir(flat_evaluation)
    hierarchy_pack = _load_json(hierarchy_dir / "evaluation_summary.json")
    flat_pack = _load_json(flat_dir / "evaluation_summary.json")

    hierarchy_pack_labels = [
        str(value) for value in hierarchy_pack.get("hierarchy_labels", [])
    ]
    flat_pack_labels = [str(value) for value in flat_pack.get("hierarchy_labels", [])]
    labels = (
        [str(value) for value in hierarchy_labels]
        if hierarchy_labels is not None
        else hierarchy_pack_labels
    )
    if labels != hierarchy_pack_labels:
        raise ValueError(
            "Requested labels do not match hierarchical evaluation labels: "
            f"requested={labels}, evaluation={hierarchy_pack_labels}"
        )
    if labels != flat_pack_labels:
        raise ValueError(
            "Flat and hierarchy evaluations do not use the same ordered labels: "
            f"hierarchy={labels}, flat={flat_pack_labels}"
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metric_rows: List[Dict[str, Any]] = []
    paired_results: Dict[str, Any] = {}
    outcome_frames: List[pd.DataFrame] = []

    for level_number, label in enumerate(labels, start=1):
        level_name = f"level{level_number}_{label}"
        h_summary = _load_level_summary(hierarchy_dir, level_number, label)
        f_summary = _load_level_summary(flat_dir, level_number, label)
        metric_rows.extend(
            _metric_delta_rows(
                level_name=level_name,
                hierarchy_summary=h_summary,
                flat_summary=f_summary,
            )
        )
        outcomes = _outcome_frame(
            _load_level_audit(hierarchy_dir, level_number, label),
            _load_level_audit(flat_dir, level_number, label),
            comparison_name=level_name,
        )
        outcome_frames.append(outcomes)
        paired_results[level_name] = _paired_summary(
            outcomes,
            n_bootstrap=n_bootstrap,
            random_state=random_state + level_number,
        )

    path_outcomes = _outcome_frame(
        _path_audit(hierarchy_dir, labels),
        _path_audit(flat_dir, labels),
        comparison_name="full_path_all_truth",
    )
    outcome_frames.append(path_outcomes)
    paired_results["full_path_all_truth"] = _paired_summary(
        path_outcomes,
        n_bootstrap=n_bootstrap,
        random_state=random_state + len(labels) + 1,
    )

    h_path = hierarchy_pack.get("full_path", {})
    f_path = flat_pack.get("full_path", {})
    h_path_acc = _as_float(h_path.get("accuracy"))
    f_path_acc = _as_float(f_path.get("accuracy"))
    metric_rows.append(
        {
            "level": "full_path_fully_called",
            "metric": "accuracy",
            "hierarchical": h_path_acc,
            "non_hierarchical_flat": f_path_acc,
            "delta_hierarchy_minus_flat": (
                h_path_acc - f_path_acc
                if h_path_acc is not None and f_path_acc is not None
                else None
            ),
        }
    )

    metrics = pd.DataFrame(metric_rows)
    metrics_path = out / "metric_deltas.tsv"
    metrics.to_csv(metrics_path, sep="\t", index=False)
    all_outcomes = pd.concat(outcome_frames, ignore_index=True)
    outcomes_path = out / "paired_sample_outcomes.tsv"
    all_outcomes.to_csv(outcomes_path, sep="\t", index=False)

    summary = {
        "status": "success",
        "comparison": "hierarchical_minus_non_hierarchical_global",
        "hierarchy_labels": labels,
        "hierarchical_evaluation": str(hierarchy_dir),
        "flat_evaluation": str(flat_dir),
        "metric_delta_direction": "positive values favour the hierarchical model",
        "paired_correctness": paired_results,
        "official_full_path_fully_called": {
            "hierarchical": h_path,
            "non_hierarchical_flat": f_path,
            "accuracy_delta_hierarchy_minus_flat": (
                h_path_acc - f_path_acc
                if h_path_acc is not None and f_path_acc is not None
                else None
            ),
            "caution": (
                "This official full-path measure uses only fully called paths. Use "
                "paired_correctness.full_path_all_truth for the practical end-to-end comparison."
            ),
        },
        "artifacts": {
            "metric_deltas": str(metrics_path),
            "paired_sample_outcomes": str(outcomes_path),
            "report": str(out / "comparison_report.md"),
            "summary": str(out / "comparison_summary.json"),
        },
    }
    _write_json(summary, out / "comparison_summary.json")
    _write_markdown_report(summary, metrics, out / "comparison_report.md")
    logger.info("Hierarchy vs flat comparison complete | out=%s", out)
    return summary


def _format_number(value: Any, digits: int = 3) -> str:
    number = _as_float(value)
    return "NA" if number is None else f"{number:.{digits}f}"


def _write_markdown_report(
    summary: Dict[str, Any], metrics: pd.DataFrame, path: Path
) -> None:
    selected_metrics = metrics[
        metrics["metric"].isin(
            [
                "accuracy_end_to_end_all_truth",
                "balanced_accuracy",
                "macro_f1",
                "coverage_call_rate",
                "accuracy",
            ]
        )
    ]
    lines = [
        "# Hierarchical vs non-hierarchical held-out comparison",
        "",
        "Positive deltas favour the hierarchical model. Both arms use the same ordered targets and held-out evaluation artifacts.",
        "",
        "| Level | Metric | Hierarchical | Flat global | Delta |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in selected_metrics.iterrows():
        lines.append(
            "| {level} | {metric} | {hierarchy} | {flat} | {delta} |".format(
                level=row["level"],
                metric=row["metric"],
                hierarchy=_format_number(row["hierarchical"]),
                flat=_format_number(row["non_hierarchical_flat"]),
                delta=_format_number(row["delta_hierarchy_minus_flat"]),
            )
        )
    lines.extend(
        [
            "",
            "## Paired end-to-end correctness",
            "",
            "Abstentions and missing predictions count as incorrect here.",
            "",
            "| Target | N | Hierarchical | Flat global | Delta (95% bootstrap CI) | McNemar p | Interpretation |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for name, paired in summary["paired_correctness"].items():
        ci = paired.get("accuracy_delta_ci95", {})
        ci_text = f"{_format_number(paired.get('accuracy_delta_hierarchy_minus_flat'))} ({_format_number(ci.get('low'))}, {_format_number(ci.get('high'))})"
        lines.append(
            "| {name} | {n} | {h} | {f} | {ci} | {p} | {interpretation} |".format(
                name=name,
                n=paired.get("n_paired_samples", 0),
                h=_format_number(paired.get("hierarchy_accuracy_all_paired_truth")),
                f=_format_number(paired.get("flat_accuracy_all_paired_truth")),
                ci=ci_text,
                p=_format_number(paired.get("mcnemar_exact_pvalue"), digits=4),
                interpretation=paired.get("interpretation", "NA"),
            )
        )
    lines.extend(
        [
            "",
            "The paired effect size is the main practical comparison. The McNemar result tests whether the two models have different correctness rates among samples on which their outcomes disagree; it should be interpreted with the effect size and confidence interval, not alone.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare hierarchical and independent-global evaluation packs on paired held-out samples."
        )
    )
    parser.add_argument("--hierarchical-evaluation", required=True)
    parser.add_argument("--flat-evaluation", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hierarchy-labels", nargs="+", default=None)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    summary = compare_hierarchy_with_flat_baseline(
        hierarchical_evaluation=args.hierarchical_evaluation,
        flat_evaluation=args.flat_evaluation,
        output_dir=args.output_dir,
        hierarchy_labels=args.hierarchy_labels,
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
    )
    print(json.dumps(summary, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
