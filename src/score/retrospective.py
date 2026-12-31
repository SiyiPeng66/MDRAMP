"""Summarize archived binary outcomes (Supplementary Methods 24.1–24.3).

This module consumes a frozen evaluation export. It neither fits a model nor
returns per-unit predictions or rankings. The input identifies each statistical
unit once per endpoint, even when making paired comparisons.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from src.score.calibration import brier_score, expected_calibration_error, negative_log_likelihood
from src.score.paired_auc import paired_auc
from src.score.round_statistics import fisher_endpoints, trend_test, wilson_interval

ROUNDS = ("R0", "R1", "R2", "R3")
NLL_EPS = 1e-7
Mode = Literal["roundwise", "fixed"]


@dataclass(frozen=True)
class Observation:
    unit_id: str
    outcome: int | None
    score_a: float | None
    score_b: float | None
    probability: float | None


def _fields(header: list[str], mode: Mode) -> set[str]:
    fields = set(header)
    if not fields or len(header) != len(fields) or "" in fields:
        raise ValueError("A nonempty header with unique field names is required")
    required = {"unit_id", "endpoint", "outcome"}
    if mode == "roundwise":
        required.add("round")
        if "probability" in fields:
            required.add("fit_through")
    if fields.intersection({"score_a", "score_b"}):
        required.update({"score_a", "score_b"})
    if required - fields:
        raise ValueError(f"Missing columns: {sorted(required - fields)}")
    unexpected = fields - required - {"probability"}
    if unexpected:
        raise ValueError(f"Unexpected columns: {sorted(unexpected)}")
    return fields


def _number(value: str, column: str, line: int) -> float:
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"Line {line}: invalid {column}") from None
    if not math.isfinite(number):
        raise ValueError(f"Line {line}: non-finite {column}")
    if column == "probability" and not 0 <= number <= 1:
        raise ValueError(f"Line {line}: probability outside [0, 1]")
    return number


def _groups(content: bytes, mode: Mode):
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    header = [v.strip() for v in next(reader, [])]
    fields = _fields(header, mode)
    groups: dict[tuple[str, str], list[Observation]] = {}
    seen = set()
    for values in reader:
        if not values:
            continue
        line = reader.line_num
        if len(values) != len(header):
            raise ValueError(f"Line {line}: wrong number of columns")
        row = dict(zip(header, (v.strip() for v in values)))
        unit, endpoint = row["unit_id"], row["endpoint"]
        group = row.get("round", "fixed")
        if not unit or not endpoint or row["outcome"] not in {"", "0", "1"}:
            raise ValueError(f"Line {line}: unit_id, endpoint and binary or blank outcome required")
        if mode == "roundwise" and group not in ROUNDS:
            raise ValueError(f"Line {line}: expected R0, R1, R2 or R3")
        if (endpoint, unit) in seen:
            raise ValueError(f"Line {line}: duplicate unit_id within endpoint")
        seen.add((endpoint, unit))

        outcome = int(row["outcome"]) if row["outcome"] else None
        scores = {}
        for name in ("score_a", "score_b", "probability"):
            if name not in fields:
                continue
            if name == "probability" and mode == "roundwise" and group == "R0":
                if row[name] or row["fit_through"]:
                    raise ValueError(f"Line {line}: R0 has no earlier round for calibration")
                continue
            if row[name]:
                scores[name] = _number(row[name], name, line)
            elif outcome is not None:
                raise ValueError(f"Line {line}: missing {name} for a labelled observation")
        if "fit_through" in fields and group != "R0":
            # Declared cumulative cutoff. This checks chronology, not the fit itself.
            if row["probability"] or row["fit_through"]:
                if row["fit_through"] != ROUNDS[ROUNDS.index(group) - 1]:
                    raise ValueError(f"Line {line}: fit_through must be the preceding round")
        observation = Observation(unit, outcome, scores.get("score_a"),
                                  scores.get("score_b"), scores.get("probability"))
        groups.setdefault((endpoint, group), []).append(observation)
    if not groups:
        raise ValueError("No records in export")
    return fields, groups


def _summary(rows, *, replicates, seed, bins):
    # Stable ordering makes paired draws reproducible after a CSV row reorder.
    valid = sorted((r for r in rows if r.outcome is not None), key=lambda r: r.unit_id)
    y = [r.outcome for r in valid]
    n, hits = len(y), sum(y)
    summary = {"n": n, "excluded_missing": len(rows) - n, "hits": hits,
               "rate": hits / n if n else None,
               "wilson95": list(wilson_interval(hits, n)) if n else None}
    if not valid:
        summary["unavailable"] = "no_valid_outcomes"
        return summary
    if valid[0].score_a is not None:
        if hits in (0, n):
            summary["paired_auroc"] = {"unavailable": "single_class"}
        else:
            summary["paired_auroc"] = paired_auc(
                y, [r.score_a for r in valid], [r.score_b for r in valid],
                replicates=replicates, seed=seed,
            )
    if valid[0].probability is not None:
        p = [r.probability for r in valid]
        summary["probability_metrics"] = {
            "ece": expected_calibration_error(y, p, bins),
            "brier": brier_score(y, p),
            "nll": negative_log_likelihood(y, p, NLL_EPS),
        }
    return summary


def analyze(content: bytes, *, mode: Mode, trend_endpoint: str | None = None,
            replicates: int = 10_000, seed: int = 11, bins: int = 10) -> dict:
    """Evaluate one immutable CSV snapshot and return aggregate results only."""
    if mode not in {"roundwise", "fixed"}:
        raise ValueError("mode must be roundwise or fixed")
    if trend_endpoint is not None and mode != "roundwise":
        raise ValueError("A trend endpoint requires roundwise mode")
    if not all(type(v) is int for v in (replicates, seed, bins)) or min(replicates, bins) < 1 or seed < 0:
        raise ValueError("Expected positive replicates and bins, and a nonnegative seed")
    fields, groups = _groups(content, mode)
    results: dict[str, dict] = {}
    settings = {}
    if "score_a" in fields:
        settings["paired_auroc"] = {"replicates": replicates, "seed": seed,
                                    "bootstrap": "paired_class_stratified_percentile"}
    if "probability" in fields:
        settings["probability"] = {"equal_width_bins": bins, "nll_eps": NLL_EPS,
                                   "source": "archived_probabilities"}
    for (endpoint, group), rows in sorted(groups.items()):
        summary = _summary(rows, replicates=replicates, seed=seed, bins=bins)
        if mode == "roundwise" and "probability_metrics" in summary:
            summary["declared_fit_through"] = ROUNDS[ROUNDS.index(group) - 1]
        results.setdefault(endpoint, {})[group] = summary

    report = {"schema_version": 1, "analysis": "post_hoc", "mode": mode,
              "input_sha256": hashlib.sha256(content).hexdigest(), "settings": settings,
              "endpoints": results}
    if trend_endpoint is not None:
        series = results.get(trend_endpoint, {})
        if not all(series.get(key, {}).get("n") for key in ROUNDS):
            raise ValueError("Trend endpoint needs valid observations in all four rounds")
        hits = [series[k]["hits"] for k in ROUNDS]
        totals = [series[k]["n"] for k in ROUNDS]
        trend = (trend_test(hits, totals) if 0 < sum(hits) < sum(totals)
                 else {"unavailable": "single_class"})
        report["round_tests"] = {
            "endpoint": trend_endpoint,
            "cochran_armitage_two_sided": trend,
            "secondary_fisher_r0_r3_unadjusted_p": fisher_endpoints(hits, totals),
        }
    return report


def _publish(target: Path, report: dict) -> None:
    """Publish a complete report without replacing another run's file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                            delete_on_close=False) as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.close()
        os.link(stream.name, target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Frozen UTF-8 CSV")
    parser.add_argument("--output", required=True, type=Path, help="New JSON report")
    parser.add_argument("--mode", choices=("fixed", "roundwise"), required=True)
    parser.add_argument("--trend-endpoint", help="Prespecified endpoint for R0–R3 tests")
    parser.add_argument("--replicates", type=int, default=10_000, help="Bootstrap draws (default 10000)")
    parser.add_argument("--seed", type=int, default=11, help="Bootstrap seed (default 11)")
    parser.add_argument("--bins", type=int, default=10, help="Equal-width ECE bins (default 10)")
    args = parser.parse_args(argv)
    try:
        report = analyze(args.input.read_bytes(), mode=args.mode,
                         trend_endpoint=args.trend_endpoint, replicates=args.replicates,
                         seed=args.seed, bins=args.bins)
        _publish(args.output, report)
    except (OSError, csv.Error, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
