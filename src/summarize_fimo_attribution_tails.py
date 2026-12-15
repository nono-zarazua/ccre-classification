#!/usr/bin/env python3
"""Summarize HOCOMOCO clusters occurring in attribution-score tails."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


TASKS = ("evn", "svn", "evs")
ARCHITECTURES = ("alphagenome", "ls-gkm")
FIMO_QVALUE_THRESHOLD = 0.05
FIMO_QVALUE_METHOD = "Benjamini-Hochberg"
FIMO_QVALUE_SCOPE = "independently per motif across scanned positions"


def tail_thresholds(hit_table: Path, tail_fraction: float, chunksize: int) -> dict[str, float]:
    chunks = []
    for chunk in pd.read_csv(
        hit_table,
        sep="\t",
        compression="gzip",
        usecols=["attribution"],
        chunksize=chunksize,
    ):
        chunks.append(chunk["attribution"].to_numpy(dtype=np.float64, copy=True))
    values = np.concatenate(chunks)
    positive = values[values > 0]
    negative = values[values < 0]
    if not len(positive) or not len(negative):
        raise ValueError(f"Both attribution signs are required in {hit_table}")

    positive_count = max(1, math.ceil(tail_fraction * len(positive)))
    negative_count = max(1, math.ceil(tail_fraction * len(negative)))
    positive_index = len(positive) - positive_count
    negative_index = negative_count - 1
    return {
        "positive": float(np.partition(positive, positive_index)[positive_index]),
        "negative": float(np.partition(negative, negative_index)[negative_index]),
        "positive_hits": int(len(positive)),
        "negative_hits": int(len(negative)),
    }


def summarize_table(
    hit_table: Path,
    architecture: str,
    task: str,
    tail_fraction: float,
    chunksize: int,
) -> pd.DataFrame:
    thresholds = tail_thresholds(hit_table, tail_fraction, chunksize)
    total_counts: Counter[str] = Counter()
    tail_values: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)

    for chunk in pd.read_csv(
        hit_table,
        sep="\t",
        compression="gzip",
        usecols=["motif_name", "q-value", "attribution"],
        chunksize=chunksize,
    ):
        qvalues = chunk["q-value"].to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(qvalues).all():
            raise ValueError(f"Non-finite FIMO q-values in {hit_table}")
        if (qvalues > FIMO_QVALUE_THRESHOLD + 1e-12).any():
            observed = float(qvalues.max())
            raise ValueError(
                f"FIMO q-value {observed:g} exceeds the expected "
                f"{FIMO_QVALUE_THRESHOLD:g} threshold in {hit_table}"
            )
        total_counts.update(chunk["motif_name"].value_counts().to_dict())
        positive = chunk.loc[chunk["attribution"] >= thresholds["positive"]]
        negative = chunk.loc[chunk["attribution"] <= thresholds["negative"]]
        for sign, selected in (("positive", positive), ("negative", negative)):
            for motif, group in selected.groupby("motif_name", sort=False):
                tail_values[(str(motif), sign)].append(
                    group["attribution"].to_numpy(dtype=np.float64, copy=True)
                )

    rows = []
    for (motif, sign), chunks in tail_values.items():
        values = np.concatenate(chunks)
        q1, median, q3 = np.quantile(values, [0.25, 0.50, 0.75])
        strongest = values.max() if sign == "positive" else values.min()
        rows.append(
            {
                "architecture": architecture,
                "task": task.upper(),
                "motif_cluster": motif,
                "attribution_sign": sign,
                "tail_threshold": thresholds[sign],
                "median_tail_attribution": median,
                "q1_tail_attribution": q1,
                "q3_tail_attribution": q3,
                "iqr_tail_attribution": q3 - q1,
                "maximum_tail_attribution": strongest,
                "tail_hit_count": len(values),
                "total_fimo_hit_count": total_counts[motif],
            }
        )

    result = pd.DataFrame(rows)
    result["fimo_qvalue_threshold"] = FIMO_QVALUE_THRESHOLD
    result["fimo_qvalue_method"] = FIMO_QVALUE_METHOD
    result["fimo_qvalue_scope"] = FIMO_QVALUE_SCOPE
    result["tail_fraction_requested"] = tail_fraction
    result["selected_tail_hit_fraction"] = (
        result["tail_hit_count"]
        / result.groupby("attribution_sign")["tail_hit_count"].transform("sum")
    )
    result["sign_specific_hit_count"] = result["attribution_sign"].map(
        {
            "positive": thresholds["positive_hits"],
            "negative": thresholds["negative_hits"],
        }
    )
    return result.sort_values(
        ["attribution_sign", "tail_hit_count", "motif_cluster"],
        ascending=[True, False, True],
        ignore_index=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--tail-fraction", type=float, default=0.01)
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument(
        "--combined-output",
        type=Path,
        default=Path("reports/tables/fimo_attribution_top1pct_clusters_GRCh38.tsv"),
    )
    args = parser.parse_args()
    if not 0 < args.tail_fraction < 0.5:
        parser.error("--tail-fraction must be between 0 and 0.5")
    return args


def main() -> None:
    args = parse_args()
    repo = args.repo_root.resolve()
    summaries = []
    for architecture in ARCHITECTURES:
        for task in TASKS:
            output_dir = (
                repo
                / "results"
                / task
                / "GRCh38"
                / architecture
                / "real"
                / "motif_enrichment"
                / "through_chrX"
            )
            hit_table = output_dir / "fimo_attribution_hits.tsv.gz"
            if not hit_table.exists():
                raise FileNotFoundError(hit_table)
            summary = summarize_table(
                hit_table,
                architecture,
                task,
                args.tail_fraction,
                args.chunksize,
            )
            per_analysis = output_dir / "fimo_attribution_top1pct_clusters.tsv"
            summary.to_csv(per_analysis, sep="\t", index=False)
            summaries.append(summary)
            print(f"Wrote {len(summary):,} motif-sign rows to {per_analysis}")

    combined = pd.concat(summaries, ignore_index=True)
    combined_output = repo / args.combined_output
    combined_output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(combined_output, sep="\t", index=False)
    print(f"Wrote {len(combined):,} rows to {combined_output}")


if __name__ == "__main__":
    main()
