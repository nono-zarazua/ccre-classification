#!/usr/bin/env python3
"""Ablate GkmExplain seqlets and measure effects with the trained LS-GKM model.

This is the LS-GKM analogue of ``tangermeme_analysis.py``: recursive seqlets
are the candidate regions, dinucleotide shuffles replace each region, and
``gkmpredict`` measures native-minus-ablated decision-score changes. Random
same-class, equal-length, non-seqlet windows provide the empirical null.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from deeplift.dinuc_shuffle import dinuc_shuffle


DNA = "ACGT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("evn", "svn", "evs"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gkmpredict", type=Path, required=True)
    parser.add_argument("--positive-fasta", type=Path, required=True)
    parser.add_argument("--negative-fasta", type=Path, required=True)
    parser.add_argument("--recursive-manifest", type=Path, required=True)
    parser.add_argument("--recursive-seqlets", type=Path, required=True)
    parser.add_argument("--candidate-windows", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-candidate-sites", type=int, default=30_000)
    parser.add_argument("--controls-per-candidate", type=int, default=4)
    parser.add_argument("--ablation-shuffles", type=int, default=20)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--region-fdr", type=float, default=0.05)
    parser.add_argument("--control-quantile", type=float, default=0.95)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for path in (
        args.model, args.gkmpredict, args.positive_fasta, args.negative_fasta,
        args.recursive_manifest, args.recursive_seqlets, args.candidate_windows,
    ):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty input: {path}")
    for name in (
        "max_candidate_sites", "controls_per_candidate", "ablation_shuffles",
        "threads", "bootstrap_replicates",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in ("region_fdr", "control_quantile"):
        if not 0 < getattr(args, name) <= 1:
            raise ValueError(f"--{name.replace('_', '-')} must be in (0, 1]")


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    identifier: str | None = None
    sequence: list[str] = []
    with path.open() as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if identifier is not None:
                    records.append((identifier, "".join(sequence).upper()))
                identifier = line[1:].strip()
                sequence = []
            elif identifier is None:
                raise ValueError(f"{path}:{line_number}: sequence before header")
            else:
                sequence.append(line)
    if identifier is not None:
        records.append((identifier, "".join(sequence).upper()))
    if not records:
        raise ValueError(f"No FASTA records in {path}")
    for identifier, sequence_string in records:
        invalid = sorted(set(sequence_string) - set(DNA))
        if invalid:
            raise ValueError(f"Non-ACGT bases {invalid} in {identifier}")
    return records


def one_hot(sequence: str) -> np.ndarray:
    result = np.zeros((len(sequence), 4), dtype=np.int8)
    for index, base in enumerate(sequence):
        result[index, DNA.index(base)] = 1
    return result


def shuffled_sequence(sequence: str, rng: np.random.RandomState) -> str:
    shuffled = dinuc_shuffle(one_hot(sequence), rng=rng)
    return "".join(DNA[int(row.argmax())] for row in shuffled)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def intervals_overlap(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    return any(start < other_end and other_start < end for other_start, other_end in intervals)


def select_controls(
    candidates: pd.DataFrame,
    all_seqlets: pd.DataFrame,
    manifest: pd.DataFrame,
    records: dict[str, list[tuple[str, str]]],
    controls_per_candidate: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 300_000)
    excluded = {
        (class_name, int(example_idx)): list(zip(group.start.astype(int), group.end.astype(int)))
        for (class_name, example_idx), group in all_seqlets.groupby(["class_name", "example_idx"])
    }
    available_cache: dict[tuple[str, int, int], np.ndarray] = {}
    eligible_examples: dict[tuple[str, int], np.ndarray] = {}

    def prepare_width(class_name: str, width: int) -> None:
        key = (class_name, width)
        if key in eligible_examples:
            return
        eligible = []
        for example_idx, (_, sequence) in enumerate(records[class_name]):
            blocked = excluded.get((class_name, example_idx), [])
            starts = np.asarray(
                [
                    start for start in range(len(sequence) - width + 1)
                    if not intervals_overlap(start, start + width, blocked)
                ],
                dtype=np.int32,
            )
            available_cache[(class_name, example_idx, width)] = starts
            if len(starts):
                eligible.append(example_idx)
        if not eligible:
            raise RuntimeError(
                f"No non-seqlet control windows for class={class_name}, width={width}"
            )
        eligible_examples[key] = np.asarray(eligible, dtype=np.int32)
    native_lookup = {
        (row.class_name, int(row.example_idx)): float(row.native_score)
        for row in manifest.itertuples(index=False)
    }
    used_controls: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    rows = []
    for candidate in candidates.itertuples(index=False):
        class_name = str(candidate.class_name)
        candidate_index = int(candidate.example_idx)
        width = int(candidate.width)
        prepare_width(class_name, width)
        for _ in range(controls_per_candidate):
            chosen: tuple[int, int] | None = None
            own_starts = available_cache[(class_name, candidate_index, width)]
            own_available = [
                int(start) for start in own_starts
                if not intervals_overlap(
                    int(start), int(start) + width,
                    used_controls[(class_name, candidate_index)],
                )
            ]
            if own_available:
                chosen = (candidate_index, int(rng.choice(own_available)))
            else:
                pool = eligible_examples[(class_name, width)]
                # Sampling from the precomputed pool avoids constructing and
                # shuffling every same-class example list for every candidate.
                for _attempt in range(1000):
                    example_idx = int(rng.choice(pool))
                    starts = available_cache[(class_name, example_idx, width)]
                    available = [
                        int(start) for start in starts
                        if not intervals_overlap(
                            int(start), int(start) + width,
                            used_controls[(class_name, example_idx)],
                        )
                    ]
                    if available:
                        chosen = (example_idx, int(rng.choice(available)))
                        break
            if chosen is None:
                raise RuntimeError(f"No matched control for candidate {candidate.candidate_id}")
            example_idx, start = chosen
            end = start + width
            control_id = len(rows)
            used_controls[(class_name, example_idx)].append((start, end))
            rows.append(
                {
                    "site_id": f"control:{control_id}",
                    "site_type": "control",
                    "control_id": control_id,
                    "matched_candidate_id": int(candidate.candidate_id),
                    "control_match": "same_sequence" if example_idx == candidate_index else "same_class",
                    "class_name": class_name,
                    "label": int(candidate.label),
                    "example_idx": example_idx,
                    "sequence_id": records[class_name][example_idx][0],
                    "start": start,
                    "end": end,
                    "width": width,
                    "sign": str(candidate.sign),
                    "attribution": np.nan,
                    "absolute_attribution": np.nan,
                    "pattern_id": None,
                    "pattern_name": None,
                    "motif": None,
                    "representative_gene": None,
                    "motif_match_significant": False,
                    "native_score": native_lookup[(class_name, example_idx)],
                }
            )
    return pd.DataFrame(rows)


def score_ablation(
    sites: pd.DataFrame,
    records: dict[str, list[tuple[str, str]]],
    args: argparse.Namespace,
    work: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fasta_path = work / "ablated_sequences.fa"
    score_path = work / "ablated_scores.txt"
    expected: dict[str, tuple[str, int, float]] = {}
    with fasta_path.open("w") as handle:
        for site_index, site in enumerate(sites.itertuples(index=False)):
            sequence = records[str(site.class_name)][int(site.example_idx)][1]
            native = float(site.native_score)
            region = sequence[int(site.start):int(site.end)]
            # RandomState accepts only unsigned 32-bit seeds. Production runs
            # contain 150,000 candidate/control sites, so the deterministic
            # arithmetic progression must be reduced into that valid range.
            site_seed = (args.seed + site_index * 100_003) % (2**32)
            rng = np.random.RandomState(site_seed)
            for replicate in range(args.ablation_shuffles):
                replacement = shuffled_sequence(region, rng)
                altered = sequence[:int(site.start)] + replacement + sequence[int(site.end):]
                identifier = f"s{site_index}r{replicate}"
                expected[identifier] = (str(site.site_id), replicate, native)
                handle.write(f">{identifier}\n{altered}\n")
    compatible_model = work / "compatible.model.txt"
    norc_lines = 0
    with args.model.open() as source, compatible_model.open("w") as destination:
        for line in source:
            if line.rstrip("\n") == "norc 0":
                norc_lines += 1
                continue
            destination.write(line)
    if norc_lines > 1:
        raise ValueError(f"Multiple norc 0 headers in model: {args.model}")
    model_for_prediction = compatible_model if norc_lines == 1 else args.model
    if norc_lines == 0:
        compatible_model.unlink()
    command = [
        str(args.gkmpredict), "-T", str(args.threads), str(fasta_path),
        str(model_for_prediction), str(score_path),
    ]
    subprocess.run(command, check=True)
    replicate_rows = []
    seen: set[str] = set()
    with score_path.open() as handle:
        for line_number, raw in enumerate(handle, start=1):
            fields = raw.rstrip("\n").split("\t")
            if len(fields) != 2 or fields[0] not in expected:
                raise ValueError(f"Unexpected gkmpredict row {score_path}:{line_number}")
            identifier, score_text = fields
            if identifier in seen:
                raise ValueError(f"Duplicate gkmpredict identifier: {identifier}")
            seen.add(identifier)
            site_id, replicate, native = expected[identifier]
            ablated = float(score_text)
            replicate_rows.append(
                {
                    "site_id": site_id,
                    "ablation_replicate": replicate,
                    "ablated_score": ablated,
                    "ablation_delta": native - ablated,
                }
            )
    if seen != set(expected):
        raise RuntimeError(f"gkmpredict returned {len(seen):,}/{len(expected):,} scores")
    replicates = pd.DataFrame(replicate_rows)
    aggregate = replicates.groupby("site_id", sort=False).agg(
        mean_ablated_score=("ablated_score", "mean"),
        mean_ablation_delta=("ablation_delta", "mean"),
        median_ablation_delta=("ablation_delta", "median"),
        sd_ablation_delta=("ablation_delta", "std"),
    ).reset_index()
    return sites.merge(aggregate, on="site_id", how="left", validate="one_to_one"), replicates


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted_ranked = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted


def test_regions(
    candidate_scores: pd.DataFrame,
    control_scores: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    null_lookup: dict[tuple[str, str], np.ndarray] = {}
    null_rows = []
    for (class_name, sign), group in control_scores.groupby(["class_name", "sign"], sort=True):
        null = group["mean_ablation_delta"].abs().to_numpy(float)
        null_lookup[(str(class_name), str(sign))] = null
        threshold = float(np.quantile(null, args.control_quantile))
        null_rows.extend(
            {
                "class_name": class_name,
                "sign": sign,
                "absolute_control_effect": value,
                "control_quantile_threshold": threshold,
            }
            for value in null
        )
    tested = candidate_scores.copy()
    pvalues, thresholds, sizes = [], [], []
    for row in tested.itertuples(index=False):
        null = null_lookup[(str(row.class_name), str(row.sign))]
        effect = abs(float(row.mean_ablation_delta))
        pvalues.append((1 + int(np.sum(null >= effect))) / (len(null) + 1))
        thresholds.append(float(np.quantile(null, args.control_quantile)))
        sizes.append(len(null))
    tested["empirical_pvalue"] = pvalues
    tested["adjusted_pvalue"] = benjamini_hochberg(np.asarray(pvalues))
    tested["control_effect_threshold"] = thresholds
    tested["matched_null_size"] = sizes
    tested["important_region"] = (
        (tested["adjusted_pvalue"] <= args.region_fdr)
        & (tested["mean_ablation_delta"].abs() > tested["control_effect_threshold"])
    )
    return tested, pd.DataFrame(null_rows)


def motif_summary(tested: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    annotated = tested.loc[tested["motif"].notna()].copy()
    rows = []
    rng = np.random.default_rng(args.seed + 400_000)
    for (motif, gene, sign), group in annotated.groupby(
        ["motif", "representative_gene", "sign"], dropna=False, sort=True
    ):
        effects = group["mean_ablation_delta"].to_numpy(float)
        bootstrap = np.asarray([
            rng.choice(effects, size=len(effects), replace=True).mean()
            for _ in range(args.bootstrap_replicates)
        ])
        rows.append(
            {
                "motif": motif,
                "representative_gene": gene,
                "sign": sign,
                "n_sites": len(group),
                "n_sequences": group[["class_name", "example_idx"]].drop_duplicates().shape[0],
                "n_positive_class_sites": int((group["label"] == 1).sum()),
                "n_negative_class_sites": int((group["label"] == 0).sum()),
                "n_important_regions": int(group["important_region"].sum()),
                "mean_attribution": group["attribution"].mean(),
                "median_attribution": group["attribution"].median(),
                "total_attribution": group["attribution"].sum(),
                "mean_ablation_delta": effects.mean(),
                "median_ablation_delta": np.median(effects),
                "sign_consistency": max(np.mean(effects > 0), np.mean(effects < 0)),
                "bootstrap_ci_low": np.quantile(bootstrap, 0.025),
                "bootstrap_ci_high": np.quantile(bootstrap, 0.975),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["n_important_regions", "n_sites"], ascending=[False, False]
    ) if rows else pd.DataFrame()


def main() -> None:
    args = parse_args()
    validate_args(args)
    started = time.time()
    output_files = [
        "all_seqlets.tsv", "candidate_windows.tsv", "matched_control_windows.tsv",
        "ablation_replicates.tsv", "candidate_region_tests.tsv",
        "matched_control_ablation.tsv", "control_null.tsv", "motif_cluster_summary.tsv",
        "audit.json", "metadata.json",
    ]
    existing = [args.output_dir / name for name in output_files if (args.output_dir / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"Output already exists: {existing[0]}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".gkmexplain_ablation.", dir=args.output_dir))
    try:
        records = {
            "positive": read_fasta(args.positive_fasta),
            "negative": read_fasta(args.negative_fasta),
        }
        manifest = pd.read_csv(args.recursive_manifest, sep="\t")
        manifest["example_idx"] = manifest["class_example_idx"].astype(int)
        all_seqlets = pd.read_csv(args.recursive_seqlets, sep="\t")
        candidates = pd.read_csv(args.candidate_windows, sep="\t")
        if len(candidates) > args.max_candidate_sites:
            raise ValueError("Recursive candidate table exceeds --max-candidate-sites")
        audit = {
            "recursive_seqlets": len(all_seqlets),
            "annotated_recursive_seqlets": int(all_seqlets["motif"].notna().sum()),
        }
        controls = select_controls(
            candidates, all_seqlets, manifest, records,
            args.controls_per_candidate, args.seed,
        )
        all_sites = pd.concat((candidates, controls), ignore_index=True, sort=False)
        site_scores, replicates = score_ablation(all_sites, records, args, work)
        candidate_scores = site_scores.loc[site_scores["site_type"] == "candidate"].copy()
        control_scores = site_scores.loc[site_scores["site_type"] == "control"].copy()
        tested, control_null = test_regions(candidate_scores, control_scores, args)
        summary = motif_summary(tested, args)

        audit.update(
            {
                "selected_candidates": len(candidates),
                "selected_candidate_sequences": candidates[["class_name", "example_idx"]].drop_duplicates().shape[0],
                "matched_controls": len(controls),
                "unique_control_windows": int(
                    controls[["class_name", "example_idx", "start", "end"]]
                    .drop_duplicates()
                    .shape[0]
                ),
                "reused_control_assignments": 0,
                "same_sequence_controls": int(
                    (controls["control_match"] == "same_sequence").sum()
                ),
                "ablation_replicates": len(replicates),
                "important_regions": int(tested["important_region"].sum()),
                "annotated_candidates": int(tested["motif"].notna().sum()),
            }
        )
        all_seqlets.to_csv(work / "all_seqlets.tsv", sep="\t", index=False)
        candidates.to_csv(work / "candidate_windows.tsv", sep="\t", index=False)
        controls.to_csv(work / "matched_control_windows.tsv", sep="\t", index=False)
        replicates.to_csv(work / "ablation_replicates.tsv", sep="\t", index=False)
        tested.to_csv(work / "candidate_region_tests.tsv", sep="\t", index=False)
        control_scores.to_csv(work / "matched_control_ablation.tsv", sep="\t", index=False)
        control_null.to_csv(work / "control_null.tsv", sep="\t", index=False)
        summary.to_csv(work / "motif_cluster_summary.tsv", sep="\t", index=False)
        with (work / "audit.json").open("w") as handle:
            json.dump(audit, handle, indent=2, sort_keys=True)
            handle.write("\n")
        metadata = {
            "task": args.task,
            "method": "dinucleotide-shuffle region ablation scored by gkmpredict",
            "decision_score": "native LS-GKM decision score minus ablated decision score",
            "parameters": {
                "max_candidate_sites": args.max_candidate_sites,
                "controls_per_candidate": args.controls_per_candidate,
                "ablation_shuffles": args.ablation_shuffles,
                "seed": args.seed,
                "region_fdr": args.region_fdr,
                "control_quantile": args.control_quantile,
                "bootstrap_replicates": args.bootstrap_replicates,
            },
            "inputs": {
                name: {"path": str(path), "sha256": sha256(path)}
                for name, path in {
                    "model": args.model,
                    "positive_fasta": args.positive_fasta,
                    "negative_fasta": args.negative_fasta,
                    "recursive_manifest": args.recursive_manifest,
                    "recursive_seqlets": args.recursive_seqlets,
                    "candidate_windows": args.candidate_windows,
                }.items()
            },
            "software": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "slurm": {
                key: os.environ.get(key)
                for key in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID")
            },
            "elapsed_seconds": time.time() - started,
        }
        with (work / "metadata.json").open("w") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")
        for name in output_files:
            destination = args.output_dir / name
            if destination.exists():
                destination.unlink()
            (work / name).replace(destination)
        print(json.dumps({"audit": audit, "elapsed_seconds": metadata["elapsed_seconds"]}, indent=2))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
