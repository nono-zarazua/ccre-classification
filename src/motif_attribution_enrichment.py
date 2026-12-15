#!/usr/bin/env python3
"""Motif-first, attribution-aware enrichment for AlphaGenome and LS-GKM.

The analysis follows the Tangermeme FIMO + attribution-thresholding vignette:
scan every held-out sequence with the clustered HOCOMOCO database, sum the
model's nucleotide scores across each hit, and test motif prevalence between
the positive and negative sequence classes.  Dinucleotide-shuffled sequences
provide motif- and sign-specific empirical attribution cutoffs.  In addition
to the cutoff analysis, a continuous per-sequence comparison is retained so
the conclusions do not depend on one percentile.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import fisher_exact, mannwhitneyu
from tangermeme.io import read_meme


DNA = "ACGT"
CLASS_SEMANTICS = {
    "evn": {"positive": "enhancer", "negative": "genomic background"},
    "svn": {"positive": "silencer", "negative": "genomic background"},
    "evs": {"positive": "enhancer", "negative": "silencer"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("alphagenome", "ls-gkm"), required=True)
    parser.add_argument("--task", choices=tuple(CLASS_SEMANTICS), required=True)
    parser.add_argument("--positive-fasta", type=Path, required=True)
    parser.add_argument("--negative-fasta", type=Path, required=True)
    parser.add_argument("--motif-meme", type=Path, required=True)
    parser.add_argument("--motif-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fimo-qvalue", type=float, default=0.05)
    parser.add_argument("--fimo-executable", type=Path, required=True)
    parser.add_argument("--fimo-max-stored-scores", type=int, default=100_000)
    parser.add_argument("--control-quantile", type=float, default=0.95)
    parser.add_argument("--minimum-control-hits", type=int, default=20)
    parser.add_argument("--enrichment-fdr", type=float, default=0.05)
    parser.add_argument("--score-shards", type=int, default=8)
    parser.add_argument("--positive-scores", type=Path)
    parser.add_argument("--negative-scores", type=Path)
    parser.add_argument("--positive-control-fasta", type=Path)
    parser.add_argument("--negative-control-fasta", type=Path)
    parser.add_argument("--positive-control-scores", type=Path)
    parser.add_argument("--negative-control-scores", type=Path)
    parser.add_argument("--attributions", type=Path)
    parser.add_argument("--attribution-audit", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--control-sequences-per-class", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--scan-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    common = [args.positive_fasta, args.negative_fasta, args.motif_meme, args.motif_metadata]
    if args.architecture == "ls-gkm":
        specific = [
            args.positive_scores, args.negative_scores,
            args.positive_control_fasta, args.negative_control_fasta,
            args.positive_control_scores, args.negative_control_scores,
        ]
    else:
        specific = [args.attributions, args.attribution_audit, args.checkpoint, args.weights]
        if not torch.cuda.is_available():
            raise RuntimeError("AlphaGenome shuffled-control attribution requires a CUDA GPU")
    for path in common + specific:
        if path is None or not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty input: {path}")
    if not args.fimo_executable.is_file() or not os.access(args.fimo_executable, os.X_OK):
        raise FileNotFoundError(f"Missing or non-executable FIMO: {args.fimo_executable}")
    for name in ("fimo_qvalue", "control_quantile", "enrichment_fdr"):
        value = getattr(args, name)
        if not 0 < value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be in (0, 1)")
    if args.minimum_control_hits < 1 or args.control_sequences_per_class < 1:
        raise ValueError("Control counts must be positive")
    if args.scan_batch_size < 1:
        raise ValueError("--scan-batch-size must be positive")
    if args.fimo_max_stored_scores < 1:
        raise ValueError("--fimo-max-stored-scores must be positive")
    if args.output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory exists: {args.output_dir}")


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    identifier: str | None = None
    parts: list[str] = []
    with path.open() as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if identifier is not None:
                    records.append((identifier, "".join(parts).upper()))
                identifier, parts = line[1:].strip(), []
            elif identifier is None:
                raise ValueError(f"{path}:{line_number}: sequence before FASTA header")
            else:
                parts.append(line)
    if identifier is not None:
        records.append((identifier, "".join(parts).upper()))
    if not records:
        raise ValueError(f"No FASTA records in {path}")
    invalid = sorted(set().union(*(set(sequence) for _, sequence in records)) - set(DNA + "N"))
    if invalid:
        raise ValueError(f"Unsupported FASTA characters in {path}: {invalid}")
    return records


def encode_padded(records: list[tuple[str, str]], length: int | None = None) -> np.ndarray:
    maximum = max(map(lambda record: len(record[1]), records)) if length is None else length
    X = np.zeros((len(records), 4, maximum), dtype=np.int8)
    for example_idx, (_, sequence) in enumerate(records):
        if len(sequence) > maximum:
            raise ValueError(f"Sequence length {len(sequence)} exceeds requested width {maximum}")
        for position, base in enumerate(sequence):
            if base in DNA:
                X[example_idx, DNA.index(base), position] = 1
    return X


def sharded_order(records: list[tuple[str, str]], n_shards: int) -> list[tuple[str, str]]:
    return [record for shard in range(n_shards) for record in records[shard::n_shards]]


def parse_mode0(path: Path, records: list[tuple[str, str]], n_shards: int) -> list[np.ndarray]:
    expected = sharded_order(records, n_shards)
    parsed: dict[str, np.ndarray] = {}
    with path.open() as handle:
        for line_number, (raw, (identifier, sequence)) in enumerate(
            zip(handle, expected, strict=True), start=1
        ):
            fields = raw.rstrip("\n").split("\t", maxsplit=2)
            if len(fields) != 3 or fields[0] != identifier.split(maxsplit=1)[0]:
                raise ValueError(f"{path}:{line_number}: FASTA/score order mismatch")
            matrix = np.asarray(
                [[float(value) for value in row.split(",")] for row in fields[2].split(";") if row],
                dtype=np.float32,
            )
            if matrix.shape != (len(sequence), 4):
                raise ValueError(f"{path}:{line_number}: score shape {matrix.shape}")
            parsed[identifier] = matrix.sum(axis=1)
    if len(parsed) != len(records):
        raise ValueError(f"{path}: parsed {len(parsed):,}/{len(records):,} sequences")
    return [parsed[identifier] for identifier, _ in records]


def bh(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    result = np.full(len(pvalues), np.nan)
    valid = np.isfinite(pvalues)
    values = pvalues[valid]
    if not len(values):
        return result
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.minimum.accumulate((ranked * len(ranked) / np.arange(1, len(ranked) + 1))[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.minimum(adjusted, 1.0)
    result[np.flatnonzero(valid)] = restored
    return result


def read_cluster_metadata(path: Path) -> pd.DataFrame:
    metadata = pd.read_csv(path, sep="\t").rename(columns={
        "Representative_Motif": "representative_motif",
        "Representative_Motif_Gene_Symbol": "representative_gene",
        "Cluster_Size": "cluster_size",
        "Primary_Family": "primary_family",
        "Primary_Subfamily": "primary_subfamily",
        "Clustered_Motifs_Gene_Symbols": "clustered_gene_symbols",
    })
    return metadata


def write_onehot_fasta(X: np.ndarray, path: Path) -> None:
    """Write one-hot sequences with stable numeric identifiers for FIMO."""
    alphabet = np.asarray(list(DNA))
    with path.open("w") as handle:
        for example_idx, sequence in enumerate(X):
            known = sequence.sum(axis=0) > 0
            bases = np.full(sequence.shape[1], "N", dtype="<U1")
            bases[known] = alphabet[sequence[:, known].argmax(axis=0)]
            handle.write(f">{example_idx}\n{''.join(bases)}\n")


def scan_qvalue_hits(
    X: np.ndarray,
    motif_meme: Path,
    motif_names: list[str],
    qvalue: float,
    executable: Path,
    max_stored_scores: int,
    scan_dir: Path,
    n_jobs: int,
) -> pd.DataFrame:
    """Run official MEME FIMO independently per motif and combine the hits.

    FIMO treats motifs independently when calculating occurrence statistics.
    Separate invocations therefore preserve its q-value procedure while
    applying ``--max-stored-scores`` to one motif instead of the full motif
    database. This avoids both cross-motif memory pressure and approximate
    q-values caused by the shared occurrence cap.
    """
    fasta = scan_dir.parent / f"{scan_dir.name}.fa"
    write_onehot_fasta(X, fasta)
    scan_dir.mkdir(parents=True)

    def scan_one(item: tuple[int, str]) -> pd.DataFrame:
        motif_idx, motif_name = item
        motif_dir = scan_dir / f"motif_{motif_idx:04d}"
        command = [
            str(executable),
            "--verbosity", "2",
            "--motif", motif_name,
            "--oc", str(motif_dir),
            "--qv-thresh",
            "--thresh", str(qvalue),
            "--max-stored-scores", str(max_stored_scores),
            str(motif_meme),
            str(fasta),
        ]
        completed = subprocess.run(command, text=True, capture_output=True)
        if completed.returncode:
            raise RuntimeError(
                f"FIMO failed for motif {motif_name!r} with exit code "
                f"{completed.returncode}: {completed.stderr[-2000:]}"
            )
        warning_text = completed.stderr.lower()
        if any(message in warning_text for message in (
            "maximum number of stored scores",
            "max stored scores",
            "reported motifs may be incomplete",
        )):
            raise RuntimeError(
                f"FIMO reached --max-stored-scores for motif {motif_name!r}; "
                "its q-values would be approximate"
            )
        try:
            table = pd.read_csv(motif_dir / "fimo.tsv", sep="\t", comment="#")
        except pd.errors.EmptyDataError:
            table = pd.DataFrame()
        shutil.rmtree(motif_dir, ignore_errors=True)
        return table

    try:
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            tables = list(executor.map(scan_one, enumerate(motif_names)))
    finally:
        fasta.unlink(missing_ok=True)
        shutil.rmtree(scan_dir, ignore_errors=True)

    nonempty = [table for table in tables if not table.empty]
    hits = pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame()
    if hits.empty:
        result = pd.DataFrame(columns=[
            "motif_name", "motif_idx", "example_idx", "start", "end",
            "strand", "score", "p-value", "q-value",
        ])
    else:
        required = {
            "motif_id", "sequence_name", "start", "stop", "strand", "score",
            "p-value", "q-value",
        }
        missing = required - set(hits.columns)
        if missing:
            raise ValueError(f"FIMO output is missing columns: {sorted(missing)}")
        motif_to_idx = {name: index for index, name in enumerate(motif_names)}
        hits = hits.rename(columns={"motif_id": "motif_name", "stop": "end"})
        hits["motif_idx"] = hits.motif_name.map(motif_to_idx)
        if hits.motif_idx.isna().any():
            unknown = sorted(hits.loc[hits.motif_idx.isna(), "motif_name"].unique())
            raise ValueError(f"FIMO returned unknown motif identifiers: {unknown[:10]}")
        hits["motif_idx"] = hits.motif_idx.astype(int)
        hits["example_idx"] = pd.to_numeric(hits.sequence_name, errors="raise").astype(int)
        if not hits.example_idx.between(0, len(X) - 1).all():
            raise ValueError("FIMO returned an out-of-range sequence identifier")
        # Official FIMO coordinates are one-based and inclusive. Internally we
        # retain zero-based, half-open intervals to index attribution arrays.
        hits["start"] = hits.start.astype(int) - 1
        hits["end"] = hits.end.astype(int)
        result = hits[[
            "motif_name", "motif_idx", "example_idx", "start", "end",
            "strand", "score", "p-value", "q-value",
        ]].sort_values(["example_idx", "start", "motif_idx"], ignore_index=True)
    return result


def attributed_hit_batches(
    hits: pd.DataFrame,
    scores: list[np.ndarray] | np.ndarray,
    batch_size: int,
):
    """Yield attributed chunks from one whole-dataset FIMO scan."""
    for start in range(0, len(hits), batch_size):
        yield add_attribution(hits.iloc[start:start + batch_size].copy(), scores)


def add_attribution(hits: pd.DataFrame, scores: list[np.ndarray] | np.ndarray) -> pd.DataFrame:
    result = hits.copy()
    values = np.empty(len(result), dtype=np.float64)
    for index, row in enumerate(result.itertuples(index=False)):
        score = scores[int(row.example_idx)]
        values[index] = np.asarray(score[int(row.start):int(row.end)], dtype=float).sum()
    result["attribution"] = values
    result["attribution_sign"] = np.select(
        [values > 0, values < 0], ["positive", "negative"], default="zero"
    )
    result["attribution_magnitude"] = np.abs(values)
    return result


def alphagenome_inputs(args: argparse.Namespace) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    from tangermeme.ersatz import dinucleotide_shuffle
    from tangermeme.saliency import saliency
    from tangermeme_analysis import load_model, sample_and_encode

    device = torch.device("cuda")
    model, checkpoint = load_model(args.checkpoint, args.weights, device)
    sequence_length = int(checkpoint["config"]["sequence_length"])
    X, manifest = sample_and_encode(
        args.positive_fasta, args.negative_fasta, 1, sequence_length,
        args.seed, all_sequences=True,
    )
    attribution = torch.load(args.attributions, map_location="cpu", weights_only=True)
    if tuple(attribution.shape) != tuple(X.shape):
        raise ValueError(f"Attribution shape {tuple(attribution.shape)} != sequence shape {tuple(X.shape)}")
    audit = json.loads(args.attribution_audit.read_text())
    if audit.get("selected_method") != "saliency":
        raise ValueError("Current enrichment implementation expects saved AlphaGenome saliency")

    rng = np.random.default_rng(args.seed)
    selected: list[int] = []
    for label in (1, 0):
        indices = manifest.index[manifest.label == label].to_numpy()
        size = min(args.control_sequences_per_class, len(indices))
        selected.extend(rng.choice(indices, size=size, replace=False).tolist())
    X_selected = X[selected]
    shuffled = dinucleotide_shuffle(
        X_selected, n=1, random_state=args.seed + 10_000,
        allow_N=True, n_jobs=args.n_jobs,
    )[:, 0]
    control_attr = saliency(
        model, shuffled, target=0, batch_size=args.batch_size,
        gradient_correction=True, device=device,
    ).cpu().sum(dim=1).numpy()
    del model
    torch.cuda.empty_cache()
    return X.numpy(), manifest, attribution.sum(dim=1).numpy(), shuffled.numpy(), control_attr


def lsgkm_inputs(args: argparse.Namespace) -> tuple[np.ndarray, pd.DataFrame, list[np.ndarray], np.ndarray, list[np.ndarray]]:
    positive = read_fasta(args.positive_fasta)
    negative = read_fasta(args.negative_fasta)
    positive_scores = parse_mode0(args.positive_scores, positive, args.score_shards)
    negative_scores = parse_mode0(args.negative_scores, negative, args.score_shards)
    records = positive + negative
    manifest = pd.DataFrame({
        "example_idx": np.arange(len(records)),
        "sequence_id": [identifier for identifier, _ in records],
        "label": [1] * len(positive) + [0] * len(negative),
        "class_name": ["positive"] * len(positive) + ["negative"] * len(negative),
    })

    control_positive = read_fasta(args.positive_control_fasta)
    control_negative = read_fasta(args.negative_control_fasta)
    control_positive_scores = parse_mode0(
        args.positive_control_scores, control_positive, args.score_shards
    )
    control_negative_scores = parse_mode0(
        args.negative_control_scores, control_negative, args.score_shards
    )
    return (
        encode_padded(records), manifest, positive_scores + negative_scores,
        encode_padded(control_positive + control_negative),
        control_positive_scores + control_negative_scores,
    )


def derive_thresholds(
    control_hits: pd.DataFrame,
    motif_names: list[str],
    quantile: float,
    minimum_hits: int,
) -> pd.DataFrame:
    nonzero = control_hits.loc[control_hits.attribution_sign != "zero"].copy()
    global_thresholds = {
        sign: float(group.attribution_magnitude.quantile(quantile))
        for sign, group in nonzero.groupby("attribution_sign")
    }
    rows = []
    for motif in motif_names:
        for sign in ("positive", "negative"):
            values = nonzero.loc[
                (nonzero.motif_name == motif) & (nonzero.attribution_sign == sign),
                "attribution_magnitude",
            ]
            use_specific = len(values) >= minimum_hits
            threshold = (
                float(values.quantile(quantile)) if use_specific
                else global_thresholds.get(sign, np.nan)
            )
            rows.append({
                "motif_name": motif,
                "attribution_sign": sign,
                "control_hits": len(values),
                "control_quantile": quantile,
                "attribution_threshold": threshold,
                "threshold_source": "motif-specific" if use_specific else "pooled-fallback",
            })
    return pd.DataFrame(rows)


def collect_control_thresholds(
    fimo_hits: pd.DataFrame,
    scores: list[np.ndarray] | np.ndarray,
    motif_names: list[str],
    batch_size: int,
    quantile: float,
    minimum_hits: int,
) -> tuple[pd.DataFrame, int]:
    """Collect null-hit score distributions and derive empirical cutoffs."""
    values: dict[tuple[int, str], list[np.ndarray]] = {}
    pooled: dict[str, list[np.ndarray]] = {"positive": [], "negative": []}
    total = 0
    for hits in attributed_hit_batches(fimo_hits, scores, batch_size):
        total += len(hits)
        nonzero = hits.loc[hits.attribution_sign != "zero"]
        for (motif_idx, sign), group in nonzero.groupby(
            ["motif_idx", "attribution_sign"], sort=False
        ):
            observed = group.attribution_magnitude.to_numpy(dtype=np.float64, copy=True)
            values.setdefault((int(motif_idx), str(sign)), []).append(observed)
            pooled[str(sign)].append(observed)
    pooled_values = {
        sign: np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
        for sign, chunks in pooled.items()
    }
    rows = []
    for motif_idx, motif in enumerate(motif_names):
        for sign in ("positive", "negative"):
            chunks = values.get((motif_idx, sign), [])
            observed = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
            specific = len(observed) >= minimum_hits
            source = observed if specific else pooled_values[sign]
            rows.append({
                "motif_name": motif,
                "motif_idx": motif_idx,
                "attribution_sign": sign,
                "control_hits": len(observed),
                "control_quantile": quantile,
                "attribution_threshold": float(np.quantile(source, quantile)) if len(source) else np.nan,
                "threshold_source": "motif-specific" if specific else "pooled-fallback",
            })
    return pd.DataFrame(rows), total


def aggregate_real_hits(
    fimo_hits: pd.DataFrame,
    scores: list[np.ndarray] | np.ndarray,
    manifest: pd.DataFrame,
    motif_names: list[str],
    thresholds: pd.DataFrame,
    batch_size: int,
    hit_table_path: Path | None = None,
    curve_path: Path | None = None,
    curve_points: int = 50_000,
) -> dict[str, Any]:
    """Persist attributed FIMO hits and calculate downstream aggregates."""
    n_sequences, n_motifs = len(manifest), len(motif_names)
    ordered_manifest = manifest.set_index("example_idx").reindex(range(n_sequences))
    labels = ordered_manifest.label.to_numpy()
    class_names = ordered_manifest.class_name.to_numpy()
    sequence_ids = ordered_manifest.sequence_id.to_numpy()
    hit_counts = np.zeros((2, n_motifs), dtype=np.int64)
    sequence_counts = np.zeros((2, n_motifs), dtype=np.int64)
    passing_hit_counts = np.zeros((2, 2, n_motifs), dtype=np.int64)
    passing_sequence_counts = np.zeros((2, 2, n_motifs), dtype=np.int64)
    maximum = np.zeros((2, n_sequences, n_motifs), dtype=np.float32)
    threshold_matrix = np.full((2, n_motifs), np.nan, dtype=np.float64)
    sign_to_idx = {"positive": 0, "negative": 1}
    for row in thresholds.itertuples(index=False):
        threshold_matrix[sign_to_idx[row.attribution_sign], int(row.motif_idx)] = row.attribution_threshold

    total = 0
    attribution_chunks: list[np.ndarray] = []
    hit_handle = gzip.open(hit_table_path, "wt") if hit_table_path is not None else None
    wrote_header = False
    try:
        for hits in attributed_hit_batches(fimo_hits, scores, batch_size):
            total += len(hits)
            example_indices = hits.example_idx.to_numpy(dtype=int)
            hits["sequence_id"] = sequence_ids[example_indices]
            hits["label"] = labels[example_indices]
            hits["class_name"] = class_names[example_indices]
            attribution_chunks.append(hits.attribution.to_numpy(dtype=np.float32, copy=True))

            for label in (0, 1):
                class_idx = 1 - label
                selected = hits.loc[hits.label == label]
                if selected.empty:
                    continue
                hit_counts[class_idx] += np.bincount(
                    selected.motif_idx.to_numpy(dtype=int), minlength=n_motifs
                )
                present = selected[["example_idx", "motif_idx"]].drop_duplicates()
                sequence_counts[class_idx] += np.bincount(
                    present.motif_idx.to_numpy(dtype=int), minlength=n_motifs
                )

            hits["attribution_threshold"] = np.nan
            hits["passes_control"] = False
            nonzero_mask = hits.attribution_sign != "zero"
            if nonzero_mask.any():
                nonzero = hits.loc[nonzero_mask]
                sign_indices = nonzero.attribution_sign.map(sign_to_idx).to_numpy(dtype=int)
                motif_indices = nonzero.motif_idx.to_numpy(dtype=int)
                cutoffs = threshold_matrix[sign_indices, motif_indices]
                passes = np.isfinite(cutoffs) & (
                    nonzero.attribution_magnitude.to_numpy() >= cutoffs
                )
                hits.loc[nonzero_mask, "attribution_threshold"] = cutoffs
                hits.loc[nonzero_mask, "passes_control"] = passes

                for sign, sign_idx in sign_to_idx.items():
                    signed = hits.loc[hits.attribution_sign == sign]
                    if signed.empty:
                        continue
                    grouped = signed.groupby(
                        ["example_idx", "motif_idx"], sort=False
                    ).attribution_magnitude.max()
                    coordinates = np.asarray(grouped.index.tolist(), dtype=int)
                    maximum[sign_idx, coordinates[:, 0], coordinates[:, 1]] = grouped.to_numpy(
                        dtype=np.float32
                    )
                    passing = signed.loc[signed.passes_control]
                    for label in (0, 1):
                        class_idx = 1 - label
                        selected = passing.loc[passing.label == label]
                        if selected.empty:
                            continue
                        passing_hit_counts[class_idx, sign_idx] += np.bincount(
                            selected.motif_idx.to_numpy(dtype=int), minlength=n_motifs
                        )
                        present = selected[["example_idx", "motif_idx"]].drop_duplicates()
                        passing_sequence_counts[class_idx, sign_idx] += np.bincount(
                            present.motif_idx.to_numpy(dtype=int), minlength=n_motifs
                        )

            if hit_handle is not None:
                columns = [
                    "motif_name", "motif_idx", "example_idx", "sequence_id",
                    "label", "class_name", "start", "end", "strand", "score",
                    "p-value", "q-value", "attribution", "attribution_sign",
                    "attribution_magnitude", "attribution_threshold", "passes_control",
                ]
                hits.to_csv(
                    hit_handle, sep="\t", index=False, columns=columns,
                    header=not wrote_header,
                )
                wrote_header = True
    finally:
        if hit_handle is not None:
            hit_handle.close()

    if curve_path is not None:
        ordered = np.sort(
            np.concatenate(attribution_chunks) if attribution_chunks else np.empty(0, dtype=np.float32)
        )
        n = len(ordered)
        if n:
            indices = np.unique(
                np.linspace(0, n - 1, num=min(n, curve_points), dtype=np.int64)
            )
            curve = pd.DataFrame({
                "rank": indices + 1,
                "fraction": indices / max(1, n - 1),
                "attribution": ordered[indices],
                "total_hits": n,
            })
        else:
            curve = pd.DataFrame(columns=["rank", "fraction", "attribution", "total_hits"])
        curve.to_csv(curve_path, sep="\t", index=False)
    return {
        "total_hits": total,
        "hit_counts": hit_counts,
        "sequence_counts": sequence_counts,
        "passing_hit_counts": passing_hit_counts,
        "passing_sequence_counts": passing_sequence_counts,
        "maximum": maximum,
        "labels": labels,
    }


def enrichment_from_aggregates(
    aggregates: dict[str, Any],
    thresholds: pd.DataFrame,
    motif_names: list[str],
    fdr: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = aggregates["labels"]
    n_positive, n_negative = int((labels == 1).sum()), int((labels == 0).sum())
    raw_rows, attributed_rows = [], []
    threshold_lookup = thresholds.set_index(["motif_idx", "attribution_sign"])
    for motif_idx, motif in enumerate(motif_names):
        positive_sequences = int(aggregates["sequence_counts"][0, motif_idx])
        negative_sequences = int(aggregates["sequence_counts"][1, motif_idx])
        odds, pvalue = fisher_exact([
            [positive_sequences, n_positive - positive_sequences],
            [negative_sequences, n_negative - negative_sequences],
        ])
        raw_rows.append({
            "motif_name": motif,
            "positive_hits": int(aggregates["hit_counts"][0, motif_idx]),
            "negative_hits": int(aggregates["hit_counts"][1, motif_idx]),
            "positive_sequences": positive_sequences,
            "negative_sequences": negative_sequences,
            "positive_sequence_fraction": positive_sequences / n_positive,
            "negative_sequence_fraction": negative_sequences / n_negative,
            "odds_ratio_positive_vs_negative": odds,
            "pvalue": pvalue,
        })
        for sign_idx, sign in enumerate(("positive", "negative")):
            positive_passing = int(aggregates["passing_sequence_counts"][0, sign_idx, motif_idx])
            negative_passing = int(aggregates["passing_sequence_counts"][1, sign_idx, motif_idx])
            odds, pvalue = fisher_exact([
                [positive_passing, n_positive - positive_passing],
                [negative_passing, n_negative - negative_passing],
            ])
            # Cast away from the float32 aggregate before the tie correction.
            # Sparse motif vectors contain many exact zeros; at test-set scale,
            # float32 rounding can make SciPy's asymptotic tie variance slightly
            # negative and yield a spurious NaN p-value.
            positive_values = aggregates["maximum"][
                sign_idx, labels == 1, motif_idx
            ].astype(np.float64, copy=False)
            negative_values = aggregates["maximum"][
                sign_idx, labels == 0, motif_idx
            ].astype(np.float64, copy=False)
            if (
                np.all(positive_values == positive_values[0])
                and np.all(negative_values == negative_values[0])
                and positive_values[0] == negative_values[0]
            ):
                continuous_statistic = n_positive * n_negative / 2
                continuous_pvalue = 1.0
            else:
                continuous = mannwhitneyu(
                    positive_values, negative_values, alternative="two-sided"
                )
                continuous_statistic = float(continuous.statistic)
                continuous_pvalue = float(continuous.pvalue)
                if not np.isfinite(continuous_pvalue):
                    raise RuntimeError(
                        f"Non-finite Mann-Whitney p-value for {motif!r}, sign {sign!r}"
                    )
            threshold = threshold_lookup.loc[(motif_idx, sign)]
            attributed_rows.append({
                "motif_name": motif,
                "attribution_sign": sign,
                "attribution_threshold": threshold.attribution_threshold,
                "threshold_source": threshold.threshold_source,
                "control_hits": int(threshold.control_hits),
                "positive_passing_hits": int(aggregates["passing_hit_counts"][0, sign_idx, motif_idx]),
                "negative_passing_hits": int(aggregates["passing_hit_counts"][1, sign_idx, motif_idx]),
                "positive_passing_sequences": positive_passing,
                "negative_passing_sequences": negative_passing,
                "positive_passing_fraction": positive_passing / n_positive,
                "negative_passing_fraction": negative_passing / n_negative,
                "thresholded_odds_ratio_positive_vs_negative": odds,
                "thresholded_pvalue": pvalue,
                "positive_median_max_attribution": float(np.median(positive_values)),
                "negative_median_max_attribution": float(np.median(negative_values)),
                "continuous_rank_biserial": 2 * continuous_statistic / (n_positive * n_negative) - 1,
                "continuous_pvalue": continuous_pvalue,
            })
    raw = pd.DataFrame(raw_rows)
    raw["adjusted_pvalue"] = bh(raw.pvalue.to_numpy())
    raw["significant"] = raw.adjusted_pvalue <= fdr
    attributed = pd.DataFrame(attributed_rows)
    attributed["thresholded_adjusted_pvalue"] = bh(attributed.thresholded_pvalue.to_numpy())
    attributed["continuous_adjusted_pvalue"] = bh(attributed.continuous_pvalue.to_numpy())
    attributed["thresholded_significant"] = attributed.thresholded_adjusted_pvalue <= fdr
    attributed["continuous_significant"] = attributed.continuous_adjusted_pvalue <= fdr
    return (
        raw.sort_values(["significant", "adjusted_pvalue"], ascending=[False, True]),
        attributed.sort_values(
            ["thresholded_significant", "thresholded_adjusted_pvalue"],
            ascending=[False, True],
        ),
    )


def raw_enrichment(hits: pd.DataFrame, manifest: pd.DataFrame, fdr: float) -> pd.DataFrame:
    n_positive = int((manifest.label == 1).sum())
    n_negative = int((manifest.label == 0).sum())
    rows = []
    for motif, group in hits.groupby("motif_name", sort=True):
        positive_sequences = group.loc[group.label == 1, "example_idx"].nunique()
        negative_sequences = group.loc[group.label == 0, "example_idx"].nunique()
        odds, pvalue = fisher_exact([
            [positive_sequences, n_positive - positive_sequences],
            [negative_sequences, n_negative - negative_sequences],
        ])
        rows.append({
            "motif_name": motif,
            "positive_hits": int((group.label == 1).sum()),
            "negative_hits": int((group.label == 0).sum()),
            "positive_sequences": positive_sequences,
            "negative_sequences": negative_sequences,
            "positive_sequence_fraction": positive_sequences / n_positive,
            "negative_sequence_fraction": negative_sequences / n_negative,
            "odds_ratio_positive_vs_negative": odds,
            "pvalue": pvalue,
        })
    result = pd.DataFrame(rows)
    result["adjusted_pvalue"] = bh(result.pvalue.to_numpy())
    result["significant"] = result.adjusted_pvalue <= fdr
    return result.sort_values(["significant", "adjusted_pvalue"], ascending=[False, True])


def attribution_enrichment(
    hits: pd.DataFrame,
    manifest: pd.DataFrame,
    fdr: float,
) -> pd.DataFrame:
    n_positive = int((manifest.label == 1).sum())
    n_negative = int((manifest.label == 0).sum())
    rows = []
    for (motif, sign), group in hits.loc[hits.attribution_sign != "zero"].groupby(
        ["motif_name", "attribution_sign"], sort=True
    ):
        passing = group.loc[group.passes_control]
        positive_sequences = passing.loc[passing.label == 1, "example_idx"].nunique()
        negative_sequences = passing.loc[passing.label == 0, "example_idx"].nunique()
        odds, pvalue = fisher_exact([
            [positive_sequences, n_positive - positive_sequences],
            [negative_sequences, n_negative - negative_sequences],
        ])

        per_sequence = group.groupby("example_idx").attribution_magnitude.max()
        positive_values = np.zeros(n_positive, dtype=float)
        negative_values = np.zeros(n_negative, dtype=float)
        positive_index = manifest.loc[manifest.label == 1, "example_idx"].to_numpy()
        negative_index = manifest.loc[manifest.label == 0, "example_idx"].to_numpy()
        positive_values[:] = per_sequence.reindex(positive_index, fill_value=0).to_numpy()
        negative_values[:] = per_sequence.reindex(negative_index, fill_value=0).to_numpy()
        continuous = mannwhitneyu(positive_values, negative_values, alternative="two-sided")
        rank_biserial = 2 * float(continuous.statistic) / (n_positive * n_negative) - 1
        rows.append({
            "motif_name": motif,
            "attribution_sign": sign,
            "attribution_threshold": group.attribution_threshold.iloc[0],
            "threshold_source": group.threshold_source.iloc[0],
            "control_hits": int(group.control_hits.iloc[0]),
            "positive_passing_hits": int(((passing.label == 1)).sum()),
            "negative_passing_hits": int(((passing.label == 0)).sum()),
            "positive_passing_sequences": positive_sequences,
            "negative_passing_sequences": negative_sequences,
            "positive_passing_fraction": positive_sequences / n_positive,
            "negative_passing_fraction": negative_sequences / n_negative,
            "thresholded_odds_ratio_positive_vs_negative": odds,
            "thresholded_pvalue": pvalue,
            "positive_median_max_attribution": float(np.median(positive_values)),
            "negative_median_max_attribution": float(np.median(negative_values)),
            "continuous_rank_biserial": rank_biserial,
            "continuous_pvalue": float(continuous.pvalue),
        })
    result = pd.DataFrame(rows)
    result["thresholded_adjusted_pvalue"] = bh(result.thresholded_pvalue.to_numpy())
    result["continuous_adjusted_pvalue"] = bh(result.continuous_pvalue.to_numpy())
    result["thresholded_significant"] = result.thresholded_adjusted_pvalue <= fdr
    result["continuous_significant"] = result.continuous_adjusted_pvalue <= fdr
    return result.sort_values(
        ["thresholded_significant", "thresholded_adjusted_pvalue"],
        ascending=[False, True],
    )


def attach_metadata(table: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table["representative_motif"] = table.motif_name.str.split().str[0]
    columns = [
        "representative_motif", "representative_gene", "cluster_size",
        "primary_family", "primary_subfamily", "clustered_gene_symbols",
    ]
    return table.merge(metadata[columns], on="representative_motif", how="left", validate="many_to_one")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> None:
    args = parse_args()
    validate_args(args)
    started = time.time()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    parent = args.output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{args.output_dir.name}.", dir=parent))
    try:
        if args.architecture == "alphagenome":
            X, manifest, scores, X_control, control_scores = alphagenome_inputs(args)
        else:
            X, manifest, scores, X_control, control_scores = lsgkm_inputs(args)

        motif_names = list(read_meme(str(args.motif_meme)).keys())
        control_fimo_hits = scan_qvalue_hits(
            X_control,
            args.motif_meme,
            motif_names,
            args.fimo_qvalue,
            args.fimo_executable,
            args.fimo_max_stored_scores,
            work / "fimo_control",
            args.n_jobs,
        )
        thresholds, n_control_hits = collect_control_thresholds(
            control_fimo_hits,
            control_scores,
            motif_names,
            args.scan_batch_size,
            args.control_quantile,
            args.minimum_control_hits,
        )
        real_fimo_hits = scan_qvalue_hits(
            X,
            args.motif_meme,
            motif_names,
            args.fimo_qvalue,
            args.fimo_executable,
            args.fimo_max_stored_scores,
            work / "fimo_real",
            args.n_jobs,
        )
        aggregates = aggregate_real_hits(
            real_fimo_hits,
            scores,
            manifest,
            motif_names,
            thresholds,
            args.scan_batch_size,
            hit_table_path=work / "fimo_attribution_hits.tsv.gz",
            curve_path=work / "fimo_attribution_curve.tsv",
        )

        cluster_metadata = read_cluster_metadata(args.motif_metadata)
        raw, attributed = enrichment_from_aggregates(
            aggregates, thresholds, motif_names, args.enrichment_fdr
        )
        raw = attach_metadata(raw, cluster_metadata)
        attributed = attach_metadata(attributed, cluster_metadata)
        thresholds = attach_metadata(thresholds, cluster_metadata)

        manifest.to_csv(work / "manifest.tsv", sep="\t", index=False)
        thresholds.to_csv(work / "control_attribution_thresholds.tsv", sep="\t", index=False)
        raw.to_csv(work / "motif_sequence_enrichment.tsv", sep="\t", index=False)
        attributed.to_csv(work / "motif_attribution_enrichment.tsv", sep="\t", index=False)

        metadata = {
            "architecture": args.architecture,
            "task": args.task,
            "class_semantics": CLASS_SEMANTICS[args.task],
            "method": "MEME FIMO q-value-filtered motif scanning plus attribution summed across each motif hit",
            "parameters": {
                "fimo_qvalue": args.fimo_qvalue,
                "fimo_qvalue_scope": "BH-based FIMO q-values calculated independently per motif across scanned positions",
                "fimo_max_stored_scores": args.fimo_max_stored_scores,
                "control_quantile": args.control_quantile,
                "minimum_control_hits": args.minimum_control_hits,
                "enrichment_fdr": args.enrichment_fdr,
                "control_sequences_per_class": (
                    args.control_sequences_per_class if args.architecture == "alphagenome" else None
                ),
                "seed": args.seed,
            },
            "counts": {
                "test_sequences": len(manifest),
                "positive_sequences": int((manifest.label == 1).sum()),
                "negative_sequences": int((manifest.label == 0).sum()),
                "fimo_hits": int(aggregates["total_hits"]),
                "control_fimo_hits": int(n_control_hits),
                "attribution_supported_hits": int(aggregates["passing_hit_counts"].sum()),
                "raw_enriched_motifs": int(raw.significant.sum()),
                "thresholded_attribution_enriched_motif_signs": int(attributed.thresholded_significant.sum()),
                "continuous_attribution_enriched_motif_signs": int(attributed.continuous_significant.sum()),
            },
            "inference_units": {
                "raw_enrichment": "sequence-level motif presence; two-sided Fisher exact test",
                "thresholded_attribution_enrichment": "sequence-level presence of a control-passing motif hit; two-sided Fisher exact test",
                "continuous_attribution_enrichment": "per-sequence maximum signed-magnitude motif attribution (zero if absent); two-sided Mann-Whitney U",
                "multiple_testing": "Benjamini-Hochberg within each output family",
                "fimo_hit_filter": "FIMO q-value threshold; q-values are calculated independently for each motif",
            },
            "inputs": {
                "positive_fasta": str(args.positive_fasta),
                "negative_fasta": str(args.negative_fasta),
                "motif_meme": str(args.motif_meme),
                "motif_metadata": str(args.motif_metadata),
            },
            "checksums": {
                "positive_fasta": sha256(args.positive_fasta),
                "negative_fasta": sha256(args.negative_fasta),
                "motif_meme": sha256(args.motif_meme),
                "motif_metadata": sha256(args.motif_metadata),
            },
            "software": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "torch": torch.__version__,
                "fimo": subprocess.run(
                    [str(args.fimo_executable), "--version"],
                    text=True, capture_output=True, check=True,
                ).stdout.strip(),
            },
            "elapsed_seconds": time.time() - started,
        }
        write_json(work / "metadata.json", metadata)
        if args.output_dir.exists():
            shutil.rmtree(args.output_dir)
        work.replace(args.output_dir)
        print(json.dumps(metadata, indent=2, sort_keys=True))
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
