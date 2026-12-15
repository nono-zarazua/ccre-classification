#!/usr/bin/env python3
"""Call and annotate recursive seqlets from existing GKMExplain mode-0 scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import tangermeme
from tangermeme.annotate import annotate_seqlets
from tangermeme.io import read_meme
from tangermeme.seqlet import recursive_seqlets


DNA = "ACGT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("evn", "svn", "evs"), required=True)
    parser.add_argument("--positive-fasta", type=Path, required=True)
    parser.add_argument("--negative-fasta", type=Path, required=True)
    parser.add_argument("--positive-scores", type=Path, required=True)
    parser.add_argument("--negative-scores", type=Path, required=True)
    parser.add_argument("--motif-meme", type=Path, required=True)
    parser.add_argument("--motif-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-shards", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--min-length", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=25)
    parser.add_argument("--tomtom-pvalue", type=float, default=0.05)
    parser.add_argument("--max-candidate-sites", type=int, default=30_000)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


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
                identifier = line[1:].strip()
                parts = []
            elif identifier is None:
                raise ValueError(f"{path}:{line_number}: sequence before header")
            else:
                parts.append(line)
    if identifier is not None:
        records.append((identifier, "".join(parts).upper()))
    if not records:
        raise ValueError(f"No FASTA records in {path}")
    for identifier, sequence in records:
        invalid = sorted(set(sequence) - set(DNA))
        if invalid:
            raise ValueError(f"Non-ACGT bases {invalid} in {identifier}")
    return records


def sharded_order(records: list[tuple[str, str]], n_shards: int) -> list[tuple[str, str]]:
    return [record for shard in range(n_shards) for record in records[shard::n_shards]]


def parse_mode0(
    path: Path, records: list[tuple[str, str]], n_shards: int
) -> tuple[np.ndarray, list[np.ndarray]]:
    expected = sharded_order(records, n_shards)
    parsed: dict[str, tuple[float, np.ndarray]] = {}
    with path.open() as handle:
        for line_number, (raw, (identifier, sequence)) in enumerate(
            zip(handle, expected, strict=True), start=1
        ):
            fields = raw.rstrip("\n").split("\t", maxsplit=2)
            if len(fields) != 3:
                raise ValueError(f"{path}:{line_number}: expected three fields")
            if fields[0] != identifier.split(maxsplit=1)[0]:
                raise ValueError(f"{path}:{line_number}: FASTA order mismatch")
            matrix = np.asarray(
                [[float(value) for value in row.split(",")] for row in fields[2].split(";") if row],
                dtype=np.float32,
            )
            if matrix.shape != (len(sequence), 4):
                raise ValueError(f"{path}:{line_number}: invalid matrix shape {matrix.shape}")
            parsed[identifier] = (float(fields[1]), matrix.sum(axis=1))
    if len(parsed) != len(records):
        raise ValueError(f"{path}: parsed {len(parsed):,}/{len(records):,} records")
    return (
        np.asarray([parsed[identifier][0] for identifier, _ in records], dtype=np.float64),
        [parsed[identifier][1] for identifier, _ in records],
    )


def one_hot(sequence: str) -> np.ndarray:
    result = np.zeros((4, len(sequence)), dtype=np.int8)
    for index, base in enumerate(sequence):
        result[DNA.index(base), index] = 1
    return result


def overlaps(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    return any(start < other_end and other_start < end for other_start, other_end in intervals)


def call_recursive(
    scores: torch.Tensor,
    X: torch.Tensor,
    threshold: float,
    min_length: int,
    max_length: int,
) -> pd.DataFrame:
    kwargs = {
        "threshold": threshold,
        "min_seqlet_len": min_length,
        "max_seqlet_len": max_length,
        "additional_flanks": 0,
    }
    positive = recursive_seqlets(scores, **kwargs).copy()
    negative = recursive_seqlets(-scores, **kwargs).copy()
    negative["attribution"] = -negative["attribution"]
    positive_intervals = {
        int(example_idx): list(zip(group.start.astype(int), group.end.astype(int)))
        for example_idx, group in positive.groupby("example_idx")
    }
    negative = negative.loc[
        [
            not overlaps(
                int(row.start), int(row.end),
                positive_intervals.get(int(row.example_idx), []),
            )
            for row in negative.itertuples(index=False)
        ]
    ]
    result = pd.concat((positive, negative), ignore_index=True, sort=False)
    result = result.loc[:, ["example_idx", "start", "end", "attribution"]].copy()
    result = result.astype(
        {"example_idx": "int64", "start": "int64", "end": "int64", "attribution": "float64"}
    )
    result["sign"] = np.where(result.attribution > 0, "positive", "negative")
    result["absolute_attribution"] = result.attribution.abs()
    known = X.sum(dim=1) > 0
    result["known_fraction"] = [
        float(known[int(row.example_idx), int(row.start):int(row.end)].float().mean())
        for row in result.itertuples(index=False)
    ]
    return result.loc[result.known_fraction == 1.0].reset_index(drop=True)


def annotate(
    X: torch.Tensor,
    seqlets: pd.DataFrame,
    motif_meme: Path,
    motif_metadata: Path,
    pvalue_threshold: float,
    n_jobs: int,
) -> pd.DataFrame:
    motifs = list(read_meme(str(motif_meme)).keys())
    coordinates = seqlets[["example_idx", "start", "end"]].astype("int64")
    indices, pvalues = annotate_seqlets(
        X, coordinates, str(motif_meme), n_nearest=1, n_jobs=n_jobs
    )
    result = seqlets.copy()
    result["motif_index"] = indices[:, 0].cpu().numpy().astype(int)
    result["tomtom_pvalue"] = pvalues[:, 0].cpu().numpy()
    accepted = (result.motif_index >= 0) & (result.tomtom_pvalue <= pvalue_threshold)
    result["motif"] = pd.NA
    result.loc[accepted, "motif"] = [motifs[index] for index in result.loc[accepted, "motif_index"]]
    metadata = pd.read_csv(motif_metadata, sep="\t").rename(
        columns={
            "Representative_Motif": "representative_motif",
            "Representative_Motif_Gene_Symbol": "representative_gene",
            "Cluster_Size": "cluster_size",
            "Primary_Family": "primary_family",
            "Primary_Subfamily": "primary_subfamily",
            "Clustered_Motifs_Gene_Symbols": "clustered_gene_symbols",
        }
    )
    result["representative_motif"] = result.motif.str.split().str[0]
    result = result.merge(
        metadata[[
            "representative_motif", "representative_gene", "cluster_size",
            "primary_family", "primary_subfamily", "clustered_gene_symbols",
        ]],
        on="representative_motif", how="left", validate="many_to_one",
    )
    return result


def cap_candidates(seqlets: pd.DataFrame, maximum: int) -> pd.DataFrame:
    groups = list(seqlets.groupby(["class_name", "sign"], sort=True))
    if len(seqlets) <= maximum:
        selected = seqlets.copy()
    else:
        quota = maximum // len(groups)
        selected = pd.concat([group.nlargest(quota, "absolute_attribution") for _, group in groups])
        remaining = maximum - len(selected)
        if remaining:
            selected = pd.concat((
                selected,
                seqlets.loc[~seqlets.index.isin(selected.index)].nlargest(
                    remaining, "absolute_attribution"
                ),
            ))
    selected = selected.nlargest(maximum, "absolute_attribution").reset_index(drop=True)
    selected.insert(0, "candidate_id", np.arange(len(selected), dtype=int))
    selected.insert(0, "site_id", "candidate:" + selected.candidate_id.astype(str))
    selected.insert(1, "site_type", "candidate")
    return selected


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    for path in (
        args.positive_fasta, args.negative_fasta, args.positive_scores,
        args.negative_scores, args.motif_meme, args.motif_metadata,
    ):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty input: {path}")
    started = time.time()
    outputs = ["manifest.tsv", "recursive_seqlets.tsv", "candidate_windows.tsv", "motif_annotation_summary.tsv", "audit.json", "metadata.json"]
    existing = [args.output_dir / name for name in outputs if (args.output_dir / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"Output exists: {existing[0]}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".gkm_recursive.", dir=args.output_dir))
    try:
        class_inputs = (
            ("positive", 1, args.positive_fasta, args.positive_scores),
            ("negative", 0, args.negative_fasta, args.negative_scores),
        )
        loaded: list[tuple[str, int, list[tuple[str, str]], np.ndarray, list[np.ndarray]]] = []
        maximum_length = 0
        for class_name, label, fasta, score_path in class_inputs:
            records = read_fasta(fasta)
            predictions, scores = parse_mode0(score_path, records, args.score_shards)
            loaded.append((class_name, label, records, predictions, scores))
            maximum_length = max(maximum_length, max(map(len, (sequence for _, sequence in records))))
        n_examples = sum(len(item[2]) for item in loaded)
        X = np.zeros((n_examples, 4, maximum_length), dtype=np.int8)
        S = np.zeros((n_examples, maximum_length), dtype=np.float32)
        manifest_rows: list[dict[str, Any]] = []
        offset = 0
        for class_name, label, records, predictions, scores in loaded:
            for local_idx, ((identifier, sequence), prediction, contribution) in enumerate(
                zip(records, predictions, scores, strict=True)
            ):
                left = (maximum_length - len(sequence)) // 2
                right = left + len(sequence)
                example_idx = offset + local_idx
                X[example_idx, :, left:right] = one_hot(sequence)
                S[example_idx, left:right] = contribution
                manifest_rows.append({
                    "example_idx": example_idx,
                    "class_example_idx": local_idx,
                    "class_name": class_name,
                    "label": label,
                    "sequence_id": identifier,
                    "length": len(sequence),
                    "left_padding": left,
                    "native_score": float(prediction),
                })
            offset += len(records)
        manifest = pd.DataFrame(manifest_rows)
        X_tensor = torch.from_numpy(X)
        seqlets = call_recursive(
            torch.from_numpy(S), X_tensor, args.threshold, args.min_length, args.max_length
        )
        seqlets = annotate(
            X_tensor, seqlets, args.motif_meme, args.motif_metadata,
            args.tomtom_pvalue, args.n_jobs,
        )
        seqlets = seqlets.merge(manifest, on="example_idx", how="left", validate="many_to_one")
        seqlets["padded_start"] = seqlets.start
        seqlets["padded_end"] = seqlets.end
        seqlets["start"] = seqlets.padded_start - seqlets.left_padding
        seqlets["end"] = seqlets.padded_end - seqlets.left_padding
        seqlets["width"] = seqlets.end - seqlets.start
        if not ((seqlets.start >= 0) & (seqlets.end <= seqlets.length)).all():
            raise RuntimeError("Recursive seqlet coordinate mapping escaped an original sequence")
        seqlets = seqlets.rename(columns={"example_idx": "global_example_idx"})
        seqlets["example_idx"] = seqlets["class_example_idx"].astype(int)
        seqlets.insert(0, "screen_seqlet_id", np.arange(len(seqlets), dtype=int))
        candidates = cap_candidates(seqlets, args.max_candidate_sites)
        motif_summary = (
            seqlets.loc[seqlets.motif.notna()]
            .groupby(["motif", "representative_gene", "sign"], dropna=False)
            .agg(
                n_sites=("motif", "size"),
                n_sequences=("example_idx", "nunique"),
                mean_attribution=("attribution", "mean"),
                median_attribution=("attribution", "median"),
                total_attribution=("attribution", "sum"),
            )
            .reset_index()
            .sort_values("n_sites", ascending=False)
        )
        manifest.to_csv(work / "manifest.tsv", sep="\t", index=False)
        seqlets.to_csv(work / "recursive_seqlets.tsv", sep="\t", index=False)
        candidates.to_csv(work / "candidate_windows.tsv", sep="\t", index=False)
        motif_summary.to_csv(work / "motif_annotation_summary.tsv", sep="\t", index=False)
        audit = {
            "n_sequences": len(manifest),
            "recursive_seqlets": len(seqlets),
            "annotated_seqlets": int(seqlets.motif.notna().sum()),
            "candidate_sites": len(candidates),
            "candidate_sequences": candidates.example_idx.nunique(),
            "candidate_strata": {
                f"{class_name}:{sign}": len(group)
                for (class_name, sign), group in candidates.groupby(["class_name", "sign"])
            },
            "requires_gpu": False,
        }
        with (work / "audit.json").open("w") as handle:
            json.dump(audit, handle, indent=2, sort_keys=True); handle.write("\n")
        metadata = {
            "task": args.task,
            "method": "GKMExplain mode-0 contributions + Tangermeme recursive_seqlets and annotate_seqlets",
            "parameters": {
                "score_shards": args.score_shards,
                "threshold": args.threshold,
                "min_length": args.min_length,
                "max_length": args.max_length,
                "tomtom_pvalue": args.tomtom_pvalue,
                "max_candidate_sites": args.max_candidate_sites,
            },
            "inputs": {
                name: {"path": str(path), "sha256": sha256(path)}
                for name, path in {
                    "positive_fasta": args.positive_fasta,
                    "negative_fasta": args.negative_fasta,
                    "positive_scores": args.positive_scores,
                    "negative_scores": args.negative_scores,
                    "motif_meme": args.motif_meme,
                    "motif_metadata": args.motif_metadata,
                }.items()
            },
            "software": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__, "pandas": pd.__version__,
                "torch": torch.__version__, "tangermeme": tangermeme.__version__,
            },
            "slurm": {key: os.environ.get(key) for key in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID")},
            "elapsed_seconds": time.time() - started,
        }
        with (work / "metadata.json").open("w") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True); handle.write("\n")
        for name in outputs:
            destination = args.output_dir / name
            if destination.exists(): destination.unlink()
            (work / name).replace(destination)
        print(json.dumps({"audit": audit, "elapsed_seconds": metadata["elapsed_seconds"]}, indent=2))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
