#!/usr/bin/env bash
## Motif-first, attribution-aware enrichment from existing GKMExplain scores.
#SBATCH --job-name=gkm_motif_enrich
#SBATCH --chdir=/work/zarazuanav/workspace/repos/ccre-classification
#SBATCH --output=/work/zarazuanav/workspace/repos/ccre-classification/slurmlogs/gkm_motif_enrich.%A_%a.out
#SBATCH --error=/work/zarazuanav/workspace/repos/ccre-classification/slurmlogs/gkm_motif_enrich.%A_%a.err
#SBATCH --mail-user=zarazuanav@uni-potsdam.de
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-2%3
set -euo pipefail
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
FIMO_MAX_STORED_SCORES="${FIMO_MAX_STORED_SCORES:-100000}"

module load lang/Miniforge3/24.1.2-0
set +u
source activate alphagenome
set -u

tasks=(evn svn evs)
task_id="${SLURM_ARRAY_TASK_ID}"
(( task_id >= 0 && task_id < ${#tasks[@]} )) || { echo "ERROR: task must be 0-2" >&2; exit 1; }
task="${tasks[task_id]}"
root="data/processed/${task}/GRCh38/real"
raw="predictions/${task}/GRCh38/ls-gkm/real/gkmexplain/through_chrX"

"${CONDA_PREFIX}/bin/python" src/motif_attribution_enrichment.py \
  --architecture ls-gkm \
  --task "${task}" \
  --positive-fasta "${root}/test_pos.fa" \
  --negative-fasta "${root}/test_neg.fa" \
  --positive-scores "${raw}/test_pos_mode0.txt" \
  --negative-scores "${raw}/test_neg_mode0.txt" \
  --positive-control-fasta "${raw}/test_pos_dinucleotide_shuffled.fa" \
  --negative-control-fasta "${raw}/test_neg_dinucleotide_shuffled.fa" \
  --positive-control-scores "${raw}/test_pos_null_mode0.txt" \
  --negative-control-scores "${raw}/test_neg_null_mode0.txt" \
  --motif-meme data/motifs/hocomoco14/H14CORE-CLUSTERED.meme \
  --motif-metadata data/motifs/hocomoco14/cluster_list.tsv \
  --output-dir "results/${task}/GRCh38/ls-gkm/real/motif_enrichment/through_chrX" \
  --fimo-qvalue 0.05 \
  --fimo-executable /home/zarazuanav/.conda/envs/meme-suite/bin/fimo \
  --fimo-max-stored-scores "${FIMO_MAX_STORED_SCORES}" \
  --control-quantile 0.95 \
  --minimum-control-hits 20 \
  --enrichment-fdr 0.05 \
  --score-shards 8 \
  --scan-batch-size 100000 \
  --seed 42 \
  --overwrite
