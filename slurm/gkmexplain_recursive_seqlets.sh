#!/usr/bin/env bash
## Call recursive seqlets from existing GKMExplain contributions; CPU only.
#SBATCH --job-name=gkm_recursive
#SBATCH --chdir=/work/zarazuanav/workspace/repos/ccre-classification
#SBATCH --output=/work/zarazuanav/workspace/repos/ccre-classification/slurmlogs/gkm_recursive.%A_%a.out
#SBATCH --error=/work/zarazuanav/workspace/repos/ccre-classification/slurmlogs/gkm_recursive.%A_%a.err
#SBATCH --mail-user=zarazuanav@uni-potsdam.de
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-2%2
set -euo pipefail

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
output="results/${task}/GRCh38/ls-gkm/real/gkmexplain_recursive/through_chrX"

"${CONDA_PREFIX}/bin/python" src/build_gkmexplain_recursive_seqlets.py \
  --task "${task}" \
  --positive-fasta "${root}/test_pos.fa" \
  --negative-fasta "${root}/test_neg.fa" \
  --positive-scores "${raw}/test_pos_mode0.txt" \
  --negative-scores "${raw}/test_neg_mode0.txt" \
  --motif-meme data/motifs/hocomoco14/H14CORE-CLUSTERED.meme \
  --motif-metadata data/motifs/hocomoco14/cluster_list.tsv \
  --output-dir "${output}" \
  --score-shards 8 \
  --threshold 0.01 \
  --min-length 4 \
  --max-length 25 \
  --tomtom-pvalue 0.05 \
  --max-candidate-sites 30000 \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --overwrite
