#!/usr/bin/env bash
## Ablate final-model GkmExplain seqlets and rescore with LS-GKM.
#SBATCH --job-name=gkm_ablation
#SBATCH --chdir=/work/zarazuanav/workspace/repos/ccre-classification
#SBATCH --output=/work/zarazuanav/workspace/repos/ccre-classification/slurmlogs/gkm_ablation.%A_%a.out
#SBATCH --error=/work/zarazuanav/workspace/repos/ccre-classification/slurmlogs/gkm_ablation.%A_%a.err
#SBATCH --mail-user=zarazuanav@uni-potsdam.de
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-2%2
set -euo pipefail

module load lang/Miniforge3/24.1.2-0
set +u
source activate ls-gkm
set -u

tasks=(evn svn evs)
task_id="${SLURM_ARRAY_TASK_ID}"
(( task_id >= 0 && task_id < ${#tasks[@]} )) || {
  echo "ERROR: SLURM_ARRAY_TASK_ID must be 0-2" >&2
  exit 1
}
task="${tasks[task_id]}"
root="data/processed/${task}/GRCh38/real"
recursive="results/${task}/GRCh38/ls-gkm/real/gkmexplain_recursive/through_chrX"
output="results/${task}/GRCh38/ls-gkm/real/gkmexplain_recursive_ablation/through_chrX"
model="models/${task}/GRCh38/ls-gkm/real/chromosome_learning_curves/through_chrX/through_chrX.model.txt"

"${CONDA_PREFIX}/bin/python" src/gkmexplain_ablation.py \
  --task "${task}" \
  --model "${model}" \
  --gkmpredict repos/lsgkm/bin/gkmpredict \
  --positive-fasta "${root}/test_pos.fa" \
  --negative-fasta "${root}/test_neg.fa" \
  --recursive-manifest "${recursive}/manifest.tsv" \
  --recursive-seqlets "${recursive}/recursive_seqlets.tsv" \
  --candidate-windows "${recursive}/candidate_windows.tsv" \
  --output-dir "${output}" \
  --max-candidate-sites "${MAX_CANDIDATE_SITES:-30000}" \
  --controls-per-candidate "${CONTROLS_PER_CANDIDATE:-4}" \
  --ablation-shuffles "${ABLATION_SHUFFLES:-20}" \
  --threads "${SLURM_CPUS_PER_TASK}" \
  --seed 42 \
  --region-fdr 0.05 \
  --control-quantile 0.95 \
  --bootstrap-replicates 1000 \
  --overwrite

echo "GkmExplain ablation PASS: ${task}; end $(date)"
