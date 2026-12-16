#!/usr/bin/env bash
set -euo pipefail

export PATH="/home/zarazuanav/.conda/envs/ls-gkm/bin:${PATH}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"
outdir="reports/rendered/feature-importance"
mkdir -p "${outdir}"

Rscript -e 'rmarkdown::render(
  "reports/motif_attribution_enrichment_GRCh38_results.Rmd",
  output_file="alphagenome_motif_enrichment_GRCh38_vol2.html",
  output_dir="reports/rendered/feature-importance",
  params=list(architecture="alphagenome", display_name="AlphaGenome"),
  knit_root_dir=getwd(), envir=new.env(parent=globalenv())
)'

Rscript -e 'rmarkdown::render(
  "reports/motif_attribution_enrichment_GRCh38_results.Rmd",
  output_file="lsgkm_motif_enrichment_GRCh38_vol2.html",
  output_dir="reports/rendered/feature-importance",
  params=list(architecture="ls-gkm", display_name="LS-GKM"),
  knit_root_dir=getwd(), envir=new.env(parent=globalenv())
)'

Rscript src/render_motif_attribution_comparison.R
