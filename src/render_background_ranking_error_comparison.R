#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(grid)
})

script_arg <- grep("^--file=", commandArgs(trailingOnly=FALSE), value=TRUE)
script_path <- normalizePath(sub("^--file=", "", script_arg[[1]]))
repo_root <- dirname(dirname(script_path))
source(file.path(repo_root, "reports", "chromosome_learning_helpers.R"))

background_colors <- c(Real="#0072B2", Synthetic="#D55E00")
background_shapes <- c(Real=16, Synthetic=16)
background_lines <- c(Real="solid", Synthetic="dashed")

read_metrics <- function(path, expected_kind, expected_model) {
  x <- read.delim(path, sep="\t", stringsAsFactors=FALSE, check.names=FALSE)
  required <- c(
    "model", "dataset", "negative_kind", "checkpoint_index", "split",
    "auroc"
  )
  missing <- setdiff(required, names(x))
  if (length(missing)) {
    stop("Missing columns in ", path, ": ", paste(missing, collapse=", "))
  }
  if (!all(x$model == expected_model)) stop("Model mismatch in ", path)
  if (!all(x$negative_kind == expected_kind)) {
    stop("Background-type mismatch in ", path)
  }
  x
}

task_metrics <- function(task) {
  paths <- function(model, background) {
    file.path(
      repo_root, "results", task, "GRCh38", model, background,
      "chromosome_learning_curves", "metrics.tsv"
    )
  }
  bind_rows(
    read_metrics(paths("alphagenome", "real"), "real", "alphagenome"),
    read_metrics(paths("alphagenome", "synthetic"), "synthetic", "alphagenome"),
    read_metrics(paths("ls-gkm", "real"), "real", "lsgkm"),
    read_metrics(paths("ls-gkm", "synthetic"), "synthetic", "lsgkm")
  ) |>
    mutate(
      Model=factor(
        recode(model, alphagenome="AlphaGenome", lsgkm="LS-GKM"),
        levels=c("AlphaGenome", "LS-GKM")
      ),
      Background=factor(
        recode(negative_kind, real="Real", synthetic="Synthetic"),
        levels=c("Real", "Synthetic")
      ),
      Split=factor(
        recode(
          split, train_100="Full training pool", validation="Validation",
          test="Test"
        ),
        levels=c("Full training pool", "Validation", "Test")
      ),
      ranking_error=1-auroc
    ) |>
    arrange(Model, Background, Split, checkpoint_index)
}

metric_limits <- function(values) {
  span <- diff(range(values, na.rm=TRUE))
  padding <- max(span*.08, .002)
  range(values, na.rm=TRUE) + c(-padding, padding)
}

ranking_error_plot <- function(task, title_prefix) {
  metrics <- task_metrics(task)
  ggplot(
    metrics,
    aes(
      checkpoint_index, ranking_error, color=Background, shape=Background,
      linetype=Background, group=Background
    )
  ) +
    geom_line(linewidth=.9) +
    geom_point(size=2.1) +
    facet_grid(Split ~ Model, scales="free_x") +
    scale_color_manual(values=background_colors) +
    scale_shape_manual(values=background_shapes) +
    scale_linetype_manual(values=background_lines) +
    chromosome_x_scale(metrics) +
    chromosome_x_theme() +
    coord_cartesian(ylim=metric_limits(metrics$ranking_error)) +
    labs(
      title=paste(title_prefix, "AUROC ranking error by negative-background type"),
      x="Training endpoint chromosome",
      y="1 - AUROC",
      color="Negative background",
      shape="Negative background",
      linetype="Negative background"
    ) +
    theme_minimal(base_size=12) +
    theme(
      panel.grid.minor=element_blank(),
      legend.position="bottom",
      axis.title=element_text(size=14),
      axis.text=element_text(size=12),
      strip.text=element_text(size=14),
      legend.title=element_text(size=14),
      legend.text=element_text(size=14),
      plot.title=element_text(size=17, face="bold", hjust=.5),
      plot.margin=margin(18, 12, 12, 18)
    )
}

evn_plot <- ranking_error_plot("evn", "EVN")
svn_plot <- ranking_error_plot("svn", "SVN")

output_dir <- file.path(
  repo_root, "reports", "rendered", "comparison", "real_vs_synthetic"
)
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
output_path <- file.path(
  output_dir, "evn_svn_ranking_error_GRCh38.png"
)

png(output_path, width=4200, height=5000, res=300, bg="white")
grid.newpage()
layout <- grid.layout(nrow=2, ncol=1, heights=unit(c(1, 1), "null"))
pushViewport(viewport(layout=layout))
print(evn_plot, vp=viewport(layout.pos.row=1, layout.pos.col=1))
print(svn_plot, vp=viewport(layout.pos.row=2, layout.pos.col=1))
upViewport()
grid.text(
  "a", x=unit(.008, "npc"), y=unit(.992, "npc"),
  just=c("left", "top"), gp=gpar(fontsize=18, fontface="bold")
)
grid.text(
  "b", x=unit(.008, "npc"), y=unit(.492, "npc"),
  just=c("left", "top"), gp=gpar(fontsize=18, fontface="bold")
)
dev.off()

message("Created ", output_path)
