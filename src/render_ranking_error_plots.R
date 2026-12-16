#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})

source("reports/chromosome_learning_helpers.R")

theme_set(
  theme_minimal(base_size=11) +
    theme(
      panel.grid.minor=element_blank(),
      legend.position="bottom",
      axis.title=element_text(size=14),
      axis.text=element_text(size=12),
      strip.text=element_text(size=14),
      legend.title=element_text(size=14),
      legend.text=element_text(size=14),
      plot.title=element_text(size=16, hjust=.5),
      plot.margin=margin(10, 30, 10, 10)
    )
)

task_colors <- c(EVN="#0072B2", SVN="#D55E00")
model_colors <- c(AlphaGenome="#0072B2", `LS-GKM`="#D55E00")
mode_lines <- c(Native="solid", `Cross-task`="dashed")
output_dir <- "reports/rendered/ranking-errors"
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)

read_metrics <- function(path) {
  read.delim(path, sep="\t", stringsAsFactors=FALSE, check.names=FALSE)
}

metric_limits <- function(values) {
  span <- diff(range(values, na.rm=TRUE))
  pad <- max(span * .08, .002)
  range(values, na.rm=TRUE) + c(-pad, pad)
}

comparison <- read_metrics(
  "results/comparison/GRCh38/real/native_metrics.tsv"
) |>
  filter(evaluation_mode == "native") |>
  mutate(
    Model=recode(model, lsgkm="LS-GKM", alphagenome="AlphaGenome"),
    Task=toupper(model_task),
    Split=factor(
      recode(split, train_100="Full training pool",
             validation="Validation", test="Test"),
      levels=c("Full training pool", "Validation", "Test")
    ),
    ranking_error=1-auroc
  )

comparison_plot <- ggplot(
  comparison,
  aes(checkpoint_index, ranking_error, color=Task, group=Task)
) +
  geom_line(linewidth=.85) +
  geom_point(size=1.8) +
  facet_grid(Split ~ Model, scales="free_x") +
  scale_color_manual(values=task_colors) +
  chromosome_x_scale(comparison) +
  chromosome_x_theme() +
  coord_cartesian(ylim=metric_limits(comparison$ranking_error)) +
  labs(
    title="EVN and SVN ranking errors for real, genomic backgrounds",
    x="Training endpoint chromosome", y="1 - AUROC", color="Native task"
  )

ggsave(
  file.path(output_dir, "results-comparison_ranking_error.png"),
  plot=comparison_plot, width=10, height=7, units="in", dpi=300, bg="white"
)

cross <- read_metrics(
  "results/cross_task/GRCh38/real/native_vs_cross_metrics.tsv"
) |>
  mutate(
    Model=recode(model, lsgkm="LS-GKM", alphagenome="AlphaGenome"),
    `Model task`=toupper(model_task),
    `Evaluation task`=toupper(evaluation_task),
    Mode=factor(recode(evaluation_mode, native="Native", cross="Cross-task"),
                levels=c("Native", "Cross-task")),
    Split=factor(
      recode(split, train_100="Full training pool",
             validation="Validation", test="Test"),
      levels=c("Full training pool", "Validation", "Test")
    ),
    ranking_error=1-auroc
  )

cross_plot <- ggplot(
  cross,
  aes(checkpoint_index, ranking_error, color=`Evaluation task`, linetype=Mode,
      group=interaction(`Model task`, `Evaluation task`, Mode))
) +
  geom_line(linewidth=.85) +
  geom_point(size=1.8) +
  facet_grid(Split ~ Model, scales="free_x") +
  scale_color_manual(values=task_colors) +
  scale_linetype_manual(values=mode_lines) +
  chromosome_x_scale(cross) +
  chromosome_x_theme() +
  coord_cartesian(ylim=metric_limits(cross$ranking_error)) +
  labs(
    title="EVN and SVN ranking errors for native and cross-task",
    x="Training endpoint chromosome", y="1 - AUROC",
    color="Evaluation data", linetype="Mode"
  )

ggsave(
  file.path(output_dir, "results-cross_ranking_error.png"),
  plot=cross_plot, width=10, height=7, units="in", dpi=300, bg="white"
)

evs <- bind_rows(
  read_metrics("results/evs/GRCh38/alphagenome/real/chromosome_learning_curves/metrics.tsv"),
  read_metrics("results/evs/GRCh38/ls-gkm/real/chromosome_learning_curves/metrics.tsv")
) |>
  mutate(
    Model=factor(recode(model, alphagenome="AlphaGenome", lsgkm="LS-GKM"),
                 levels=c("AlphaGenome", "LS-GKM")),
    Split=factor(
      recode(split, train_100="Full training pool",
             validation="Validation", test="Test"),
      levels=c("Full training pool", "Validation", "Test")
    ),
    ranking_error=1-auroc
  )

evs_plot <- ggplot(
  evs,
  aes(checkpoint_index, ranking_error, color=Model, group=Model)
) +
  geom_line(linewidth=.85) +
  geom_point(size=1.8) +
  facet_grid(Split ~ Model, scales="free_x") +
  scale_color_manual(values=model_colors) +
  chromosome_x_scale(evs) +
  chromosome_x_theme() +
  coord_cartesian(ylim=metric_limits(evs$ranking_error)) +
  labs(
    title="EVS ranking error",
    x="Training endpoint chromosome", y="1 - AUROC", color="Model"
  ) +
  guides(color="none")

ggsave(
  file.path(output_dir, "results-EVS_ranking_error.png"),
  plot=evs_plot, width=10, height=7, units="in", dpi=300, bg="white"
)
