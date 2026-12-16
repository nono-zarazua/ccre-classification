#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(scales)
})

source("reports/chromosome_learning_helpers.R")

theme_set(
  theme_minimal(base_size=12) +
    theme(panel.grid.minor=element_blank())
)

output_dir <- "reports/rendered/chromosome-distributions"
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)

read_metrics <- function(path) {
  read.delim(path, sep="\t", stringsAsFactors=FALSE, check.names=FALSE)
}

render_background_distribution <- function(task) {
  metrics <- bind_rows(
    read_metrics(file.path(
      "results", tolower(task), "GRCh38", "alphagenome", "real",
      "chromosome_learning_curves", "metrics.tsv"
    )) |>
      mutate(Group="Real"),
    read_metrics(file.path(
      "results", tolower(task), "GRCh38", "alphagenome", "synthetic",
      "chromosome_learning_curves", "metrics.tsv"
    )) |>
      mutate(Group="Synthetic")
  ) |>
    mutate(
      Split=recode(split,
                   train_100="Full training pool",
                   validation="Validation",
                   test="Test")
    )

  composition <- chromosome_composition(metrics |>
    transmute(Group, Split, checkpoint_index, endpoint_chromosome,
              n_training_total, n_evaluation_total))

  plot <- chromosome_composition_plot(
    composition,
    title=paste(task, "real-versus-synthetic chromosome composition"),
    palette=c(Real="#0072B2", Synthetic="#D55E00")
  )

  ggsave(
    file.path(output_dir, paste0("results-", task,
                                "_chromosome_distribution.png")),
    plot=plot, width=10, height=12, units="in", dpi=300, bg="white"
  )
}

render_evs_distribution <- function() {
  metrics <- read_metrics(file.path(
    "results", "evs", "GRCh38", "alphagenome", "real",
    "chromosome_learning_curves", "metrics.tsv"
  )) |>
    mutate(
      Group="EVS",
      Split=recode(split,
                   train_100="Full training pool",
                   validation="Validation",
                   test="Test")
    )

  composition <- chromosome_composition(metrics |>
    transmute(Group, Split, checkpoint_index, endpoint_chromosome,
              n_training_total, n_evaluation_total))

  plot <- chromosome_composition_plot(
    composition,
    title="EVS chromosome composition"
  )

  ggsave(
    file.path(output_dir, "results-EVS_chromosome_distribution.png"),
    plot=plot, width=10, height=8, units="in", dpi=300, bg="white"
  )
}

render_background_distribution("EVN")
render_background_distribution("SVN")
render_evs_distribution()
