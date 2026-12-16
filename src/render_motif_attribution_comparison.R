#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(grid)
  library(scales)
})

script_arg <- grep("^--file=", commandArgs(trailingOnly=FALSE), value=TRUE)
script_path <- normalizePath(sub("^--file=", "", script_arg[[1]]))
repo_root <- dirname(dirname(script_path))
task_labels <- c(evn="EVN", svn="SVN", evs="EVS")
task_levels <- unname(task_labels)
task_colors <- c(EVN="#0072B2", SVN="#D55E00", EVS="#009E73")

read_architecture <- function(architecture) {
  curves <- bind_rows(lapply(names(task_labels), function(task) {
    path <- file.path(
      repo_root, "results", task, "GRCh38", architecture, "real",
      "motif_enrichment", "through_chrX", "fimo_attribution_curve.tsv"
    )
    read.delim(path, check.names=FALSE) |>
      mutate(Task=unname(task_labels[[task]]))
  })) |>
    mutate(Task=factor(Task, levels=task_levels))

  threshold_path <- file.path(
    repo_root, "reports", "tables",
    paste0(architecture, "_fimo_attribution_kneedle_thresholds_GRCh38.tsv")
  )
  thresholds <- read.delim(threshold_path, check.names=FALSE) |>
    mutate(Task=factor(Task, levels=task_levels))

  list(curves=curves, thresholds=thresholds)
}

make_plot <- function(architecture, display_name) {
  data <- read_architecture(architecture)
  ggplot(
    data$curves,
    aes(x=rank, y=attribution, color=Task, group=Task)
  ) +
    geom_hline(yintercept=0, color="grey40", linewidth=.45) +
    geom_hline(
      data=data$thresholds,
      aes(yintercept=attribution_threshold),
      color="black", linewidth=.55, linetype="dashed"
    ) +
    geom_vline(
      data=data$thresholds,
      aes(xintercept=curve_rank),
      color="black", linewidth=.45, linetype="dotted"
    ) +
    geom_line(linewidth=.7) +
    facet_wrap(~Task, ncol=1, scales="fixed") +
    scale_color_manual(values=task_colors, guide="none") +
    scale_x_continuous(labels=label_comma()) +
    labs(
      title=paste(display_name, "attribution score per FIMO match"),
      x="Match rank (sorted by attribution)",
      y="Attribution sum"
    ) +
    theme_minimal(base_size=13) +
    theme(
      panel.grid.minor=element_blank(),
      strip.text=element_text(size=14, face="bold"),
      axis.title=element_text(size=14),
      axis.text=element_text(size=11),
      plot.title=element_text(size=16, face="bold", hjust=.5),
      plot.margin=margin(18, 12, 12, 16)
    )
}

alphagenome_plot <- make_plot("alphagenome", "AlphaGenome")
lsgkm_plot <- make_plot("ls-gkm", "LS-GKM")

output_dir <- file.path(repo_root, "reports", "rendered", "feature-importance")
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
output_path <- file.path(
  output_dir, "alphagenome_lsgkm_fimo_attribution_comparison_GRCh38.png"
)

png(output_path, width=4200, height=6000, res=300, bg="white")
grid.newpage()
layout <- grid.layout(nrow=2, ncol=1, heights=unit(c(1, 1), "null"))
pushViewport(viewport(layout=layout))
print(alphagenome_plot, vp=viewport(layout.pos.row=1, layout.pos.col=1))
print(lsgkm_plot, vp=viewport(layout.pos.row=2, layout.pos.col=1))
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
