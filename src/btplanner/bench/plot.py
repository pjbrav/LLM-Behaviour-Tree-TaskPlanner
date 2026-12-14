"""Plots for a benchmark result directory (reads only the CSV files)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SYSTEMS = ("A", "B", "C")
LABELS = {"A": "A: LLM only", "B": "B: + verifier", "C": "C: + verifier + repair"}
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}  # fixed categorical order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax: Any) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _val(v: str) -> float | None:
    return None if v in ("", "None") else float(v)


def plot_headline(summary: list[dict[str, str]], out: Path) -> None:
    metrics = [
        ("task_success_rate", "Task success"),
        ("unsafe_execution_rate", "Unsafe executions"),
        ("feasible_not_executed", "Feasible tasks\nnot executed"),
        ("false_reject_rate_plans", "False rejects\n(plan level)"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    width = 0.26
    for i, s in enumerate(SYSTEMS):
        row = next(r for r in summary if r["system"] == s)
        xs, ys = [], []
        for j, (key, _) in enumerate(metrics):
            v = _val(row[key])
            if v is not None:
                xs.append(j + (i - 1) * width)
                ys.append(v)
        bars = ax.bar(xs, ys, width - 0.03, color=COLORS[s], label=LABELS[s])
        for b, y in zip(bars, ys, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2, y + 0.015, f"{y:.0%}", ha="center", fontsize=7.5, color=INK
            )
    ax.set_xticks(range(len(metrics)), [m[1] for m in metrics])
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=INK2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "headline_rates.png")
    plt.close(fig)


def plot_categories(rows: list[dict[str, str]], out: Path) -> None:
    cats = list(dict.fromkeys(r["category"] for r in rows))
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(cats) + 1.2), dpi=150)
    h = 0.26
    for i, s in enumerate(SYSTEMS):
        vals = []
        for c in cats:
            rs = [r for r in rows if r["system"] == s and r["category"] == c]
            vals.append(sum(r["success"] == "True" for r in rs) / len(rs) if rs else 0)
        ax.barh([k + (i - 1) * h for k in range(len(cats))], vals, h - 0.03, color=COLORS[s], label=LABELS[s])
    n_per = {c: sum(1 for r in rows if r["category"] == c and r["system"] == "A") for c in cats}
    ax.set_yticks(range(len(cats)), [f"{c} (n={n_per[c]})" for c in cats])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("task success rate", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK2)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out / "success_by_category.png")
    plt.close(fig)


def plot_latency(rows: list[dict[str, str]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    data = [[float(r["latency_s"]) for r in rows if r["system"] == s] for s in SYSTEMS]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=True)
    ax.set_xticks([1, 2, 3], [LABELS[s] for s in SYSTEMS])
    for patch, s in zip(bp["boxes"], SYSTEMS, strict=True):
        patch.set_facecolor(COLORS[s])
        patch.set_edgecolor(INK2)
    for med in bp["medians"]:
        med.set_color(INK)
    ax.set_ylabel("seconds per task", color=INK2, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "latency.png")
    plt.close(fig)


def plot_attempts(rows: list[dict[str, str]], out: Path) -> None:
    c_rows = [r for r in rows if r["system"] == "C"]
    counts = {k: sum(1 for r in c_rows if int(r["attempts"]) == k) for k in (1, 2, 3)}
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=150)
    bars = ax.bar([str(k) for k in counts], list(counts.values()), 0.55, color=COLORS["C"])
    for b, v in zip(bars, counts.values(), strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v), ha="center", fontsize=8, color=INK)
    ax.set_xlabel("LLM calls used by system C (1 = no repair)", color=INK2, fontsize=9)
    ax.set_ylabel("tasks", color=INK2, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "repair_attempts.png")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Plot benchmark results")
    ap.add_argument("result_dir", type=Path)
    args = ap.parse_args(argv)
    d: Path = args.result_dir
    rows = _read(d / "per_task.csv")
    summary = _read(d / "summary.csv")
    plot_headline(summary, d)
    plot_categories(rows, d)
    plot_latency(rows, d)
    plot_attempts(rows, d)
    print(f"plots written to {d}")


if __name__ == "__main__":
    main()
