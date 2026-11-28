from collections import defaultdict
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def plot_learning(directory, *, smoke):
    episodes = read_csv(directory / "episodes.csv")
    evaluation = read_csv(directory / "evaluation.csv")
    batches = defaultdict(list)
    for row in evaluation:
        if row["split"] == "validation":
            batches[int(row["step"])].append(row)

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
    title = "PPO · Unitree Go1"
    if smoke:
        title += " - короткая проверка"
    fig.suptitle(title, fontsize=15)
    if episodes:
        steps = [int(row["step"]) for row in episodes]
        rewards = np.array([float(row["reward"]) for row in episodes])
        window = min(20, max(2, len(rewards) // 4))
        axes[0].scatter(steps, rewards, s=14, alpha=0.35, color="#2563a7", label="Эпизоды")
        if len(rewards) >= window:
            average = np.convolve(rewards, np.ones(window) / window, mode="valid")
            average_steps = np.asarray(steps[window - 1:])
            # несколько сред завершают эпизод на одном общем шаге.
            last_at_step = np.r_[average_steps[1:] != average_steps[:-1], True]
            axes[0].plot(average_steps[last_at_step], average[last_at_step],
                         color="#184978", label=f"Скользящее среднее (окно {window})")
        axes[0].legend(loc="best", frameon=False)
    else:
        axes[0].text(0.5, 0.5, "Нет завершённых эпизодов", transform=axes[0].transAxes,
                     ha="center", va="center")

    steps = sorted(batches)
    scale = 1000 if smoke else 1
    distances = [[scale * float(row["distance_m"]) for row in batches[step]] for step in steps]
    rates = [100 * np.mean([row["success"] == "True" for row in batches[step]]) for step in steps]
    axes[1].plot(steps, [np.mean(values) for values in distances], "o-", color="#1e7664",
                 label="Среднее на валидации")
    axes[1].fill_between(steps, [min(values) for values in distances],
                         [max(values) for values in distances], color="#1e7664", alpha=0.18)
    if not smoke:
        axes[1].axhline(3, color="#786449", linestyle="--", linewidth=1, label="Цель Т3")
    axes[1].legend(loc="best", frameon=False)
    axes[2].plot(steps, rates, "o-", color="#1e7664")
    axes[2].set_ylim(-5, 105)
    axes[0].set_ylabel("Награда за эпизод")
    axes[1].set_ylabel("Дистанция вперёд, мм" if smoke else "Дистанция вперёд, м")
    axes[2].set_ylabel("Успехи, %")
    axes[2].set_xlabel("Шаги среды обучения")
    axes[2].xaxis.set_major_locator(MaxNLocator(integer=True))
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.savefig(directory / "learning.png", dpi=160)
    plt.close(fig)
