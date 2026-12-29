import json
import platform
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np
import pymatching
import stim

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator

COLORS = ["#4c6a8a", "#b0764f", "#5f8a6b", "#86678f", "#8c8c5a"]
MARKERS = ["o", "s", "^", "D", "v"]
TITLES = {"mwpm": "Minimum-weight matching", "greedy": "Greedy matching"}


def write_report(results, out_dir, config):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    payload = {
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "stim": stim.__version__,
            "pymatching": pymatching.__version__,
            "numpy": np.__version__,
        },
        "results": [asdict(r) for r in results],
    }
    (out / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out / "results.md").write_text(_markdown(results, config), encoding="utf-8")
    _plot_error_rates(results, out / "logical_error.png")
    _plot_timing(results, out / "decode_time.png")


def _markdown(results, config):
    lines = [
        f"Noise: {config['noise']}. Shots per point: {config['shots']}. Seed: {config['seed']}.",
        "Error rates are logical error per round with 95% Wilson intervals.",
        "",
        "| d | rounds | p | decoder | failures | error per round | 95% interval | us/shot |",
        "|--:|--:|--:|:--|--:|--:|:--|--:|",
    ]
    for r in sorted(results, key=lambda r: (r.distance, r.p, r.decoder)):
        lines.append(
            f"| {r.distance} | {r.rounds} | {r.p:g} | {r.decoder} | {r.failures} "
            f"| {r.logical_error_per_round:.2e} | {r.ci_low:.1e} to {r.ci_high:.1e} "
            f"| {r.decode_us_per_shot:.2f} |"
        )
    return "\n".join(lines) + "\n"


def _plot_error_rates(results, path):
    decoders = list(dict.fromkeys(r.decoder for r in results))
    distances = sorted({r.distance for r in results})
    rates = sorted({r.p for r in results})

    fig, axes = plt.subplots(
        1, len(decoders), figsize=(5.2 * len(decoders), 4.2), sharey=True, squeeze=False
    )
    for ax, decoder in zip(axes[0], decoders):
        for k, d in enumerate(distances):
            points = sorted(
                (r for r in results if r.decoder == decoder and r.distance == d), key=lambda r: r.p
            )
            color = COLORS[k % len(COLORS)]
            seen = [r for r in points if r.failures]
            if seen:
                y = np.array([r.logical_error_per_round for r in seen])
                error = [y - [r.ci_low for r in seen], [r.ci_high for r in seen] - y]
                ax.errorbar(
                    [r.p for r in seen], y, yerr=error, color=color, label=f"d = {d}",
                    marker=MARKERS[k % len(MARKERS)], markersize=4.5, capsize=2, linewidth=1.3,
                )
            # A point with no observed failures only bounds the rate from above.
            empty = [r for r in points if not r.failures]
            if empty:
                ax.plot(
                    [r.p for r in empty], [r.ci_high for r in empty], linestyle="none",
                    marker="v", markerfacecolor="none", color=color,
                    label=None if seen else f"d = {d}",
                )
        ax.set_title(TITLES.get(decoder, decoder))
        ax.set_xscale("log")
        ax.set_yscale("log")
        _rate_ticks(ax, rates)
        ax.set_xlabel("Physical error rate p (%)")
        ax.grid(True, color="#dddddd", linewidth=0.7)
    axes[0][0].set_ylabel("Logical error rate per round")
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _rate_ticks(ax, rates):
    # Label sampled rates, skipping any that would sit too close to the previous one.
    ticks = [rates[0]]
    min_ratio = (rates[-1] / rates[0]) ** 0.11
    for p in rates[1:]:
        if p / ticks[-1] >= min_ratio:
            ticks.append(p)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{100 * p:g}" for p in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())


def _plot_timing(results, path):
    decoders = list(dict.fromkeys(r.decoder for r in results))
    distances = sorted({r.distance for r in results})
    p = max(r.p for r in results)

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for k, decoder in enumerate(decoders):
        points = sorted(
            (r for r in results if r.decoder == decoder and r.p == p), key=lambda r: r.distance
        )
        ax.plot(
            [r.distance for r in points],
            [r.decode_us_per_shot / r.rounds for r in points],
            color=COLORS[k], marker=MARKERS[k], label=TITLES.get(decoder, decoder),
        )
    ax.set_yscale("log")
    ax.set_xticks(distances)
    ax.set_xlabel("Code distance d")
    ax.set_ylabel("Decode time per round (µs)")
    ax.set_title(f"p = {100 * p:g}%")
    ax.grid(True, color="#dddddd", linewidth=0.7)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
