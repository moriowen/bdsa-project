#!/usr/bin/env python3
"""Figure: how each method spends the same 16 MiB (historical slots per layer and per KV head).

Usage: python3 -I plot_allocation.py <out dir> [example label, default M3]
Reads the compact traces written by analyze_retention.py.
"""
import gzip, json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ("snapkv", "pyramidkv", "adakv", "headkv")
NAMES = {"snapkv": "SnapKV", "pyramidkv": "PyramidKV", "adakv": "Ada-SnapKV", "headkv": "HeadKV-R2"}


def main(out, label="M3"):
    out = Path(out)
    caps = {m: np.array(json.load(gzip.open(out / "traces" / f"{label}_{m}.json.gz"))["historical_capacity"]) for m in METHODS}
    vmax = max(c.max() for c in caps.values())
    fig, axes = plt.subplots(1, 4, figsize=(14, 5.2), sharey=True)
    for ax, m in zip(axes, METHODS):
        im = ax.imshow(caps[m], aspect="auto", cmap="viridis", norm=matplotlib.colors.LogNorm(vmin=1, vmax=vmax))
        ax.set_title(f"{NAMES[m]}\nper layer: {caps[m].sum(1).min()}-{caps[m].sum(1).max()} slots", fontsize=10)
        ax.set_xlabel("KV head"); ax.set_xticks(range(8))
    axes[0].set_ylabel("layer")
    fig.colorbar(im, ax=axes, shrink=0.8, label="historical slots kept by the head (log scale)")
    fig.suptitle(f"Same 16 MiB, different allocation (example {label}; each method also keeps the 8-token window in every head)", x=0.01, ha="left", fontsize=11)
    fig.savefig(out / "figures" / "allocation_by_method.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    for m in METHODS:
        print(m, "per-layer", caps[m].sum(1).tolist(), "per-head min/max", int(caps[m].min()), int(caps[m].max()))


if __name__ == "__main__":
    main(*sys.argv[1:])
