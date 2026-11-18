#!/usr/bin/env python3

"""
Script to plot a synthetic interferogram created by create_synthetic_interferogram.py. Shows the ground truth
(uncorrupted phase) beside the decorrelated (noisy) phase. 

Usage:
    For uncorrupted phase juxtaposed with noisy phase:
    python plot_interferogram.py <path/to/interferogram_XXXX.npz>

    For visualization of every step in noise addition, from uncorrupted phase to noisy phase: 
    python plot_interferogram.py <path/to/interferogram_XXXX.npz> --sequence

Saves a .png with the same name next to the .npz file and opens the figure. 
"""

import json
import math
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

PHASE_STYLE = dict(origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi)


def _load(npz_path):
    '''Loads the arrays, metadata and image extent (km) from an .npz file.'''
    data = np.load(npz_path)
    meta = json.loads(str(data["metadata"]))
    # The grid runs from -extent to +extent km in both directions
    extent_km = meta["grid_extent_km"]
    extent = [-extent_km, extent_km, -extent_km, extent_km]
    return data, meta, extent


def _title(npz_path, data, meta):
    '''Builds a figure title from the file name and source parameters.'''
    return (
        f"{os.path.basename(npz_path)}   "
        f"Mw {meta['Mw']:.1f}, strike {meta['strike_deg']:.0f}°, "
        f"dip {meta['dip_deg']:.0f}°, depth {meta['depth_km']:.1f} km, "
        f"mean coherence {data['coherence'].mean():.2f}"
    )


def _save_and_show(fig, png_path):
    '''Saves the figure as a PNG and opens it.'''
    fig.savefig(png_path, dpi=150)
    print(f"Saved figure to: {png_path}")
    plt.show()


def plot_interferogram(npz_path):
    '''Draws the clean and noisy wrapped phase side by side and saves a PNG.'''
    data, meta, extent = _load(npz_path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    panels = [
        (data["phase_wrapped"], "Uncorrupted"),
        (data["phase_noisy"], "With noise and decorrelation"),
    ]
    for ax, (phase, title) in zip(axes, panels):
        image = ax.imshow(phase, extent=extent, **PHASE_STYLE)
        ax.set_title(title)
        ax.set_xlabel("East (km)")
    axes[0].set_ylabel("North (km)")
    fig.colorbar(image, ax=axes, shrink=0.85, label="Wrapped phase (rad)")
    fig.suptitle(_title(npz_path, data, meta))

    _save_and_show(fig, os.path.splitext(npz_path)[0] + ".png")


def plot_noise_sequence(npz_path, max_columns=4):
    '''Draws each step of the noise addition, from clean to final, and saves a PNG.'''
    data, meta, extent = _load(npz_path)
    if "cumulative_signals" not in data.files:
        print(f"Error: {os.path.basename(npz_path)} has no noise steps. "
              f"Generate it with return_components=True.")
        sys.exit(1)

    signals = data["cumulative_signals"]
    names = [str(name) for name in data["cumulative_names"]]

    n_steps = len(names)
    n_cols = min(n_steps, max_columns)
    n_rows = math.ceil(n_steps / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.3 * n_cols, 3.4 * n_rows),
                             constrained_layout=True, squeeze=False)

    for step, (ax, phase, name) in enumerate(zip(axes.flat, signals, names)):
        image = ax.imshow(phase, extent=extent, **PHASE_STYLE)
        label = name.replace("_", " ")
        if step == 0:
            title = "1. Uncorrupted"
        elif step == n_steps - 1:
            title = f"{step + 1}. + {label} (final)"
        else:
            title = f"{step + 1}. + {label}"
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide unused panels when the steps don't fill the last row
    for ax in axes.flat[n_steps:]:
        ax.set_visible(False)

    fig.colorbar(image, ax=axes, shrink=0.8, label="Wrapped phase (rad)")
    fig.suptitle(_title(npz_path, data, meta))

    _save_and_show(fig, os.path.splitext(npz_path)[0] + "_sequence.png")


def main():
    args = sys.argv[1:]
    show_sequence = "--sequence" in args
    paths = [arg for arg in args if arg != "--sequence"]

    if len(paths) != 1:
        print("Error: You must specify one .npz file to plot.")
        print("Usage: python plot_interferogram.py <path/to/interferogram.npz> [--sequence]")
        sys.exit(1)

    npz_path = paths[0]
    if not os.path.isfile(npz_path):
        print(f"Error: File not found: {npz_path}")
        sys.exit(1)

    if show_sequence:
        plot_noise_sequence(npz_path)
    else:
        plot_interferogram(npz_path)


if __name__ == "__main__":
    main()