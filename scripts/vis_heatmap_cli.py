#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render CS2 heatmap in radar pixel coordinates"
    )
    parser.add_argument("csv_path", help="Input debug CSV or parsed CSV")
    parser.add_argument("map_image", help="Radar PNG path")
    parser.add_argument("output_image", help="Output heatmap PNG path")
    parser.add_argument("--title", default="Mirage Heatmap")
    parser.add_argument(
        "--sigma",
        type=float,
        default=10.0,
        help="Gaussian blur sigma in pixels",
    )
    parser.add_argument(
        "--bins-x",
        type=int,
        default=256,
        help="Histogram bins on X axis",
    )
    parser.add_argument(
        "--bins-y",
        type=int,
        default=256,
        help="Histogram bins on Y axis",
    )
    parser.add_argument(
        "--use-debug-csv",
        action="store_true",
        help="Use radar_x/radar_y from debug CSV",
    )
    parser.add_argument(
        "--x-col",
        default="attacker_x",
        help="Raw world X column if not using debug CSV",
    )
    parser.add_argument(
        "--y-col",
        default="attacker_y",
        help="Raw world Y column if not using debug CSV",
    )
    parser.add_argument("--map-pos-x", type=float, default=None)
    parser.add_argument("--map-pos-y", type=float, default=None)
    parser.add_argument("--map-scale", type=float, default=None)
    parser.add_argument("--flip-y", action="store_true")
    return parser.parse_args()


def world_to_radar(
    world_x: pd.Series,
    world_y: pd.Series,
    pos_x: float,
    pos_y: float,
    scale: float,
    flip_y: bool,
) -> tuple[pd.Series, pd.Series]:
    radar_x = (world_x - pos_x) / scale
    if flip_y:
        radar_y = (pos_y - world_y) / scale
    else:
        radar_y = (world_y - pos_y) / scale
    return radar_x, radar_y


def gaussian_kernel1d(sigma: float, truncate: float = 3.0) -> np.ndarray:
    if sigma <= 0:
        return np.array([1.0], dtype=np.float32)
    radius = max(1, int(truncate * sigma + 0.5))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x * x) / (2 * sigma * sigma))
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def gaussian_blur_separable(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return arr

    kernel = gaussian_kernel1d(sigma)
    pad = len(kernel) // 2

    # blur X
    padded = np.pad(arr, ((0, 0), (pad, pad)), mode="edge")
    blurred_x = np.empty_like(arr, dtype=np.float32)
    for i in range(arr.shape[0]):
        blurred_x[i] = np.convolve(padded[i], kernel, mode="valid")

    # blur Y
    padded = np.pad(blurred_x, ((pad, pad), (0, 0)), mode="edge")
    blurred_y = np.empty_like(arr, dtype=np.float32)
    for j in range(arr.shape[1]):
        blurred_y[:, j] = np.convolve(padded[:, j], kernel, mode="valid")

    return blurred_y


def main() -> int:
    args = parse_args()

    csv_path = Path(args.csv_path)
    radar_path = Path(args.map_image)
    output_path = Path(args.output_image)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not radar_path.exists():
        raise FileNotFoundError(f"Radar image not found: {radar_path}")

    df = pd.read_csv(csv_path)
    radar_img = Image.open(radar_path).convert("RGBA")
    width, height = radar_img.size

    if args.use_debug_csv:
        required = ["radar_x", "radar_y"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns for debug CSV mode: {missing}")

        plot_df = df[["radar_x", "radar_y"]].dropna().copy()
        if "in_bounds" in df.columns:
            plot_df = df[df["in_bounds"].fillna(False).astype(bool)][["radar_x", "radar_y"]].dropna().copy()

        x = plot_df["radar_x"].astype(float).to_numpy()
        y = plot_df["radar_y"].astype(float).to_numpy()

    else:
        if args.map_pos_x is None or args.map_pos_y is None or args.map_scale is None:
            raise ValueError("Raw CSV mode requires --map-pos-x, --map-pos-y, --map-scale")

        if args.x_col not in df.columns or args.y_col not in df.columns:
            raise ValueError(f"CSV дээр {args.x_col}, {args.y_col} баганууд алга")

        plot_df = df[[args.x_col, args.y_col]].dropna().copy()
        rx, ry = world_to_radar(
            plot_df[args.x_col].astype(float),
            plot_df[args.y_col].astype(float),
            args.map_pos_x,
            args.map_pos_y,
            args.map_scale,
            args.flip_y,
        )

        plot_df["radar_x"] = rx
        plot_df["radar_y"] = ry
        plot_df = plot_df[
            (plot_df["radar_x"] >= 0)
            & (plot_df["radar_x"] <= width)
            & (plot_df["radar_y"] >= 0)
            & (plot_df["radar_y"] <= height)
        ].copy()

        x = plot_df["radar_x"].to_numpy()
        y = plot_df["radar_y"].to_numpy()

    if len(x) == 0:
        raise ValueError("No valid coordinates to render heatmap")

    heat, _, _ = np.histogram2d(
        x,
        y,
        bins=[args.bins_x, args.bins_y],
        range=[[0, width], [0, height]],
    )

    heat = heat.T.astype(np.float32)
    heat = gaussian_blur_separable(heat, sigma=args.sigma)

    if heat.max() > 0:
        heat = heat / heat.max()

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(radar_img)
    ax.imshow(
        heat,
        alpha=0.60,
        extent=[0, width, height, 0],
        interpolation="bilinear",
    )

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_title(f"{args.title} | n={len(x)}", fontsize=16)
    ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
