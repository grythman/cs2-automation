#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image

DEFAULT_ZONES_NORMALIZED = {
    "top_mid": [
        [0.70, 0.30], [0.88, 0.30], [0.88, 0.55], [0.70, 0.55]
    ],
    "mid": [
        [0.60, 0.50], [0.80, 0.50], [0.80, 0.70], [0.60, 0.70]
    ],
    "window": [
        [0.50, 0.48], [0.60, 0.48], [0.60, 0.60], [0.50, 0.60]
    ],
    "short": [
        [0.60, 0.30], [0.70, 0.30], [0.70, 0.45], [0.60, 0.45]
    ],
    "connector": [
        [0.65, 0.70], [0.75, 0.70], [0.75, 0.82], [0.65, 0.82]
    ],
    "underpass": [
        [0.55, 0.75], [0.70, 0.75], [0.70, 0.90], [0.55, 0.90]
    ],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render Mirage zone overlay")
    p.add_argument("map_image", help="Radar image path")
    p.add_argument("output_image", help="Output overlay image path")
    p.add_argument("--zones-json", default=None, help="Refined zones JSON path")
    p.add_argument("--title", default="Mirage Mid Zones")
    return p.parse_args()


def load_zones(zones_json: str | None) -> tuple[dict[str, list[list[float]]], str]:
    if not zones_json:
        return DEFAULT_ZONES_NORMALIZED, "default_normalized"

    path = Path(zones_json)
    if not path.exists():
        raise FileNotFoundError(f"Zones JSON not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))

    if "zones_pixels" in data:
        return data["zones_pixels"], "pixels"
    if "zones_normalized" in data:
        return data["zones_normalized"], "normalized"

    raise ValueError("zones-json must contain zones_pixels or zones_normalized")


def to_pixel_points(
    points: list[list[float]],
    mode: str,
    width: int,
    height: int,
) -> list[tuple[float, float]]:
    if mode == "pixels":
        return [(float(x), float(y)) for x, y in points]
    if mode == "normalized":
        return [(float(x) * width, float(y) * height) for x, y in points]
    raise ValueError(f"Unsupported mode: {mode}")


def polygon_center(points: list[tuple[float, float]]) -> tuple[float, float]:
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    return cx, cy


def main() -> int:
    args = parse_args()

    radar_path = Path(args.map_image)
    out_path = Path(args.output_image)

    if not radar_path.exists():
        raise FileNotFoundError(f"Radar image not found: {radar_path}")

    radar = Image.open(radar_path).convert("RGBA")
    width, height = radar.size

    zones, mode = load_zones(args.zones_json)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(radar)

    for name, raw_points in zones.items():
        points = to_pixel_points(raw_points, mode, width, height)

        poly = Polygon(
            points,
            closed=True,
            linewidth=2,
            edgecolor="cyan",
            facecolor="deepskyblue",
            alpha=0.22,
        )
        ax.add_patch(poly)

        cx, cy = polygon_center(points)
        ax.text(
            cx,
            cy,
            name,
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
            color="black",
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="skyblue",
                edgecolor="black",
                alpha=0.8,
            ),
        )

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_title(args.title, fontsize=18)
    ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
