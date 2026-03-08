#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


# Initial normalized seed zones
SEED_ZONES = {
    "top_mid": [(0.70, 0.30), (0.88, 0.30), (0.88, 0.55), (0.70, 0.55)],
    "mid": [(0.60, 0.50), (0.80, 0.50), (0.80, 0.70), (0.60, 0.70)],
    "window": [(0.50, 0.48), (0.60, 0.48), (0.60, 0.60), (0.50, 0.60)],
    "short": [(0.60, 0.30), (0.70, 0.30), (0.70, 0.45), (0.60, 0.45)],
    "connector": [(0.65, 0.70), (0.75, 0.70), (0.75, 0.82), (0.65, 0.82)],
    "underpass": [(0.55, 0.75), (0.70, 0.75), (0.70, 0.90), (0.55, 0.90)],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Auto-refine Mirage zones from debugCsv")
    p.add_argument("debug_csv", help="CSV with radar_x/radar_y")
    p.add_argument("radar_png", help="Radar image")
    p.add_argument("output_json", help="Refined zones JSON")
    p.add_argument("--output-overlay", required=True, help="Overlay preview PNG")
    p.add_argument("--sigma", type=float, default=8.0)
    p.add_argument("--threshold-quantile", type=float, default=0.82)
    p.add_argument("--roi-expand", type=float, default=0.12, help="Expand seed bbox by ratio")
    p.add_argument("--min-points", type=int, default=8)
    p.add_argument("--margin-px", type=int, default=20)
    return p.parse_args()


def gaussian_kernel1d(sigma: float, truncate: float = 3.0) -> np.ndarray:
    if sigma <= 0:
        return np.array([1.0], dtype=np.float32)
    radius = max(1, int(truncate * sigma + 0.5))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2 * sigma * sigma))
    k /= k.sum()
    return k.astype(np.float32)


def gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return arr.astype(np.float32)

    kernel = gaussian_kernel1d(sigma)
    pad = len(kernel) // 2

    padded = np.pad(arr, ((0, 0), (pad, pad)), mode="edge")
    out_x = np.empty_like(arr, dtype=np.float32)
    for i in range(arr.shape[0]):
        out_x[i] = np.convolve(padded[i], kernel, mode="valid")

    padded = np.pad(out_x, ((pad, pad), (0, 0)), mode="edge")
    out_y = np.empty_like(arr, dtype=np.float32)
    for j in range(arr.shape[1]):
        out_y[:, j] = np.convolve(padded[:, j], kernel, mode="valid")

    return out_y


def scale_polygon(norm_points, width, height):
    return [(x * width, y * height) for x, y in norm_points]


def polygon_bbox(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def expand_bbox(bbox, width, height, expand_ratio):
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    dx = w * expand_ratio
    dy = h * expand_ratio
    return (
        max(0, int(round(x1 - dx))),
        max(0, int(round(y1 - dy))),
        min(width - 1, int(round(x2 + dx))),
        min(height - 1, int(round(y2 + dy))),
    )


def points_in_bbox(df: pd.DataFrame, bbox):
    x1, y1, x2, y2 = bbox
    return df[
        (df["radar_x"] >= x1)
        & (df["radar_x"] <= x2)
        & (df["radar_y"] >= y1)
        & (df["radar_y"] <= y2)
    ].copy()


def build_local_density(local_df: pd.DataFrame, bbox, sigma: float):
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1 + 1)
    h = max(1, y2 - y1 + 1)

    grid = np.zeros((h, w), dtype=np.float32)

    xs = np.clip((local_df["radar_x"] - x1).round().astype(int).to_numpy(), 0, w - 1)
    ys = np.clip((local_df["radar_y"] - y1).round().astype(int).to_numpy(), 0, h - 1)

    for x, y in zip(xs, ys):
        grid[y, x] += 1.0

    blurred = gaussian_blur(grid, sigma=sigma)
    return blurred


def connected_components(mask: np.ndarray):
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []

    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue

            q = deque([(x, y)])
            seen[y, x] = True
            pts = []

            while q:
                cx, cy = q.popleft()
                pts.append((cx, cy))

                for nx, ny in ((cx+1, cy), (cx-1, cy), (cx, cy+1), (cx, cy-1)):
                    if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((nx, ny))

            comps.append(pts)

    return comps


def component_centroid(comp):
    arr = np.array(comp, dtype=np.float32)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def component_bbox(comp):
    arr = np.array(comp, dtype=np.float32)
    x1 = float(arr[:, 0].min())
    y1 = float(arr[:, 1].min())
    x2 = float(arr[:, 0].max())
    y2 = float(arr[:, 1].max())
    return x1, y1, x2, y2


def choose_best_component(comps, seed_center_local):
    if not comps:
        return None

    sx, sy = seed_center_local
    best = None
    best_score = None

    for comp in comps:
        cx, cy = component_centroid(comp)
        area = len(comp)
        dist = ((cx - sx) ** 2 + (cy - sy) ** 2) ** 0.5
        score = dist - area * 0.02
        if best_score is None or score < best_score:
            best_score = score
            best = comp

    return best


def refine_zone(local_df: pd.DataFrame, bbox, density, seed_bbox_global, q, min_points, margin_px):
    if len(local_df) < min_points:
        return None

    x1, y1, x2, y2 = bbox
    seed_x1, seed_y1, seed_x2, seed_y2 = seed_bbox_global

    seed_w = seed_x2 - seed_x1
    seed_h = seed_y2 - seed_y1
    seed_area = max(1.0, seed_w * seed_h)
    seed_cx = (seed_x1 + seed_x2) / 2
    seed_cy = (seed_y1 + seed_y2) / 2

    positive = density[density > 0]
    if positive.size == 0:
        return None

    threshold = float(np.quantile(positive, q))
    mask = density >= threshold
    comps = connected_components(mask)
    if not comps:
        return None

    best = None
    best_score = None

    for comp in comps:
        bx1, by1, bx2, by2 = component_bbox(comp)
        bx1 += x1
        bx2 += x1
        by1 += y1
        by2 += y1

        comp_w = max(1.0, bx2 - bx1)
        comp_h = max(1.0, by2 - by1)
        comp_area = comp_w * comp_h

        cx = (bx1 + bx2) / 2
        cy = (by1 + by2) / 2

        # seed center-ээс холдох penalty
        dist = ((cx - seed_cx) ** 2 + (cy - seed_cy) ** 2) ** 0.5

        # seed хэмжээтэй ойр байх bonus
        area_ratio = comp_area / seed_area
        area_penalty = abs(area_ratio - 1.0)

        score = dist + (area_penalty * 120.0)

        if best_score is None or score < best_score:
            best_score = score
            best = (bx1, by1, bx2, by2)

    if best is None:
        return None

    bx1, by1, bx2, by2 = best

    # component орчим дахь бодит цэгүүд
    near = local_df[
        (local_df["radar_x"] >= bx1 - margin_px)
        & (local_df["radar_x"] <= bx2 + margin_px)
        & (local_df["radar_y"] >= by1 - margin_px)
        & (local_df["radar_y"] <= by2 + margin_px)
    ].copy()

    if len(near) < min_points:
        return None

    qx1 = float(np.percentile(near["radar_x"], 20))
    qx2 = float(np.percentile(near["radar_x"], 80))
    qy1 = float(np.percentile(near["radar_y"], 20))
    qy2 = float(np.percentile(near["radar_y"], 80))

    qx1 -= margin_px
    qx2 += margin_px
    qy1 -= margin_px
    qy2 += margin_px

    # --- clamp refined box to seed neighborhood ---
    max_shift_x = seed_w * 0.12
    max_shift_y = seed_h * 0.12

    refined_cx = (qx1 + qx2) / 2
    refined_cy = (qy1 + qy2) / 2

    refined_w = max(seed_w * 0.55, min(seed_w * 1.10, qx2 - qx1))
    refined_h = max(seed_h * 0.55, min(seed_h * 1.10, qy2 - qy1))

    refined_cx = max(seed_cx - max_shift_x, min(seed_cx + max_shift_x, refined_cx))
    refined_cy = max(seed_cy - max_shift_y, min(seed_cy + max_shift_y, refined_cy))

    qx1 = refined_cx - refined_w / 2
    qx2 = refined_cx + refined_w / 2
    qy1 = refined_cy - refined_h / 2
    qy2 = refined_cy + refined_h / 2

    refined = [
        (qx1, qy1),
        (qx2, qy1),
        (qx2, qy2),
        (qx1, qy2),
    ]
    return refined


def to_normalized(points, width, height):
    return [[round(x / width, 6), round(y / height, 6)] for x, y in points]


def draw_overlay(radar_png: Path, zones_px: dict, out_png: Path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    radar = Image.open(radar_png).convert("RGBA")
    width, height = radar.size

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(radar)

    for name, points in zones_px.items():
        poly = Polygon(
            points,
            closed=True,
            linewidth=2,
            edgecolor="cyan",
            facecolor="deepskyblue",
            alpha=0.22,
        )
        ax.add_patch(poly)

        cx = sum(p[0] for p in points) / len(points)
        cy = sum(p[1] for p in points) / len(points)
        ax.text(
            cx, cy, name,
            ha="center", va="center",
            fontsize=10, weight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="skyblue", edgecolor="black", alpha=0.8),
        )

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_title("Mirage Mid Zones Auto-Refined")
    ax.axis("off")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()

    csv_path = Path(args.debug_csv)
    radar_path = Path(args.radar_png)
    out_json = Path(args.output_json)
    out_overlay = Path(args.output_overlay)

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    if not radar_path.exists():
        raise FileNotFoundError(radar_path)

    radar = Image.open(radar_path).convert("RGBA")
    width, height = radar.size

    df = pd.read_csv(csv_path)
    required = {"radar_x", "radar_y"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if "in_bounds" in df.columns:
        df = df[df["in_bounds"].fillna(False).astype(bool)].copy()

    df = df[["radar_x", "radar_y"]].dropna().copy()
    if df.empty:
        raise ValueError("No valid radar points")

    refined_px = {}
    diagnostics = {}

    for zone_name, norm_poly in SEED_ZONES.items():
        seed_poly_px = scale_polygon(norm_poly, width, height)
        seed_bbox = polygon_bbox(seed_poly_px)
        roi_bbox = expand_bbox(seed_bbox, width, height, args.roi_expand)
        local_df = points_in_bbox(df, roi_bbox)

        if len(local_df) < args.min_points:
            refined_px[zone_name] = seed_poly_px
            diagnostics[zone_name] = {
                "status": "fallback_seed",
                "points_in_roi": int(len(local_df)),
            }
            continue

        density = build_local_density(local_df, roi_bbox, sigma=args.sigma)
        refined = refine_zone(
            local_df=local_df,
            bbox=roi_bbox,
            density=density,
            seed_bbox_global=seed_bbox,
            q=args.threshold_quantile,
            min_points=args.min_points,
            margin_px=args.margin_px,
        )

        if refined is None:
            refined_px[zone_name] = seed_poly_px
            diagnostics[zone_name] = {
                "status": "fallback_seed",
                "points_in_roi": int(len(local_df)),
            }
        else:
            refined_px[zone_name] = refined
            diagnostics[zone_name] = {
                "status": "refined",
                "points_in_roi": int(len(local_df)),
            }

    result = {
        "map": "de_mirage",
        "image_width": width,
        "image_height": height,
        "zones_normalized": {
            name: to_normalized(points, width, height)
            for name, points in refined_px.items()
        },
        "zones_pixels": {
            name: [[round(x, 2), round(y, 2)] for x, y in points]
            for name, points in refined_px.items()
        },
        "diagnostics": diagnostics,
        "params": {
            "sigma": args.sigma,
            "threshold_quantile": args.threshold_quantile,
            "roi_expand": args.roi_expand,
            "min_points": args.min_points,
            "margin_px": args.margin_px,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    draw_overlay(radar_path, refined_px, out_overlay)

    print(str(out_json))
    print(str(out_overlay))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
