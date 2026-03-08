#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QC checker for CS2 radar-transformed debug coordinates."
    )
    parser.add_argument("debug_csv", help="CSV exported by debug_vis_cli.py")
    parser.add_argument("radar_png", help="Radar image path")
    parser.add_argument("output_json", help="QC summary JSON output path")
    parser.add_argument(
        "--sample-dir",
        required=True,
        help="Directory for sample screenshots",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=12,
        help="How many sample screenshots to generate",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=180,
        help="Crop tile size in pixels",
    )
    parser.add_argument(
        "--max-oob-ratio",
        type=float,
        default=0.10,
        help="Threshold for OOB ratio warning",
    )
    return parser.parse_args()


def safe_float(v) -> float | None:
    try:
        if pd.isna(v):
            return None
        return float(v)
    except Exception:
        return None


def crop_box(cx: float, cy: float, width: int, height: int, tile: int) -> tuple[int, int, int, int]:
    half = tile // 2
    x1 = max(0, int(round(cx)) - half)
    y1 = max(0, int(round(cy)) - half)
    x2 = min(width, x1 + tile)
    y2 = min(height, y1 + tile)

    # edge clamp
    x1 = max(0, x2 - tile)
    y1 = max(0, y2 - tile)
    return x1, y1, x2, y2


def save_sample_crop(
    radar_img,
    row: pd.Series,
    out_path: Path,
    tile_size: int,
    width: int,
    height: int,
) -> dict:
    radar_x = safe_float(row.get("radar_x"))
    radar_y = safe_float(row.get("radar_y"))
    point_index = int(row["point_index"])
    is_oob = bool(row.get("oob", False))

    if radar_x is None or radar_y is None:
        return {
            "point_index": point_index,
            "path": str(out_path),
            "status": "skipped_null_radar_coords",
        }

    clipped_x = min(max(radar_x, 0), width)
    clipped_y = min(max(radar_y, 0), height)

    x1, y1, x2, y2 = crop_box(clipped_x, clipped_y, width, height, tile_size)
    crop = radar_img.crop((x1, y1, x2, y2))

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(crop)

    local_x = clipped_x - x1
    local_y = clipped_y - y1

    ax.scatter([local_x], [local_y], s=40, marker="x" if is_oob else "o")
    ax.text(local_x + 4, local_y - 4, str(point_index), fontsize=9)

    title = f"idx={point_index} | oob={int(is_oob)}"
    ax.set_title(title)
    ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return {
        "point_index": point_index,
        "path": str(out_path),
        "status": "ok",
        "oob": is_oob,
        "radar_x": radar_x,
        "radar_y": radar_y,
    }


def main() -> int:
    args = parse_args()

    debug_csv = Path(args.debug_csv)
    radar_png = Path(args.radar_png)
    output_json = Path(args.output_json)
    sample_dir = Path(args.sample_dir)

    if not debug_csv.exists():
        raise FileNotFoundError(f"Debug CSV not found: {debug_csv}")
    if not radar_png.exists():
        raise FileNotFoundError(f"Radar image not found: {radar_png}")

    df = pd.read_csv(debug_csv)

    required_cols = ["point_index", "raw_x", "raw_y", "radar_x", "radar_y", "oob", "in_bounds"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df.empty:
        raise ValueError("Debug CSV is empty")

    radar_img = Image.open(radar_png).convert("RGBA")
    width, height = radar_img.size

    total_points = int(len(df))
    oob_count = int(df["oob"].fillna(False).astype(bool).sum())
    in_bounds_count = total_points - oob_count
    oob_ratio = (oob_count / total_points) if total_points else 0.0

    radar_x_min = safe_float(df["radar_x"].min())
    radar_x_max = safe_float(df["radar_x"].max())
    radar_y_min = safe_float(df["radar_y"].min())
    radar_y_max = safe_float(df["radar_y"].max())

    raw_x_min = safe_float(df["raw_x"].min())
    raw_x_max = safe_float(df["raw_x"].max())
    raw_y_min = safe_float(df["raw_y"].min())
    raw_y_max = safe_float(df["raw_y"].max())

    warnings: list[str] = []

    if oob_ratio > args.max_oob_ratio:
        warnings.append(
            f"OOB ratio too high: {oob_ratio:.3f} > threshold {args.max_oob_ratio:.3f}"
        )

    if radar_x_min is not None and radar_x_min < -0.05 * width:
        warnings.append("radar_x_min is strongly negative; possible bad origin/scale")
    if radar_y_min is not None and radar_y_min < -0.05 * height:
        warnings.append("radar_y_min is strongly negative; possible bad origin/scale")
    if radar_x_max is not None and radar_x_max > 1.05 * width:
        warnings.append("radar_x_max exceeds image width significantly")
    if radar_y_max is not None and radar_y_max > 1.05 * height:
        warnings.append("radar_y_max exceeds image height significantly")

    # sample selection
    in_df = df[df["in_bounds"].fillna(False).astype(bool)].copy()
    oob_df = df[df["oob"].fillna(False).astype(bool)].copy()

    samples: list[pd.Series] = []

    # 1) OOB samples first
    if not oob_df.empty:
        samples.extend(list(oob_df.head(max(1, args.sample_count // 2)).itertuples(index=False, name=None)))

    # 2) spread in-bounds samples
    remaining = args.sample_count - len(samples)
    if remaining > 0 and not in_df.empty:
        take_idx = sorted(set(
            int(round(i))
            for i in pd.Series(range(len(in_df))).sample(
                n=min(remaining, len(in_df)),
                random_state=42,
                replace=False,
            ).tolist()
        ))
        samples.extend(list(in_df.iloc[take_idx].itertuples(index=False, name=None)))

    # rebuild rows safely from combined sample indexes
    sample_rows = []
    used_indices = set()
    for _, row in pd.concat([
        oob_df.head(max(1, args.sample_count // 2)),
        in_df.sample(n=min(max(0, args.sample_count - min(len(oob_df), max(1, args.sample_count // 2))), len(in_df)), random_state=42) if not in_df.empty else in_df
    ], ignore_index=True).iterrows():
        idx = int(row["point_index"])
        if idx in used_indices:
            continue
        used_indices.add(idx)
        sample_rows.append(row)
        if len(sample_rows) >= args.sample_count:
            break

    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_outputs = []

    for row in sample_rows:
        point_index = int(row["point_index"])
        out_path = sample_dir / f"sample_{point_index:03d}.png"
        meta = save_sample_crop(
            radar_img=radar_img,
            row=row,
            out_path=out_path,
            tile_size=args.tile_size,
            width=width,
            height=height,
        )
        sample_outputs.append(meta)

    summary = {
        "status": "warning" if warnings else "ok",
        "debug_csv": str(debug_csv),
        "radar_png": str(radar_png),
        "image": {
            "width": width,
            "height": height,
        },
        "counts": {
            "total_points": total_points,
            "in_bounds_count": in_bounds_count,
            "oob_count": oob_count,
            "oob_ratio": round(oob_ratio, 6),
        },
        "ranges": {
            "raw_x": {"min": raw_x_min, "max": raw_x_max},
            "raw_y": {"min": raw_y_min, "max": raw_y_max},
            "radar_x": {"min": radar_x_min, "max": radar_x_max},
            "radar_y": {"min": radar_y_min, "max": radar_y_max},
        },
        "thresholds": {
            "max_oob_ratio": args.max_oob_ratio,
        },
        "warnings": warnings,
        "sample_screenshots": sample_outputs,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(str(output_json))
    print(str(sample_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
