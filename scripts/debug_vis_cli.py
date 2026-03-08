#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug CS2 attacker positions on radar.")
    parser.add_argument("parsed_csv", help="Input parsed kills CSV")
    parser.add_argument("radar_png", help="Radar image path")
    parser.add_argument("output_png", help="Output debug PNG path")
    parser.add_argument(
        "--output-csv",
        required=True,
        help="Output CSV with raw/transformed coordinates",
    )
    parser.add_argument(
        "--x-col",
        default="attacker_x",
        help="Column name for world X coordinate",
    )
    parser.add_argument(
        "--y-col",
        default="attacker_y",
        help="Column name for world Y coordinate",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=100,
        help="Max number of points to render for debug",
    )
    parser.add_argument(
        "--map-pos-x",
        type=float,
        required=True,
        help="Radar transform origin X",
    )
    parser.add_argument(
        "--map-pos-y",
        type=float,
        required=True,
        help="Radar transform origin Y",
    )
    parser.add_argument(
        "--map-scale",
        type=float,
        required=True,
        help="Radar transform scale",
    )
    parser.add_argument(
        "--flip-y",
        action="store_true",
        help="Flip Y axis using standard CS radar transform",
    )
    return parser.parse_args()


def resolve_column(df: pd.DataFrame, requested: str) -> str:
    lower_map = {c.lower(): c for c in df.columns}

    if requested in df.columns:
        return requested

    if requested.lower() in lower_map:
        return lower_map[requested.lower()]

    raise ValueError(
        f"Missing column (case-insensitive): {requested}. "
        f"Available columns: {list(df.columns)}"
    )


def get_existing_columns_case_insensitive(df: pd.DataFrame, candidates: list[str]) -> list[str]:
    lower_map = {c.lower(): c for c in df.columns}
    found: list[str] = []
    seen: set[str] = set()

    for c in candidates:
        key = c.lower()
        if key in lower_map:
            real = lower_map[key]
            if real not in seen:
                found.append(real)
                seen.add(real)

    return found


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


def main() -> int:
    args = parse_args()

    parsed_path = Path(args.parsed_csv)
    radar_path = Path(args.radar_png)
    output_png = Path(args.output_png)
    output_csv = Path(args.output_csv)

    if not parsed_path.exists():
        raise FileNotFoundError(f"Parsed CSV not found: {parsed_path}")
    if not radar_path.exists():
        raise FileNotFoundError(f"Radar PNG not found: {radar_path}")

    df = pd.read_csv(parsed_path)

    x_col = resolve_column(df, args.x_col)
    y_col = resolve_column(df, args.y_col)

    df = df.copy()
    df = df[df[x_col].notna() & df[y_col].notna()].reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid rows after filtering non-null coordinates")

    if args.sample > 0:
        df = df.head(args.sample).copy()

    radar_img = Image.open(radar_path).convert("RGBA")
    width, height = radar_img.size

    df["point_index"] = range(1, len(df) + 1)
    df["raw_x"] = pd.to_numeric(df[x_col], errors="coerce")
    df["raw_y"] = pd.to_numeric(df[y_col], errors="coerce")

    df["radar_x"], df["radar_y"] = world_to_radar(
        df["raw_x"],
        df["raw_y"],
        args.map_pos_x,
        args.map_pos_y,
        args.map_scale,
        args.flip_y,
    )

    df["image_width"] = int(width)
    df["image_height"] = int(height)

    df["in_bounds"] = (
        (df["radar_x"] >= 0)
        & (df["radar_x"] <= width)
        & (df["radar_y"] >= 0)
        & (df["radar_y"] <= height)
    )
    df["oob"] = ~df["in_bounds"]

    export_cols = [
        "point_index",
        "raw_x",
        "raw_y",
        "radar_x",
        "radar_y",
        "image_width",
        "image_height",
        "in_bounds",
        "oob",
    ]

    passthrough_candidates = [
        "tick",
        "round_num",
        "round",
        "map_name",
        "map",
        "attacker_name",
        "attacker_team",
        "attacker_team_name",
        "attacker_side",
        "attacker_team_side",
        "victim_name",
        "victim_team",
        "victim_team_name",
        "victim_side",
        "victim_team_side",
        "user_name",
        "user_team_name",
        "side",
        "weapon",
        "headshot",
    ]
    passthrough_cols = get_existing_columns_case_insensitive(df, passthrough_candidates)

    # duplicate col-оос хамгаална
    final_cols: list[str] = []
    seen: set[str] = set()
    for c in export_cols + passthrough_cols:
        if c not in seen:
            final_cols.append(c)
            seen.add(c)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df[final_cols].to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(radar_img)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)

    in_df = df[df["in_bounds"]].copy()
    oob_df = df[df["oob"]].copy()

    if not in_df.empty:
        ax.scatter(in_df["radar_x"], in_df["radar_y"], s=30, alpha=0.9)

        for _, row in in_df.iterrows():
            ax.text(
                float(row["radar_x"]) + 4,
                float(row["radar_y"]) - 4,
                str(int(row["point_index"])),
                fontsize=8,
            )

    if not oob_df.empty:
        clipped_x = oob_df["radar_x"].clip(0, width)
        clipped_y = oob_df["radar_y"].clip(0, height)
        ax.scatter(clipped_x, clipped_y, s=40, marker="x", alpha=0.9)

        for (_, row), x, y in zip(oob_df.iterrows(), clipped_x, clipped_y):
            ax.text(
                float(x) + 4,
                float(y) - 4,
                f'{int(row["point_index"])}*',
                fontsize=8,
            )

    oob_count = int(df["oob"].sum())
    ax.set_title(
        f"Debug Attackers | n={len(df)} | oob={oob_count} | x_col={x_col} | y_col={y_col}"
    )
    ax.axis("off")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(str(output_png))
    print(str(output_csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
