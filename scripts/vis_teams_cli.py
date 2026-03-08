#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from world_mapper import MAP_EXTENTS


def norm(s):
    if pd.isna(s):
        return ""
    return str(s).strip().upper()


def main():
    parser = argparse.ArgumentParser(description="Plot side kill locations on official radar")
    parser.add_argument("input_csv")
    parser.add_argument("map_image")
    parser.add_argument("output_png")
    parser.add_argument("--map", default="de_mirage")
    parser.add_argument("--side-a", default="CT")
    parser.add_argument("--side-b", default="TERRORIST")
    parser.add_argument("--title", default="CS2 Side Kill Locations")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    extent = MAP_EXTENTS[args.map]

    df["attacker_side"] = df["attacker_team_name"].apply(norm)

    side_a_df = df[df["attacker_side"] == norm(args.side_a)].copy()
    side_b_df = df[df["attacker_side"] == norm(args.side_b)].copy()

    print("Available sides:")
    print(sorted(df["attacker_side"].dropna().astype(str).unique().tolist()))
    print(f"{args.side_a}: {len(side_a_df)} rows")
    print(f"{args.side_b}: {len(side_b_df)} rows")

    map_img = plt.imread(args.map_image)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(map_img, extent=extent, alpha=0.82)

    if len(side_a_df) > 0:
        ax.scatter(
            side_a_df["user_X"], side_a_df["user_Y"],
            s=32, label=args.side_a,
            edgecolors="black", linewidths=0.8
        )

    if len(side_b_df) > 0:
        ax.scatter(
            side_b_df["user_X"], side_b_df["user_Y"],
            s=32, label=args.side_b,
            edgecolors="black", linewidths=0.8
        )

    ax.set_title(args.title, fontsize=22, weight="bold")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    if len(side_a_df) > 0 or len(side_b_df) > 0:
        ax.legend(loc="upper right", fontsize=16)
    ax.grid(alpha=0.15)

    out = Path(args.output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    print(out)

if __name__ == "__main__":
    raise SystemExit(main())
