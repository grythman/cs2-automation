#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import pandas as pd

ZONE_RECTS = {
    "top_mid": (-200, 900, -700, -250),
    "mid": (-250, 650, -250, 250),
    "window": (-700, -300, 250, 650),
    "connector": (-150, 120, -850, -300),
    "short": (-1100, -650, -300, 250),
    "underpass": (-500, -80, -550, -100),
}

MID_ZONES = {"top_mid", "mid", "window", "connector", "short", "underpass"}
PRESSURE_ZONES = {"window", "connector"}


def norm_side(value: object) -> str:
    if pd.isna(value):
        return "UNKNOWN"
    return str(value).strip().upper()


def point_in_rect(x: float, y: float, rect: Tuple[float, float, float, float]) -> bool:
    x_min, x_max, y_min, y_max = rect
    return x_min <= x <= x_max and y_min <= y <= y_max


def get_zone(x: object, y: object) -> str:
    if pd.isna(x) or pd.isna(y):
        return "unknown"
    try:
        xf = float(x)
        yf = float(y)
    except Exception:
        return "unknown"
    for zone_name, rect in ZONE_RECTS.items():
        if point_in_rect(xf, yf, rect):
            return zone_name
    return "other"


def build_zone_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["attacker_side"] = df["attacker_team_name"].apply(norm_side) if "attacker_team_name" in df.columns else "UNKNOWN"
    df["victim_zone"] = df.apply(lambda r: get_zone(r.get("user_X"), r.get("user_Y")), axis=1)
    df["attacker_zone"] = df.apply(lambda r: get_zone(r.get("attacker_X"), r.get("attacker_Y")), axis=1)
    return df


def pct(num: int, den: int) -> float:
    if den == 0:
        return 0.0
    return round((num / den) * 100, 2)


def main():
    parser = argparse.ArgumentParser(description="Compute Mirage mid control scores from kill CSV")
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    df = build_zone_cols(df)

    total_deaths = len(df)
    mid_deaths_df = df[df["victim_zone"].isin(MID_ZONES)].copy()
    mid_deaths = len(mid_deaths_df)

    ct_mid_kills = int((mid_deaths_df["attacker_side"] == "CT").sum())
    t_mid_kills = int((mid_deaths_df["attacker_side"] == "TERRORIST").sum())

    ct_mid_kill_share = pct(ct_mid_kills, mid_deaths)
    t_mid_kill_share = pct(t_mid_kills, mid_deaths)

    pressure_df = df[df["victim_zone"].isin(PRESSURE_ZONES)].copy()
    pressure_total = len(pressure_df)
    ct_pressure_kills = int((pressure_df["attacker_side"] == "CT").sum())
    t_pressure_kills = int((pressure_df["attacker_side"] == "TERRORIST").sum())

    connector_deaths = int((df["victim_zone"] == "connector").sum())
    window_deaths = int((df["victim_zone"] == "window").sum())
    connector_ct = int(((df["victim_zone"] == "connector") & (df["attacker_side"] == "CT")).sum())
    window_ct = int(((df["victim_zone"] == "window") & (df["attacker_side"] == "CT")).sum())

    connector_window_pressure_score = round(pct(connector_ct + window_ct, max(connector_deaths + window_deaths, 1)), 2)

    if mid_deaths == 0:
        interpretation = "No meaningful mid fights detected."
    elif ct_mid_kill_share >= 60 and connector_window_pressure_score >= 60:
        interpretation = "CT side strongly controlled Mirage mid, especially through connector/window pressure."
    elif t_mid_kill_share >= 60:
        interpretation = "T side found more success in mid fights."
    else:
        interpretation = "Mid control was contested without a dominant side."

    result = {
        "map": "de_mirage",
        "total_deaths": total_deaths,
        "mid_related_deaths": mid_deaths,
        "mid_related_deaths_pct": pct(mid_deaths, total_deaths),
        "ct_mid_kills": ct_mid_kills,
        "t_mid_kills": t_mid_kills,
        "ct_mid_kill_share_pct": ct_mid_kill_share,
        "t_mid_kill_share_pct": t_mid_kill_share,
        "connector_deaths": connector_deaths,
        "window_deaths": window_deaths,
        "connector_ct_kills": connector_ct,
        "window_ct_kills": window_ct,
        "connector_window_pressure_score_pct": connector_window_pressure_score,
        "ct_pressure_share_pct": pct(ct_pressure_kills, pressure_total),
        "t_pressure_share_pct": pct(t_pressure_kills, pressure_total),
        "interpretation": interpretation,
    }

    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved JSON: {out}")
    print("\n=== MID CONTROL SCORE ===")
    print(f"Total deaths: {total_deaths}")
    print(f"Mid-related deaths: {mid_deaths} ({result['mid_related_deaths_pct']}%)")
    print(f"CT mid kill share: {ct_mid_kill_share}%")
    print(f"T mid kill share: {t_mid_kill_share}%")
    print(f"Connector/Window pressure score: {connector_window_pressure_score}%")
    print(f"Interpretation: {interpretation}")


if __name__ == "__main__":
    raise SystemExit(main())
