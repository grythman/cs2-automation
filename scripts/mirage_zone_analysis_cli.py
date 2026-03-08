#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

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

MID_RELATED_ZONES = {
    "top_mid",
    "mid",
    "window",
    "short",
    "connector",
    "underpass",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze Mirage zones from debugCsv")
    p.add_argument("debug_csv", help="debug CSV with radar_x/radar_y")
    p.add_argument("output_json", help="analysis JSON output")
    p.add_argument("--zones-json", default=None, help="Refined zones JSON path")
    p.add_argument("--zone-table-csv", required=True, help="Detailed zone table CSV")
    p.add_argument("--summary-csv", required=True, help="Zone summary CSV")
    return p.parse_args()


def load_zones(zones_json: str | None) -> tuple[dict[str, list[list[float]]], str]:
    if not zones_json:
        return DEFAULT_ZONES_NORMALIZED, "normalized"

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


def point_in_polygon(x: float, y: float, polygon: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(polygon)
    j = n - 1

    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i

    return inside


def guess_side_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    attacker_col = None
    victim_col = None

    for c in ["attacker_side", "attacker_team_side", "attacker_team", "side"]:
        if c in df.columns:
            attacker_col = c
            break

    for c in ["victim_side", "victim_team_side", "victim_team"]:
        if c in df.columns:
            victim_col = c
            break

    return attacker_col, victim_col


def normalize_side(v: object) -> str:
    s = str(v).strip().lower()

    if s in {"t", "terrorist", "attack", "attacker", "offense"}:
        return "T"
    if s in {"ct", "counter-terrorist", "defense", "defender"}:
        return "CT"

    # team name fallback
    if "terror" in s:
        return "T"
    if "counter" in s:
        return "CT"

    return "UNKNOWN"


def safe_round(v: float, n: int = 4) -> float:
    return round(float(v), n)


def main() -> int:
    args = parse_args()

    csv_path = Path(args.debug_csv)
    out_json = Path(args.output_json)
    zone_table_csv = Path(args.zone_table_csv)
    summary_csv = Path(args.summary_csv)

    if not csv_path.exists():
        raise FileNotFoundError(f"debug CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required = {"radar_x", "radar_y"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if "image_width" not in df.columns or "image_height" not in df.columns:
        raise ValueError("debug CSV must contain image_width and image_height")

    if "in_bounds" in df.columns:
        df = df[df["in_bounds"].fillna(False).astype(bool)].copy()

    df = df[df["radar_x"].notna() & df["radar_y"].notna()].copy()
    if df.empty:
        raise ValueError("No valid rows in debug CSV")

    width = int(df["image_width"].iloc[0])
    height = int(df["image_height"].iloc[0])

    zones_raw, mode = load_zones(args.zones_json)
    zones_px = {
        name: to_pixel_points(points, mode, width, height)
        for name, points in zones_raw.items()
    }

    attacker_side_col, victim_side_col = guess_side_columns(df)

    records: list[dict] = []

    for _, row in df.iterrows():
        x = float(row["radar_x"])
        y = float(row["radar_y"])

        matched_zone = "outside"
        for zone_name, poly in zones_px.items():
            if point_in_polygon(x, y, poly):
                matched_zone = zone_name
                break

        attacker_side = normalize_side(row[attacker_side_col]) if attacker_side_col else "UNKNOWN"
        victim_side = normalize_side(row[victim_side_col]) if victim_side_col else "UNKNOWN"

        records.append({
            "point_index": int(row["point_index"]) if "point_index" in row and pd.notna(row["point_index"]) else None,
            "radar_x": x,
            "radar_y": y,
            "zone": matched_zone,
            "attacker_side": attacker_side,
            "victim_side": victim_side,
            "tick": row["tick"] if "tick" in df.columns else None,
            "round_num": row["round_num"] if "round_num" in df.columns else None,
            "attacker_name": row["attacker_name"] if "attacker_name" in df.columns else None,
            "victim_name": row["victim_name"] if "victim_name" in df.columns else None,
            "weapon": row["weapon"] if "weapon" in df.columns else None,
            "headshot": row["headshot"] if "headshot" in df.columns else None,
        })

    zone_df = pd.DataFrame(records)

    zone_table_csv.parent.mkdir(parents=True, exist_ok=True)
    zone_df.to_csv(zone_table_csv, index=False, encoding="utf-8-sig")

    zone_totals = (
        zone_df.groupby("zone", dropna=False)
        .size()
        .reset_index(name="total_kills")
        .sort_values("total_kills", ascending=False)
        .reset_index(drop=True)
    )

    zone_by_side = (
        zone_df.groupby(["zone", "attacker_side"], dropna=False)
        .size()
        .reset_index(name="kills")
        .sort_values(["zone", "kills"], ascending=[True, False])
        .reset_index(drop=True)
    )

    zone_summary = zone_by_side.pivot_table(
        index="zone",
        columns="attacker_side",
        values="kills",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()

    if "T" not in zone_summary.columns:
        zone_summary["T"] = 0
    if "CT" not in zone_summary.columns:
        zone_summary["CT"] = 0
    if "UNKNOWN" not in zone_summary.columns:
        zone_summary["UNKNOWN"] = 0

    zone_summary["total_kills"] = zone_summary["T"] + zone_summary["CT"] + zone_summary["UNKNOWN"]
    zone_summary["t_share"] = zone_summary.apply(
        lambda r: safe_round(r["T"] / r["total_kills"]) if r["total_kills"] > 0 else 0.0,
        axis=1,
    )
    zone_summary["ct_share"] = zone_summary.apply(
        lambda r: safe_round(r["CT"] / r["total_kills"]) if r["total_kills"] > 0 else 0.0,
        axis=1,
    )
    zone_summary["contest_score"] = (zone_summary["T"] - zone_summary["CT"]).abs()

    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    zone_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    total_points = int(len(zone_df))
    outside_kills = int((zone_df["zone"] == "outside").sum())
    outside_share = safe_round(outside_kills / total_points) if total_points > 0 else 0.0

    mid_related_kills = int(zone_df["zone"].isin(MID_RELATED_ZONES).sum())
    mid_zone_share = safe_round(mid_related_kills / total_points) if total_points > 0 else 0.0

    top_zone = None
    top_zone_kills = 0
    if not zone_totals.empty:
        top_zone = str(zone_totals.iloc[0]["zone"])
        top_zone_kills = int(zone_totals.iloc[0]["total_kills"])

    dominant_side = "UNKNOWN"
    total_t = int((zone_df["attacker_side"] == "T").sum())
    total_ct = int((zone_df["attacker_side"] == "CT").sum())
    if total_t > total_ct:
        dominant_side = "T"
    elif total_ct > total_t:
        dominant_side = "CT"

    contested_candidates = zone_summary[zone_summary["zone"] != "outside"].copy()
    if not contested_candidates.empty:
        contested_candidates["balance_gap"] = (contested_candidates["T"] - contested_candidates["CT"]).abs()
        contested_candidates = contested_candidates.sort_values(
            ["balance_gap", "total_kills"],
            ascending=[True, False],
        )
        most_contested_zone = str(contested_candidates.iloc[0]["zone"])
    else:
        most_contested_zone = None

    non_outside = zone_summary[zone_summary["zone"] != "outside"].copy()
    if not non_outside.empty:
        least_active_zone = str(
            non_outside.sort_values("total_kills", ascending=True).iloc[0]["zone"]
        )
    else:
        least_active_zone = None

    key_takeaways: list[str] = []

    key_takeaways.append(
        f"Mid-related zones accounted for {safe_round(mid_zone_share * 100, 2)}% of tracked kills."
    )

    if top_zone is not None:
        key_takeaways.append(
            f"The most active zone was {top_zone} with {top_zone_kills} kills."
        )

    if dominant_side in {"T", "CT"}:
        key_takeaways.append(
            f"{dominant_side} side produced more tracked kills overall in the sampled data."
        )

    if most_contested_zone:
        key_takeaways.append(
            f"The most contested area was {most_contested_zone}, where both sides were active."
        )

    if outside_share >= 0.35:
        key_takeaways.append(
            f"A large share of kills happened outside the defined mid zones ({safe_round(outside_share * 100, 2)}%)."
        )
    else:
        key_takeaways.append(
            f"Only {safe_round(outside_share * 100, 2)}% of kills happened outside the defined mid zones."
        )

    result = {
        "map": "de_mirage",
        "zones_source": mode if args.zones_json else "default_normalized",
        "total_points": total_points,
        "top_zone": top_zone,
        "top_zone_kills": top_zone_kills,
        "mid_zone_kills": mid_related_kills,
        "mid_zone_share": mid_zone_share,
        "outside_kills": outside_kills,
        "outside_share": outside_share,
        "dominant_side": dominant_side,
        "most_contested_zone": most_contested_zone,
        "least_active_zone": least_active_zone,
        "total_t_kills": total_t,
        "total_ct_kills": total_ct,
        "zone_totals": zone_totals.to_dict(orient="records"),
        "zone_by_side": zone_by_side.to_dict(orient="records"),
        "zone_summary": zone_summary.to_dict(orient="records"),
        "key_takeaways": key_takeaways,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(str(out_json))
    print(str(zone_table_csv))
    print(str(summary_csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
