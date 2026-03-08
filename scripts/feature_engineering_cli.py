import argparse
import json
from pathlib import Path

import pandas as pd

def norm(s):
    if pd.isna(s):
        return ""
    return str(s).strip().upper()

def top_zones(df, x_col="user_X", y_col="user_Y", bins=6):
    if len(df) == 0:
        return []

    x_bins = pd.cut(df[x_col], bins=bins)
    y_bins = pd.cut(df[y_col], bins=bins)

    grouped = (
        df.groupby([x_bins, y_bins], observed=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(3)
    )

    result = []
    for _, row in grouped.iterrows():
        result.append({
            "x_range": str(row[x_col]),
            "y_range": str(row[y_col]),
            "count": int(row["count"]),
        })
    return result

def summarize_side(df, side_name):
    side_df = df[df["attacker_side"] == norm(side_name)].copy()
    return {
        "side_name": side_name,
        "kills": int(len(side_df)),
        "awp_kills": int((side_df["weapon_norm"] == "awp").sum()),
        "headshots": int(side_df["headshot"].fillna(False).astype(bool).sum()) if "headshot" in side_df.columns else 0,
        "top_kill_zones": top_zones(side_df, "user_X", "user_Y"),
    }

def main():
    parser = argparse.ArgumentParser(description="Generate MVP feature summary JSON")
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    parser.add_argument("--map", default="de_mirage")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    df["attacker_side"] = df["attacker_team_name"].apply(norm)
    df["weapon_norm"] = df["weapon"].fillna("").astype(str).str.lower().str.strip()

    print("Available sides:")
    print(sorted(df["attacker_side"].dropna().astype(str).unique().tolist()))

    summary_ct = summarize_side(df, "CT")
    summary_t = summarize_side(df, "TERRORIST")

    if summary_ct["kills"] > summary_t["kills"]:
        main_pattern = "CT side had more kill events than TERRORIST"
    elif summary_t["kills"] > summary_ct["kills"]:
        main_pattern = "TERRORIST side had more kill events than CT"
    else:
        main_pattern = "CT and TERRORIST had equal kill events"

    result = {
        "map": args.map,
        "ct_side": summary_ct,
        "t_side": summary_t,
        "main_pattern": main_pattern,
    }

    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
