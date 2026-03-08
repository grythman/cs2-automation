import argparse
import json
from pathlib import Path

from demoparser2 import DemoParser


def main():
    parser = argparse.ArgumentParser(description="Extract CS2 kill events from demo to CSV")
    parser.add_argument("demo_file", help="Path to .dem file")
    parser.add_argument("output_csv", help="Path to output CSV")
    parser.add_argument("--summary-json", dest="summary_json", default=None, help="Optional summary JSON path")
    args = parser.parse_args()

    demo_path = Path(args.demo_file)
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    dp = DemoParser(str(demo_path))

    df_kills = dp.parse_event("player_death", player=["X", "Y", "team_name"])
    
    wanted_cols = [
        "tick",
        "user_X",
        "user_Y",
        "attacker_X",
        "attacker_Y",
        "attacker_name",
        "attacker_team_name",
        "user_name",
        "user_team_name",
        "weapon",
        "headshot",
        "ct_team_name",
        "t_team_name",
    ]

    existing_cols = [c for c in wanted_cols if c in df_kills.columns]
    df_final = df_kills[existing_cols].copy()

    if "user_X" in df_final.columns and "user_Y" in df_final.columns:
        df_final = df_final.dropna(subset=["user_X", "user_Y"])

    df_final.to_csv(out_csv, index=False)

    print(f"Saved CSV: {out_csv}")
    print("Columns:", df_final.columns.tolist())
    print(f"Rows: {len(df_final)}")

    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "demo_file": str(demo_path),
            "output_csv": str(out_csv),
            "rows": int(len(df_final)),
            "columns": df_final.columns.tolist(),
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"Saved summary: {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
