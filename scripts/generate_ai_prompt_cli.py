#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an LLM prompt from CS2 Mirage zone analysis JSON."
    )
    parser.add_argument("summary_json", help="Path to mirage_zone_analysis.json")
    return parser.parse_args()


def pct(v: object) -> str:
    try:
        return f"{float(v) * 100:.1f}%"
    except Exception:
        return "N/A"


def main() -> int:
    args = parse_args()

    summary_path = Path(args.summary_json)
    if not summary_path.exists():
        print(f"ERROR: summary JSON not found: {summary_path}", file=sys.stderr)
        return 1

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    map_name = summary.get("map", "unknown")
    total_points = summary.get("total_points", 0)
    top_zone = summary.get("top_zone")
    top_zone_kills = summary.get("top_zone_kills", 0)
    mid_zone_kills = summary.get("mid_zone_kills", 0)
    mid_zone_share = summary.get("mid_zone_share", 0)
    outside_kills = summary.get("outside_kills", 0)
    outside_share = summary.get("outside_share", 0)
    dominant_side = summary.get("dominant_side", "UNKNOWN")
    most_contested_zone = summary.get("most_contested_zone")
    least_active_zone = summary.get("least_active_zone")
    total_t_kills = summary.get("total_t_kills", 0)
    total_ct_kills = summary.get("total_ct_kills", 0)
    key_takeaways = summary.get("key_takeaways", [])
    zone_totals = summary.get("zone_totals", [])
    zone_by_side = summary.get("zone_by_side", [])
    zone_summary = summary.get("zone_summary", [])

    prompt = f"""You are a CS2 tactical analyst and YouTube content strategist.

Your task:
Using the structured Mirage zone analysis below, create:
1) 3 SEO-friendly YouTube titles in Mongolian
2) 3 Mongolian thumbnail text options
3) a short YouTube description in Mongolian
4) a 60-90 second Mongolian script
5) a longer analytical Mongolian script

Output rules:
- Return ONLY valid raw JSON
- Do not use markdown
- Do not wrap output in triple backticks
- Be analytical, not clickbait
- Tone: scientific, tactical, insight-driven
- If evidence is weak, clearly say it is an MVP inference
- Focus on why one side likely controlled mid better
- Use the numeric evidence below
- Keep thumbnail texts short and punchy
- Titles should be interesting but not deceptive

Required output JSON schema:
{{
  "youtube_titles": ["", "", ""],
  "thumbnail_texts": ["", "", ""],
  "description": "",
  "short_script": "",
  "long_script": ""
}}

Structured analysis:
- Map: {map_name}
- Total tracked events: {total_points}
- Most active zone: {top_zone} ({top_zone_kills} kills)
- Mid-related kills: {mid_zone_kills} ({pct(mid_zone_share)})
- Outside-zone kills: {outside_kills} ({pct(outside_share)})
- Dominant attacking side in tracked events: {dominant_side}
- Most contested zone: {most_contested_zone}
- Least active zone: {least_active_zone}
- Total T-side kills: {total_t_kills}
- Total CT-side kills: {total_ct_kills}

Key takeaways:
{json.dumps(key_takeaways, ensure_ascii=False, indent=2)}

Zone totals:
{json.dumps(zone_totals, ensure_ascii=False, indent=2)}

Zone by side:
{json.dumps(zone_by_side, ensure_ascii=False, indent=2)}

Zone summary:
{json.dumps(zone_summary, ensure_ascii=False, indent=2)}

Interpretation priority:
- Explain whether the game flow was mid-centric or not
- Explain which side had stronger control or punish potential
- Highlight the most contested and most active areas
- Translate zone statistics into tactical storytelling
- Make the content suitable for CS2 analysis viewers on YouTube
"""

    print(prompt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
