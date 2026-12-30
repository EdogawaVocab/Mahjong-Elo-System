#!/usr/bin/env python3
"""
Pull the games, rate everyone, and write the files the spreadsheet and the bot use.

  python update_ratings.py                       # games from Airtable (needs AIRTABLE_TOKEN, AIRTABLE_BASE_ID)
  python update_ratings.py --from-csv games.csv  # games from CSV file(s) instead (handy for testing)

Every run replays all games from scratch, so a corrected or deleted game in Airtable is picked up on the
next run. Players are ordered and ranked by conservative elo (mu - 3*sigma on the 1500 scale).

Writes into --out-dir (default ./output):
  ratings.xlsx    the spreadsheet for people (Ratings / Games / Notes sheets)
  ratings.json    the same ratings in a form the Discord bot reads
  changes.json    who moved since the previous run (conservative elo and rank), for the bot to announce
  ratings_prev.json  the previous run's ratings (used to work out the changes)

Needs csv_to_spreadsheet.py, mahjong_trueskill_margin.py and airtable_source.py in the same folder.
Requires: pandas, trueskill, openpyxl, requests
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import mahjong_trueskill_margin as mtm
from csv_to_spreadsheet import build_workbook


def write_json_atomic(path, obj):
    """Writes to a temporary file first, so the bot never reads a half-written file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def compute_changes(previous, current, threshold=1.0):
    """Compares two lists of player rows (as in ratings.json) and lists what moved.

    Margin weights are recomputed on every run, so adding one game nudges everyone's rating by a fraction
    of a point; changes smaller than `threshold` conservative-elo points are ignored unless the rank changed.
    """
    before = {p["name"]: p for p in previous}
    out = []
    for p in current:
        b = before.get(p["name"])
        if b is None:
            out.append({"name": p["name"], "new": True, "conservative": p["conservative"], "rank": p["rank"]})
            continue
        d = p["conservative"] - b["conservative"]
        if abs(d) >= threshold or p["rank"] != b["rank"]:
            out.append({"name": p["name"], "new": False,
                        "conservative_before": b["conservative"], "conservative": p["conservative"],
                        "delta": d, "rank_before": b["rank"], "rank": p["rank"]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-csv", nargs="+", metavar="CSV", help="read games from CSV file(s) instead of Airtable")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--min-hanchans", type=float, default=5)
    ap.add_argument("--clip-low", type=float, default=0.5)
    ap.add_argument("--clip-high", type=float, default=1.5)
    ap.add_argument("--east-weight", type=float, default=1.0)
    ap.add_argument("--airtable-view", default=os.environ.get("AIRTABLE_VIEW"),
                    help="Airtable view name or ID to read games from (default: $AIRTABLE_VIEW). The chombo columns are "
                         "only filled in the Detailed view, and only records visible in the view are returned.")
    ap.add_argument("--chombo-elo", type=float, default=mtm.CHOMBO_ELO, help="elo deducted per chombo, after rating (0 = off)")
 
    args = ap.parse_args()
    args.sort_by, args.no_weights = "conservative", False     # what build_workbook expects
 
    if args.from_csv:
        games = mtm.load_games(args.from_csv)
        skipped = []
    else:
        import airtable_source
        games, skipped = airtable_source.fetch_games(view=args.airtable_view)
    if not games:
        sys.exit("No games found.")
    if skipped:
        print(f"Warning: skipped {len(skipped)} incomplete Airtable rows: {', '.join(skipped[:5])}"
              + (" ..." if len(skipped) > 5 else ""))
 
    rated_games = mtm.apply_chombo_penalties(games, penalty=mtm.CHOMBO_PENALTY)
 
    pair_weights = mtm.pairwise_margin_weights(games, args.clip_low, args.clip_high)
    weights = mtm.game_weight_summaries(pair_weights)
    table = mtm.rate_all(rated_games, args.clip_low, args.clip_high, args.east_weight, args.min_hanchans,
                         chombo_elo=args.chombo_elo, raw_games=games)
    table = table.sort_values("conservative", ascending=False).reset_index(drop=True)
 
    players = [{"name": r.player, "rank": i + 1, "games": int(r.games), "hanchans": float(r.hanchans),
                "avg_place": float(r.avg_place), "mu": float(r.mu), "sigma": float(r.sigma), "chombos": int(r.chombos),
                "elo": float(r.elo), "conservative": float(r.conservative)}
               for i, r in enumerate(table.itertuples(index=False))]
 
    os.makedirs(args.out_dir, exist_ok=True)
    path = lambda name: os.path.join(args.out_dir, name)
 
    previous = []
    if os.path.exists(path("ratings.json")):
        with open(path("ratings.json"), encoding="utf-8") as fh:
            previous = json.load(fh)["players"]
        write_json_atomic(path("ratings_prev.json"), {"players": previous})
 
    snapshot = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "games_used": len(games), "sorted_by": "conservative", "players": players}
    write_json_atomic(path("ratings.json"), snapshot)
    changes = compute_changes(previous, players) if previous else []
    write_json_atomic(path("changes.json"), {"generated_at": snapshot["generated_at"], "changes": changes})
    build_workbook(games, table, weights, args).save(path("ratings.xlsx"))
 
    print(f"Rated {len(games)} games; {len(players)} players listed; {len(changes)} changes since last run "
          f"-> {args.out_dir}/")
 
 


if __name__ == "__main__":
    main()
