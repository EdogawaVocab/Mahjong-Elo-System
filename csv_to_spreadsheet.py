#!/usr/bin/env python3
"""
Turn game CSVs into a spreadsheet of calculated ratings.

  python csv_to_spreadsheet.py games.csv -o ratings.xlsx
  python csv_to_spreadsheet.py games_2025.csv games_2026.csv -o ratings.xlsx --min-hanchans 5

Reads your Airtable-style game export(s), rates every player with margin-weighted TrueSkill
(see mahjong_trueskill_margin.py, which must sit in the same folder), and writes an .xlsx with:
  - "Ratings": one row per player, rated elo and a conservative elo (formulas, so they stay live)
  - "Games":   every game that was used, with its margin weight, for checking
  - "Notes":   the settings used and how to read the numbers

Required CSV columns:
  Game ID, Timestamp, Game length, and for each of First/Second/Third/Fourth:
  "<Place> place name" and "<Place> place"  (the final score)

Requires: pandas, trueskill, openpyxl
"""
import argparse
import os
import sys

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import mahjong_trueskill_margin as mtm

HEADER_FONT = Font(name="Arial", bold=True, color="FFFFFF", size=10)
HEADER_FILL = PatternFill("solid", start_color="1F3864")
BODY_FONT = Font(name="Arial", size=10)
NOTE_FONT = Font(name="Arial", size=9)


def check_columns(paths):
    """Fails early, with a readable message, if a CSV is missing a column the rating code needs."""
    needed = ["Game ID", "Timestamp", "Game length"]
    for p in mtm.PLACES:
        needed += [f"{p} place name", f"{p} place"]
    for path in paths:
        if not os.path.exists(path):
            sys.exit(f"File not found: {path}")
        cols = set(pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns)
        missing = [c for c in needed if c not in cols]
        if missing:
            sys.exit(f"{path} is missing these columns: {', '.join(missing)}")


def style_header(ws, row=1, height=32):
    for c in ws[row]:
        if c.value is not None:
            c.font, c.fill = HEADER_FONT, HEADER_FILL
            c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
    ws.row_dimensions[row].height = height


def build_workbook(games, table, weights, args):
    wb = Workbook()

    # ---- Ratings -----------------------------------------------------------
    ws = wb.active
    ws.title = "Ratings"
    ws.append(["Rank", "Player", "Games", "Hanchans", "Avg place", "mu", "sigma",
               "Elo (1500 scale)", "Conservative elo (mu - 3*sigma)", "Chombos"])
    for i, r in enumerate(table.itertuples(index=False)):
        row = i + 2
        ws.append([None, r.player, int(r.games), float(r.hanchans), float(r.avg_place),
                   float(r.mu), float(r.sigma),
                   f"=1500+40*(F{row}-25)-$M$1*J{row}",
                   f"=1500+40*((F{row}-3*G{row})-25)-$M$1*J{row}",
                   int(r.chombos)])
        ws.cell(row=row, column=1, value=f"=RANK(I{row},$I$2:$I${len(table) + 1},0)")
    last = len(table) + 1
    style_header(ws)
    for row in ws.iter_rows(min_row=2, max_row=last):
        for c in row:
            c.font = BODY_FONT
        row[3].number_format = "0.0"
        row[4].number_format = "0.00"
        row[5].number_format = "0.00"
        row[6].number_format = "0.00"
        row[7].number_format = "#,##0"
        row[8].number_format = "#,##0"
        row[9].number_format = "0"
    for col, w in zip("ABCDEFGHIJ", [7, 24, 8, 10, 10, 9, 9, 14, 20, 10]):
        ws.column_dimensions[col].width = w
    ws["L1"], ws["M1"] = "Elo penalty per chombo", args.chombo_elo
    ws["L1"].font = BODY_FONT
    ws["M1"].font = Font(name="Arial", size=10, color="0000FF")      # blue = editable input
    ws.column_dimensions["L"].width = 22
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:J{last}"

    # ---- Games -------------------------------------------------------------
    wg = wb.create_sheet("Games")
    wg.append(["Date / time", "Length", "1st", "2nd", "3rd", "4th",
               "1st score", "2nd score", "3rd score", "4th score", "Margin weight"])
    for g, w in zip(games, weights):
        names = ["(anonymous)" if p.startswith("anon_") else p for p in g.players]
        wg.append([g.time.to_pydatetime(), g.length, *names, *g.scores, w])
    style_header(wg)
    for row in wg.iter_rows(min_row=2, max_row=len(games) + 1):
        for c in row:
            c.font = BODY_FONT
        row[0].number_format = "yyyy-mm-dd hh:mm"
        for k in range(6, 10):
            row[k].number_format = "#,##0"
        row[10].number_format = "0.000"
    for col, w in zip("ABCDEFGHIJK", [17, 8, 20, 20, 20, 20, 11, 11, 11, 11, 13]):
        wg.column_dimensions[col].width = w
    wg.freeze_panes = "A2"
    wg.auto_filter.ref = f"A1:K{len(games) + 1}"

    # ---- Notes -------------------------------------------------------------
    wn = wb.create_sheet("Notes")
    lines = [
        ("Notes", True),
        (f"{len(games)} games, {games[0].time:%Y-%m-%d} to {games[-1].time:%Y-%m-%d}. "
         f"Players with fewer than {args.min_hanchans:g} hanchans are not listed (their games still count in "
         "everyone else's ratings). East games count as half a hanchan for that cutoff.", False),
        (("Method: plain TrueSkill on finishing order (1st to 4th), beta = 25/3, tau = 25/300, no draws. "
          "Margin weights were switched off, so every game counts equally." if args.no_weights else
          "Method: TrueSkill on finishing order (1st to 4th), beta = 25/3, tau = 25/300, no draws. Each game's "
          "rating change is scaled by a margin weight: the 1st-to-4th score gap divided by the median gap, "
          f"limited to {args.clip_low:g} to {args.clip_high:g}, then rescaled so the average weight is 1. "
          "Weights are on the Games sheet."), False),
        ("Elo (1500 scale) = 1500 + 40 x (mu - 25); a new player is 1500. The conservative elo uses mu - 3 x sigma, "
         "so players with few games are marked down until the system is more certain about them.", False),
        (f"Chombos: each recorded chombo takes {args.chombo_elo:g} off both elo and conservative elo, applied after the rating is "
         "calculated, so it does not change placements, margin weights, mu, sigma or anyone else's rating. The penalty is "
         "the blue cell M1 on the Ratings sheet; the Chombos column holds each player's total.", False),
        ("mu, sigma, games and hanchans are values computed by the script. Elo, conservative elo and rank are "
         "formulas. Anonymous '(Not uw)' seats are treated as one-off players and not listed.", False),
        ("With a small number of games, ratings are mostly provisional: rating gaps of a few dozen points are "
         "within the noise.", False),
    ]
    for i, (text, bold) in enumerate(lines, start=1):
        c = wn.cell(row=i, column=1, value=text)
        c.font = Font(name="Arial", size=10, bold=bold)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    wn.column_dimensions["A"].width = 110
    return wb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="game CSV file(s)")
    ap.add_argument("-o", "--out", help="output .xlsx path (default: ratings.xlsx next to the first CSV)")
    ap.add_argument("--min-hanchans", type=float, default=5, help="hide players below this many hanchans")
    ap.add_argument("--clip-low", type=float, default=0.5, help="lowest margin weight before rescaling")
    ap.add_argument("--clip-high", type=float, default=1.5, help="highest margin weight before rescaling")
    ap.add_argument("--east-weight", type=float, default=1.0, help="extra multiplier for East games")
    ap.add_argument("--chombo-elo", type=float, default=mtm.CHOMBO_ELO, help="elo deducted per chombo, after rating (0 = off)")
    ap.add_argument("--no-weights", action="store_true", help="plain placement-only TrueSkill, no margin weights")
    args = ap.parse_args()

    check_columns(args.csv)
    games = mtm.load_games(args.csv)
    if not games:
        sys.exit("No games found in the input.")

    rated_games = mtm.apply_chombo_penalties(games, penalty=mtm.CHOMBO_PENALTY)   # no-op while CHOMBO_PENALTY is 0
    if args.no_weights:
        weights = [1.0] * len(games)
    else:
        pair_weights = mtm.pairwise_margin_weights(games, args.clip_low, args.clip_high)
        weights = mtm.game_weight_summaries(pair_weights)
    table = mtm.rate_all(rated_games, args.clip_low, args.clip_high, args.east_weight,
                         args.min_hanchans, weighted=not args.no_weights, chombo_elo=args.chombo_elo,
                         raw_games=games)
    table = table.sort_values("conservative", ascending=False).reset_index(drop=True)

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.csv[0])), "ratings.xlsx")
    build_workbook(games, table, weights, args).save(out)
    print(f"Rated {len(games)} games, {len(table)} players listed -> {out}")


if __name__ == "__main__":
    main()
