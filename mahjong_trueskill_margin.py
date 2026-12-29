#!/usr/bin/env python3
"""
TrueSkill ratings for mahjong, with points-based (margin) game weights.

How it works
  1. Each hanchan is a 4-player ranked free-for-all: finishing order (1st-4th) is the outcome
     TrueSkill sees. Every player is a team of one.
  2. Points enter through a per-game weight: the gap between 1st and 4th score, divided by the median
     gap over all games, clipped to [CLIP_LOW, CLIP_HIGH] (default 0.5 to 1.5), then rescaled so the
     average weight is exactly 1. Close games move ratings less, lopsided games move them more.
  3. The weight scales how far each player's rating moves in that game:
        new = old + weight * (TrueSkill's updated value - old)      (applied to both mu and sigma)
     (The trueskill library's own `weights` argument had no effect for one-player teams in testing,
     so the scaling is done here.)
  4. Display rating ("elo") = 1500 + 40 * (mu - 25), so numbers look like Tenhou-style ratings. The
     ordering is the same as mu. "conservative" is (mu - 3*sigma) on the same scale, which marks down
     players whose rating is still uncertain.

Chombos: each recorded chombo deducts a flat amount of elo (CHOMBO_ELO, default 10) from the player's final
elo and conservative elo. This is applied after all ratings are calculated, so it does not change placements,
margin weights, mu, sigma or anyone else's rating. Chombo counts come from the optional columns
"<Place> place chombos" (blank = 0). The older score-deduction hook (CHOMBO_PENALTY) is switched off (0) for
this reason: with it on, every chombo game was forced to the maximum margin weight.

East games: they already tend to have smaller score gaps, so the margin weight shrinks them
automatically. `--east-weight` adds an extra multiplier (default 1, i.e. none). East games count as
half a hanchan for the minimum-hanchans filter, as in the club's leaderboard script.

Input: one or more Airtable-export CSVs with columns
  Game ID, Timestamp, Game length, and for each of First/Second/Third/Fourth:
  "<Place> place name" and "<Place> place" (the final score)

Usage:
  python mahjong_trueskill_margin.py games1.csv games2.csv --min-hanchans 5 --out ratings.csv
Requires: pandas, trueskill   (pip install pandas trueskill)
"""
import argparse
import re
import statistics
from dataclasses import dataclass, field 

import pandas as pd
import trueskill as ts

PLACES = ["First", "Second", "Third", "Fourth"]
_ANON = re.compile(r"^\((non|not) ?uw\)(\s*\[username\])?$", re.I)   # placeholder names for non-members

# TrueSkill settings (beta raised from the default because mahjong has a lot of luck)
MU0, SIGMA0 = 25.0, 25.0 / 3
BETA, TAU = 25.0 / 3, 25.0 / 300
SIGMA_FLOOR = 0.5
CHOMBO_PENALTY = 0.0      # score points removed per chombo BEFORE rating (0 = off; see docstring)
CHOMBO_ELO = 10.0         # elo removed per chombo AFTER rating


@dataclass
class Game:
    time: pd.Timestamp
    length: str            # "East" or "South"
    players: list          # names, 1st to 4th
    scores: list           # final scores, 1st to 4th
    chombos: list = field(default_factory=lambda: [0, 0, 0, 0])


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def parse_time(s):
    """Handles '2026/12/8 3:13午前' and '04/07/2026 8:22 PM' style timestamps."""
    s = str(s).strip()
    m = re.match(r"(\d+)/(\d+)/(\d+) (\d+):(\d+)\s*(午前|午後)", s)
    if m:
        y, mo, d, h, mi, ap = m.groups()
        h = int(h) % 12 + (12 if ap == "午後" else 0)
        return pd.Timestamp(int(y), int(mo), int(d), h, int(mi))
    return pd.to_datetime(s, format="%m/%d/%Y %I:%M %p")


def load_games(paths):
    """Reads the CSVs and returns games in chronological order."""
    raw = []
    for order, path in enumerate(paths):
        df = pd.read_csv(path, encoding="utf-8-sig")
        for _, r in df.iterrows():
            chombos = [
                int(r[f"{p} place chombos"]) if f"{p} place chombos" in df.columns and pd.notna(r[f"{p} place chombos"]) else 0
                for p in PLACES
            ]
            raw.append((parse_time(r["Timestamp"]), order, int(r["Game ID"]), r["Game length"],
                        [str(r[f"{p} place name"]).strip() for p in PLACES],
                        [float(r[f"{p} place"]) for p in PLACES],
                        chombos))
    raw.sort(key=lambda x: (x[0], x[1], x[2]))
    games = []
    for gi, (t, _, _, length, names, scores, chombos) in enumerate(raw):
        # every anonymous seat becomes its own one-off player
        names = [f"anon_{gi}_{i}" if _ANON.match(n) else n for i, n in enumerate(names)]
        games.append(Game(t, length, names, scores, chombos))
    return games


# ----------------------------------------------------------------------------
# Margin weights
# ----------------------------------------------------------------------------
def margin_weights(games, clip_low=0.5, clip_high=1.5):
    """One weight per game: clipped (1st - 4th gap / median gap), rescaled to average 1."""
    gaps = [max(g.scores) - min(g.scores) for g in games]
    median_gap = statistics.median(gaps)
    clipped = [min(max(gap / median_gap, clip_low), clip_high) for gap in gaps]
    mean = sum(clipped) / len(clipped)
    return [c / mean for c in clipped]


# ----------------------------------------------------------------------------
# Rating
# ----------------------------------------------------------------------------
def rate_games(games, weights=None, east_weight=1.0, beta=BETA, tau=TAU):
    """Replays the games in order and returns {player: trueskill.Rating}.

    weights: per-game multipliers (default: all 1, i.e. plain placement-only TrueSkill).
    """
    env = ts.TrueSkill(mu=MU0, sigma=SIGMA0, beta=beta, tau=tau, draw_probability=0.0)
    ratings = {}
    for gi, g in enumerate(games):
        for p in g.players:
            ratings.setdefault(p, env.create_rating())
        w = (weights[gi] if weights is not None else 1.0) * (east_weight if g.length == "East" else 1.0)

        before = {p: ratings[p] for p in g.players}
        updated = env.rate([{p: before[p]} for p in g.players], ranks=[0, 1, 2, 3])
        for group in updated:
            for p, r in group.items():
                b = before[p]
                ratings[p] = env.create_rating(
                    mu=b.mu + w * (r.mu - b.mu),
                    sigma=max(b.sigma + w * (r.sigma - b.sigma), SIGMA_FLOOR),
                )
    return ratings


def to_display(mu):
    """TrueSkill mu on a 1500-centred scale."""
    return 1500 + 40 * (mu - MU0)


def rate_all(games, clip_low=0.5, clip_high=1.5, east_weight=1.0, min_hanchans=5.0, weighted=True,
             chombo_elo=CHOMBO_ELO):
    """DataFrame with one row per player (anonymous seats and short histories excluded)."""
    w = margin_weights(games, clip_low, clip_high) if weighted else None
    ratings = rate_games(games, w, east_weight)

    stats = {}
    for g in games:
        h = 1.0 if g.length == "South" else 0.5
        for i, p in enumerate(g.players):
            s = stats.setdefault(p, {"games": 0, "hanchans": 0.0, "place": 0.0, "chombos": 0})
            s["games"] += 1
            s["hanchans"] += h
            s["place"] += h * (i + 1)
            s["chombos"] += int(g.chombos[i]) if g.chombos else 0

    rows = []
    for p, s in stats.items():
        if p.startswith("anon_") or s["hanchans"] < min_hanchans:
            continue
        r = ratings[p]
        rows.append({
            "player": p,
            "games": s["games"],
            "hanchans": s["hanchans"],
            "avg_place": s["place"] / s["hanchans"],
            "mu": r.mu,
            "sigma": r.sigma,
            "chombos": int(s["chombos"]),
            # the chombo deduction comes off after the rating is calculated; it never feeds back into mu or sigma
            "elo": to_display(r.mu) - chombo_elo * s["chombos"],
            "conservative": to_display(r.mu - 3 * r.sigma) - chombo_elo * s["chombos"],   # mu - 3*sigma, 1500 scale
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="game CSV files")
    ap.add_argument("--clip-low", type=float, default=0.5, help="lowest allowed game weight before rescaling")
    ap.add_argument("--clip-high", type=float, default=1.5, help="highest allowed game weight before rescaling")
    ap.add_argument("--east-weight", type=float, default=1.0, help="extra multiplier for East games")
    ap.add_argument("--min-hanchans", type=float, default=5, help="hide players below this many hanchans")
    ap.add_argument("--chombo-elo", type=float, default=CHOMBO_ELO, help="elo deducted per chombo, after rating (0 = off)")
    ap.add_argument("--no-weights", action="store_true", help="plain placement-only TrueSkill")
    ap.add_argument("--out", help="write the table to this CSV file")
    a = ap.parse_args()

    games = load_games(a.csv)
    table = rate_all(apply_chombo_penalties(games, CHOMBO_PENALTY), a.clip_low, a.clip_high, a.east_weight,
                     a.min_hanchans, not a.no_weights, a.chombo_elo)
    table = table.sort_values("elo", ascending=False)
    print(f"{len(games)} games, {games[0].time:%Y-%m-%d} to {games[-1].time:%Y-%m-%d}")
    print(table.round(2).to_string(index=False))
    if a.out:
        table.round(3).to_csv(a.out, index=False)

def apply_chombo_penalties(games, penalty=CHOMBO_PENALTY):
    """Deducts `penalty * chombos[i]` per seat without changing 1st-4th order."""
    return [
        Game(
            g.time,
            g.length,
            list(g.players),
            [float(s) - penalty * int(c) for s, c in zip(g.scores, g.chombos or [0] * len(g.players))],
            list(g.chombos) if g.chombos else [0] * len(g.players),
        )
        for g in games
    ]


if __name__ == "__main__":
    main()
