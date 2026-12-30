#!/usr/bin/env python3
"""
TrueSkill ratings for mahjong, with dampened pairwise points-based (margin) weights.

How it works
  1. Each hanchan is a 4-player ranked free-for-all. Pairwise margins are computed from
     |score_i - score_j| across all 6 seat pairs, divided by the median pairwise gap over all
     games, clipped to [CLIP_LOW, CLIP_HIGH] (default 0.5 to 1.5), and rescaled so the mean
     pair weight is 1.0.
  2. Each pair (i, j) is rated with TrueSkill 1v1 (higher score wins; ties fall back to
     finishing order). Each player's delta_mu and delta_sigma are scaled by that pair's weight
     (times EAST_WEIGHT for East games), averaged across their 3 matchups, and clamped at SIGMA_FLOOR.
  3. Display rating ("elo") = 1500 + 40 * (mu - 25). "conservative" is (mu - 3*sigma) on the same scale.

Chombos: each recorded chombo deducts a flat amount of elo (CHOMBO_ELO, default 10) from the player's final
elo and conservative elo after rating. Margin weights always use raw scores so chombos cannot warp weights.
"""
import argparse
import itertools
import re
import statistics
from dataclasses import dataclass, field

import pandas as pd
import trueskill as ts

PLACES = ["First", "Second", "Third", "Fourth"]
_ANON = re.compile(r"^\((non|not) ?uw\)(\s*\[username\])?$", re.I)

MU0, SIGMA0 = 25.0, 25.0 / 3
BETA, TAU = 25.0 / 3, 25.0 / 300
SIGMA_FLOOR = 0.5
CHOMBO_PENALTY = 0.0
CHOMBO_ELO = 10.0


@dataclass
class Game:
    time: pd.Timestamp
    length: str            # "East" or "South"
    players: list          # names, 1st to 4th
    scores: list           # final scores, 1st to 4th
    chombos: list = field(default_factory=lambda: [0, 0, 0, 0])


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
        names = [f"anon_{gi}_{i}" if _ANON.match(n) else n for i, n in enumerate(names)]
        games.append(Game(t, length, names, scores, chombos))
    return games


# ----------------------------------------------------------------------------
# Pairwise dampened margin weights
# ----------------------------------------------------------------------------
def pairwise_margin_weights(games, clip_low=0.5, clip_high=1.5):
    """Returns per-game dicts {(i, j): weight} using clipped |score_i - score_j| / median_gap."""
    if not games:
        return []
    all_gaps = []
    per_game_gaps = []
    for g in games:
        gaps = {}
        for i, j in itertools.combinations(range(4), 2):
            d = abs(float(g.scores[i]) - float(g.scores[j]))
            gaps[(i, j)] = d
            all_gaps.append(d)
        per_game_gaps.append(gaps)

    median_gap = statistics.median(all_gaps) if all_gaps else 1.0
    if median_gap == 0.0:
        median_gap = 1.0

    raw_weights = []
    flat = []
    for gaps in per_game_gaps:
        w_dict = {}
        for pair, d in gaps.items():
            w = min(max(d / median_gap, clip_low), clip_high)
            w_dict[pair] = w
            flat.append(w)
        raw_weights.append(w_dict)

    mean_w = (sum(flat) / len(flat)) if flat else 1.0
    return [{pair: w / mean_w for pair, w in w_dict.items()} for w_dict in raw_weights]


def game_weight_summaries(pair_weights):
    """Mean pairwise weight per game (for display on the Games sheet)."""
    return [(sum(d.values()) / len(d)) if d else 1.0 for d in pair_weights]


def margin_weights(games, clip_low=0.5, clip_high=1.5):
    """Backward-compatible helper returning one summary weight per game."""
    return game_weight_summaries(pairwise_margin_weights(games, clip_low, clip_high))


# ----------------------------------------------------------------------------
# Rating
# ----------------------------------------------------------------------------
def rate_games_pairwise(games, pair_weights=None, east_weight=1.0, beta=BETA, tau=TAU):
    """Replays games chronologically using clipped-ratio dampened pairwise 1v1 TrueSkill."""
    env = ts.TrueSkill(mu=MU0, sigma=SIGMA0, beta=beta, tau=tau, draw_probability=0.0)
    ratings = {}
    pairs = list(itertools.combinations(range(4), 2))

    for gi, g in enumerate(games):
        length_mult = east_weight if g.length == "East" else 1.0
        w_dict = pair_weights[gi] if pair_weights is not None else {p: 1.0 for p in pairs}

        pre = {p: ratings.setdefault(p, env.create_rating()) for p in g.players}
        delta_mu = {p: 0.0 for p in g.players}
        delta_sigma = {p: 0.0 for p in g.players}

        for i, j in pairs:
            p_i, p_j = g.players[i], g.players[j]
            r_i, r_j = pre[p_i], pre[p_j]
            w = w_dict.get((i, j), 1.0) * length_mult

            if g.scores[i] > g.scores[j]:
                new_i, new_j = env.rate_1vs1(r_i, r_j)
            elif g.scores[j] > g.scores[i]:
                new_j, new_i = env.rate_1vs1(r_j, r_i)
            elif i < j:
                new_i, new_j = env.rate_1vs1(r_i, r_j)
            else:
                new_j, new_i = env.rate_1vs1(r_j, r_i)

            delta_mu[p_i] += w * (new_i.mu - r_i.mu)
            delta_mu[p_j] += w * (new_j.mu - r_j.mu)
            delta_sigma[p_i] += w * (new_i.sigma - r_i.sigma)
            delta_sigma[p_j] += w * (new_j.sigma - r_j.sigma)

        for p in g.players:
            r = pre[p]
            ratings[p] = env.create_rating(
                mu=r.mu + (delta_mu[p] / 3.0),
                sigma=max(r.sigma + (delta_sigma[p] / 3.0), SIGMA_FLOOR),
            )
    return ratings


def to_display(mu):
    """TrueSkill mu on a 1500-centred scale."""
    return 1500 + 40 * (mu - MU0)


def rate_all(games, clip_low=0.5, clip_high=1.5, east_weight=1.0, min_hanchans=5.0, weighted=True,
             chombo_elo=CHOMBO_ELO, raw_games=None):
    """DataFrame with one row per player (anonymous seats and short histories excluded)."""
    weight_source = raw_games if raw_games is not None else games
    pair_weights = pairwise_margin_weights(weight_source, clip_low, clip_high) if weighted else None
    ratings = rate_games_pairwise(games, pair_weights=pair_weights, east_weight=east_weight)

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
            "elo": to_display(r.mu) - chombo_elo * s["chombos"],
            "conservative": to_display(r.mu - 3 * r.sigma) - chombo_elo * s["chombos"],
        })
    return pd.DataFrame(rows)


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="game CSV files")
    ap.add_argument("--clip-low", type=float, default=0.5, help="lowest allowed pair weight before rescaling")
    ap.add_argument("--clip-high", type=float, default=1.5, help="highest allowed pair weight before rescaling")
    ap.add_argument("--east-weight", type=float, default=1.0, help="extra multiplier for East games")
    ap.add_argument("--min-hanchans", type=float, default=5, help="hide players below this many hanchans")
    ap.add_argument("--chombo-elo", type=float, default=CHOMBO_ELO, help="elo deducted per chombo, after rating (0 = off)")
    ap.add_argument("--no-weights", action="store_true", help="unweighted pairwise TrueSkill")
    ap.add_argument("--out", help="write the table to this CSV file")
    a = ap.parse_args()

    games = load_games(a.csv)
    rated_games = apply_chombo_penalties(games, CHOMBO_PENALTY)
    table = rate_all(rated_games, a.clip_low, a.clip_high, a.east_weight,
                     a.min_hanchans, not a.no_weights, a.chombo_elo, raw_games=games)
    table = table.sort_values("elo", ascending=False)
    print(f"{len(games)} games, {games[0].time:%Y-%m-%d} to {games[-1].time:%Y-%m-%d}")
    print(table.round(2).to_string(index=False))
    if a.out:
        table.round(3).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()

