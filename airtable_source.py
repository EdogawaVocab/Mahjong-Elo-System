"""
Pulls the games from Airtable and converts them into the Game objects the rating code uses.

Expected Airtable layout (the same one the leaderboard Apps Script reads):
  Games table:   Timestamp, Game length ("East" / "South"), and for First/Second/Third/Fourth:
                 "<Place> place name"  (linked record to the Players table),
                 "<Place> place"       (final score)
  Players table: Name

Credentials come from environment variables, not from the code:
  AIRTABLE_TOKEN     a personal access token with read access to the base
  AIRTABLE_BASE_ID   the base ID (starts with "app")

Requires: requests, pandas
"""
import os
import time

import pandas as pd
import requests

from mahjong_trueskill_margin import PLACES, _ANON, Game

API = "https://api.airtable.com/v0"


def _get_page(base_id, table, token, params):
    """One API request, with a wait-and-retry if Airtable says we are going too fast (HTTP 429)."""
    url = f"{API}/{base_id}/{requests.utils.quote(table)}"
    for attempt in range(5):
        r = requests.get(url, headers={"Authorization": f"Bearer {token}"}, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(30)          # Airtable asks clients to back off for 30 seconds
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Airtable kept rate-limiting the request (HTTP 429).")


def fetch_records(base_id, table, token, params=None, view = None):
    """All records of a table, following Airtable's pagination."""
    records, offset = [], None
    while True:
        p = dict(params or {})
        if view:
            p["view"] = view
        if offset:
            p["offset"] = offset
        page = _get_page(base_id, table, token, p)
        records += page["records"]
        offset = page.get("offset")
        if not offset:
            return records


def records_to_games(game_records, player_names):
    """Converts raw Games records into chronological Game objects.

    player_names: {record id: name} from the Players table.
    Rows that are incomplete (missing a player or a score) are skipped and reported.
    """
    rows, skipped = [], []
    for rec in game_records:
        f = rec["fields"]
        try:
            names = [player_names[f[f"{p} place name"][0]] for p in PLACES]
            scores = [float(f[f"{p} place"]) for p in PLACES]
            chombos = [int(f.get(f"{p} place chombos", 0) or 0) for p in PLACES]
            t = pd.to_datetime(f["Timestamp"], utc=True).tz_localize(None)   # stored as UTC
            rows.append((t, rec["id"], f["Game length"], names, scores, chombos))
        except (KeyError, IndexError, TypeError, ValueError):
            skipped.append(rec["id"])
    rows.sort(key=lambda r: (r[0], r[1]))

    games = []
    for gi, (t, _, length, names, scores, chombos) in enumerate(rows):
        # every anonymous seat becomes its own one-off player
        names = [f"anon_{gi}_{i}" if _ANON.match(n) else n for i, n in enumerate(names)]
        games.append(Game(t, length, names, scores, chombos))
    return games, skipped


def fetch_games(base_id=None, token=None, games_table="Games", players_table="Players", view = None):
    """Downloads players and games from Airtable. Returns (games, ids of skipped incomplete rows)."""
    base_id = base_id or os.environ["AIRTABLE_BASE_ID"]
    token = token or os.environ["AIRTABLE_TOKEN"]
    players = {r["id"]: str(r["fields"].get("Name", "")).strip()
               for r in fetch_records(base_id, players_table, token)}
    recs = fetch_records(base_id, games_table, token,
                         {"sort[0][field]": "Timestamp", "sort[0][direction]": "asc"}, view = view)
    if not any(f"{p} place chombos" in r["fields"] for r in recs for p in PLACES):
        print("Warning: none of the games has a chombo field. If you expected chombos, read from the view that "
              "shows them (--airtable-view or $AIRTABLE_VIEW); otherwise every player is treated as chombo-free.")
    if view:
        print(f"Read {len(recs)} games from view '{view}' (a filtered view would silently leave games out).")
    
    return records_to_games(recs, players)
