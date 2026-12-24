"""
DraftKings NFL Classic Lineup Optimizer (10-Person League Edition)

Builds optimal 9-player DraftKings NFL Classic lineups ($50,000 cap:
1 QB, 2 RB, 3 WR, 1 TE, 1 FLEX, 1 DST) using Mixed-Integer Linear Programming
(SciPy HiGHS) combined with correlated Monte Carlo simulation for small-field
(10-person) contests.

Primary data source:
    Exported `DKSalaries.csv` from your DraftKings contest page.
Optional live fetch:
    `--fetch-dk` queries DraftKings' undocumented public draftables endpoint.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import requests
from scipy.optimize import Bounds, LinearConstraint, milp

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent
SALARY_CAP = 50_000
ROSTER_SLOTS = ("QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "DST")
FLEX_POSITIONS = {"RB", "WR", "TE"}
EXCLUDED_INJURY_STATUSES = {"IR", "OUT", "O", "SUSP", "NFI", "PUP"}

# Maps full NFL team names (e.g. from The Odds API) to DraftKings abbreviations.
NFL_TEAM_NAME_TO_ABBREV = {
    "arizona cardinals": "ARI",
    "atlanta falcons": "ATL",
    "baltimore ravens": "BAL",
    "buffalo bills": "BUF",
    "carolina panthers": "CAR",
    "chicago bears": "CHI",
    "cincinnati bengals": "CIN",
    "cleveland browns": "CLE",
    "dallas cowboys": "DAL",
    "denver broncos": "DEN",
    "detroit lions": "DET",
    "green bay packers": "GB",
    "houston texans": "HOU",
    "indianapolis colts": "IND",
    "jacksonville jaguars": "JAX",
    "kansas city chiefs": "KC",
    "las vegas raiders": "LV",
    "los angeles chargers": "LAC",
    "los angeles rams": "LAR",
    "miami dolphins": "MIA",
    "minnesota vikings": "MIN",
    "new england patriots": "NE",
    "new orleans saints": "NO",
    "new york giants": "NYG",
    "new york jets": "NYJ",
    "philadelphia eagles": "PHI",
    "pittsburgh steelers": "PIT",
    "san francisco 49ers": "SF",
    "seattle seahawks": "SEA",
    "tampa bay buccaneers": "TB",
    "tennessee titans": "TEN",
    "washington commanders": "WAS",
}

# Typical DraftKings weekly standard deviation as a fraction of mean projection
# when a user does not supply explicit StdDev / Ceiling columns.
DEFAULT_CV_BY_POS = {
    "QB": 0.32,
    "RB": 0.45,
    "WR": 0.50,
    "TE": 0.55,
    "DST": 0.65,
}


@dataclass
class Player:
    """Represents a single DraftKings-eligible player or DST."""

    idx: int
    player_id: str
    name: str
    name_id: str
    position: str
    salary: int
    team: str
    opponent: str
    game_key: str
    kickoff_ts: float
    game_info: str
    dk_avg_pts: float
    projection: float
    std_dev: float
    ceiling: float
    ownership: float = 0.0
    status: str = ""
    proj_source: str = "DK Avg"
    vegas_team_total: float | None = None
    vegas_spread: float | None = None


@dataclass
class LineupResult:
    """Holds a valid 9-player DraftKings lineup and its simulation metrics."""

    players: list[Player]
    assigned_slots: dict[str, list[Player]]
    total_salary: int
    total_projection: float
    mean_sim_score: float = 0.0
    p90_sim_score: float = 0.0
    win_rate: float = 0.0
    top3_rate: float = 0.0
    metadata: dict[str, str] = field(default_factory=dict)


def normalize_name(name: str) -> str:
    """Normalize player/DST names so CSVs from different sites match reliably."""
    s = str(name).strip().lower()
    # Handle DST variants like "Ravens D/ST", "Baltimore Ravens", "BAL"
    s = re.sub(r"\bd/st\b|\bdst\b|\bdefense\b", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s)
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_game_info(game_info: str, team: str) -> tuple[str, str, float]:
    """
    Parse DraftKings `Game Info` (e.g. 'KC@BUF 11/17/2026 04:25PM ET').

    Returns (opponent_abbrev, canonical_game_key, kickoff_unix_timestamp).
    """
    text = str(game_info or "").strip()
    team_upper = team.strip().upper()
    opponent = ""
    game_key = text.split()[0].upper() if text else team_upper

    matchup_match = re.match(r"^([A-Z]{2,4})@([A-Z]{2,4})\b", text.upper())
    if matchup_match:
        away, home = matchup_match.group(1), matchup_match.group(2)
        game_key = f"{away}@{home}"
        if team_upper == away:
            opponent = home
        elif team_upper == home:
            opponent = away

    kickoff_ts = 0.0
    dt_match = re.search(r"(\d{2}/\d{2}/\d{4}\s+\d{1,2}:\d{2}(?:AM|PM))", text.upper())
    if dt_match:
        try:
            parsed = dt.datetime.strptime(dt_match.group(1), "%m/%d/%Y %I:%M%p")
            kickoff_ts = parsed.timestamp()
        except ValueError:
            kickoff_ts = 0.0

    return opponent, game_key, kickoff_ts


def _clean_position(pos: str) -> str:
    p = str(pos).strip().upper()
    if p in {"D", "DEF", "D/ST", "DST"}:
        return "DST"
    return p


def fetch_dk_contests(timeout: int = 15) -> list[dict]:
    """
    Fetch NFL Classic contests from DraftKings' undocumented lobby endpoint.

    Note: DraftKings does not provide an official public API; this endpoint can
    change or return HTTP 403/429 depending on network/bot protection.
    """
    url = "https://www.draftkings.com/lobby/getcontests?sport=NFL"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    contests = data.get("Contests", [])
    seen_dg: set[int] = set()
    slates: list[dict] = []
    for c in contests:
        dg = c.get("dg")
        game_type = str(c.get("gameType", ""))
        if not dg or dg in seen_dg:
            continue
        if "classic" not in game_type.lower():
            continue
        seen_dg.add(dg)
        slates.append(
            {
                "draft_group_id": int(dg),
                "name": c.get("n", f"Slate {dg}"),
                "start_time": c.get("sdstring", ""),
                "game_type": game_type,
            }
        )
    return slates


def fetch_dk_draftables_to_df(draft_group_id: int, timeout: int = 15) -> pd.DataFrame:
    """
    Fetch player salaries for a DraftKings draftGroupId into DKSalaries.csv columns.
    """
    url = f"https://api.draftkings.com/draftgroups/v1/draftgroups/{draft_group_id}/draftables"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    draftables = payload.get("draftables", [])
    if not draftables:
        raise ValueError(f"No draftables returned for draftGroupId={draft_group_id}")

    rows: list[dict] = []
    seen_ids: set[str] = set()
    for d in draftables:
        pid = str(d.get("draftableId") or d.get("playerId") or "")
        if not pid or pid in seen_ids:
            continue
        seen_ids.add(pid)
        pos = _clean_position(d.get("position", ""))
        if pos not in {"QB", "RB", "WR", "TE", "DST"}:
            continue
        name = str(d.get("displayName", "")).strip()
        salary = int(d.get("salary") or 0)
        team = str(d.get("teamAbbreviation", "")).strip().upper()
        comp = d.get("competition") or {}
        comp_name = str(comp.get("name", "")).strip()
        start_time = str(comp.get("startTime", "")).strip()
        game_info = comp_name
        if start_time:
            try:
                parsed = dt.datetime.fromisoformat(start_time.replace("Z", "+00:00"))
                game_info = f"{comp_name} {parsed.strftime('%m/%d/%Y %I:%M%p')} ET"
            except ValueError:
                pass

        fppg = 0.0
        for attr in d.get("draftStatAttributes") or []:
            if str(attr.get("id")) == "90" or "fppg" in str(attr.get("sortValue", "")).lower():
                try:
                    fppg = float(attr.get("value", 0.0) or 0.0)
                except (TypeError, ValueError):
                    fppg = 0.0
                break

        rows.append(
            {
                "Position": pos,
                "Name + ID": f"{name} ({pid})",
                "Name": name,
                "ID": pid,
                "Roster Position": f"{pos}/FLEX" if pos in FLEX_POSITIONS else pos,
                "Salary": salary,
                "Game Info": game_info,
                "TeamAbbrev": team,
                "AvgPointsPerGame": fppg,
            }
        )

    return pd.DataFrame(rows)


def calc_dk_points_from_sleeper_stats(stats: dict, position: str) -> float:
    """
    Convert Sleeper projected stat lines into DraftKings NFL scoring.

    Falls back to `pts_ppr` when granular offensive stat lines are absent
    (e.g., for DEF or sparse entries).
    """
    if not stats:
        return 0.0

    pos = _clean_position(position)
    if pos == "DST":
        if "pts_ppr" in stats:
            return float(stats["pts_ppr"] or 0.0)
        if "pts_std" in stats:
            return float(stats["pts_std"] or 0.0)
        return 0.0

    offensive_keys = ("pass_yd", "pass_td", "rush_yd", "rush_td", "rec", "rec_yd", "rec_td")
    if not any(k in stats for k in offensive_keys):
        return float(stats.get("pts_ppr") or stats.get("pts_half_ppr") or stats.get("pts_std") or 0.0)

    pass_yd = float(stats.get("pass_yd", 0.0) or 0.0)
    pass_td = float(stats.get("pass_td", 0.0) or 0.0)
    pass_int = float(stats.get("pass_int", 0.0) or 0.0)
    rush_yd = float(stats.get("rush_yd", 0.0) or 0.0)
    rush_td = float(stats.get("rush_td", 0.0) or 0.0)
    rec = float(stats.get("rec", 0.0) or 0.0)
    rec_yd = float(stats.get("rec_yd", 0.0) or 0.0)
    rec_td = float(stats.get("rec_td", 0.0) or 0.0)
    fum_lost = float(stats.get("fum_lost", 0.0) or 0.0)
    two_pt = (
        float(stats.get("pass_2pt", 0.0) or 0.0)
        + float(stats.get("rush_2pt", 0.0) or 0.0)
        + float(stats.get("rec_2pt", 0.0) or 0.0)
    )

    dk_pts = (
        pass_yd * 0.04
        + pass_td * 4.0
        - pass_int * 1.0
        + rush_yd * 0.1
        + rush_td * 6.0
        + rec * 1.0
        + rec_yd * 0.1
        + rec_td * 6.0
        - fum_lost * 1.0
        + two_pt * 2.0
    )
    return round(dk_pts, 3)


def parse_sleeper_projections(
    proj_payload: dict | list,
    players_meta: dict[str, dict],
) -> pd.DataFrame:
    """
    Convert Sleeper projections JSON + Sleeper players directory into a standard
    projections DataFrame (`Name, Team, Position, Projection`).
    """
    items: list[tuple[str, dict]] = []
    if isinstance(proj_payload, dict):
        for pid, entry in proj_payload.items():
            if isinstance(entry, dict):
                items.append((str(entry.get("player_id") or pid), entry))
    elif isinstance(proj_payload, list):
        for entry in proj_payload:
            if isinstance(entry, dict):
                pid = str(entry.get("player_id") or "")
                if pid:
                    items.append((pid, entry))

    rows: list[dict] = []
    for pid, entry in items:
        meta = players_meta.get(pid, {})
        pos = _clean_position(entry.get("position") or meta.get("position") or "")
        if pos not in {"QB", "RB", "WR", "TE", "DST"}:
            continue

        team = str(entry.get("team") or meta.get("team") or "").strip().upper()
        if pos == "DST":
            name = team or pid
        else:
            full_name = meta.get("full_name") or (
                f"{meta.get('first_name', '')} {meta.get('last_name', '')}".strip()
            )
            name = str(full_name).strip()
        if not name:
            continue

        stats = entry.get("stats") or {}
        dk_proj = calc_dk_points_from_sleeper_stats(stats, pos)
        if dk_proj <= 0.0:
            continue

        rows.append(
            {
                "Name": name,
                "Team": team,
                "Position": pos,
                "Projection": round(dk_proj, 2),
            }
        )

    return pd.DataFrame(rows)


def fetch_sleeper_projections(
    season: int | None = None,
    week: int | None = None,
    season_type: str | None = None,
    cache_path: Path = BASE_DIR / ".sleeper_players_cache.json",
    timeout: int = 20,
) -> tuple[pd.DataFrame, int, int, str]:
    """
    Fetch free weekly NFL projections from Sleeper's public/internal endpoints.

    Returns (projections_df, season, week, season_type).
    """
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

    if season is None or week is None or season_type is None:
        state_resp = requests.get("https://api.sleeper.app/v1/state/nfl", headers=headers, timeout=timeout)
        state_resp.raise_for_status()
        state = state_resp.json()
        season = int(season or state.get("season") or dt.date.today().year)
        week = int(week or state.get("display_week") or state.get("week") or 1)
        raw_st = str(season_type or state.get("season_type") or "regular").lower()
        season_type = "regular" if raw_st in {"off", "pre"} else raw_st

    # Cache the ~5MB Sleeper NFL players directory for 24 hours
    players_meta: dict[str, dict] | None = None
    if cache_path.exists():
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
        if age_hours < 24.0:
            players_meta = json.loads(cache_path.read_text(encoding="utf-8"))

    if players_meta is None:
        pl_resp = requests.get("https://api.sleeper.app/v1/players/nfl", headers=headers, timeout=timeout)
        pl_resp.raise_for_status()
        players_meta = pl_resp.json()
        cache_path.write_text(json.dumps(players_meta), encoding="utf-8")

    url = (
        f"https://api.sleeper.app/projections/nfl/{season}/{week}"
        f"?season_type={season_type}&position[]=QB&position[]=RB&position[]=WR&position[]=TE&position[]=DEF"
    )
    proj_resp = requests.get(url, headers=headers, timeout=timeout)
    proj_resp.raise_for_status()
    df = parse_sleeper_projections(proj_resp.json(), players_meta)
    return df, season, week, season_type


def parse_odds_api_events(events: Sequence[dict]) -> dict[str, tuple[float, float]]:
    """
    Convert The Odds API `/v4/sports/americanfootball_nfl/odds` JSON events
    into `{TEAM_ABBREV: (implied_team_total, team_spread)}`.
    """
    vegas: dict[str, tuple[float, float]] = {}
    for ev in events:
        home_name = str(ev.get("home_team", "")).strip().lower()
        away_name = str(ev.get("away_team", "")).strip().lower()
        home_abbr = NFL_TEAM_NAME_TO_ABBREV.get(home_name)
        away_abbr = NFL_TEAM_NAME_TO_ABBREV.get(away_name)
        if not home_abbr or not away_abbr:
            continue

        spread_vals: list[float] = []
        total_vals: list[float] = []
        for book in ev.get("bookmakers") or []:
            for market in book.get("markets") or []:
                mkey = market.get("key")
                outcomes = market.get("outcomes") or []
                if mkey == "spreads":
                    for o in outcomes:
                        if str(o.get("name", "")).strip().lower() == home_name and o.get("point") is not None:
                            spread_vals.append(float(o["point"]))
                elif mkey == "totals":
                    for o in outcomes:
                        if str(o.get("name", "")).strip().lower() == "over" and o.get("point") is not None:
                            total_vals.append(float(o["point"]))

        if not total_vals:
            continue
        total = float(np.median(total_vals))
        home_spread = float(np.median(spread_vals)) if spread_vals else 0.0
        vegas[home_abbr] = (round(total / 2.0 - home_spread / 2.0, 2), round(home_spread, 2))
        vegas[away_abbr] = (round(total / 2.0 + home_spread / 2.0, 2), round(-home_spread, 2))
    return vegas


def fetch_odds_api_vegas(api_key: str, timeout: int = 15) -> dict[str, tuple[float, float]]:
    """Fetch live NFL spreads and totals from The Odds API (requires free API key)."""
    url = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds"
    params = {
        "apiKey": api_key,
        "regions": "us",
        "markets": "spreads,totals",
        "oddsFormat": "american",
    }
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    return parse_odds_api_events(resp.json())


def _find_column(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    lower_map = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def load_projections_map(path: Path) -> dict[str, dict[str, float]]:
    """
    Load optional external projections CSV.

    Accepted name/id columns: `ID`, `Name`, `Player`, `Player Name`.
    Accepted value columns: `Projection` / `Proj` / `FPTS` / `Points`,
    and optional `StdDev`, `Ceiling`, `Floor`, `Ownership`.
    """
    df = pd.read_csv(path)
    id_col = _find_column(df, ["ID", "PlayerID", "dk_id"])
    name_col = _find_column(df, ["Name", "Player", "Player Name", "displayName"])
    proj_col = _find_column(df, ["Projection", "Proj", "Projected", "FPTS", "Points", "DK_Pts"])
    if proj_col is None:
        raise ValueError(
            f"Projections file {path} must contain a Projection/Proj/FPTS/Points column."
        )
    if id_col is None and name_col is None:
        raise ValueError(f"Projections file {path} must contain an ID or Name/Player column.")

    std_col = _find_column(df, ["StdDev", "Std", "SD"])
    ceil_col = _find_column(df, ["Ceiling", "Ceil", "P90", "Upside"])
    floor_col = _find_column(df, ["Floor", "P10"])
    own_col = _find_column(df, ["Ownership", "Own", "ProjOwn", "Own%"])
    team_col = _find_column(df, ["Team", "TeamAbbrev", "Tm"])

    mapping: dict[str, dict[str, float]] = {}
    for _, row in df.iterrows():
        proj_val = pd.to_numeric(row[proj_col], errors="coerce")
        if pd.isna(proj_val):
            continue
        entry: dict[str, float] = {"projection": float(proj_val)}
        if std_col and pd.notna(pd.to_numeric(row[std_col], errors="coerce")):
            entry["std_dev"] = float(row[std_col])
        if ceil_col and pd.notna(pd.to_numeric(row[ceil_col], errors="coerce")):
            entry["ceiling"] = float(row[ceil_col])
        if floor_col and pd.notna(pd.to_numeric(row[floor_col], errors="coerce")):
            entry["floor"] = float(row[floor_col])
        if own_col and pd.notna(pd.to_numeric(str(row[own_col]).rstrip("%"), errors="coerce")):
            entry["ownership"] = float(str(row[own_col]).rstrip("%"))

        if id_col and pd.notna(row[id_col]):
            mapping[f"id:{str(row[id_col]).strip()}"] = entry
        if name_col and pd.notna(row[name_col]):
            norm = normalize_name(str(row[name_col]))
            mapping[f"name:{norm}"] = entry
            if team_col and pd.notna(row[team_col]):
                tm = str(row[team_col]).strip().upper()
                mapping[f"name_team:{norm}|{tm}"] = entry
    return mapping


def load_vegas_map(path: Path) -> dict[str, tuple[float, float]]:
    """
    Load optional Vegas lines CSV.

    Supports either:
      - Team-level rows: `Team`, `ImpliedTotal` (or `Total` + `Spread`)
      - Game-level rows: `Away`, `Home`, `Total`, `HomeSpread` (or `Spread`)
    Returns `{TEAM_ABBREV: (implied_team_total, team_spread)}`.
    """
    df = pd.read_csv(path)
    team_col = _find_column(df, ["Team", "TeamAbbrev", "Tm"])
    total_col = _find_column(df, ["Total", "GameTotal", "OverUnder", "O/U"])
    implied_col = _find_column(df, ["ImpliedTotal", "TeamTotal", "Implied"])
    spread_col = _find_column(df, ["Spread", "Line", "TeamSpread", "HomeSpread"])
    away_col = _find_column(df, ["Away", "AwayTeam"])
    home_col = _find_column(df, ["Home", "HomeTeam"])

    vegas: dict[str, tuple[float, float]] = {}
    if team_col:
        for _, row in df.iterrows():
            tm = str(row[team_col]).strip().upper()
            if not tm or tm == "NAN":
                continue
            spread = float(row[spread_col]) if spread_col and pd.notna(row[spread_col]) else 0.0
            if implied_col and pd.notna(row[implied_col]):
                imp = float(row[implied_col])
            elif total_col and pd.notna(row[total_col]):
                imp = float(row[total_col]) / 2.0 - spread / 2.0
            else:
                continue
            vegas[tm] = (imp, spread)
    elif away_col and home_col and total_col:
        for _, row in df.iterrows():
            away = str(row[away_col]).strip().upper()
            home = str(row[home_col]).strip().upper()
            total = float(row[total_col])
            home_spread = float(row[spread_col]) if spread_col and pd.notna(row[spread_col]) else 0.0
            vegas[home] = (total / 2.0 - home_spread / 2.0, home_spread)
            vegas[away] = (total / 2.0 + home_spread / 2.0, -home_spread)
    else:
        raise ValueError(
            f"Vegas file {path} must have Team + Total/ImpliedTotal, or Away/Home/Total."
        )
    return vegas


def build_player_pool(
    dk_df: pd.DataFrame,
    projections_map: dict[str, dict[str, float]] | None = None,
    vegas_map: dict[str, tuple[float, float]] | None = None,
    min_proj: float = 0.5,
    vegas_weight: float = 0.10,
    include_out: bool = False,
    proj_source_label: str = "Custom",
    allow_dk_fallback: bool = False,
) -> tuple[list[Player], dict[str, int]]:
    """
    Convert a DKSalaries DataFrame into `Player` objects ready for optimization.
    """
    required = {"Position", "Name", "ID", "Salary", "TeamAbbrev"}
    missing = required - set(dk_df.columns)
    if missing:
        raise ValueError(f"DKSalaries data is missing required columns: {sorted(missing)}")

    players: list[Player] = []
    matched_custom = 0
    matched_vegas = 0
    filtered_out = 0
    unmatched_skipped = 0
    fallback_used = 0

    for _, row in dk_df.iterrows():
        pos = _clean_position(row["Position"])
        if pos not in {"QB", "RB", "WR", "TE", "DST"}:
            continue

        raw_status = row.get("Status")
        status = "" if pd.isna(raw_status) else str(raw_status).strip().upper()
        if not include_out and status in EXCLUDED_INJURY_STATUSES:
            filtered_out += 1
            continue

        salary = int(pd.to_numeric(row["Salary"], errors="coerce") or 0)
        if salary <= 0:
            continue

        pid = str(row["ID"]).strip()
        name = str(row["Name"]).strip()
        name_id = str(row.get("Name + ID") or f"{name} ({pid})").strip()
        team = str(row["TeamAbbrev"]).strip().upper()
        game_info = str(row.get("Game Info") or "").strip()
        opponent, game_key, kickoff_ts = parse_game_info(game_info, team)
        dk_avg = float(pd.to_numeric(row.get("AvgPointsPerGame", 0.0), errors="coerce") or 0.0)

        custom = None
        if projections_map:
            norm = normalize_name(name)
            custom = (
                projections_map.get(f"id:{pid}")
                or projections_map.get(f"name_team:{norm}|{team}")
                or projections_map.get(f"name:{norm}")
            )
            if custom is None and pos == "DST":
                custom = (
                    projections_map.get(f"name_team:{team.lower()}|{team}")
                    or projections_map.get(f"name:{team.lower()}")
                )

        if projections_map is not None:
            if custom is not None:
                base_proj = custom["projection"]
                source = proj_source_label
            elif allow_dk_fallback:
                base_proj = dk_avg
                source = "DK Avg"
            else:
                unmatched_skipped += 1
                continue
        else:
            base_proj = dk_avg
            source = "DK Avg"

        if base_proj < min_proj:
            continue

        if custom is not None:
            matched_custom += 1
        elif projections_map is not None:
            fallback_used += 1

        v_team_total = None
        v_spread = None
        adj_proj = base_proj
        if vegas_map and team in vegas_map:
            matched_vegas += 1
            v_team_total, v_spread = vegas_map[team]
            # League-average NFL team implied total is ~22.5 pts.
            # Adjust offensive projections gently toward strong scoring environments,
            # and adjust RB/DST slightly for positive game script (favorites).
            env_delta = (v_team_total - 22.5) / 22.5
            if pos in {"QB", "WR", "TE"}:
                adj_proj *= 1.0 + vegas_weight * env_delta
            elif pos == "RB":
                fav_boost = (-v_spread / 14.0) * 0.05 if v_spread is not None else 0.0
                adj_proj *= 1.0 + vegas_weight * 0.7 * env_delta + fav_boost
            elif pos == "DST" and v_spread is not None:
                # Favorites force opponent dropbacks -> more sacks/turnovers
                adj_proj *= 1.0 + (-v_spread / 14.0) * 0.08

        if custom and "std_dev" in custom:
            std_dev = max(1.0, custom["std_dev"])
        elif custom and "ceiling" in custom and "floor" in custom:
            std_dev = max(1.0, (custom["ceiling"] - custom["floor"]) / 2.56)
        else:
            std_dev = max(1.5, adj_proj * DEFAULT_CV_BY_POS[pos])

        if custom and "ceiling" in custom:
            ceiling = custom["ceiling"]
        else:
            ceiling = adj_proj + 1.28 * std_dev

        ownership = custom.get("ownership", 0.0) if custom else 0.0

        players.append(
            Player(
                idx=len(players),
                player_id=pid,
                name=name,
                name_id=name_id,
                position=pos,
                salary=salary,
                team=team,
                opponent=opponent,
                game_key=game_key,
                kickoff_ts=kickoff_ts,
                game_info=game_info,
                dk_avg_pts=dk_avg,
                projection=round(adj_proj, 3),
                std_dev=round(std_dev, 3),
                ceiling=round(ceiling, 3),
                ownership=ownership,
                status=status,
                proj_source=source,
                vegas_team_total=v_team_total,
                vegas_spread=v_spread,
            )
        )

    stats = {
        "pool_size": len(players),
        "matched_custom": matched_custom,
        "matched_vegas": matched_vegas,
        "filtered_out": filtered_out,
        "unmatched_skipped": unmatched_skipped,
        "fallback_used": fallback_used,
    }
    return players, stats


def assign_dk_slots(players: Sequence[Player]) -> dict[str, list[Player]]:
    """
    Assign 9 selected players into DraftKings slots, placing the latest-kickoff
    eligible RB/WR/TE in the FLEX slot for maximum late-swap flexibility.
    """
    by_pos: dict[str, list[Player]] = {"QB": [], "RB": [], "WR": [], "TE": [], "DST": []}
    for p in players:
        by_pos[p.position].append(p)

    # Identify which extra flex player we have (beyond 2 RB, 3 WR, 1 TE)
    flex_candidates: list[Player] = []
    if len(by_pos["RB"]) > 2:
        flex_candidates.extend(by_pos["RB"])
    if len(by_pos["WR"]) > 3:
        flex_candidates.extend(by_pos["WR"])
    if len(by_pos["TE"]) > 1:
        flex_candidates.extend(by_pos["TE"])

    if len(flex_candidates) == 0:
        raise ValueError("Invalid roster counts for FLEX assignment.")

    # Pick the candidate with the latest kickoff_ts (tie-break: lowest salary)
    flex_player = max(flex_candidates, key=lambda p: (p.kickoff_ts, -p.salary))
    by_pos[flex_player.position].remove(flex_player)

    return {
        "QB": sorted(by_pos["QB"], key=lambda p: p.kickoff_ts),
        "RB": sorted(by_pos["RB"], key=lambda p: p.kickoff_ts),
        "WR": sorted(by_pos["WR"], key=lambda p: p.kickoff_ts),
        "TE": sorted(by_pos["TE"], key=lambda p: p.kickoff_ts),
        "FLEX": [flex_player],
        "DST": by_pos["DST"],
    }


def solve_milp_lineup(
    players: Sequence[Player],
    scores: Sequence[float],
    salary_cap: int = SALARY_CAP,
    min_salary: int = 0,
    stack_qb_pass_catchers: int = 1,
    bring_back: bool = False,
    no_opposing_dst: bool = True,
    max_per_team: int = 4,
    locked_names: Iterable[str] = (),
    excluded_names: Iterable[str] = (),
    forbidden_lineups: Sequence[set[int]] = (),
) -> list[Player] | None:
    """
    Solve the exact DraftKings NFL Classic lineup MILP using SciPy HiGHS.
    """
    n = len(players)
    if n < 9:
        return None

    locked_norm = {normalize_name(x) for x in locked_names}
    excluded_norm = {normalize_name(x) for x in excluded_names}

    lb = np.zeros(n, dtype=float)
    ub = np.ones(n, dtype=float)
    for p in players:
        p_norm = normalize_name(p.name)
        if p_norm in excluded_norm or p.player_id in excluded_names:
            ub[p.idx] = 0.0
        if p_norm in locked_norm or p.player_id in locked_names:
            lb[p.idx] = 1.0

    rows: list[np.ndarray] = []
    l_bounds: list[float] = []
    u_bounds: list[float] = []

    def add_constraint(vec: np.ndarray, low: float, high: float) -> None:
        rows.append(vec)
        l_bounds.append(low)
        u_bounds.append(high)

    # 1. Salary cap (and optional minimum salary)
    sal_vec = np.array([p.salary for p in players], dtype=float)
    add_constraint(sal_vec, float(min_salary), float(salary_cap))

    # 2. Exact roster size = 9
    add_constraint(np.ones(n, dtype=float), 9.0, 9.0)

    # 3. Position rules
    is_qb = np.array([1.0 if p.position == "QB" else 0.0 for p in players])
    is_rb = np.array([1.0 if p.position == "RB" else 0.0 for p in players])
    is_wr = np.array([1.0 if p.position == "WR" else 0.0 for p in players])
    is_te = np.array([1.0 if p.position == "TE" else 0.0 for p in players])
    is_dst = np.array([1.0 if p.position == "DST" else 0.0 for p in players])
    is_flex = is_rb + is_wr + is_te

    add_constraint(is_qb, 1.0, 1.0)
    add_constraint(is_rb, 2.0, 3.0)
    add_constraint(is_wr, 3.0, 4.0)
    add_constraint(is_te, 1.0, 2.0)
    add_constraint(is_flex, 7.0, 7.0)
    add_constraint(is_dst, 1.0, 1.0)

    # Group indices by team and position
    teams = sorted({p.team for p in players if p.team})
    for tm in teams:
        tm_all = np.array([1.0 if p.team == tm else 0.0 for p in players])
        if max_per_team > 0:
            add_constraint(tm_all, 0.0, float(max_per_team))

        # QB + Pass Catcher stack: sum(WR/TE on tm) - k * sum(QB on tm) >= 0
        if stack_qb_pass_catchers > 0:
            qb_tm = np.array([1.0 if (p.team == tm and p.position == "QB") else 0.0 for p in players])
            pc_tm = np.array(
                [1.0 if (p.team == tm and p.position in {"WR", "TE"}) else 0.0 for p in players]
            )
            if qb_tm.sum() > 0:
                add_constraint(pc_tm - stack_qb_pass_catchers * qb_tm, 0.0, 9.0)

        # Bring-back: sum(opposing RB/WR/TE in QB's game) - sum(QB on tm) >= 0
        if bring_back:
            qb_tm = np.array([1.0 if (p.team == tm and p.position == "QB") else 0.0 for p in players])
            opp_skill = np.array(
                [
                    1.0
                    if (p.opponent == tm and p.position in {"RB", "WR", "TE"})
                    else 0.0
                    for p in players
                ]
            )
            if qb_tm.sum() > 0 and opp_skill.sum() > 0:
                add_constraint(opp_skill - qb_tm, 0.0, 9.0)

        # No offensive skill/QB player facing selected DST:
        # For each team tm DST, sum(players with opponent == tm and pos != DST) + 8 * dst_tm <= 8
        if no_opposing_dst:
            dst_tm = np.array([1.0 if (p.team == tm and p.position == "DST") else 0.0 for p in players])
            off_vs_tm = np.array(
                [
                    1.0 if (p.opponent == tm and p.position != "DST") else 0.0
                    for p in players
                ]
            )
            if dst_tm.sum() > 0 and off_vs_tm.sum() > 0:
                add_constraint(off_vs_tm + 8.0 * dst_tm, 0.0, 8.0)

    # Exclusion cuts to prevent repeating previously found lineups
    for prev_set in forbidden_lineups:
        cut = np.array([1.0 if i in prev_set else 0.0 for i in range(n)], dtype=float)
        add_constraint(cut, 0.0, 8.0)

    A = np.vstack(rows)
    constraints = LinearConstraint(A, l_bounds, u_bounds)
    c = -np.asarray(scores, dtype=float)  # milp minimizes c @ x
    integrality = np.ones(n, dtype=int)
    bounds = Bounds(lb, ub)

    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
    if not res.success or res.x is None:
        return None

    chosen = [players[i] for i in range(n) if res.x[i] > 0.5]
    if len(chosen) != 9:
        return None
    return chosen


def generate_candidate_lineups(
    players: Sequence[Player],
    num_candidates: int = 25,
    ceiling_weight: float = 0.25,
    rng_seed: int = 42,
    **solver_kwargs,
) -> list[list[Player]]:
    """
    Generate diverse, high-upside candidate lineups by combining:
      1) Exact optimal lineups across mean/ceiling blends
      2) Random projection perturbations so nearby value combinations are explored
    """
    rng = np.random.default_rng(rng_seed)
    candidates: list[list[Player]] = []
    seen_sets: list[set[int]] = []

    base_scores = np.array(
        [(1.0 - ceiling_weight) * p.projection + ceiling_weight * p.ceiling for p in players],
        dtype=float,
    )
    stds = np.array([p.std_dev for p in players], dtype=float)

    for k in range(num_candidates):
        if k == 0:
            scores = base_scores
        elif k == 1:
            scores = np.array([p.ceiling for p in players], dtype=float)
        elif k == 2:
            scores = np.array([p.projection for p in players], dtype=float)
        else:
            # Perturb by ~25% of player std_dev to surface strong alternative combos
            noise = rng.normal(0.0, 0.25 * stds)
            scores = np.maximum(0.1, base_scores + noise)

        lineup = solve_milp_lineup(
            players,
            scores=scores,
            forbidden_lineups=seen_sets,
            **solver_kwargs,
        )
        if lineup is None:
            break
        idx_set = {p.idx for p in lineup}
        seen_sets.append(idx_set)
        candidates.append(lineup)

    return candidates


def simulate_league_outcomes(
    players: Sequence[Player],
    candidates: Sequence[Sequence[Player]],
    league_size: int = 10,
    n_sims: int = 4000,
    rng_seed: int = 123,
    solver_kwargs: dict | None = None,
) -> list[LineupResult]:
    """
    Simulate `n_sims` correlated NFL game weeks and evaluate each candidate
    lineup against `league_size - 1` realistic opponent lineups.

    Correlations modeled:
      - Game-level pace/environment shock (shared by both teams in a game)
      - Team-level offensive shock (shared by QB + pass catchers; inverted for opp DST)
      - Individual player performance shock (right-skewed via lognormal calibration)
    """
    rng = np.random.default_rng(rng_seed)
    n_players = len(players)
    solver_kwargs = dict(solver_kwargs or {})

    # Build a pool of realistic opponent lineups (friends using consensus projections
    # with slight variations and looser stacking requirements).
    opp_kwargs = {
        "salary_cap": solver_kwargs.get("salary_cap", SALARY_CAP),
        "min_salary": solver_kwargs.get("min_salary", 48_500),
        "stack_qb_pass_catchers": 0,
        "bring_back": False,
        "no_opposing_dst": True,
        "max_per_team": 4,
    }
    mean_scores = np.array([p.projection for p in players], dtype=float)
    stds = np.array([p.std_dev for p in players], dtype=float)

    opp_lineups: list[list[int]] = []
    opp_seen: list[set[int]] = []
    num_opp_pool = max(league_size - 1, 18)
    for j in range(num_opp_pool):
        if j == 0:
            s = mean_scores
        else:
            s = np.maximum(0.1, mean_scores + rng.normal(0.0, 0.22 * stds))
        lu = solve_milp_lineup(players, s, forbidden_lineups=opp_seen, **opp_kwargs)
        if lu is None:
            break
        idxs = [p.idx for p in lu]
        opp_seen.append(set(idxs))
        opp_lineups.append(idxs)

    # Fallback if strict min_salary blocked opponent builds
    if len(opp_lineups) < league_size - 1:
        opp_kwargs["min_salary"] = 0
        for _ in range(league_size - 1 - len(opp_lineups)):
            s = np.maximum(0.1, mean_scores + rng.normal(0.0, 0.25 * stds))
            lu = solve_milp_lineup(players, s, forbidden_lineups=opp_seen, **opp_kwargs)
            if lu is None:
                break
            idxs = [p.idx for p in lu]
            opp_seen.append(set(idxs))
            opp_lineups.append(idxs)

    # Map games and teams for correlated shocks
    games = sorted({p.game_key for p in players})
    teams = sorted({p.team for p in players})
    game_idx_arr = np.array([games.index(p.game_key) for p in players], dtype=int)
    team_idx_arr = np.array([teams.index(p.team) for p in players], dtype=int)
    opp_team_idx_arr = np.array(
        [teams.index(p.opponent) if p.opponent in teams else team_idx_arr[i] for i, p in enumerate(players)],
        dtype=int,
    )
    is_dst = np.array([p.position == "DST" for p in players], dtype=bool)
    is_qb_or_pc = np.array([p.position in {"QB", "WR", "TE"} for p in players], dtype=bool)

    # Generate latent correlated normal shocks: Z ~ N(0, 1)
    # 20% game variance, 30% team variance (QB/WR/TE), 50% player variance
    z_game = rng.normal(0.0, 1.0, size=(n_sims, len(games)))
    z_team = rng.normal(0.0, 1.0, size=(n_sims, len(teams)))
    z_indiv = rng.normal(0.0, 1.0, size=(n_sims, n_players))

    z = np.empty((n_sims, n_players), dtype=float)
    for i in range(n_players):
        g_shock = z_game[:, game_idx_arr[i]]
        if is_dst[i]:
            # Opposing offense doing poorly boosts DST
            t_shock = -z_team[:, opp_team_idx_arr[i]]
            z[:, i] = np.sqrt(0.35) * t_shock + np.sqrt(0.65) * z_indiv[:, i]
        elif is_qb_or_pc[i]:
            t_shock = z_team[:, team_idx_arr[i]]
            z[:, i] = np.sqrt(0.20) * g_shock + np.sqrt(0.30) * t_shock + np.sqrt(0.50) * z_indiv[:, i]
        else:  # RB
            t_shock = z_team[:, team_idx_arr[i]]
            z[:, i] = np.sqrt(0.15) * g_shock + np.sqrt(0.15) * t_shock + np.sqrt(0.70) * z_indiv[:, i]

    # Convert Z to right-skewed Lognormal scores preserving exact mean & std_dev
    mu_safe = np.maximum(mean_scores, 0.5)
    cv2 = (stds / mu_safe) ** 2
    sigma_ln = np.sqrt(np.log1p(cv2))
    mu_ln = np.log(mu_safe) - 0.5 * sigma_ln**2
    sim_player_scores = np.exp(mu_ln[None, :] + sigma_ln[None, :] * z)

    # Precompute opponent lineup scores per sim (n_sims x num_opp_pool)
    if opp_lineups:
        opp_matrix = np.zeros((n_sims, len(opp_lineups)), dtype=float)
        for j, idxs in enumerate(opp_lineups):
            opp_matrix[:, j] = sim_player_scores[:, idxs].sum(axis=1)
    else:
        opp_matrix = np.zeros((n_sims, 1), dtype=float)

    results: list[LineupResult] = []
    n_opponents = league_size - 1

    for cand in candidates:
        idxs = [p.idx for p in cand]
        cand_scores = sim_player_scores[:, idxs].sum(axis=1)

        # Sample n_opponents for each sim if opp_pool is larger than n_opponents
        if opp_matrix.shape[1] >= n_opponents and n_opponents > 0:
            # Deterministic rotating slices keep variance low and reproducible
            opp_slice = np.empty((n_sims, n_opponents), dtype=float)
            pool_len = opp_matrix.shape[1]
            for s_idx in range(n_opponents):
                col_indices = (np.arange(n_sims) + s_idx) % pool_len
                opp_slice[:, s_idx] = opp_matrix[np.arange(n_sims), col_indices]
        else:
            opp_slice = opp_matrix

        # Count how many opponents beat candidate in each sim
        # Ties count fractionally or require strict beat; strict >= with small tie-break
        num_better = (opp_slice > cand_scores[:, None]).sum(axis=1)
        win_rate = float((num_better == 0).mean())
        top3_rate = float((num_better < min(3, league_size)).mean())

        assigned = assign_dk_slots(cand)
        results.append(
            LineupResult(
                players=list(cand),
                assigned_slots=assigned,
                total_salary=sum(p.salary for p in cand),
                total_projection=round(sum(p.projection for p in cand), 2),
                mean_sim_score=round(float(cand_scores.mean()), 2),
                p90_sim_score=round(float(np.percentile(cand_scores, 90)), 2),
                win_rate=round(win_rate * 100.0, 2),
                top3_rate=round(top3_rate * 100.0, 2),
            )
        )

    results.sort(key=lambda r: (r.win_rate, r.p90_sim_score, r.total_projection), reverse=True)
    return results


def export_lineup_csv(result: LineupResult, output_path: Path) -> None:
    """Write a DraftKings-compatible lineup upload CSV (`QB,RB,RB,WR,WR,WR,TE,FLEX,DST`)."""
    headers = list(ROSTER_SLOTS)
    row = [
        result.assigned_slots["QB"][0].name_id,
        result.assigned_slots["RB"][0].name_id,
        result.assigned_slots["RB"][1].name_id,
        result.assigned_slots["WR"][0].name_id,
        result.assigned_slots["WR"][1].name_id,
        result.assigned_slots["WR"][2].name_id,
        result.assigned_slots["TE"][0].name_id,
        result.assigned_slots["FLEX"][0].name_id,
        result.assigned_slots["DST"][0].name_id,
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerow(row)


def format_lineup_report(results: Sequence[LineupResult], league_size: int, top_n: int = 3) -> str:
    """Create a human-readable summary of the top recommended lineups."""
    lines: list[str] = []
    for rank, res in enumerate(results[:top_n], start=1):
        lines.append(
            f"\n=== Lineup #{rank} | 1st-Place Prob ({league_size}-team): {res.win_rate:.1f}% "
            f"| Top-3 Prob: {res.top3_rate:.1f}% | Salary: ${res.total_salary:,} / ${SALARY_CAP:,} "
            f"| Proj: {res.total_projection:.2f} | 90th-Pct Ceiling: {res.p90_sim_score:.2f} ==="
        )
        lines.append(f"{'Slot':<6} {'Player':<24} {'Team':<5} {'Opp':<5} {'Salary':>8} {'Proj':>7} {'Ceil':>7} {'Src':<8} {'Game Info'}")
        lines.append("-" * 101)
        ordered_pairs: list[tuple[str, Player]] = [
            ("QB", res.assigned_slots["QB"][0]),
            ("RB1", res.assigned_slots["RB"][0]),
            ("RB2", res.assigned_slots["RB"][1]),
            ("WR1", res.assigned_slots["WR"][0]),
            ("WR2", res.assigned_slots["WR"][1]),
            ("WR3", res.assigned_slots["WR"][2]),
            ("TE", res.assigned_slots["TE"][0]),
            ("FLEX", res.assigned_slots["FLEX"][0]),
            ("DST", res.assigned_slots["DST"][0]),
        ]
        for slot, p in ordered_pairs:
            opp_str = p.opponent or "-"
            display_name = f"{p.name} [{p.status}]" if p.status else p.name
            lines.append(
                f"{slot:<6} {display_name[:23]:<24} {p.team:<5} {opp_str:<5} "
                f"${p.salary:>7,} {p.projection:>7.2f} {p.ceiling:>7.2f} {p.proj_source:<8} {p.game_info}"
            )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DraftKings NFL Classic Lineup Optimizer for a 10-person friends' league."
    )
    parser.add_argument(
        "--dk-csv",
        type=Path,
        default=BASE_DIR / "DKSalaries.csv",
        help="Path to DraftKings exported DKSalaries.csv (default: DKSalaries.csv in repo folder).",
    )
    parser.add_argument(
        "--fetch-dk",
        action="store_true",
        help="Attempt to fetch player salaries live from DraftKings' unofficial public endpoint.",
    )
    parser.add_argument(
        "--draft-group-id",
        type=int,
        default=None,
        help="DraftKings draftGroupId to fetch when using --fetch-dk (optional; auto-picks first Classic slate if omitted).",
    )
    parser.add_argument(
        "--projections",
        type=Path,
        default=None,
        help="Optional CSV of external projections (skips Sleeper auto-fetch).",
    )
    parser.add_argument(
        "--fetch-sleeper",
        action="store_true",
        help="Fetch weekly NFL projections from Sleeper API (enabled by default unless --projections or --no-sleeper is set).",
    )
    parser.add_argument(
        "--no-sleeper",
        action="store_true",
        help="Skip fetching Sleeper projections and fall back to DraftKings AvgPointsPerGame.",
    )
    parser.add_argument("--season", type=int, default=None, help="NFL season year for --fetch-sleeper (auto-detected if omitted).")
    parser.add_argument("--week", type=int, default=None, help="NFL week number for --fetch-sleeper (auto-detected if omitted).")
    parser.add_argument(
        "--vegas",
        type=Path,
        default=None,
        help="Optional CSV of Vegas game totals/spreads (Team/Total/Spread or Away/Home/Total).",
    )
    parser.add_argument(
        "--odds-api-key",
        type=str,
        default=None,
        help="Optional The Odds API key (or set THE_ODDS_API_KEY env var) to fetch live Vegas spreads & totals.",
    )
    parser.add_argument(
        "--include-out",
        action="store_true",
        help="Keep players marked IR/OUT/SUSP in DKSalaries.csv (excluded by default).",
    )
    parser.add_argument(
        "--allow-dk-fallback",
        action="store_true",
        help="When using Sleeper/--projections, fall back to DK AvgPointsPerGame for unmatched players instead of skipping them.",
    )
    parser.add_argument("--league-size", type=int, default=10, help="Number of teams in your league (default: 10).")
    parser.add_argument("--sims", type=int, default=4000, help="Number of Monte Carlo week simulations (default: 4000).")
    parser.add_argument("--candidates", type=int, default=25, help="Number of candidate lineups to simulate (default: 25).")
    parser.add_argument(
        "--ceiling-weight",
        type=float,
        default=0.30,
        help="Weight on ceiling vs mean when generating candidates (0.0=pure mean, 1.0=pure ceiling; default: 0.30).",
    )
    parser.add_argument("--stack-qb", type=int, default=1, help="Min WR/TE from QB's team (default: 1; 0 to disable).")
    parser.add_argument(
        "--no-stack",
        "--no-qb-stack",
        dest="no_stack",
        action="store_true",
        help="Disable requiring a WR/TE from the same team as your QB.",
    )
    parser.add_argument("--bring-back", action="store_true", help="Require an opposing skill player in QB's game.")
    parser.add_argument("--allow-opposing-dst", action="store_true", help="Allow offensive players against your own DST.")
    parser.add_argument("--max-per-team", type=int, default=4, help="Max players from one NFL team (default: 4).")
    parser.add_argument("--min-salary", type=int, default=0, help="Minimum salary to spend out of $50,000 (default: 0).")
    parser.add_argument("--lock", nargs="*", default=[], help="Player names or IDs to force into every lineup.")
    parser.add_argument("--exclude", nargs="*", default=[], help="Player names or IDs to exclude.")
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "optimal_lineup.csv",
        help="Output CSV path formatted for DraftKings upload (default: optimal_lineup.csv in repo folder).",
    )
    parser.add_argument("--top", type=int, default=3, help="Number of top lineups to print (default: 3).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if load_dotenv is not None:
        load_dotenv(BASE_DIR / ".env")
        load_dotenv()

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.fetch_dk:
        try:
            dg_id = args.draft_group_id
            if dg_id is None:
                slates = fetch_dk_contests()
                if not slates:
                    print("No active NFL Classic slates found on DraftKings endpoint.", file=sys.stderr)
                    return 1
                print("Found DraftKings NFL Classic slates:")
                for s in slates[:8]:
                    print(f"  draftGroupId={s['draft_group_id']} | {s['name']} | {s['start_time']}")
                dg_id = slates[0]["draft_group_id"]
                print(f"Using draftGroupId={dg_id} (pass --draft-group-id to pick another).")
            dk_df = fetch_dk_draftables_to_df(dg_id)
            dk_df.to_csv(args.dk_csv, index=False)
            print(f"Saved fetched player pool ({len(dk_df)} rows) to {args.dk_csv}")
        except Exception as exc:
            print(
                f"Failed to fetch from DraftKings public endpoint ({exc}).\n"
                "Please export DKSalaries.csv manually from your DraftKings contest page and rerun without --fetch-dk.",
                file=sys.stderr,
            )
            return 1
    else:
        if not args.dk_csv.exists():
            print(
                f"File not found: {args.dk_csv}\n"
                "Export DKSalaries.csv from DraftKings (Contest -> Draft -> Export to CSV) "
                "into this folder.",
                file=sys.stderr,
            )
            return 1
        dk_df = pd.read_csv(args.dk_csv)

    proj_map = load_projections_map(args.projections) if args.projections else None
    proj_source_label = "Custom" if proj_map is not None else "DK Avg"
    use_sleeper = args.fetch_sleeper or (proj_map is None and not args.no_sleeper)
    if use_sleeper:
        try:
            sleeper_df, s_yr, s_wk, s_type = fetch_sleeper_projections(season=args.season, week=args.week)
            sleeper_out = BASE_DIR / "sleeper_projections.csv"
            sleeper_df.to_csv(sleeper_out, index=False)
            print(
                f"Fetched {len(sleeper_df)} weekly projections from Sleeper "
                f"({s_yr} {s_type} week {s_wk}) -> {sleeper_out}"
            )
            proj_map = load_projections_map(sleeper_out)
            proj_source_label = "Sleeper"
        except Exception as exc:
            print(
                f"Warning: Failed to fetch Sleeper projections ({exc}). "
                "Falling back to --projections CSV or DK AvgPointsPerGame.",
                file=sys.stderr,
            )

    vegas_map = load_vegas_map(args.vegas) if args.vegas else None
    odds_key = args.odds_api_key or os.environ.get("THE_ODDS_API_KEY")
    if odds_key and vegas_map is None:
        try:
            vegas_map = fetch_odds_api_vegas(odds_key)
            print(f"Fetched live Vegas lines for {len(vegas_map)} teams via The Odds API.")
        except Exception as exc:
            safe_msg = re.sub(r"apiKey=[^&\s'\"]+", "apiKey=***", str(exc))
            print(f"Warning: Failed to fetch The Odds API lines ({safe_msg}).", file=sys.stderr)

    if proj_map is None:
        print(
            "Note: No external projections provided; using DraftKings AvgPointsPerGame as baseline.",
            file=sys.stderr,
        )

    players, stats = build_player_pool(
        dk_df,
        projections_map=proj_map,
        vegas_map=vegas_map,
        include_out=args.include_out,
        proj_source_label=proj_source_label,
        allow_dk_fallback=args.allow_dk_fallback,
    )
    print(
        f"Loaded {stats['pool_size']} eligible players "
        f"(excluded IR/OUT: {stats['filtered_out']}, "
        f"unmatched skipped: {stats['unmatched_skipped']}, "
        f"{proj_source_label} matched: {stats['matched_custom']}, "
        f"DK Avg fallback: {stats['fallback_used']}, Vegas matched: {stats['matched_vegas']})."
    )

    solver_kwargs = {
        "salary_cap": SALARY_CAP,
        "min_salary": args.min_salary,
        "stack_qb_pass_catchers": 0 if args.no_stack else args.stack_qb,
        "bring_back": args.bring_back,
        "no_opposing_dst": not args.allow_opposing_dst,
        "max_per_team": args.max_per_team,
        "locked_names": args.lock,
        "excluded_names": args.exclude,
    }

    candidates = generate_candidate_lineups(
        players,
        num_candidates=args.candidates,
        ceiling_weight=args.ceiling_weight,
        **solver_kwargs,
    )
    if not candidates:
        print("No valid lineup found under the current constraints.", file=sys.stderr)
        return 1

    results = simulate_league_outcomes(
        players,
        candidates,
        league_size=args.league_size,
        n_sims=args.sims,
        solver_kwargs=solver_kwargs,
    )

    print(format_lineup_report(results, league_size=args.league_size, top_n=args.top))
    export_lineup_csv(results[0], args.output)
    print(f"\nExported #1 lineup to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
