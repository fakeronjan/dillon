"""
generate_data.py - reads dillon_ratings_with_standings.csv and writes JSON for the DILLON web frontend.
Run after dillon.py. Outputs to docs/data/.

NFL-specific tweaks vs LOBO/DUNCAN:
  - REACT 20-week rolling rating, decomposed into Offense + Defense via a
    Massey-style dual solver (engine commit 534caff)
  - AFC/NFC conference + division mapping for all 44 historical team names since 1970
  - Weekly cadence (cume_week_id, not daily)
  - Records can include ties (W-L-T), e.g. "10-5-1"
  - Snapshot date derived from the LATEST actual game date in that season-week
"""

import pandas as pd
import numpy as np
import json
import os
import re
import collections
from bisect import bisect_right
from datetime import datetime, timezone

os.makedirs('docs/data/teams', exist_ok=True)
os.makedirs('docs/data/seasons', exist_ok=True)

print("Reading ratings...")
df = pd.read_csv('dillon_ratings_with_standings.csv')

games = pd.read_csv('all_NFL_games.csv')
games['date'] = pd.to_datetime(games['date'], errors='coerce')
# Y2K fix: pandas parses "9/20/70" as 2070-09-20, but it's 1970-09-20.
# Anything past 2030 is wrong (NFL hasn't played those games yet).
_y2k_mask = games['date'].dt.year > 2030
games.loc[_y2k_mask, 'date'] = games.loc[_y2k_mask, 'date'].apply(lambda d: d.replace(year=d.year - 100))

# Build season_week → date (use the LATEST game date in that week)
_sw_to_date = (
    games.dropna(subset=['date'])
    .groupby('season_week')['date']
    .max()
    .dt.date
    .to_dict()
)


def sw_to_date_str(sw):
    d = _sw_to_date.get(float(sw))
    return str(d) if d else ''


df['date'] = df['season_week'].apply(sw_to_date_str)

# Per-(team, season_week) date the team actually played. The week's snapshot
# date above is its LAST game (usually Monday night), so a Sunday or Thursday
# game shown under it reads a day or more late.
_team_game_date = {}
for _col in ('winner', 'loser'):
    for (_t, _sw), _d in games.dropna(subset=['date']).groupby([_col, 'season_week'])['date'].max().items():
        _team_game_date[(_t, float(_sw))] = str(_d.date())


def team_game_date(team, sw, fallback):
    return _team_game_date.get((team, float(sw)), fallback)


# ── Conference + Division mapping (covers all 44 team names since 1970) ──────
# Uses CURRENT division of the franchise lineage. Pre-2002 NFL had a different
# 6-division layout, so historical teams are mapped to where their lineage sits today.
TEAM_CONFERENCE = {
    # AFC East
    'Buffalo Bills':            ('AFC', 'East'),
    'Miami Dolphins':           ('AFC', 'East'),
    'New England Patriots':     ('AFC', 'East'),
    'Boston Patriots':          ('AFC', 'East'),  # → New England 1971
    'New York Jets':            ('AFC', 'East'),

    # AFC North (post-2002)
    'Baltimore Ravens':         ('AFC', 'North'),
    'Cincinnati Bengals':       ('AFC', 'North'),
    'Cleveland Browns':         ('AFC', 'North'),
    'Pittsburgh Steelers':      ('AFC', 'North'),

    # AFC South (post-2002, new division)
    'Houston Texans':           ('AFC', 'South'),
    'Indianapolis Colts':       ('AFC', 'South'),
    'Baltimore Colts':          ('AFC', 'South'),  # → Indianapolis Colts 1984
    'Jacksonville Jaguars':     ('AFC', 'South'),
    'Tennessee Titans':         ('AFC', 'South'),
    'Tennessee Oilers':         ('AFC', 'South'),  # → Tennessee Titans 1999
    'Houston Oilers':           ('AFC', 'South'),  # → Tennessee Oilers/Titans

    # AFC West
    'Denver Broncos':           ('AFC', 'West'),
    'Kansas City Chiefs':       ('AFC', 'West'),
    'Las Vegas Raiders':        ('AFC', 'West'),
    'Los Angeles Raiders':      ('AFC', 'West'),  # 1982-1994
    'Oakland Raiders':          ('AFC', 'West'),  # 1970-1981, 1995-2019
    'Los Angeles Chargers':     ('AFC', 'West'),  # since 2017
    'San Diego Chargers':       ('AFC', 'West'),

    # NFC East
    'Dallas Cowboys':           ('NFC', 'East'),
    'New York Giants':          ('NFC', 'East'),
    'Philadelphia Eagles':      ('NFC', 'East'),
    'Washington Commanders':    ('NFC', 'East'),  # since 2022
    'Washington Football Team': ('NFC', 'East'),  # 2020-2021
    'Washington Redskins':      ('NFC', 'East'),  # until 2019

    # NFC North (post-2002, was NFC Central)
    'Chicago Bears':            ('NFC', 'North'),
    'Detroit Lions':            ('NFC', 'North'),
    'Green Bay Packers':        ('NFC', 'North'),
    'Minnesota Vikings':        ('NFC', 'North'),

    # NFC South (post-2002, new division)
    'Atlanta Falcons':          ('NFC', 'South'),
    'Carolina Panthers':        ('NFC', 'South'),
    'New Orleans Saints':       ('NFC', 'South'),
    'Tampa Bay Buccaneers':     ('NFC', 'South'),

    # NFC West
    'Arizona Cardinals':        ('NFC', 'West'),  # since 1994 (was NFC East until 2002)
    'Phoenix Cardinals':        ('NFC', 'West'),  # 1988-1993; lineage to current AZ
    'St. Louis Cardinals':      ('NFC', 'West'),  # 1970-1987; lineage to current AZ
    'Los Angeles Rams':         ('NFC', 'West'),  # 1970-1994, 2016-now
    'St. Louis Rams':           ('NFC', 'West'),  # 1995-2015
    'San Francisco 49ers':      ('NFC', 'West'),
    'Seattle Seahawks':         ('NFC', 'West'),  # since 2002 (was AFC West before)
}


def conf(team):
    return TEAM_CONFERENCE.get(team, ('Other', 'Other'))[0]


def div(team):
    return TEAM_CONFERENCE.get(team, ('Other', 'Other'))[1]


# ── Era-aware display names ─────────────────────────────────────────────────
# dillon.py uses canonical (current) franchise names internally so a team's
# rating is continuous across same-market rebrands. Historical UI views
# (GOAT, Champions, Standings, per-team Season cells) should show what the
# team was actually called at the time. Maps canonical → list of
# (start_season, end_season_inclusive, display_name) ranges. 9999 = ongoing.
NFL_TEAM_DISPLAY_HISTORY = {
    'New England Patriots':  [(1970, 1970, 'Boston Patriots'),
                              (1971, 9999, 'New England Patriots')],
    'Washington Commanders': [(1970, 2019, 'Washington Redskins'),
                              (2020, 2021, 'Washington Football Team'),
                              (2022, 9999, 'Washington Commanders')],
    'Arizona Cardinals':     [(1988, 1993, 'Phoenix Cardinals'),
                              (1994, 9999, 'Arizona Cardinals')],
    'Tennessee Titans':      [(1997, 1998, 'Tennessee Oilers'),
                              (1999, 9999, 'Tennessee Titans')],
}


def display_name(canonical, season):
    """Era-appropriate display name for the given canonical team and season."""
    history = NFL_TEAM_DISPLAY_HISTORY.get(canonical)
    if not history:
        return canonical
    s = int(season)
    for start, end, name in history:
        if start <= s <= end:
            return name
    return canonical


def current_display_name(canonical):
    """The team's most recent display name (used for dropdowns / current snapshot)."""
    history = NFL_TEAM_DISPLAY_HISTORY.get(canonical)
    if not history:
        return canonical
    return history[-1][2]


def historical_display_names(canonical):
    """Prior display names (most recent first), excluding the current name.
    Used to render '(formerly X / Y)' hints in the Team Summary dropdown."""
    history = NFL_TEAM_DISPLAY_HISTORY.get(canonical)
    if not history:
        return []
    current = history[-1][2]
    seen = {current}
    out = []
    for _, _, name in reversed(history[:-1]):
        if name not in seen:
            out.append(name)
            seen.add(name)
    return out


# ── Per-(team, season) conference + division history ────────────────────────
# Era-aware lookup so historical Standings / Team Summary / Champions / GOAT
# entries show the actual conference + division a team played in that season.
#
# Two major realignments:
#   - 1976 expansion: Tampa Bay (AFC West) and Seattle (NFC West) for one year
#     only, then swapped 1977 (TB → NFC Central, SEA → AFC West).
#   - 2002 realignment: 6 divisions → 8 four-team divisions. AFC/NFC Central
#     renamed to North; AFC South + NFC South created; multiple teams moved
#     (Seahawks back to NFC, Cardinals NFC East → West, Bucs/Falcons/Saints
#     to NFC South, Oilers/Titans/Jaguars to AFC South, Ravens to AFC North).
#
# Format: team_name → list of (first_season, last_season_inclusive, conf, division).
# 9999 = ongoing. Division name has no conf prefix (e.g. 'East', not 'AFC East').
TEAM_DIVISION_HISTORY = {
    # AFC East - stable from 1970
    'Buffalo Bills':            [(1970, 9999, 'AFC', 'East')],
    'Miami Dolphins':           [(1970, 9999, 'AFC', 'East')],
    'Boston Patriots':          [(1970, 1970, 'AFC', 'East')],
    'New England Patriots':     [(1971, 9999, 'AFC', 'East')],
    'New York Jets':            [(1970, 9999, 'AFC', 'East')],
    # Colts: AFC East 1970-2001 (Baltimore until 1983, Indianapolis 1984+),
    # moved to AFC South in 2002 realignment.
    'Baltimore Colts':          [(1970, 1983, 'AFC', 'East')],
    'Indianapolis Colts':       [(1984, 2001, 'AFC', 'East'),
                                 (2002, 9999, 'AFC', 'South')],

    # AFC Central (1970-2001) → AFC North (2002+)
    'Cincinnati Bengals':       [(1970, 2001, 'AFC', 'Central'),
                                 (2002, 9999, 'AFC', 'North')],
    'Cleveland Browns':         [(1970, 1995, 'AFC', 'Central'),
                                 # 1996-1998: franchise dormant (became Ravens; reactivated 1999)
                                 (1999, 2001, 'AFC', 'Central'),
                                 (2002, 9999, 'AFC', 'North')],
    'Pittsburgh Steelers':      [(1970, 2001, 'AFC', 'Central'),
                                 (2002, 9999, 'AFC', 'North')],
    'Baltimore Ravens':         [(1996, 2001, 'AFC', 'Central'),
                                 (2002, 9999, 'AFC', 'North')],

    # AFC South (created 2002) - Houston/Tennessee lineage was AFC Central
    'Houston Oilers':           [(1970, 1996, 'AFC', 'Central')],
    'Tennessee Oilers':         [(1997, 1998, 'AFC', 'Central')],
    # 'Tennessee Titans' is the DILLON-canonical name for Tennessee Oilers
    # (1997-1998) too via the TEAM_ALIASES collapse in dillon.py, so its
    # history must cover the AFC-Central Oilers era as well - otherwise
    # 1997/1998 'Tennessee Titans' rows fall through to the modern AFC South
    # fallback and corrupt playoff-field derivation.
    'Tennessee Titans':         [(1997, 2001, 'AFC', 'Central'),
                                 (2002, 9999, 'AFC', 'South')],
    'Jacksonville Jaguars':     [(1995, 2001, 'AFC', 'Central'),
                                 (2002, 9999, 'AFC', 'South')],
    'Houston Texans':           [(2002, 9999, 'AFC', 'South')],

    # AFC West - stable, with relocations within division
    'Denver Broncos':           [(1970, 9999, 'AFC', 'West')],
    'Kansas City Chiefs':       [(1970, 9999, 'AFC', 'West')],
    'Oakland Raiders':          [(1970, 1981, 'AFC', 'West'),
                                 (1995, 2019, 'AFC', 'West')],
    'Los Angeles Raiders':      [(1982, 1994, 'AFC', 'West')],
    'Las Vegas Raiders':        [(2020, 9999, 'AFC', 'West')],
    'San Diego Chargers':       [(1970, 2016, 'AFC', 'West')],
    'Los Angeles Chargers':     [(2017, 9999, 'AFC', 'West')],
    # Seahawks: 1976 NFC West expansion year, 1977-2001 AFC West, 2002+ NFC West
    'Seattle Seahawks':         [(1976, 1976, 'NFC', 'West'),
                                 (1977, 2001, 'AFC', 'West'),
                                 (2002, 9999, 'NFC', 'West')],

    # NFC East - stable from 1970
    'Dallas Cowboys':           [(1970, 9999, 'NFC', 'East')],
    'New York Giants':          [(1970, 9999, 'NFC', 'East')],
    'Philadelphia Eagles':      [(1970, 9999, 'NFC', 'East')],
    'Washington Redskins':      [(1970, 2019, 'NFC', 'East')],
    'Washington Football Team': [(2020, 2021, 'NFC', 'East')],
    'Washington Commanders':    [(2022, 9999, 'NFC', 'East')],
    # Cardinals: NFC East 1970-2001 (St. Louis until 1987, Phoenix 1988-1993,
    # Arizona 1994+), moved to NFC West in 2002 realignment.
    'St. Louis Cardinals':      [(1970, 1987, 'NFC', 'East')],
    'Phoenix Cardinals':        [(1988, 1993, 'NFC', 'East')],
    # DILLON's TEAM_ALIASES collapses Phoenix Cardinals into 'Arizona
    # Cardinals', so its history must cover the Phoenix-era NFC East years
    # too (otherwise 1988-1993 rows fall through to the modern NFC West
    # fallback).
    'Arizona Cardinals':        [(1988, 2001, 'NFC', 'East'),
                                 (2002, 9999, 'NFC', 'West')],

    # NFC Central (1970-2001) → NFC North (2002+)
    'Chicago Bears':            [(1970, 2001, 'NFC', 'Central'),
                                 (2002, 9999, 'NFC', 'North')],
    'Detroit Lions':            [(1970, 2001, 'NFC', 'Central'),
                                 (2002, 9999, 'NFC', 'North')],
    'Green Bay Packers':        [(1970, 2001, 'NFC', 'Central'),
                                 (2002, 9999, 'NFC', 'North')],
    'Minnesota Vikings':        [(1970, 2001, 'NFC', 'Central'),
                                 (2002, 9999, 'NFC', 'North')],
    # Bucs: 1976 AFC West expansion year, 1977-2001 NFC Central, 2002+ NFC South
    'Tampa Bay Buccaneers':     [(1976, 1976, 'AFC', 'West'),
                                 (1977, 2001, 'NFC', 'Central'),
                                 (2002, 9999, 'NFC', 'South')],

    # NFC South (created 2002) - Falcons/Saints were NFC West, Bucs NFC Central
    'Atlanta Falcons':          [(1970, 2001, 'NFC', 'West'),
                                 (2002, 9999, 'NFC', 'South')],
    'Carolina Panthers':        [(1995, 2001, 'NFC', 'West'),
                                 (2002, 9999, 'NFC', 'South')],
    'New Orleans Saints':       [(1970, 2001, 'NFC', 'West'),
                                 (2002, 9999, 'NFC', 'South')],

    # NFC West - Rams + 49ers (and Seahawks 1976, Bucs/etc handled above)
    'Los Angeles Rams':         [(1970, 1994, 'NFC', 'West'),
                                 (2016, 9999, 'NFC', 'West')],
    'St. Louis Rams':           [(1995, 2015, 'NFC', 'West')],
    'San Francisco 49ers':      [(1970, 9999, 'NFC', 'West')],
}


def _conf_div_for(team, season):
    s = int(season)
    history = TEAM_DIVISION_HISTORY.get(team)
    if history:
        for start, end, c, d in history:
            if start <= s <= end:
                return (c, d)
    # Fallback: current-era mapping (for any team not yet in history dict).
    return TEAM_CONFERENCE.get(team, ('Other', 'Other'))


def conf_for_season(team, season):
    return _conf_div_for(team, season)[0]


def div_for_season(team, season):
    return _conf_div_for(team, season)[1]


def clean(val):
    if pd.isna(val):
        return ''
    return str(val)


# dillon.py constructs last_match strings using the canonical franchise name
# (e.g. "W 27-20 vs. Washington Commanders" for a 1995 game when the team
# was actually the Redskins). Rewrite the opponent portion with the era-
# appropriate display name so historical Team Summary / Standings views show
# the franchise's contemporary name. Handles `vs.`, `@`, and `vs. (N)`
# (neutral-site) separators.
_LAST_MATCH_RE = re.compile(r'^([WLT])\s+(\d+\s*-\s*\d+)\s+(vs\.?(?:\s*\(N\))?|@)\s+(.+)$')

def era_aware_last_match(raw, season):
    if not raw:
        return raw
    m = _LAST_MATCH_RE.match(str(raw))
    if not m:
        return raw
    letter, score, venue, opponent = m.groups()
    return f"{letter} {score} {venue} {display_name(opponent.strip(), season)}"


def slug(name):
    return re.sub(r'[^\w]', '_', name).strip('_')


def _played(result):
    """True iff this row represents an actual game played. Upstream now
    writes empty strings for non-game-days (was 'Bye / No Game' previously)
    - both must be treated as "didn't play" or the forward-fill of
    last_match breaks for any week a team had a bye."""
    if result is None or pd.isna(result):
        return False
    s = str(result).strip()
    return s not in ('', 'Bye / No Game')


# is_game_day: row where the team actually played that week
df['is_game_day'] = df['lastgame'].apply(_played).astype(int)
df['is_end_of_season'] = df['season_flag'].isin([1, 2]).astype(int)

# Per-(team, season) forward-filled last game. Keying by season prevents
# cross-season carry-forward - at the start of a new season, teams that
# haven't played yet correctly show empty rather than their previous-season
# Super Bowl result.
_last_game_history = {}
for (team, season), tdf in df[df['is_game_day'] == 1].sort_values('season_week').groupby(['name', 'season']):
    _last_game_history[(team, int(season))] = (
        list(tdf['season_week']),
        list(tdf['lastgame']),
        [team_game_date(team, sw, d) for sw, d in zip(tdf['season_week'], tdf['date'])],
    )


def last_game_as_of(team, sw, season):
    entry = _last_game_history.get((team, int(season)))
    if not entry:
        return ''
    sws, games_list, _ = entry
    idx = bisect_right(sws, sw) - 1
    return games_list[idx] if idx >= 0 else ''


def last_game_date_as_of(team, sw, season):
    entry = _last_game_history.get((team, int(season)))
    if not entry:
        return ''
    sws, _, dates = entry
    idx = bisect_right(sws, sw) - 1
    return dates[idx] if idx >= 0 else ''


# Per-season last regular-season week
_rs_end_sw = (
    df[df['season_flag'] == 1]
    .groupby('season')['season_week']
    .max()
    .to_dict()
)


def is_playoff(season, sw):
    rs_end = _rs_end_sw.get(season)
    if rs_end is None:
        # Fall back to week-based detection (week >= 100 = playoff)
        return False
    return sw > rs_end


# Regular-season-end record per (team, season) from season_flag == 1 snapshots
_reg_record_lookup = {
    (row['name'], int(row['season'])): row['record']
    for _, row in df[df['season_flag'] == 1].iterrows()
}

# End-of-regular-season rating per (team, season) from season_flag == 1
# snapshots. The champion entry's own `rating` is the end-of-playoffs (flag == 2)
# rating, so pairing the two gives the Lists sub-view its "biggest playoff leap"
# ranking (playoffs - regular season).
_rs_rating_lookup = {
    (row['name'], int(row['season'])): round(float(row['rating']), 3)
    for _, row in df[df['season_flag'] == 1].iterrows()
}

# Final (post-playoff) record per (team, season) from season_flag == 2 snapshots.
# Used so the GOAT-RS view can show each team's actual playoff outcome alongside
# their regular-season record - mirrors GRIFFEY/SAKIC/COBI, where playoff_record
# in goat_rs reflects how the team's playoffs ultimately went. Teams that
# didn't make the playoffs fall back to their regular_record (giving "0-0").
_final_record_lookup = {
    (row['name'], int(row['season'])): row['record']
    for _, row in df[df['season_flag'] == 2].iterrows()
}


def _parse_record(rec):
    """Parse 'W-L' or 'W-L-T'. Returns (wins, losses, ties)."""
    if not rec or pd.isna(rec):
        return None
    parts = str(rec).split('-')
    try:
        if len(parts) == 2:
            return int(parts[0]), int(parts[1]), 0
        if len(parts) == 3:
            return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None
    return None


def playoff_record(full_record, regular_record):
    """Compute playoff record as (full - regular). Playoffs cannot have ties."""
    f = _parse_record(full_record)
    r = _parse_record(regular_record)
    if not f or not r:
        return ''
    pw = f[0] - r[0]
    pl = f[1] - r[1]
    if pw < 0 or pl < 0:
        return ''
    return f"{pw}-{pl}"


WEEK_LABELS = {
    101: 'Wild Card',
    102: 'Divisional',
    103: 'Conf Champ',
    104: 'Super Bowl',
}


def week_label(wk):
    return WEEK_LABELS.get(int(wk), f'Week {int(wk)}')


def snapshot_label(wk, flag):
    base = week_label(wk)
    if flag == 1:
        return f'{base} · End of regular season'
    if flag == 2:
        return f'{base} · End of playoffs'
    return base


def _record_pct(rec):
    """Win pct from W-L or W-L-T record string. Ties count as half-wins."""
    p = _parse_record(rec)
    if not p:
        return -1.0
    w, l, t = p
    g = w + l + t
    return (w + 0.5 * t) / g if g > 0 else 0.0


# Regular-season-only games (decimal week < 0.101) for tiebreaker lookups.
_rs_games = games[games['season_week'] - games['season'] < 0.101].copy()


def _h2h_pct(season, team, opponents, rs_games):
    """Win pct in head-to-head games between `team` and any team in `opponents`."""
    sub = rs_games[
        (rs_games['season'] == season)
        & ((rs_games['home_team_name'] == team) | (rs_games['visitor_team_name'] == team))
        & ((rs_games['home_team_name'].isin(opponents)) | (rs_games['visitor_team_name'].isin(opponents)))
    ]
    # Exclude self-vs-self (defensive; shouldn't happen).
    sub = sub[~((sub['home_team_name'] == team) & (sub['visitor_team_name'] == team))]
    if sub.empty:
        return None
    w = ((sub['winner'] == team) & (sub['is_tie'] == 0)).sum()
    ties = (sub['is_tie'] == 1).sum() if 'is_tie' in sub.columns else 0
    # Treat ties as half a win per NFL convention.
    games_played = len(sub)
    return (w + 0.5 * ties) / games_played if games_played else None


def _common_opponents(season, teams, rs_games):
    """Intersection of every team's opponent set this season. None if <4 common."""
    s = int(season)
    season_games = rs_games[rs_games['season'] == s]
    if season_games.empty:
        return None
    team_opps = {}
    for t in teams:
        opps = set()
        opps.update(season_games[season_games['home_team_name'] == t]['visitor_team_name'])
        opps.update(season_games[season_games['visitor_team_name'] == t]['home_team_name'])
        opps.discard(t)
        # Also exclude the tied teams themselves - common-games is vs OTHER common opps.
        opps -= set(teams)
        team_opps[t] = opps
    if not team_opps:
        return None
    common = set.intersection(*team_opps.values())
    if len(common) < 4:
        return None
    return common


def _common_games_pct(season, team, common_opps, rs_games):
    if not common_opps:
        return None
    return _h2h_pct(season, team, common_opps, rs_games)


# Pre-compute every team's full-season W-L% across all their RS games,
# used by Strength-of-Victory and Strength-of-Schedule tiebreakers.
def _build_season_records(season, rs_games):
    s = int(season)
    season_games = rs_games[rs_games['season'] == s]
    teams = set(season_games['home_team_name']) | set(season_games['visitor_team_name'])
    records = {}
    for t in teams:
        team_games = season_games[
            (season_games['home_team_name'] == t) | (season_games['visitor_team_name'] == t)
        ]
        if team_games.empty:
            continue
        w = ((team_games['winner'] == t) & (team_games['is_tie'] == 0)).sum()
        ties = (team_games['is_tie'] == 1).sum() if 'is_tie' in team_games.columns else 0
        n = len(team_games)
        records[t] = (w + 0.5 * ties) / n if n > 0 else 0.0
    return records


def _strength_of_victory(season, team, season_records, rs_games):
    """Avg W-L% of teams `team` beat this season."""
    s = int(season)
    season_games = rs_games[rs_games['season'] == s]
    won = season_games[
        ((season_games['home_team_name'] == team) & (season_games['home_pts'] > season_games['visitor_pts']))
        | ((season_games['visitor_team_name'] == team) & (season_games['visitor_pts'] > season_games['home_pts']))
    ]
    opps = []
    for _, g in won.iterrows():
        opp = g['visitor_team_name'] if g['home_team_name'] == team else g['home_team_name']
        opps.append(opp)
    if not opps:
        return 0.0
    pcts = [season_records.get(o, 0.0) for o in opps]
    return sum(pcts) / len(pcts)


def _strength_of_schedule(season, team, season_records, rs_games):
    """Avg W-L% of every opponent `team` played this season (won or lost)."""
    s = int(season)
    season_games = rs_games[rs_games['season'] == s]
    played = season_games[
        (season_games['home_team_name'] == team) | (season_games['visitor_team_name'] == team)
    ]
    opps = []
    for _, g in played.iterrows():
        opp = g['visitor_team_name'] if g['home_team_name'] == team else g['home_team_name']
        opps.append(opp)
    if not opps:
        return 0.0
    pcts = [season_records.get(o, 0.0) for o in opps]
    return sum(pcts) / len(pcts)


_pts_rankings_cache = {}


def _build_pts_rankings(season, rs_games):
    """Build per-team points-for/points-against totals and the
    combined-ranking values used by NFL tiebreaker steps 7-8."""
    s = int(season)
    season_games = rs_games[rs_games['season'] == s]
    all_teams = set(season_games['home_team_name']) | set(season_games['visitor_team_name'])

    pts_all = {t: [0, 0] for t in all_teams}  # [PS, PA]
    pts_conf = {t: [0, 0] for t in all_teams}

    for _, g in season_games.iterrows():
        h, v = g['home_team_name'], g['visitor_team_name']
        h_pts, v_pts = int(g['home_pts']), int(g['visitor_pts'])
        same_conf = conf_for_season(h, s) == conf_for_season(v, s)
        if h in pts_all:
            pts_all[h][0] += h_pts
            pts_all[h][1] += v_pts
            if same_conf:
                pts_conf[h][0] += h_pts
                pts_conf[h][1] += v_pts
        if v in pts_all:
            pts_all[v][0] += v_pts
            pts_all[v][1] += h_pts
            if same_conf:
                pts_conf[v][0] += v_pts
                pts_conf[v][1] += h_pts

    by_conf = collections.defaultdict(list)
    for t in all_teams:
        by_conf[conf_for_season(t, s)].append(t)

    rankings = {}
    # Conference combined PS+PA rank (lower is better)
    for conf, teams in by_conf.items():
        ps_sorted = sorted(teams, key=lambda t: -pts_conf[t][0])
        ps_rank = {t: i + 1 for i, t in enumerate(ps_sorted)}
        pa_sorted = sorted(teams, key=lambda t: pts_conf[t][1])
        pa_rank = {t: i + 1 for i, t in enumerate(pa_sorted)}
        for t in teams:
            rankings.setdefault(t, {})['conf_combined'] = ps_rank[t] + pa_rank[t]

    # League-wide combined PS+PA rank
    all_list = list(all_teams)
    ps_sorted = sorted(all_list, key=lambda t: -pts_all[t][0])
    ps_rank = {t: i + 1 for i, t in enumerate(ps_sorted)}
    pa_sorted = sorted(all_list, key=lambda t: pts_all[t][1])
    pa_rank = {t: i + 1 for i, t in enumerate(pa_sorted)}
    for t in all_list:
        rankings.setdefault(t, {})['all_combined'] = ps_rank[t] + pa_rank[t]
        rankings[t]['pts_all'] = tuple(pts_all[t])
        rankings[t]['pts_conf'] = tuple(pts_conf[t])

    return rankings


def _get_pts_rankings(season, rs_games):
    if season not in _pts_rankings_cache:
        _pts_rankings_cache[season] = _build_pts_rankings(season, rs_games)
    return _pts_rankings_cache[season]


def _common_games_net_pts(season, team, common_opps, rs_games):
    """Net points (scored - allowed) in games vs common opponents."""
    if not common_opps:
        return 0
    s = int(season)
    season_games = rs_games[rs_games['season'] == s]
    net = 0
    for _, g in season_games.iterrows():
        if g['home_team_name'] == team and g['visitor_team_name'] in common_opps:
            net += int(g['home_pts']) - int(g['visitor_pts'])
        elif g['visitor_team_name'] == team and g['home_team_name'] in common_opps:
            net += int(g['visitor_pts']) - int(g['home_pts'])
    return net


def _apply_points_based_cascade(season, tied_teams, rs_games):
    """Steps 7-10 of NFL tiebreaker cascade (shared by division + wild card):
      7. Conference combined PS+PA ranking (lower is better)
      8. League combined PS+PA ranking
      9. Best net points in common games (>=4 common opponents)
     10. Best net points in all games
     Then alphabetical fallback. Returns single winner."""
    survivors = list(tied_teams)
    if len(survivors) == 1:
        return survivors[0]
    rankings = _get_pts_rankings(int(season), rs_games)

    # 7. Conference combined ranking (lower = better)
    cc = {t: rankings.get(t, {}).get('conf_combined', 999) for t in survivors}
    best = min(cc.values())
    survivors2 = [t for t in survivors if cc[t] == best]
    if 0 < len(survivors2) < len(survivors):
        if len(survivors2) == 1: return survivors2[0]
        survivors = survivors2

    # 8. All-games combined ranking
    ac = {t: rankings.get(t, {}).get('all_combined', 999) for t in survivors}
    best = min(ac.values())
    survivors2 = [t for t in survivors if ac[t] == best]
    if 0 < len(survivors2) < len(survivors):
        if len(survivors2) == 1: return survivors2[0]
        survivors = survivors2

    # 9. Net points common games
    common = _common_opponents(int(season), survivors, rs_games)
    if common:
        np_common = {t: _common_games_net_pts(int(season), t, common, rs_games) for t in survivors}
        best = max(np_common.values())
        survivors2 = [t for t in survivors if np_common[t] == best]
        if 0 < len(survivors2) < len(survivors):
            if len(survivors2) == 1: return survivors2[0]
            survivors = survivors2

    # 10. Net points all games
    np_all = {t: rankings.get(t, {}).get('pts_all', (0, 0))[0]
              - rankings.get(t, {}).get('pts_all', (0, 0))[1] for t in survivors}
    best = max(np_all.values())
    survivors2 = [t for t in survivors if np_all[t] == best]
    if 0 < len(survivors2) < len(survivors):
        if len(survivors2) == 1: return survivors2[0]
        survivors = survivors2

    return sorted(survivors)[0]


def _div_record_pct(season, team, rs_games):
    """Win pct in the team's intra-division games this season."""
    div_peers = {
        t for t in rs_games[rs_games['season'] == season]['home_team_name'].unique()
        if conf_for_season(t, season) == conf_for_season(team, season)
        and div_for_season(t, season) == div_for_season(team, season)
        and t != team
    }
    if not div_peers:
        return None
    return _h2h_pct(season, team, div_peers, rs_games)


def _conf_record_pct(season, team, rs_games):
    """Win pct in the team's intra-conference games this season."""
    conf_peers = {
        t for t in rs_games[rs_games['season'] == season]['home_team_name'].unique()
        if conf_for_season(t, season) == conf_for_season(team, season)
        and t != team
    }
    if not conf_peers:
        return None
    return _h2h_pct(season, team, conf_peers, rs_games)


def _resolve_division_tie(season, tied_teams, rs_games):
    """Break a division tie using the NFL division-tiebreaker cascade:
       1. Head-to-head
       2. Best record in division games
       3. Best record in common games (>=4 common opponents)
       4. Best record in conference games
       5. Strength of victory
       6. Strength of schedule
       7. Alphabetical fallback
    Returns the winning team name."""
    if len(tied_teams) == 1:
        return tied_teams[0]
    s_int = int(season)

    def _apply(pcts):
        if not pcts or any(v is None for v in pcts.values()):
            return None
        best = max(pcts.values())
        survivors = [t for t in tied_teams if pcts[t] == best]
        if 0 < len(survivors) < len(tied_teams):
            return survivors
        return None

    # 1) Head-to-head
    h2h = {t: _h2h_pct(s_int, t, [x for x in tied_teams if x != t], rs_games) for t in tied_teams}
    survivors = _apply(h2h)
    if survivors is not None:
        if len(survivors) == 1:
            return survivors[0]
        tied_teams = survivors

    # 2) Division record
    drec = {t: _div_record_pct(s_int, t, rs_games) for t in tied_teams}
    survivors = _apply(drec)
    if survivors is not None:
        if len(survivors) == 1:
            return survivors[0]
        tied_teams = survivors

    # 3) Common games (>=4 common opponents)
    common = _common_opponents(s_int, tied_teams, rs_games)
    if common:
        cg = {t: _common_games_pct(s_int, t, common, rs_games) for t in tied_teams}
        survivors = _apply(cg)
        if survivors is not None:
            if len(survivors) == 1:
                return survivors[0]
            tied_teams = survivors

    # 4) Conference record
    crec = {t: _conf_record_pct(s_int, t, rs_games) for t in tied_teams}
    survivors = _apply(crec)
    if survivors is not None:
        if len(survivors) == 1:
            return survivors[0]
        tied_teams = survivors

    # 5) Strength of victory
    season_records = _season_records_cache.get(s_int)
    if season_records is None:
        season_records = _build_season_records(s_int, rs_games)
        _season_records_cache[s_int] = season_records
    sov = {t: _strength_of_victory(s_int, t, season_records, rs_games) for t in tied_teams}
    survivors = _apply(sov)
    if survivors is not None:
        if len(survivors) == 1:
            return survivors[0]
        tied_teams = survivors

    # 6) Strength of schedule
    sos = {t: _strength_of_schedule(s_int, t, season_records, rs_games) for t in tied_teams}
    survivors = _apply(sos)
    if survivors is not None:
        if len(survivors) == 1:
            return survivors[0]
        tied_teams = survivors

    # 7-10) Points-based cascade (combined ranking, net points)
    return _apply_points_based_cascade(s_int, tied_teams, rs_games)


_season_records_cache = {}


# ── Division winners (per season + (conference, division)) ───────────────────
# Tag the team with the best RS record in each (conference, division) at end
# of regular season. Real NFL tiebreakers are 9 steps deep - we apply the first
# three (head-to-head → division record → conference record) which resolve the
# vast majority of historical ties; alphabetical name is the final fallback.
_division_winners = set()  # set of (season, team) tuples
for season, sub in df[df['season_flag'] == 1].groupby('season'):
    s_int = int(season)
    sub = sub.copy()
    sub['_conf'] = sub.apply(lambda r: conf_for_season(r['name'], s_int), axis=1)
    sub['_div']  = sub.apply(lambda r: div_for_season(r['name'], s_int), axis=1)
    sub = sub[(sub['_conf'] != 'Other') & (sub['_div'] != 'Other')]
    sub['_pct']  = sub['record'].apply(_record_pct)
    for (_cf, _dv), grp in sub.groupby(['_conf', '_div']):
        top = grp['_pct'].max()
        tied = grp[grp['_pct'] == top]['name'].tolist()
        if not tied:
            continue
        winner = tied[0] if len(tied) == 1 else _resolve_division_tie(s_int, tied, _rs_games)
        _division_winners.add((s_int, winner))
print(f"  {len(_division_winners)} division winners flagged.")


# ── Super Bowl odds (season + playoff Monte Carlo, playoff_sim.py) ──────────
# Replaced the per-week logistic model (and its end-of-regular-season
# playoff-field lock-in) 2026-09-26, ported from LOBO/DUNCAN/GRIFFEY. Every
# weekly snapshot simulates the rest of the regular season, qualifies and
# seeds each conference under that season's format, and plays the bracket;
# played games are fixed. Finished seasons come from a per-season cache
# (title_odds_cache/, Actions cache).
print("Computing Super Bowl odds (season + playoff Monte Carlo)...")
import playoff_sim

_sim_games = pd.read_csv('all_NFL_games.csv', low_memory=False)
_sim_games = _sim_games.drop(columns=['home', 'week_id']).rename(columns={
    'home_team_name': 'home', 'visitor_team_name': 'away', 'cume_week_id': 'week_id'})
_sim_games = _sim_games[['season', 'week', 'week_id', 'home', 'away', 'home_pts', 'visitor_pts', 'is_neutral']]
_cur_season = int(_sim_games['season'].max())
_schedule = None
if os.path.exists('nfl_schedule.csv'):
    _schedule = pd.read_csv('nfl_schedule.csv')
    _played_now = _sim_games[_sim_games['season'] == _cur_season]
    _played_keys = set(zip(_played_now['week'], _played_now['home'], _played_now['away']))
    # drop fixtures already in the results (nflverse can lag on posting scores)
    _schedule = _schedule[[k not in _played_keys for k in zip(_schedule['week'], _schedule['home'], _schedule['away'])]]
_sim_ratings = df[['ranking_id', 'season', 'name', 'rating']].rename(columns={'ranking_id': 'week_id'})
_playoff_odds, _brackets = playoff_sim.compute_cached(_sim_games, _sim_ratings, _conf_div_for, _cur_season, _schedule)
_sb_odds_cache = {}  # (ranking_id, team) -> sb_odds (float, 0-1); only non-zero
for wid, team, p in _playoff_odds[['week_id', 'team', 'champ']].itertuples(index=False):
    if p > 0:
        _sb_odds_cache[(int(wid), team)] = float(p)
print(f"  Total SB-odds predictions cached: {len(_sb_odds_cache):,} (snapshot, team) pairs")


# Precompute per-snapshot SB-odds rank (1 = highest probability). Teams
# with 0% (eliminated) are unranked - display would just be "-". Built as
# a dict {ranking_id -> {team: rank}} so the per-team accessor is O(1).
_sb_odds_rank_cache = {}
_sb_pairs_by_rid = {}
for (rid, team), odds in _sb_odds_cache.items():
    if odds is None or odds <= 0:
        continue
    _sb_pairs_by_rid.setdefault(rid, []).append((team, odds))
for rid, pairs in _sb_pairs_by_rid.items():
    pairs.sort(key=lambda x: -x[1])
    rank_map = {}
    prev_odds = None
    prev_rank = 0
    for i, (team, odds) in enumerate(pairs, start=1):
        # Standard competition ranking: tied teams share the lower rank.
        if odds != prev_odds:
            prev_rank = i
            prev_odds = odds
        rank_map[team] = prev_rank
    _sb_odds_rank_cache[rid] = rank_map


# Playoff odds (share of sims where the team makes the playoffs), same
# snapshots; ranked the same way (0% = unranked).
_po_odds_cache = {(int(w), tm): float(p) for w, tm, p in
                  _playoff_odds[['week_id', 'team', 'playoffs']].itertuples(index=False) if p > 0}
_po_odds_rank_cache = {}
_po_pairs_by_rid = {}
for (rid, team), odds in _po_odds_cache.items():
    _po_pairs_by_rid.setdefault(rid, []).append((team, odds))
for rid, pairs in _po_pairs_by_rid.items():
    pairs.sort(key=lambda x: -x[1])
    rank_map, prev_odds, prev_rank = {}, None, 0
    for i, (team, odds) in enumerate(pairs, start=1):
        if odds != prev_odds:
            prev_rank, prev_odds = i, odds
        rank_map[team] = prev_rank
    _po_odds_rank_cache[rid] = rank_map


def _po_odds_val(ranking_id, team):
    return _po_odds_cache.get((int(ranking_id), team))


# Projected record (Standings' Proj Record bar): the 10th/50th/90th
# percentile of simulated final wins, plus games and real ties, for every
# snapshot while the regular season is still going (none afterwards).
_proj_cache = {}
if 'proj_mid' in _playoff_odds.columns:
    for wid, team, a, b, c, gms, ties in _playoff_odds[['week_id', 'team', 'proj_lo', 'proj_mid', 'proj_hi',
                                                       'proj_games', 'proj_ties']].itertuples(index=False):
        if not pd.isna(b):
            _proj_cache[(int(wid), team)] = {'proj': [int(a), int(b), int(c)], 'proj_games': int(gms),
                                             'proj_ties': int(ties)}


def _proj(ranking_id, team):
    return _proj_cache.get((int(ranking_id), team), {})


def _po_odds_rk(ranking_id, team):
    rm = _po_odds_rank_cache.get(int(ranking_id))
    return rm.get(team) if rm else None


def _sb_odds_val(ranking_id, team):
    """Return SB odds as float 0-1, or None if no prediction at this snapshot."""
    return _sb_odds_cache.get((int(ranking_id), team))


def _sb_odds_rk(ranking_id, team):
    """Return SB-odds rank (1 = best). None for eliminated (0%) teams."""
    rm = _sb_odds_rank_cache.get(int(ranking_id))
    return rm.get(team) if rm else None


# ── 1. Current standings ─────────────────────────────────────────────────────
print("Writing current_standings.json...")
latest_id = int(df['ranking_id'].max())
latest = df[df['ranking_id'] == latest_id].sort_values('rank').copy()
latest_date = str(latest['date'].iloc[0]) if not latest.empty else ''

standings_data = {
    'updated': latest_date,
    'teams': [
        {
            'rank':            int(r['rank']),
            'team':            r['name'],
            'display_name':    display_name(r['name'], r['season']),
            'conference':      conf_for_season(r['name'], r['season']),
            'division':        div_for_season(r['name'], r['season']),
            'division_winner': 1 if (int(r['season']), r['name']) in _division_winners else 0,
            'rating':          round(float(r['rating']), 3),
            'rating_o':        round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
            'rating_d':        round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
            'rank_o':          int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
            'rank_d':          int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
            'playoff_odds':    _po_odds_val(r['ranking_id'], r['name']),
            'playoff_odds_rank': _po_odds_rk(r['ranking_id'], r['name']),
            'sb_odds':         _sb_odds_val(r['ranking_id'], r['name']),
            'sb_odds_rank':    _sb_odds_rk(r['ranking_id'], r['name']),
            **_proj(r['ranking_id'], r['name']),
            'record':          clean(r['record']),
            'last_match':      era_aware_last_match(clean(r['lastgame']) if _played(r['lastgame']) else last_game_as_of(r['name'], r['season_week'], r['season']), r['season']),
            'sb_status':       int(r['sb_status']) if not pd.isna(r['sb_status']) else 0,
        }
        for _, r in latest.iterrows()
    ],
}
with open('docs/data/current_standings.json', 'w') as f:
    json.dump(standings_data, f, separators=(',', ':'))

# ── 2. GOAT tables (RS + PS) ─────────────────────────────────────────────────
# Two lists, mirroring GRIFFEY/SAKIC convention:
#   - goat_rs.json: top 50 by end-of-regular-season rating (any team).
#   - goat_ps.json: top 50 by end-of-postseason rating, restricted to teams
#     that reached the Super Bowl (sb_status >= 1) so the list shows actual
#     championship contenders, not playoff flameouts.
GOAT_TOP_N = 50
print("Writing goat_rs.json + goat_ps.json...")


# Short / disrupted seasons - flagged on GOAT/Champions/Standings/TeamSummary
# rows so the UI can tag them inline + footnote. 2020 NOT tagged: NFL played
# full 16-game schedule despite COVID disruption.
SHORT_SEASONS = {
    1982: {
        'tag': 'strike 9g',
        'category': 'labor',
        'note': 'The 1982 season was shortened to 9 games per team by a 57-day strike. Playoff format was expanded to 16 teams ("Super Bowl Tournament").',
    },
    1987: {
        'tag': 'strike 15g',
        'category': 'labor',
        'note': 'Three weeks of the 1987 season were played by replacement players ("scab games") during a 24-day strike; one additional week was cancelled outright, ending the season at 15 games per team.',
    },
}


def _build_goat(rows, sort_col='rating'):
    # Length rounds down to the nearest 10, capped at GOAT_TOP_N. The RS pool
    # (all teams) is huge so it always hits the cap (50); the champions-only PS
    # pool rounds down (e.g. 45 champion seasons -> top 40).
    _n = min(GOAT_TOP_N, (len(rows) // 10) * 10)
    rows = rows.sort_values(sort_col, ascending=False).head(_n).reset_index(drop=True)
    out = []
    for i, (_, r) in enumerate(rows.iterrows()):
        s = int(r['season'])
        reg = _reg_record_lookup.get((r['name'], s), '')
        # For RS snapshots, r['record'] equals the regular-season record
        # (no playoff games played yet), which would give playoff_record="0-0".
        # Use the team's FINAL record so the surfaced playoff_record reflects
        # their actual playoff outcome - matches GRIFFEY/SAKIC/COBI convention.
        final_record = _final_record_lookup.get((r['name'], s), r['record'])
        out.append({
            'rank':            i + 1,
            'team':            r['name'],
            'display_name':    display_name(r['name'], s),
            'conference':      conf_for_season(r['name'], s),
            'division':        div_for_season(r['name'], s),
            'division_winner': 1 if (s, r['name']) in _division_winners else 0,
            'season':          s,
            'short_season':          s in SHORT_SEASONS,
            'short_season_tag':      SHORT_SEASONS.get(s, {}).get('tag', '')      if s in SHORT_SEASONS else '',
            'short_season_category': SHORT_SEASONS.get(s, {}).get('category', '') if s in SHORT_SEASONS else '',
            'short_season_note':     SHORT_SEASONS.get(s, {}).get('note', '')     if s in SHORT_SEASONS else '',
            'rating':          round(float(r['rating']), 3),
            'rating_o':        round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
            'rating_d':        round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
            'record':          clean(r['record']),
            'regular_record':  reg,
            'playoff_record':  playoff_record(final_record, reg),
            'sb_status':       int(r['sb_status']) if not pd.isna(r['sb_status']) else 0,
        })
    return out


# Six GOAT files: {REACT, Offense, Defense} × {RS-end, PS-end}. The PS-end
# variants are restricted to Super Bowl participants (sb_status >= 1) so
# the list shows actual championship contenders, not playoff flameouts.
rs_rows = df[df['season_flag'] == 1].copy()
ps_rows = df[(df['season_flag'] == 2) & (df['sb_status'] == 2)].copy()  # champions only

goat_files = [
    ('goat_rs.json',   rs_rows, 'rating'),    # REACT, RS-end (canonical)
    ('goat_ps.json',   ps_rows, 'rating'),    # REACT, PS-end (canonical)
    ('goat_rs_o.json', rs_rows, 'rating_o'),  # Offense, RS-end
    ('goat_rs_d.json', rs_rows, 'rating_d'),  # Defense, RS-end
    ('goat_ps_o.json', ps_rows, 'rating_o'),  # Offense, PS-end
    ('goat_ps_d.json', ps_rows, 'rating_d'),  # Defense, PS-end
]
for fname, src, sort_col in goat_files:
    payload = _build_goat(src, sort_col=sort_col)
    with open(f'docs/data/{fname}', 'w') as f:
        json.dump(payload, f, separators=(',', ':'))

# ── 3. Per-team JSON files ───────────────────────────────────────────────────
print("Writing per-team JSON files...")
team_data = df[(df['is_game_day'] == 1) | (df['is_end_of_season'] == 1)].copy()
team_data = team_data.sort_values(['name', 'season', 'season_week'])

all_teams = sorted(df['name'].unique())
teams_index = []

for team in all_teams:
    tdf = team_data[team_data['name'] == team]
    if len(tdf) == 0:
        continue

    team_slug = slug(team)
    teams_index.append({
        'name': team,
        'display_name': current_display_name(team),
        'historical_names': historical_display_names(team),
        'conference': conf(team),
        'division': div(team),
        'slug': team_slug,
    })

    seasons = {}
    for season, sdf in tdf.groupby('season'):
        rs_end = _rs_end_sw.get(season)
        final_reg = _reg_record_lookup.get((team, int(season)))
        entries = []
        for _, r in sdf.sort_values('season_week').iterrows():
            in_postseason = (rs_end is not None) and (r['season_week'] > rs_end) and (final_reg is not None)
            if in_postseason:
                reg = final_reg
                po  = playoff_record(r['record'], final_reg)
            else:
                reg = clean(r['record'])
                po  = ''
            entries.append({
                'date':              clean(r['date']),
                'season_week':       float(r['season_week']),
                'week':              int(r['week']),
                'week_label':        week_label(r['week']),
                'display_name':      display_name(team, season),
                'rating':            round(float(r['rating']), 3),
                'rank':              int(r['rank']),
                'rating_o':          round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
                'rating_d':          round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
                'rank_o':            int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
                'rank_d':            int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
                'playoff_odds':      _po_odds_val(r['ranking_id'], team),
                'playoff_odds_rank': _po_odds_rk(r['ranking_id'], team),
                **_proj(r['ranking_id'], team),
                'sb_odds':           _sb_odds_val(r['ranking_id'], team),
                'sb_odds_rank':      _sb_odds_rk(r['ranking_id'], team),
                'record':            clean(r['record']),
                'regular_record':    reg,
                'playoff_record':    po,
                'last_match':        era_aware_last_match(clean(r['lastgame']) if _played(r['lastgame']) else last_game_as_of(team, r['season_week'], season), season),
                'game_date':         team_game_date(team, r['season_week'], None) if _played(r['lastgame']) else None,
                'is_end_of_season':  int(r['is_end_of_season']),
                'season_flag':       int(r['season_flag']),
                'is_playoff':        int(is_playoff(season, r['season_week'])),
                'sb_status':         int(r['sb_status']) if not pd.isna(r['sb_status']) else 0,
                'conference':        conf_for_season(team, season),
                'division':          div_for_season(team, season),
                'division_winner':   1 if (int(season), team) in _division_winners else 0,
            })
        seasons[int(season)] = entries

    with open(f'docs/data/teams/{team_slug}.json', 'w') as f:
        json.dump({
            'team': team,
            'conference': conf(team),
            'division': div(team),
            'seasons': seasons,
        }, f, separators=(',', ':'))

teams_index.sort(key=lambda x: x['name'])
with open('docs/data/teams_index.json', 'w') as f:
    json.dump(teams_index, f, separators=(',', ':'))

# ── 4. Season standings files ─────────────────────────────────────────────────
print("Writing season standings files...")
all_seasons = sorted(df['season'].unique())

for season in all_seasons:
    sdf = df[df['season'] == season]
    snapshots = []
    for ranking_id, rdf in sdf.groupby('ranking_id'):
        rdf = rdf.sort_values('rank')
        snap_sw   = rdf['season_week'].iloc[0]
        snap_date = clean(rdf['date'].iloc[0])
        wk        = int(rdf['week'].iloc[0])
        flag      = int(rdf['season_flag'].iloc[0])
        label     = snapshot_label(wk, flag)

        rs_end = _rs_end_sw.get(season)
        in_postseason = (rs_end is not None) and (snap_sw > rs_end)

        teams_snap = []
        for _, r in rdf.iterrows():
            if in_postseason:
                reg = _reg_record_lookup.get((r['name'], int(season)), r['record'])
                po  = playoff_record(r['record'], reg)
            else:
                reg = clean(r['record'])
                po  = ''
            played_today = _played(r['lastgame'])
            teams_snap.append({
                'rank':            int(r['rank']),
                'team':            r['name'],
                'display_name':    display_name(r['name'], season),
                'conference':      conf_for_season(r['name'], season),
                'division':        div_for_season(r['name'], season),
                'division_winner': 1 if (int(season), r['name']) in _division_winners else 0,
                'rating':          round(float(r['rating']), 3),
                'rating_o':        round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
                'rating_d':        round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
                'rank_o':          int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
                'rank_d':          int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
                'playoff_odds':    _po_odds_val(r['ranking_id'], r['name']),
                'playoff_odds_rank': _po_odds_rk(r['ranking_id'], r['name']),
                'sb_odds':         _sb_odds_val(r['ranking_id'], r['name']),
                'sb_odds_rank':    _sb_odds_rk(r['ranking_id'], r['name']),
                **_proj(r['ranking_id'], r['name']),
                'record':          clean(r['record']),
                'regular_record':  reg,
                'playoff_record':  po,
                'last_match':      era_aware_last_match(clean(r['lastgame']) if played_today else last_game_as_of(r['name'], snap_sw, season), season),
                'last_match_date': team_game_date(r['name'], snap_sw, snap_date) if played_today else last_game_date_as_of(r['name'], snap_sw, season),
                'sb_status':       int(r['sb_status']) if not pd.isna(r['sb_status']) else 0,
            })
        snapshots.append({
            'date':        snap_date,
            'season_week': float(snap_sw),
            'week':        wk,
            'label':       label,
            'teams':       teams_snap,
        })

    snapshots.sort(key=lambda x: x['season_week'])
    with open(f'docs/data/seasons/{int(season)}.json', 'w') as f:
        json.dump({'season': int(season), 'snapshots': snapshots}, f, separators=(',', ':'))

seasons_meta = {
    'seasons':    [int(s) for s in reversed(all_seasons)],
    'first_date': str(games['date'].min().date()),
    'last_date':  str(games['date'].max().date()),
    'generated_at': datetime.now(timezone.utc).isoformat(),
    'disrupted_seasons': {
        str(year): {'tag': info['tag'], 'category': info['category'], 'note': info['note']}
        for year, info in SHORT_SEASONS.items()
    },
}
with open('docs/data/seasons_index.json', 'w') as f:
    json.dump(seasons_meta, f, separators=(',', ':'))

# ── 5. Champions table (Super Bowl winners and runners-up) ───────────────────
print("Writing champions.json...")

# End-of-regular-season Super Bowl odds per (team, season): the model's title
# probability for that team at the End-of-regular-season snapshot (season_flag == 1,
# robust to the RS length changing over the eras - 14/16/17 games), i.e. how likely
# the eventual champion looked going into the playoffs. Powers the "Biggest favorites"
# / "Longest shots" lists. sb_odds_rank is the team's rank in those league-wide
# (sum-to-100%) odds at that snapshot.
_rs_sb_odds_lookup = {}
_rs_sb_odds_rank_lookup = {}
for _, row in df[df['season_flag'] == 1].iterrows():
    key = (row['name'], int(row['season']))
    _rs_sb_odds_lookup[key]      = _sb_odds_val(row['ranking_id'], row['name'])
    _rs_sb_odds_rank_lookup[key] = _sb_odds_rk(row['ranking_id'], row['name'])

champions = []

# Pre-SB snapshot lookup: week 103 is universally the snapshot taken AFTER the
# conference championship and BEFORE the Super Bowl, across all rated seasons
# (1971+). Used to evaluate matchup quality / closeness / upsets without the
# circularity of letting the SB result itself colour the "going-in" rating.
pre_sb_cols = ['name', 'season', 'rating', 'rank', 'record']
# Carry O/D through pre-SB lookup when available (defensive in case of older
# rebuilds without the columns - the engine commit 534caff is when they began).
for c in ('rating_o', 'rating_d', 'rank_o', 'rank_d'):
    if c in df.columns:
        pre_sb_cols.append(c)
pre_sb_df = df[df['week'] == 103][pre_sb_cols].copy()
pre_sb_lookup = {(r['name'], int(r['season'])): r for _, r in pre_sb_df.iterrows()}

def pre_sb_fields(name, season, reg_record):
    """Return the pre-SB rating/rank/playoff_record block, or empty if missing."""
    p = pre_sb_lookup.get((name, int(season)))
    if p is None:
        return {}
    out = {
        'rating_pre':         round(float(p['rating']),  3),
        'rank_pre':           int(p['rank']),
        'playoff_record_pre': playoff_record(clean(p['record']), reg_record),
    }
    if 'rating_o' in p and not pd.isna(p['rating_o']):
        out['rating_o_pre'] = round(float(p['rating_o']), 3)
        out['rank_o_pre']   = int(p['rank_o']) if not pd.isna(p['rank_o']) else None
    if 'rating_d' in p and not pd.isna(p['rating_d']):
        out['rating_d_pre'] = round(float(p['rating_d']), 3)
        out['rank_d_pre']   = int(p['rank_d']) if not pd.isna(p['rank_d']) else None
    return out

for season in sorted(df['season'].unique(), reverse=True):
    sdf = df[(df['season'] == season) & (df['season_flag'] == 2)]
    if sdf.empty:
        continue
    champ_row = sdf[sdf['sb_champ'] == 1]
    ru_row = sdf[sdf['sb_runnerup'] == 1]
    if champ_row.empty or ru_row.empty:
        continue

    cr = champ_row.iloc[0]
    rr = ru_row.iloc[0]

    # Final score: the Super Bowl game itself (week=104)
    sb_game = games[(games['season'] == season) & (games['week'] == 104)]
    final_score = ''
    if not sb_game.empty:
        g = sb_game.iloc[0]
        # winner column always has the SB winner; format as "winner_pts-loser_pts"
        final_score = f"{int(g['ptsw'])}-{int(g['ptsl'])}"

    champ_reg = _reg_record_lookup.get((cr['name'], int(season)), '')
    ru_reg    = _reg_record_lookup.get((rr['name'], int(season)), '')

    champions.append({
        'season':       int(season),
        'final_score':  final_score,
        # NFL is single-elimination - no series, only the Super Bowl is one game.
        'champion': {
            'team':           cr['name'],
            'display_name':   display_name(cr['name'], season),
            'conference':     conf_for_season(cr['name'], season),
            'division':        div_for_season(cr['name'], season),
            'division_winner': 1 if (int(season), cr['name']) in _division_winners else 0,
            'rating':         round(float(cr['rating']), 3),
            'rating_rs':      _rs_rating_lookup.get((cr['name'], int(season))),
            'rs_sb_odds':      _rs_sb_odds_lookup.get((cr['name'], int(season))),
            'rs_sb_odds_rank': _rs_sb_odds_rank_lookup.get((cr['name'], int(season))),
            'rank':           int(cr['rank']),
            'rating_o':       round(float(cr['rating_o']), 3) if 'rating_o' in cr and not pd.isna(cr['rating_o']) else None,
            'rating_d':       round(float(cr['rating_d']), 3) if 'rating_d' in cr and not pd.isna(cr['rating_d']) else None,
            'rank_o':         int(cr['rank_o']) if 'rank_o' in cr and not pd.isna(cr['rank_o']) else None,
            'rank_d':         int(cr['rank_d']) if 'rank_d' in cr and not pd.isna(cr['rank_d']) else None,
            'record':         clean(cr['record']),
            'regular_record': champ_reg,
            'playoff_record': playoff_record(cr['record'], champ_reg),
            **pre_sb_fields(cr['name'], season, champ_reg),
        },
        'runner_up': {
            'team':           rr['name'],
            'display_name':   display_name(rr['name'], season),
            'conference':     conf_for_season(rr['name'], season),
            'division':        div_for_season(rr['name'], season),
            'division_winner': 1 if (int(season), rr['name']) in _division_winners else 0,
            'rating':         round(float(rr['rating']), 3),
            'rank':           int(rr['rank']),
            'rating_o':       round(float(rr['rating_o']), 3) if 'rating_o' in rr and not pd.isna(rr['rating_o']) else None,
            'rating_d':       round(float(rr['rating_d']), 3) if 'rating_d' in rr and not pd.isna(rr['rating_d']) else None,
            'rank_o':         int(rr['rank_o']) if 'rank_o' in rr and not pd.isna(rr['rank_o']) else None,
            'rank_d':         int(rr['rank_d']) if 'rank_d' in rr and not pd.isna(rr['rank_d']) else None,
            'record':         clean(rr['record']),
            'regular_record': ru_reg,
            'playoff_record': playoff_record(rr['record'], ru_reg),
            **pre_sb_fields(rr['name'], season, ru_reg),
        },
    })

# Pre-rated-data Super Bowl titles (SB I through V).
# Our rating data starts at season 1971 due to the 20-week warm-up, so SBs from
# the 1966-1970 seasons aren't otherwise captured. Counts only SB-era titles -
# pre-Super Bowl NFL championships (1920-1965) and AFL championships are NOT included.
PRE_RATED_CHAMPIONSHIPS = {
    'Green Bay Packers':  2,  # SB I (1966), SB II (1967)
    'New York Jets':      1,  # SB III (1968)
    'Kansas City Chiefs': 1,  # SB IV (1969)
    'Baltimore Colts':    1,  # SB V (1970)
}

PRE_RATED_RUNNER_UPS = {
    'Kansas City Chiefs': 1,  # SB I (1966)
    'Oakland Raiders':    1,  # SB II (1967)
    'Baltimore Colts':    1,  # SB III (1968)
    'Minnesota Vikings':  1,  # SB IV (1969)
    'Dallas Cowboys':     1,  # SB V (1970)
}

# Running counts, seeded with pre-rated totals
_champ_count = dict(PRE_RATED_CHAMPIONSHIPS)
_ru_count    = dict(PRE_RATED_RUNNER_UPS)
for entry in reversed(champions):
    ct = entry['champion']['team']
    rt = entry['runner_up']['team']
    _champ_count[ct] = _champ_count.get(ct, 0) + 1
    _ru_count[rt]    = _ru_count.get(rt, 0) + 1
    entry['champion']['title_count']      = _champ_count[ct]
    entry['runner_up']['runner_up_count'] = _ru_count[rt]

# Pre-rated Super Bowls (I-V, seasons 1966-1970): listed for completeness on
# the Super Bowls tab. No ratings/ranks (data anchor is 1971); team cells aren't
# linked. Counts here are the running totals AT THAT POINT IN TIME, independent
# of the seeded counts above (which feed downstream rated rows).
PRE_RATED_SB_ROWS = [
    # SB V - Jan 1971 - season 1970 - first post-merger Super Bowl, no AFL
    {'sb_num': 'V', 'season': 1970, 'final_score': '16-13',
     'champion':  {'team': 'Baltimore Colts',    'title_count': 1, 'regular_record': '11-2-1', 'playoff_record': '3-0'},
     'runner_up': {'team': 'Dallas Cowboys',     'runner_up_count': 1, 'regular_record': '10-4', 'playoff_record': '2-1'}},
    # SB IV - Jan 1970 - season 1969 - last AFL season
    {'sb_num': 'IV', 'season': 1969, 'final_score': '23-7',
     'champion':  {'team': 'Kansas City Chiefs', 'title_count': 1, 'regular_record': '11-3', 'playoff_record': '3-0', 'afl': True},
     'runner_up': {'team': 'Minnesota Vikings',  'runner_up_count': 1, 'regular_record': '12-2', 'playoff_record': '2-1'}},
    # SB III - Jan 1969 - season 1968
    {'sb_num': 'III', 'season': 1968, 'final_score': '16-7',
     'champion':  {'team': 'New York Jets',      'title_count': 1, 'regular_record': '11-3', 'playoff_record': '2-0', 'afl': True},
     'runner_up': {'team': 'Baltimore Colts',    'runner_up_count': 1, 'regular_record': '13-1', 'playoff_record': '2-1'}},
    # SB II - Jan 1968 - season 1967
    {'sb_num': 'II', 'season': 1967, 'final_score': '33-14',
     'champion':  {'team': 'Green Bay Packers',  'title_count': 2, 'regular_record': '9-4-1', 'playoff_record': '3-0'},
     'runner_up': {'team': 'Oakland Raiders',    'runner_up_count': 1, 'regular_record': '13-1', 'playoff_record': '1-1', 'afl': True}},
    # SB I - Jan 1967 - season 1966
    {'sb_num': 'I', 'season': 1966, 'final_score': '35-10',
     'champion':  {'team': 'Green Bay Packers',  'title_count': 1, 'regular_record': '12-2',   'playoff_record': '2-0'},
     'runner_up': {'team': 'Kansas City Chiefs', 'runner_up_count': 1, 'regular_record': '11-2-1', 'playoff_record': '1-1', 'afl': True}},
]

for row in PRE_RATED_SB_ROWS:
    champ_entry = {
        'team':           row['champion']['team'],
        'display_name':   row['champion']['team'],
        'title_count':    row['champion']['title_count'],
        'regular_record': row['champion']['regular_record'],
        'playoff_record': row['champion']['playoff_record'],
    }
    if row['champion'].get('afl'):
        champ_entry['afl'] = True
    ru_entry = {
        'team':            row['runner_up']['team'],
        'display_name':    row['runner_up']['team'],
        'runner_up_count': row['runner_up']['runner_up_count'],
        'regular_record':  row['runner_up']['regular_record'],
        'playoff_record':  row['runner_up']['playoff_record'],
    }
    if row['runner_up'].get('afl'):
        ru_entry['afl'] = True
    champions.append({
        'season':      row['season'],
        'final_score': row['final_score'],
        'pre_rated':   True,
        'champion':    champ_entry,
        'runner_up':   ru_entry,
    })

with open('docs/data/champions.json', 'w') as f:
    json.dump({'NFL': champions}, f, separators=(',', ':'))

print(f"Done. {len(teams_index)} teams, {len(standings_data['teams'])} in current standings.")
print(f"Wrote {len(all_seasons)} season files. Standings date: {latest_date}")

# Hygiene: flag any rated team missing from TEAM_CONFERENCE. Without this,
# expansion teams (or future renames) silently fall through to ('Other',
# 'Other') and disappear from the conference filter pillbox.
_unknown = sorted({t for t in df['name'].unique() if t not in TEAM_CONFERENCE})
if _unknown:
    print()
    print('⚠️  WARNING: teams in rated data missing from TEAM_CONFERENCE:')
    for t in _unknown:
        print(f'    - {t!r}')
    print('    These teams will display as "Other" until added.')
    print()


# ── 6. Playoff odds tab (docs/data/playoff_odds/) ────────────────────────────
# Same schema as LOBO/DUNCAN/COBI/GRIFFEY: per season, a snapshot for every
# week from the end of the regular season on, with seeds, games so far, and
# the chance to get past each round (last = Super Bowl odds).
print("Writing playoff_odds/...")
os.makedirs('docs/data/playoff_odds', exist_ok=True)
_rt = df.set_index(['ranking_id', 'name'])
_date_by_rid = df.drop_duplicates('ranking_id').set_index('ranking_id')['date'].to_dict()
_po_idx = _playoff_odds.set_index(['week_id', 'team'])


def _int_or_none(v):
    return None if pd.isna(v) else int(v)


_po_seasons = []
for season in sorted(_brackets, reverse=True):
    names, short = playoff_sim.round_names(season)
    n_rounds = len(names)
    enter = playoff_sim.entry_rounds(season)
    sg = _sim_games[(_sim_games['season'] == season) & (_sim_games['week'] >= 100)]
    snaps = []
    for wid, (seeds, matchups, n_sims) in sorted(_brackets[season].items()):
        series = {}
        first_week = 102 if playoff_sim.fmt(season) == 'four' else 101
        for rnd, bo, ta, tb, wins, decided in matchups:
            game = sg[(sg['week'] == first_week + rnd - 1) & sg['home'].isin([ta, tb]) & sg['away'].isin([ta, tb])]
            for me, opp in ((ta, tb), (tb, ta)):
                w = wins.count(me); l = len(wins) - w
                entry = {'round': short[rnd - 1], 'opp': display_name(opp, season), 'w': w, 'l': l,
                         'best_of': 1, 'done': decided is not None, 'won': decided == me}
                if decided is not None and len(game):
                    x = game.iloc[0]
                    mine, theirs = (x.home_pts, x.visitor_pts) if x.home == me else (x.visitor_pts, x.home_pts)
                    entry['score'] = f"{int(mine)}-{int(theirs)}"
                series.setdefault(me, []).append(entry)
        teams_ = []
        for team, seed in seeds.items():
            if seed not in enter or (wid, team) not in _po_idx.index or (wid, team) not in _rt.index:
                continue
            pr = _po_idx.loc[(wid, team)]
            adv = [float(pr[f'r{k}']) for k in range(2, n_rounds + 1)] + [float(pr['champ'])]
            r = _rt.loc[(wid, team)]
            ser = series.get(team, [])
            teams_.append({
                'team': display_name(team, season), 'seed': seed, 'enter': int(enter[seed]),
                'rating': round(float(r['rating']), 2), 'rank': _int_or_none(r['rank']),
                'rating_o': round(float(r['rating_o']), 2) if not pd.isna(r['rating_o']) else None,
                'rank_o': _int_or_none(r['rank_o']),
                'rating_d': round(float(r['rating_d']), 2) if not pd.isna(r['rating_d']) else None,
                'rank_d': _int_or_none(r['rank_d']),
                'adv': [round(x, 4) for x in adv],
                'eliminated': any(x['done'] and not x['won'] for x in ser)
                              and not any(not x['done'] for x in ser),
                'series': ser,
            })
        day = sg[sg['week_id'] == wid]
        played = [x for x in matchups if x[4]]
        if any(t['adv'][-1] >= 1.0 for t in teams_):
            stage = 'Champion'
        elif not played:
            stage = 'Before playoffs'
        else:
            live = [x for x in matchups if x[5] is None]
            stage = names[min(x[0] for x in live) - 1] if live else names[max(x[0] for x in played) - 1]
        snaps.append({
            'date': str(_date_by_rid.get(wid, '')), 'stage': stage, 'n_sims': int(n_sims),
            'results': [{'home': display_name(x.home, season), 'away': display_name(x.away, season),
                         'hp': int(x.home_pts), 'vp': int(x.visitor_pts)}
                        for x in day.itertuples(index=False)] if played else [],
            'teams': teams_,
        })
    _po_seasons.append({'season': int(season), 'rounds': names, 'rounds_short': short, 'snapshots': snaps})
    with open(f'docs/data/playoff_odds/{season}.json', 'w') as f:
        json.dump(_po_seasons[-1], f, separators=(',', ':'))
with open('docs/data/playoff_odds/index.json', 'w') as f:
    json.dump({'n_sims': playoff_sim.N_SIMS, 'current_season': _cur_season,
               'seasons': [x['season'] for x in _po_seasons]}, f, separators=(',', ':'))
print(f"  {len(_po_seasons)} seasons of playoff odds written")


# ── 7. Weekly Matchups tab (docs/data/weekly_matchups/) ─────────────────────
# Every game of a week previewed from the ratings going into it (win
# probability, line, O/U) plus its stakes: each team's playoff
# and Super Bowl odds with a win vs a loss, from 10k sims split by that
# game's result. 1971 on; finished seasons are cached (weekly_matchups.py).
import weekly_matchups
WM_SEASONS = list(range(1971, int(_cur_season) + 1))   # 1971: first season with ratings (from Week 4)
print("Writing weekly_matchups/...")
os.makedirs('docs/data/weekly_matchups', exist_ok=True)
_wm_ratings = pd.read_csv('dillon_react_ratings.csv').rename(columns={'ranking_id': 'week_id'})[
    ['season', 'week_id', 'name', 'rating', 'rank', 'rating_o', 'rating_d']]
_wm_all = weekly_matchups.build_cached(WM_SEASONS, _sim_games, _wm_ratings, _conf_div_for,
                                      _cur_season, _schedule)
weekly_matchups.add_juice(_wm_all, {s for s in WM_SEASONS if s != int(_cur_season)})   # ranked against completed seasons

# Kickoffs: Eastern date + time (PFR and nflverse both list Eastern) -> UTC,
# so the page shows each viewer's local time. zoneinfo applies the DST rules
# in force on that date (incl. 1974-75 winter DST). Keyed by season, week and
# the pair of teams; games with no listed time keep just the date.
from datetime import datetime as _dt, timezone as _tz
from zoneinfo import ZoneInfo as _ZI
from dillon import TEAM_ALIASES as _ALIASES, KICKOFFS_CSV as _KO_CSV
_ET = _ZI('America/New_York')
_PO_WEEKS = {'WildCard': 101, 'Division': 102, 'ConfChamp': 103, 'SuperBowl': 104}


def _kickoff(date, time):
    if pd.isna(date):
        return None, None
    d = None
    for fmt in ('%Y-%m-%d', '%m/%d/%y'):
        try:
            d = _dt.strptime(str(date), fmt)
            break
        except ValueError:
            pass
    if d is None:
        return None, None
    if pd.isna(time):
        return None, d.strftime('%Y-%m-%d')
    t = _dt.strptime(str(time), '%I:%M%p')
    local = d.replace(hour=t.hour, minute=t.minute, tzinfo=_ET)
    return local.astimezone(_tz.utc).strftime('%Y-%m-%dT%H:%MZ'), None


_ko = {}
_lg = pd.read_csv('loaded_NFL_games.csv', dtype=str)
_lg = _lg[~_lg['Date'].isin(['Date', 'Playoffs'])]
for _r in _lg.itertuples(index=False):
    _wk = _PO_WEEKS.get(_r.Week) or (int(_r.Week) if str(_r.Week).isdigit() else None)
    if _wk is None:
        continue
    _pair = frozenset((_ALIASES.get(_r[4], _r[4]), _ALIASES.get(_r[6], _r[6])))
    _ko[(int(_r.Season), _wk, _pair)] = _kickoff(_r.Date, _r.Time)
if os.path.exists(_KO_CSV):
    for _r in pd.read_csv(_KO_CSV).itertuples(index=False):
        _ko[(int(_r.season), int(_r.week), frozenset((_r.home, _r.away)))] = _kickoff(_r.date, _r.time)

_ko_miss = 0
for _s, _weeks in _wm_all.items():
    for _w in _weeks:
        for _g in _w['games']:
            _k, _d = _ko.get((int(_s), int(_w['week']), frozenset((_g['home'], _g['away']))), (None, None))
            _g['kickoff'], _g['date'] = _k, _d
            _ko_miss += _k is None and _d is None
print(f"  kickoffs: {_ko_miss} matchup(s) with no date")

# ── 8. Rivalries tab (docs/data/rivalries/) ─────────────────────────────────
# Built here, before the loop below swaps in era display names, so a pair
# keeps one franchise identity across renames (rivalries.py).
import rivalries
print("Writing rivalries/...")
rivalries.build(_wm_all, display_name)

for _s, _weeks in _wm_all.items():
    for _w in _weeks:
        for _g in _w['games']:
            _g['stakes'] = {'home': _g['stakes'][_g['home']], 'away': _g['stakes'][_g['away']]}
            _g['home'], _g['away'] = display_name(_g['home'], _s), display_name(_g['away'], _s)
    with open(f'docs/data/weekly_matchups/{_s}.json', 'w') as f:
        json.dump({'season': _s, 'weeks': _weeks}, f, separators=(',', ':'))
with open('docs/data/weekly_matchups/index.json', 'w') as f:
    json.dump({'seasons': sorted(WM_SEASONS, reverse=True), 'current_season': int(_cur_season),
               'n_sims': weekly_matchups.N_SIMS}, f, separators=(',', ':'))
print(f"  {len(WM_SEASONS)} season(s) of weekly matchups written")
