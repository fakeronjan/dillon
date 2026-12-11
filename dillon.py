# =========================================================
# DILLON NFL POWER RATINGS
# =========================================================

import json
import os
import requests
import pandas as pd
import numpy as np
from datetime import datetime

# =========================================================
# CONFIGURATION
# =========================================================

MIN_SEASON           = 1970   # first post-AFL/NFL-merger season
WEEKS_REACT          = 20     # rolling window for REACT ratings (long-view)
HOME_FIELD_ADVANTAGE = 2.5    # raw-point home advantage; subtracted from home margin pre-transform
MARGIN_CAP           = 35     # symmetric clip on the HCA-adjusted home margin

# Margin transform: cap clips margins symmetrically at MARGIN_CAP. Ratings
# read as approximate point-spread vs avg team.
MARGIN_TRANSFORM = "cap"

# WLS: weights affect observation influence, not margin magnitude.
WEIGHTING_MODE = "wls"

# Special week numbers used for playoff rounds in our data
WEEK_WILDCARD   = 101
WEEK_DIVISION   = 102
WEEK_CONFCHAMP  = 103
WEEK_SUPERBOWL  = 104

# Same-market rebrand consolidation. Maps historical team names to current
# canonical names so a single franchise's history reads as one team across
# rebrands. RELOCATIONS are deliberately kept separate ("move the team =
# lose the history" policy): Houston Oilers, Baltimore Colts, San Diego
# Chargers, LA Raiders, Oakland Raiders, St. Louis Cardinals, St. Louis
# Rams etc. all remain distinct from their post-move franchises.
TEAM_ALIASES = {
    'Boston Patriots':           'New England Patriots',
    'Washington Redskins':       'Washington Commanders',
    'Washington Football Team':  'Washington Commanders',
    'Phoenix Cardinals':         'Arizona Cardinals',
    'Tennessee Oilers':          'Tennessee Titans',
}

# pro-football-reference started returning Cloudflare bot-challenge 403s to
# scrapers around Aug 2026 (confirmed: plain requests, spoofed User-Agent,
# and cloudscraper all blocked). 2025 and earlier are already fully scraped
# and cached in loaded_NFL_games.csv, so only seasons from here on need a
# replacement source. nflverse's games.csv is free, actively maintained,
# unblocked, and uses the same relocation-aware team codes (OAK/LV, SD/LAC,
# STL/LA) this file already relies on.
NFLVERSE_START_YEAR = 2026
NFLVERSE_GAMES_URL  = 'https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv'

# Current-era (2026+) team codes only - nflverse's relocation-specific codes
# for retired franchises (OAK/SD/STL/etc.) aren't needed since we only pull
# NFLVERSE_START_YEAR onward. Add codes here if a future relocation happens.
NFLVERSE_TEAM_NAMES = {
    'ARI': 'Arizona Cardinals',      'ATL': 'Atlanta Falcons',
    'BAL': 'Baltimore Ravens',       'BUF': 'Buffalo Bills',
    'CAR': 'Carolina Panthers',      'CHI': 'Chicago Bears',
    'CIN': 'Cincinnati Bengals',     'CLE': 'Cleveland Browns',
    'DAL': 'Dallas Cowboys',         'DEN': 'Denver Broncos',
    'DET': 'Detroit Lions',          'GB':  'Green Bay Packers',
    'HOU': 'Houston Texans',         'IND': 'Indianapolis Colts',
    'JAX': 'Jacksonville Jaguars',   'KC':  'Kansas City Chiefs',
    'LA':  'Los Angeles Rams',       'LAC': 'Los Angeles Chargers',
    'LV':  'Las Vegas Raiders',      'MIA': 'Miami Dolphins',
    'MIN': 'Minnesota Vikings',      'NE':  'New England Patriots',
    'NO':  'New Orleans Saints',     'NYG': 'New York Giants',
    'NYJ': 'New York Jets',          'PHI': 'Philadelphia Eagles',
    'PIT': 'Pittsburgh Steelers',    'SEA': 'Seattle Seahawks',
    'SF':  'San Francisco 49ers',    'TB':  'Tampa Bay Buccaneers',
    'TEN': 'Tennessee Titans',       'WAS': 'Washington Commanders',
}

NFLVERSE_WEEK_LABELS = {
    'WC':  'WildCard',
    'DIV': 'Division',
    'CON': 'ConfChamp',
    'SB':  'SuperBowl',
}

# loaded_NFL_games.csv's raw column layout (see prepare_game_data). Only 8 of
# these 15 columns feed the ratings pipeline (season/week/date/winner/loser/
# ptsw/ptsl/home-marker) - the rest (day, time, boxscore, yards, turnovers)
# are scraped from PFR but dropped immediately and unavailable from
# nflverse's games.csv, so they're left blank here (Day and Time are filled:
# they feed the Weekly Matchups kickoff times).
PFR_RAW_COLUMNS = ['Week', 'Day', 'Date', 'Time', 'Winner/tie', 'Unnamed: 5',
                    'Loser/tie', 'Unnamed: 7', 'PtsW', 'PtsL', 'YdsW', 'TOW',
                    'YdsL', 'TOL', 'Season']


def _pfr_time(hhmm):
    """nflverse '20:20' (Eastern) -> PFR-style '8:20PM'; NaN stays NaN."""
    if pd.isna(hhmm):
        return np.nan
    h, m = (int(x) for x in str(hhmm).split(':')[:2])
    return f"{(h - 1) % 12 + 1}:{m:02d}{'AM' if h < 12 else 'PM'}"


# International venues. nflverse occasionally tags a game played at one as
# location 'Home' (2026_05_PHI_JAX at Tottenham), so the stadium name backs up
# the location flag. Rogers Centre (Bills in Toronto, 2008-13) is deliberately
# absent: those were treated as Buffalo home games.
INTERNATIONAL_STADIUMS = ('Wembley', 'Tottenham', 'Twickenham', 'Azteca', 'Allianz',
                          'Deutsche Bank', 'Frankfurt', 'Corinthians', 'Bernab',
                          'Stade de France', 'Croke', 'Olympiastadion', 'Melbourne',
                          'Maracan')


def _is_neutral(location, stadium):
    """nflverse location flag, plus known international venues."""
    if location == 'Neutral':
        return True
    return isinstance(stadium, str) and any(v in stadium for v in INTERNATIONAL_STADIUMS)


def scrape_nflverse_season(year):
    """Build a PFR-shaped raw games DataFrame for one season from nflverse's
    games.csv. Returns None if the season has no played games yet."""
    all_games = pd.read_csv(NFLVERSE_GAMES_URL)
    season_games = all_games[all_games['season'] == year].dropna(
        subset=['home_score', 'away_score']).copy()
    if season_games.empty:
        return None

    rows = []
    for _, g in season_games.iterrows():
        home_name = NFLVERSE_TEAM_NAMES[g['home_team']]
        away_name = NFLVERSE_TEAM_NAMES[g['away_team']]
        home_pts, away_pts = g['home_score'], g['away_score']
        neutral = _is_neutral(g['location'], g['stadium'])

        # Winner/tie is always the higher-scoring team (home team on a tie);
        # the marker column then records whether THAT team was home, away,
        # or at a neutral site - prepare_game_data decodes home/visitor from
        # that pairing, so it doesn't matter which side we call "winner" as
        # long as the two stay consistent.
        if away_pts > home_pts:
            winner, loser = away_name, home_name
            ptsw, ptsl = away_pts, home_pts
            marker = 'N' if neutral else '@'   # winner (away team) on the road
        else:
            winner, loser = home_name, away_name
            ptsw, ptsl = home_pts, away_pts
            marker = 'N' if neutral else np.nan  # winner (home team) at home

        # Week as text, like the PFR-era rows: an int here made the
        # (Season, Week, Winner, Loser) de-dup miss and duplicated 2026 rows.
        week = NFLVERSE_WEEK_LABELS.get(g['game_type'], str(int(g['week'])))

        rows.append({
            'Week': week, 'Day': str(g['weekday'])[:3] if pd.notna(g['weekday']) else np.nan,
            'Date': g['gameday'], 'Time': _pfr_time(g['gametime']),
            'Winner/tie': winner, 'Unnamed: 5': marker, 'Loser/tie': loser,
            'Unnamed: 7': np.nan, 'PtsW': ptsw, 'PtsL': ptsl,
            'YdsW': np.nan, 'TOW': np.nan, 'YdsL': np.nan, 'TOL': np.nan,
            'Season': year,
        })

    return pd.DataFrame(rows, columns=PFR_RAW_COLUMNS)


SCHEDULE_CSV = 'nfl_schedule.csv'
KICKOFFS_CSV = 'nfl_upcoming_kickoffs.csv'


def fetch_nfl_schedule(season):
    """Unplayed regular-season games of `season` (the title-odds sim's
    remaining schedule) from nflverse -> SCHEDULE_CSV, in DILLON's names."""
    all_games = pd.read_csv(NFLVERSE_GAMES_URL)
    left = all_games[(all_games['season'] == season) & (all_games['game_type'] == 'REG')
                     & all_games['home_score'].isna()]
    df = pd.DataFrame({'home': left['home_team'].map(NFLVERSE_TEAM_NAMES),
                       'away': left['away_team'].map(NFLVERSE_TEAM_NAMES),
                       'week': left['week'],
                       'is_neutral': [int(_is_neutral(l, st)) for l, st in zip(left['location'], left['stadium'])]})
    if df[['home', 'away']].isna().any().any():
        raise RuntimeError(f"unmapped nflverse team codes in the {season} schedule")
    df.to_csv(SCHEDULE_CSV, index=False)
    print(f"  {len(df)} scheduled regular-season games left in {season} -> {SCHEDULE_CSV}")

    # Kickoffs of every unplayed game this season, playoffs included (Weekly
    # Matchups previews). Eastern date + PFR-style time, like loaded_NFL_games.
    up = all_games[(all_games['season'] == season) & all_games['home_score'].isna()]
    week = up['game_type'].map({'WC': 101, 'DIV': 102, 'CON': 103, 'SB': 104}).fillna(up['week'])
    pd.DataFrame({'season': season, 'week': week.astype(int),
                  'home': up['home_team'].map(NFLVERSE_TEAM_NAMES),
                  'away': up['away_team'].map(NFLVERSE_TEAM_NAMES),
                  'date': up['gameday'], 'time': up['gametime'].map(_pfr_time)}).to_csv(KICKOFFS_CSV, index=False)
    return df


# Real playoff seeds (playoff_sim.REAL_SEEDS: once the regular season is over
# the sim seeds with these, never its own tiebreak estimate). nflverse's
# standings.csv carries each season's seeds once the NFL sets them.
NFLVERSE_STANDINGS_URL = 'https://raw.githubusercontent.com/nflverse/nfldata/master/data/standings.csv'
SEEDS_JSON = 'nfl_playoff_seeds.json'
SEEDS_PER_CONF = 7                # 2020+ format; update if the NFL changes it
SEEDS_GRACE_DAYS = 2              # after the last regular-season game, then fail


def fetch_nfl_seeds(season, games_url=NFLVERSE_GAMES_URL, standings_url=NFLVERSE_STANDINGS_URL,
                    path=SEEDS_JSON, today=None):
    """Once `season`'s regular season is over, write its real seeds into
    SEEDS_JSON. Checks: every seed 1-7 filled once per conference, codes
    map to DILLON names, and every Wild Card game nflverse lists is the
    right pairing (2v7, 3v6, 4v5) hosted by the better seed. Seeds missing
    or failing a check: a warning for SEEDS_GRACE_DAYS, then the run fails
    (the playoff odds must not run on estimated seeds)."""
    games = pd.read_csv(games_url)
    reg = games[(games['season'] == season) & (games['game_type'] == 'REG')]
    if not len(reg) or reg['home_score'].isna().any():
        return None                                   # regular season still going
    seeds, problem = {}, None
    st = pd.read_csv(standings_url)
    st = st[(st['season'] == season) & st['seed'].notna()]
    for conf in ('AFC', 'NFC'):
        x = st[st['conf'] == conf].sort_values('seed')
        names = x['team'].map(NFLVERSE_TEAM_NAMES).tolist()
        if problem is not None:
            pass
        elif x['seed'].astype(int).tolist() != list(range(1, SEEDS_PER_CONF + 1)):
            problem = f"{conf} seeds are {x['seed'].tolist()}, expected 1-{SEEDS_PER_CONF}"
        elif any(pd.isna(n) for n in names):
            problem = f"unmapped nflverse team code in the {conf} seeds: {x['team'].tolist()}"
        seeds[conf] = names
    if problem is None:
        rank = {t: (c, k + 1) for c, ts in seeds.items() for k, t in enumerate(ts)}
        wc = games[(games['season'] == season) & (games['game_type'] == 'WC')].dropna(subset=['home_team', 'away_team'])
        for h, a in zip(wc['home_team'].map(NFLVERSE_TEAM_NAMES), wc['away_team'].map(NFLVERSE_TEAM_NAMES)):
            (ch, sh), (ca, sa) = rank.get(h, ('?', 0)), rank.get(a, ('?', 0))
            if problem is None and (ch != ca or sh + sa != 9 or sh > sa):
                problem = f"Wild Card game {a} @ {h} doesn't match the seeds ({ch}{sh} vs {ca}{sa})"
    if problem is not None:
        last = pd.to_datetime(reg['gameday']).max()
        days = ((today or pd.Timestamp.now()).normalize() - last.normalize()).days
        msg = f"{season} playoff seeds not usable yet: {problem}"
        if days > SEEDS_GRACE_DAYS:
            raise RuntimeError(msg + f" ({days} days after the regular season)")
        print(f"::warning::{msg}")
        return None
    data = json.load(open(path)) if os.path.exists(path) else {}
    if data.get(str(season)) != seeds:
        data[str(season)] = seeds
        json.dump(dict(sorted(data.items())), open(path, 'w'), indent=1)
        print(f"  {season} playoff seeds -> {path}: AFC {seeds['AFC']}, NFC {seeds['NFC']}")
    return seeds


# =========================================================
# SCRAPING
# =========================================================

def scrape_games(min_season, max_season, existing_df):
    """
    Scrape any seasons not already fully captured in existing_df.
    Returns combined DataFrame, saved to loaded_NFL_games.csv.
    """
    max_season_completed = max(existing_df['Season']) - 1   # latest season may be partial
    min_season_completed = min(existing_df['Season'])

    print(f"Already have complete data for seasons {min_season_completed}-{max_season_completed}")
    print(f"Checking for new data through season {max_season}")

    new_frames = []
    for year in range(max_season_completed + 1, max_season + 1):
        if year >= NFLVERSE_START_YEAR:
            df = scrape_nflverse_season(year)
            if df is None:
                print(f"{year} - not found, skipping.")
                continue
            new_frames.append(df)
            print(f"{year} - scraped! (nflverse)")
            continue
        url = f'https://www.pro-football-reference.com/years/{year}/games.htm'
        try:
            df = pd.read_html(url)[0]
        except Exception:
            print(f"{year} - not found, skipping.")
            continue
        df['Season'] = year
        # pro-football-reference uses 'Pts' and 'Pts.1' (winner / loser points)
        df.rename(columns={'Pts': 'PtsW', 'Pts.1': 'PtsL'}, inplace=True)
        new_frames.append(df)
        print(f"{year} - scraped!")

    print("Successfully scraped!")

    combined = pd.concat([existing_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    combined.sort_values(['Season', 'Week', 'Winner/tie', 'Loser/tie'], inplace=True)
    combined.drop_duplicates(subset=['Season', 'Week', 'Winner/tie', 'Loser/tie'], keep='last', inplace=True)
    combined.to_csv('loaded_NFL_games.csv', index=False)
    return combined


# =========================================================
# GAME DATA PREPARATION
# =========================================================

def prepare_game_data(raw_df):
    """
    Clean and enrich the raw games DataFrame with margins, win flags,
    adjusted scores, week IDs, and result strings.
    """
    df = raw_df.copy()

    # Standardize columns. pro-football-reference's table:
    # ['Week','Day','Date','Time','Winner/tie','at','Loser/tie','boxscore','PtsW','PtsL','YdsW','TOW','YdsL','TOL','Season']
    df.columns = ['week', 'day', 'date', 'time', 'winner', 'home', 'loser',
                  'boxscore', 'ptsw', 'ptsl', 'ydsw', 'tow', 'ydsl', 'tol', 'season']

    df = df[['season', 'week', 'date', 'winner', 'loser', 'ptsw', 'ptsl', 'home']].copy()
    df = df[df['date'] != 'Date']
    df = df[df['date'] != 'Playoffs']
    df = df.dropna(subset=['ptsw'])

    # Scores are always whole numbers, but nflverse-sourced rows carry them as
    # native floats (home_score/away_score) while PFR-scraped rows carry them
    # as plain strings - concatenating the two upcasts the whole column to
    # float64, which then rendered every "last game" string as "27.0-14.0"
    # instead of "27-14". Force back to int right away so no downstream
    # str()/map(str) call can reintroduce a decimal.
    df['ptsw'] = pd.to_numeric(df['ptsw']).astype(int)
    df['ptsl'] = pd.to_numeric(df['ptsl']).astype(int)

    # Apply same-market rebrand consolidation before any team-keyed work
    # (margins, result strings, name_season, downstream merges). Old names
    # show up rendered as the franchise's current name everywhere.
    df['winner'] = df['winner'].replace(TEAM_ALIASES)
    df['loser']  = df['loser'].replace(TEAM_ALIASES)

    # Margin and win flags (ties register 0.5 for both sides)
    df['marginw']  = df['ptsw'] - df['ptsl']
    df['marginl']  = -df['marginw']
    df['is_tie']   = (df['ptsw'] == df['ptsl']).astype(int)
    df['winw']     = np.where(df['ptsw'] > df['ptsl'], 1, 0.5)
    df['winl']     = 1 - df['winw']

    # Recode special weeks
    df['week'] = df['week'].replace({
        'WildCard':  WEEK_WILDCARD,
        'Division':  WEEK_DIVISION,
        'ConfChamp': WEEK_CONFCHAMP,
        'SuperBowl': WEEK_SUPERBOWL,
    })
    df['week'] = pd.to_numeric(df['week'])

    # Last-game result strings (T = tie, W = win, L = loss)
    df['winner_home'] = np.where(df['home'] == '@', ' @ ', ' vs. ')
    df['winner_home'] = np.where(df['home'] == 'N', ' vs. (N) ', df['winner_home'])
    df['winner_last_game'] = np.where(
        df['winw'] == 0.5,
        'T ' + df['ptsw'].map(str) + '-' + df['ptsl'].map(str) + df['winner_home'] + df['loser'],
        'W ' + df['ptsw'].map(str) + '-' + df['ptsl'].map(str) + df['winner_home'] + df['loser']
    )
    df['loser_home'] = np.where(df['home'] == '@', ' vs. ', ' @ ')
    df['loser_home'] = np.where(df['home'] == 'N', ' vs. (N) ', df['loser_home'])
    df['loser_last_game'] = np.where(
        df['winl'] == 0.5,
        'T ' + df['ptsl'].map(str) + '-' + df['ptsw'].map(str) + df['loser_home'] + df['winner'],
        'L ' + df['ptsl'].map(str) + '-' + df['ptsw'].map(str) + df['loser_home'] + df['winner']
    )

    # Decode 'home' field into venue-aware home/visitor team mapping for the
    # solver. Original convention: NaN = winner played at home; '@' = winner
    # was the visitor (loser at home); 'N' = neutral site.
    df['home'] = df['home'].fillna('H')
    df['home'] = df['home'].replace({'@': 'V', 'N': 'N'})  # H = winner home, V = winner away, N = neutral

    # Home/visitor teams + points (used by the WLS solver).
    df['home_team_name']    = np.where(df['home'] == 'H', df['winner'], df['loser'])
    df['visitor_team_name'] = np.where(df['home'] == 'H', df['loser'],  df['winner'])
    df['home_pts']          = np.where(df['home'] == 'H', df['ptsw'],   df['ptsl'])
    df['visitor_pts']       = np.where(df['home'] == 'H', df['ptsl'],   df['ptsw'])

    # Per-game HCA: 0 for neutral sites, HOME_FIELD_ADVANTAGE otherwise.
    df['is_neutral'] = (df['home'] == 'N').astype(int)
    df['hca']        = np.where(df['is_neutral'] == 1, 0.0, HOME_FIELD_ADVANTAGE)

    # IDs
    df['week_id']        = df.groupby(['week']).ngroup() + 1
    df['season_week']    = df['season'] + df['week'] / 1000
    df['cume_week_id']   = df.groupby(['season_week']).ngroup() + 1
    df['unique_game_id'] = df.groupby(df.columns.tolist(), sort=False).ngroup() + 1

    # team-season identifiers (used downstream for SB matching)
    df['winner_season'] = df['winner'] + ' - ' + df['season'].map(str)
    df['loser_season']  = df['loser']  + ' - ' + df['season'].map(str)

    df = df.drop_duplicates(keep='first').copy()
    df.to_csv('all_NFL_games.csv', index=False)
    print('CSV of NFL games is ready!')
    return df


# =========================================================
# FAKERONJAN WLS RATINGS - homebrew weighted least squares solver
# =========================================================

def _apply_margin_transform(margin, transform, cap):
    """Sign-preserving transform applied to (raw_margin - hca)."""
    m = np.asarray(margin, dtype=float)
    if transform == "raw":
        return m
    if transform == "sqrt":
        return np.sign(m) * np.sqrt(np.abs(m))
    if transform == "cap":
        return np.clip(m, -cap, cap)
    if transform == "log":
        return np.sign(m) * np.log1p(np.abs(m))
    if transform == "tanh":
        return cap * np.tanh(m / cap)
    raise ValueError(f"Unknown MARGIN_TRANSFORM: {transform}")


# Mock games (2026-12, the fleet's shortened-season damping): every team-rating solve adds
# RIDGE_LAM mock games per team against an average opponent at a 0 margin, so a team keeps about
# E / (E + RIDGE_LAM) of its rating, E = its recency-weighted games in the window. RIDGE_LAM is 20% of a
# median team's full regular season of evidence in this window (E_full = 9.75 weighted games): a full season
# barely moves, a short one (or the first weeks of a season) is pulled toward average in proportion.
RIDGE_LAM = 1.95


def _with_mock_games(X, y, w, n_cols):
    """Append RIDGE_LAM-weighted rows pulling the first n_cols columns (team ratings) toward 0."""
    R = np.zeros((n_cols, X.shape[1]))
    R[np.arange(n_cols), np.arange(n_cols)] = 1.0
    return np.vstack([X, R]), np.concatenate([y, np.zeros(n_cols)]), np.concatenate([w, np.full(n_cols, RIDGE_LAM)])


def _solve_wls(window_df, weighting_mode, margin_transform, margin_cap):
    """
    Solve for team fakeronjan WLS ratings on a single rolling window.

    Builds X (n_games × n_teams) with +1 for home, -1 for visitor, y from
    the transformed HCA-adjusted home margin, and W from the recency
    weights. Solves min sum_i w_i * (X_i r - y_i)^2 with a zero-sum
    constraint enforced as an extra high-weight row.

    HCA is per-game (column 'hca' in window_df) - supports neutral-site
    games (Super Bowl, international games) where HCA should be 0.
    """
    teams = sorted(set(window_df["home_team_name"]) | set(window_df["visitor_team_name"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    X = np.zeros((n_games + 1, n_teams))
    y = np.zeros(n_games + 1)
    w = np.zeros(n_games + 1)

    home_pts    = window_df["home_pts"].to_numpy(dtype=float)
    visitor_pts = window_df["visitor_pts"].to_numpy(dtype=float)
    hca         = window_df["hca"].to_numpy(dtype=float)
    weights     = window_df["date_weight"].to_numpy(dtype=float)
    home_names    = window_df["home_team_name"].to_numpy()
    visitor_names = window_df["visitor_team_name"].to_numpy()

    raw_margin  = home_pts - visitor_pts - hca
    transformed = _apply_margin_transform(raw_margin, margin_transform, margin_cap)

    for i in range(n_games):
        X[i, team_idx[home_names[i]]] = 1.0
        X[i, team_idx[visitor_names[i]]] = -1.0

    if weighting_mode == "wls":
        y[:n_games] = transformed
        w[:n_games] = weights
    elif weighting_mode == "margin_scale":
        y[:n_games] = transformed * weights
        w[:n_games] = 1.0
    else:
        raise ValueError(f"Unknown WEIGHTING_MODE: {weighting_mode}")

    # Zero-sum constraint via high-weight extra row.
    X[-1, :] = 1.0
    y[-1] = 0.0
    w[-1] = 1.0e8

    X, y, w = _with_mock_games(X, y, w, n_teams)

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    r, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({"name": teams, "rating": r})
    out["rank"] = out["rating"].rank(ascending=False, method="min").astype(int)
    return out


def _solve_wls_od(window_df, weighting_mode, hca_off_share=0.5):
    """
    Solve for team OFFENSIVE + DEFENSIVE WLS ratings (Massey-style split).

    Each game contributes 2 rows:
      home_O - visitor_D = home_pts - mu - hca * off_share
      visitor_O - home_D = visitor_pts - mu + hca * def_share

    Where mu = league mean points / team / game across the window, so O and D
    are centered on zero. hca_off_share allocates the home-field advantage
    between offense (h_off) and defense (h_def). 0.5 = 50/50 split.

    Parameter vector layout: [O_1..O_n, D_1..D_n]. Two zero-sum constraint
    rows pin both vectors. A team's net contribution to point margin is
    REACT_team = O_team + D_team; the home-vs-visitor margin then satisfies
    margin = (home_REACT - visitor_REACT) + HCA, matching the single-rating
    solver's interpretation.

    No half-equation cap on first pass (the single-rating solver's MARGIN_CAP
    operates on net margin, which has no clean per-side analog). If garbage-
    time blowouts contaminate rankings we can revisit.
    """
    teams = sorted(set(window_df["home_team_name"]) | set(window_df["visitor_team_name"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    home_pts    = window_df["home_pts"].to_numpy(dtype=float)
    visitor_pts = window_df["visitor_pts"].to_numpy(dtype=float)
    hca         = window_df["hca"].to_numpy(dtype=float)
    weights     = window_df["date_weight"].to_numpy(dtype=float)
    home_names    = window_df["home_team_name"].to_numpy()
    visitor_names = window_df["visitor_team_name"].to_numpy()

    mu = (home_pts.sum() + visitor_pts.sum()) / (2 * n_games)
    h_off_share = float(hca_off_share)
    h_def_share = 1.0 - h_off_share

    # 2 rows per game + 2 zero-sum constraint rows
    X = np.zeros((2 * n_games + 2, 2 * n_teams))
    y = np.zeros(2 * n_games + 2)
    w = np.zeros(2 * n_games + 2)

    for i in range(n_games):
        h_idx = team_idx[home_names[i]]
        v_idx = team_idx[visitor_names[i]]
        # Half-equation: home_O - visitor_D = home_pts - mu - hca*h_off_share
        X[2*i,     h_idx]              = 1.0          # +home_O
        X[2*i,     n_teams + v_idx]    = -1.0         # -visitor_D
        y_home = home_pts[i] - mu - hca[i] * h_off_share
        # Half-equation: visitor_O - home_D = visitor_pts - mu + hca*h_def_share
        X[2*i + 1, v_idx]              = 1.0          # +visitor_O
        X[2*i + 1, n_teams + h_idx]    = -1.0         # -home_D
        y_vis  = visitor_pts[i] - mu + hca[i] * h_def_share

        if weighting_mode == "wls":
            y[2*i]     = y_home
            y[2*i + 1] = y_vis
            w[2*i]     = weights[i]
            w[2*i + 1] = weights[i]
        elif weighting_mode == "margin_scale":
            y[2*i]     = y_home * weights[i]
            y[2*i + 1] = y_vis  * weights[i]
            w[2*i]     = 1.0
            w[2*i + 1] = 1.0
        else:
            raise ValueError(f"Unknown WEIGHTING_MODE: {weighting_mode}")

    # Zero-sum on O
    X[-2, :n_teams] = 1.0
    y[-2] = 0.0
    w[-2] = 1.0e8
    # Zero-sum on D
    X[-1, n_teams:] = 1.0
    y[-1] = 0.0
    w[-1] = 1.0e8

    X, y, w = _with_mock_games(X, y, w, 2 * n_teams)

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    sol, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({
        "name":     teams,
        "rating_o": sol[:n_teams],
        "rating_d": sol[n_teams:],
    })
    out["rank_o"] = out["rating_o"].rank(ascending=False, method="min").astype(int)
    out["rank_d"] = out["rating_d"].rank(ascending=False, method="min").astype(int)
    return out


def compute_ratings(master_df, existing_ratings_df, window, label, compute_od=False):
    """
    Compute fakeronjan WLS ratings using a rolling `window`-week window.
    Skips ranking_ids already present in existing_ratings_df.
    """
    max_date_id = int(master_df['cume_week_id'].max())
    min_date_id = window

    if len(existing_ratings_df) > 0 and 'ranking_id' in existing_ratings_df.columns:
        max_ranked = int(existing_ratings_df['ranking_id'].max())
        min_ranked = int(existing_ratings_df['ranking_id'].min())
    else:
        max_ranked = -1
        min_ranked = -1

    print(f'Running {label} ratings ({window}-week window)...')
    new_frames = []

    for i in range(min_date_id, max_date_id + 1):
        # Always recompute the latest cached week_id so mid-week games (MNF/TNF
        # arriving after Sunday's run) get folded into that week's rating.
        if min_ranked <= i < max_ranked:
            continue

        win = master_df[
            (master_df['cume_week_id'] >= i - (window - 1)) &
            (master_df['cume_week_id'] <= i)
        ].copy()

        win['date_weight'] = (win['cume_week_id'] - i + window) / window

        current_week = win['season_week'].max()
        season       = int(win['season'].max())

        ranked = _solve_wls(
            win,
            weighting_mode=WEIGHTING_MODE,
            margin_transform=MARGIN_TRANSFORM,
            margin_cap=MARGIN_CAP,
        )
        if compute_od:
            ranked_od = _solve_wls_od(win, weighting_mode=WEIGHTING_MODE)
            ranked = ranked.merge(ranked_od, on='name', how='left')
            # REACT-calibrated O/D: shift each team's (O_raw, D_raw) by the same
            # delta so O+D == REACT exactly. The shape of the split (O - D, i.e.
            # the offensive vs defensive lean) is preserved; only the absolute
            # level is anchored to REACT. This means REACT's MARGIN_CAP - which
            # handles garbage-time blowouts in the single-rating fit - carries
            # through to O/D too, without needing a separate half-equation cap.
            #
            # delta = (REACT - O_raw - D_raw) / 2  per team
            # O = O_raw + delta;  D = D_raw + delta
            # => O + D = O_raw + D_raw + 2*delta = REACT
            # => O - D = O_raw - D_raw (split preserved)
            # Zero-sum stays intact because sum(delta) = 0 (all three vectors
            # are zero-sum across the league).
            delta = (ranked['rating'] - ranked['rating_o'] - ranked['rating_d']) / 2.0
            ranked['rating_o'] = ranked['rating_o'] + delta
            ranked['rating_d'] = ranked['rating_d'] + delta
            ranked['rank_o'] = ranked['rating_o'].rank(ascending=False, method='min').astype(int)
            ranked['rank_d'] = ranked['rating_d'].rank(ascending=False, method='min').astype(int)
        ranked['season_week'] = current_week
        ranked['ranking_id']  = i
        ranked['season']      = season
        new_frames.append(ranked)

    df = pd.concat([existing_ratings_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    # Empty-cache reads land columns as object dtype; coerce to numeric so
    # downstream merges + assemble_final's round/astype(int) work cleanly.
    for col in ('season', 'ranking_id', 'season_week'):
        df[col] = pd.to_numeric(df[col])
    df['season'] = df['season'].astype(int)
    df['ranking_id'] = df['ranking_id'].astype(int)
    df['week'] = (df['season_week'] - df['season']) * 1000
    df.sort_values(['ranking_id', 'name'], inplace=True)
    # Dedupe by (ranking_id, name) keeping the freshly computed row.
    # The latest ranking_id is always recomputed (mid-week games like MNF/TNF),
    # so we may have both an existing row and a new row for it. Without a
    # subset, drop_duplicates misses these because float precision differs.
    df.drop_duplicates(subset=['ranking_id', 'name'], keep='last', inplace=True)
    print(f'CSV of {label} ratings is ready!')
    return df


# =========================================================
# STANDINGS (W-L-T tracking, ties counted separately)
# =========================================================

def _make_pivot(df, value_col, index_col, new_value_name, aggfunc=np.sum):
    pivot = pd.pivot_table(df, values=value_col, index=[index_col], aggfunc=aggfunc)
    return pivot.fillna(0).reset_index().rename(columns={value_col: new_value_name, index_col: 'name'})


def compute_standings(master_df, existing_standings_df):
    """
    Compute cumulative season W-L-T standings per week.
    Skips ranking_ids already present in existing_standings_df.
    """
    df_for_calc = master_df[['season', 'season_week', 'cume_week_id', 'winner', 'loser', 'is_tie']].copy()
    # Add explicit per-side tracking so ties count separately from wins/losses
    df_for_calc['winner_real_win']  = np.where(df_for_calc['is_tie'] == 0, 1, 0)
    df_for_calc['loser_real_loss']  = np.where(df_for_calc['is_tie'] == 0, 1, 0)
    df_for_calc['winner_tie']       = df_for_calc['is_tie']
    df_for_calc['loser_tie']        = df_for_calc['is_tie']

    max_date_id = int(master_df['cume_week_id'].max())
    min_date_id = WEEKS_REACT

    if len(existing_standings_df) > 0 and 'ranking_id' in existing_standings_df.columns:
        max_ranked = int(existing_standings_df['ranking_id'].max())
        min_ranked = int(existing_standings_df['ranking_id'].min())
    else:
        max_ranked = -1
        min_ranked = -1

    print('Producing standings...')
    new_frames = []

    for i in range(min_date_id, max_date_id + 1):
        # Always recompute the latest cached week_id so mid-week games (MNF/TNF
        # arriving after Sunday's run) get folded into that week's rating.
        if min_ranked <= i < max_ranked:
            continue

        slicer = df_for_calc[df_for_calc['cume_week_id'] <= i]
        season = int(slicer['season'].max())
        slicer = slicer[slicer['season'] == season]
        ranking_week = slicer['season_week'].max()

        wins_w  = _make_pivot(slicer, 'winner_real_win', 'winner', 'wins_as_winner')
        loss_l  = _make_pivot(slicer, 'loser_real_loss', 'loser',  'losses_as_loser')
        tie_w   = _make_pivot(slicer, 'winner_tie',      'winner', 'ties_as_winner')
        tie_l   = _make_pivot(slicer, 'loser_tie',       'loser',  'ties_as_loser')

        merged = (wins_w.merge(loss_l, on='name', how='outer')
                        .merge(tie_w,  on='name', how='outer')
                        .merge(tie_l,  on='name', how='outer')
                        .fillna(0))

        merged['wins']   = merged['wins_as_winner'].astype(int)
        merged['losses'] = merged['losses_as_loser'].astype(int)
        merged['ties']   = (merged['ties_as_winner'] + merged['ties_as_loser']).astype(int)

        # Format: "10-5-1" if ties exist for the team, otherwise "10-5"
        def _fmt(row):
            if row['ties'] > 0:
                return f"{row['wins']}-{row['losses']}-{row['ties']}"
            return f"{row['wins']}-{row['losses']}"
        merged['record'] = merged.apply(_fmt, axis=1)

        merged = merged[['name', 'wins', 'losses', 'ties', 'record']]
        merged['ranking_id']   = i
        merged['season_week']  = ranking_week
        merged['season']       = season
        new_frames.append(merged)

    df = pd.concat([existing_standings_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    df.sort_values(['ranking_id', 'name'], inplace=True)
    # Same dedupe approach as compute_ratings - the latest ranking_id is always
    # recomputed, so the existing row and new row coexist after concat.
    df.drop_duplicates(subset=['ranking_id', 'name'], keep='last', inplace=True)
    print('CSV of standings is ready!')
    return df


# =========================================================
# FINAL ASSEMBLY
# =========================================================

def assemble_final(master_df, react_df, standings_df):
    """Merge REACT ratings + standings, add flags."""
    print('Final step - merging DILLON ratings and standings...')

    final_df = pd.merge(react_df, standings_df, how='left', on=['ranking_id', 'name'])
    final_df.rename(columns={'season_week_x': 'season_week', 'season_x': 'season'}, inplace=True)
    final_df['season'] = final_df['season'].round(0).astype(int)
    final_df['record'] = final_df['record'].fillna('0-0')

    final_df['week']        = ((final_df['season_week'] - final_df['season']) * 1000).round(0).astype(int)
    final_df['name_season'] = final_df['name'] + ' - ' + final_df['season'].map(str)

    latest_week_id = final_df['ranking_id'].max()
    final_df['most_recent_week'] = (final_df['ranking_id'] == latest_week_id).astype(int)

    # season_flag: only populated for fully-complete seasons. A season is
    # "fully complete" the moment the Super Bowl game (week=WEEK_SUPERBOWL,
    # i.e. 104) lands in the games data - event-based, mirrors GRIFFEY's
    # WS-walker and new ZIDANE's CL-Final-date gate. No date cushion means
    # badges show the day after the SB instead of waiting until April.
    def season_is_fully_complete(season):
        sb = master_df[(master_df['season'] == season) & (master_df['week'] == WEEK_SUPERBOWL)]
        return not sb.empty

    seasons = sorted(final_df['season'].unique())

    # Always compute "last regular-season week" so we know where playoffs begin,
    # even for in-progress seasons (used for filtering on the frontend).
    final_df['last_week_of_regular_season'] = 0
    for s in seasons:
        season_rows = final_df[final_df['season'] == s]
        reg = season_rows[season_rows['week'] < 100]
        if reg.empty:
            continue
        max_reg_week = reg['season_week'].max()
        final_df.loc[final_df['season_week'] == max_reg_week, 'last_week_of_regular_season'] = 1

    # season_flag: 0 = regular, 1 = last regular-season week, 2 = Super Bowl week
    final_df['season_flag'] = 0
    for s in seasons:
        if not season_is_fully_complete(s):
            continue
        season_rows = final_df[final_df['season'] == s]
        reg = season_rows[season_rows['week'] < 100]
        if not reg.empty:
            max_reg_week = reg['season_week'].max()
            final_df.loc[
                (final_df['season'] == s) & (final_df['season_week'] == max_reg_week),
                'season_flag'
            ] = 1
        final_df.loc[
            (final_df['season'] == s) & (final_df['week'] == WEEK_SUPERBOWL),
            'season_flag'
        ] = 2

    # Super Bowl champ + runner-up
    final_df['sb_champ']    = 0
    final_df['sb_runnerup'] = 0
    for s in seasons:
        sg = master_df[master_df['season'] == s]
        if sg.empty:
            continue
        if sg['week'].max() != WEEK_SUPERBOWL:
            continue
        sb_game = sg[sg['week'] == WEEK_SUPERBOWL]
        if sb_game.empty:
            continue
        winner_season = sb_game['winner_season'].iloc[0]
        loser_season  = sb_game['loser_season'].iloc[0]
        final_df.loc[final_df['name_season'] == winner_season, 'sb_champ']    = 1
        final_df.loc[final_df['name_season'] == loser_season,  'sb_runnerup'] = 1

    final_df['sb_status'] = final_df['sb_runnerup'] + 2 * final_df['sb_champ']

    # Last game info per (season, week, team)
    lastgamew = master_df[['season', 'week', 'winner', 'winner_last_game', 'loser']].rename(columns={'winner': 'name'})
    lastgamel = master_df[['season', 'week', 'loser',  'loser_last_game',  'winner']].rename(columns={'loser':  'name'})
    final_df = final_df.merge(lastgamew, how='left', on=['season', 'week', 'name'])
    final_df = final_df.merge(lastgamel, how='left', on=['season', 'week', 'name'])

    for col in ['winner_last_game', 'loser_last_game', 'winner', 'loser']:
        final_df[col] = final_df[col].fillna('')

    final_df['lastgame']  = (final_df['winner_last_game'] + final_df['loser_last_game'])
    final_df['opponent']  = final_df['loser'] + final_df['winner']

    # Drop teams with no games yet (handles expansion / pre-merger lineage edge cases)
    final_df = final_df[final_df['record'] != '0-0']

    final_df = final_df[[
        'ranking_id', 'season_week', 'season', 'week', 'name', 'name_season',
        'rating', 'rank',
        'rating_o', 'rank_o', 'rating_d', 'rank_d',
        'record', 'most_recent_week', 'last_week_of_regular_season',
        'season_flag', 'sb_champ', 'sb_runnerup', 'sb_status',
        'lastgame', 'opponent'
    ]]

    final_df.to_csv('dillon_ratings_with_standings.csv', index=False)
    print('CSV of everything is ready!')
    return final_df


# =========================================================
# MAIN
# =========================================================

if __name__ == '__main__':
    max_season = datetime.now().year + 1

    # 1. Scrape
    existing_games = pd.read_csv('loaded_NFL_games.csv')
    raw_df = scrape_games(MIN_SEASON, max_season, existing_games)

    # 2. Prepare game data
    master_df = prepare_game_data(raw_df)
    fetch_nfl_schedule(int(master_df['season'].max()))   # a failure should fail the run
    fetch_nfl_seeds(int(master_df['season'].max()))      # real seeds once the regular season ends

    # 3. REACT ratings
    try:
        existing_react = pd.read_csv('dillon_react_ratings.csv')
    except FileNotFoundError:
        existing_react = pd.DataFrame()
    react_df = compute_ratings(master_df, existing_react, WEEKS_REACT, 'REACT', compute_od=True)
    react_df.to_csv('dillon_react_ratings.csv', index=False)

    # 4. Standings
    try:
        existing_standings = pd.read_csv('weekly_standings.csv')
    except FileNotFoundError:
        existing_standings = pd.DataFrame()
    standings_df = compute_standings(master_df, existing_standings)
    standings_df.to_csv('weekly_standings.csv', index=False)

    # 5. Final assembly
    assemble_final(master_df, react_df, standings_df)
