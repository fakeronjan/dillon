"""Rivalries tab (docs/data/rivalries/): every pair of franchises that has met.

index.json  one summary row per pair (series record, playoff and Super Bowl
            meetings, closeness, the rivalry score, and Quality / Stakes /
            Juice averages from Weekly Matchups).
pairs/<slugA>__<slugB>.json  every meeting, chronological (the page reverses
            for display), with both teams' ratings going in and that game's
            Quality / Stakes / Juice.

Teams are DILLON's canonical franchises: a rename in the same city stays one
team (Redskins -> Commanders), a relocation starts a new one (Oakland Raiders
vs Las Vegas Raiders). Records cover every game from 1970; the Weekly
Matchups metrics start in 1971, so 1970 meetings carry no metrics.

Rivalry score = (2 ln(1 + games) + playoff games + 2 * Super Bowls) * sqrt(balance),
balance = 1 - |wins A - wins B| / games (ties count as games, not wins).
Averages are shrunk toward the league-wide mean by SHRINK_K phantom games.
"""
import json
import math
import os
import re

import pandas as pd

SHRINK_K = 10
HIGH = 80          # "high" Quality / Stakes / Juice cutoff (strictly greater than)
ONE_SCORE = 8      # one-score game: final margin of 8 or fewer
PS_ROUND = {101: 'Wild Card', 102: 'Divisional Round', 103: 'Conference Championship', 104: 'Super Bowl'}
OUT = 'docs/data/rivalries'


def _slug(name):
    return name.replace(' ', '_')


def _iso(d):
    for fmt in ('%Y-%m-%d', '%m/%d/%y'):
        try:
            return pd.to_datetime(d, format=fmt).strftime('%Y-%m-%d')
        except (ValueError, TypeError):
            pass
    return None


def _write_if_changed(path, obj):
    """Skip rewriting identical files so a run with no new games leaves git clean."""
    s = json.dumps(obj, separators=(',', ':'))
    if os.path.exists(path):
        with open(path) as f:
            if f.read() == s:
                return False
    with open(path, 'w') as f:
        f.write(s)
    return True


def _metrics_by_game(wm_all):
    """(season, week, frozenset(home, away)) -> Weekly Matchups game (canonical names)."""
    out = {}
    for season, weeks in wm_all.items():
        for w in weeks:
            for g in w['games']:
                out[(int(season), int(w['week']), frozenset((g['home'], g['away'])))] = g
    return out


def build(wm_all, display_name, games_csv='all_NFL_games.csv', log=print):
    """wm_all: Weekly Matchups seasons BEFORE display-name conversion (canonical
    team names; stakes keyed by team name)."""
    g = pd.read_csv(games_csv, low_memory=False)
    g['week'] = pd.to_numeric(g['week']).astype(int)
    g['season'] = g['season'].astype(int)
    metrics = _metrics_by_game(wm_all)

    pool = {k: [] for k in ('quality', 'stakes_score', 'juice')}
    for m in metrics.values():
        if m.get('result'):
            for k in pool:
                if m.get(k) is not None:
                    pool[k].append(m[k])
    league_mean = {k: (sum(v) / len(v) if v else 50.0) for k, v in pool.items()}

    meetings = {}
    for r in g.itertuples(index=False):
        home, away = r.home_team_name, r.visitor_team_name
        a, b = sorted((home, away))
        m = metrics.get((r.season, r.week, frozenset((home, away))))
        hp, ap = int(r.home_pts), int(r.visitor_pts)
        row = {
            'season': r.season, 'week': r.week, 'date': _iso(r.date),
            'home': home, 'away': away,
            'home_name': display_name(home, r.season), 'away_name': display_name(away, r.season),
            'neutral': bool(int(r.is_neutral)), 'home_pts': hp, 'away_pts': ap,
        }
        if m is not None:
            st = m['stakes']
            row.update({
                'kickoff': m.get('kickoff'),
                'home_rank': m.get('home_rank'), 'away_rank': m.get('away_rank'),
                'home_rating': m.get('home_rating'), 'away_rating': m.get('away_rating'),
                'home_record': m.get('home_record'), 'away_record': m.get('away_record'),
                'p_home': m.get('p_home'),
                'quality': m.get('quality'), 'stakes': m.get('stakes_score'), 'juice': m.get('juice'),
                'odds': {side: st[team] for side, team in (('home', home), ('away', away))},
            })
        meetings.setdefault((a, b), []).append(row)

    # Upcoming: Weekly Matchups previews (unplayed games) for the live week.
    upcoming = {}
    for (season, week, pair), m in metrics.items():
        if m.get('result') or len(pair) != 2:
            continue
        a, b = sorted(pair)
        upcoming[(a, b)] = {
            'season': season, 'week': week, 'kickoff': m.get('kickoff'), 'date': m.get('date'),
            'home': m['home'], 'away': m['away'],
            'home_name': display_name(m['home'], season), 'away_name': display_name(m['away'], season),
            'neutral': bool(m.get('neutral')), 'p_home': m.get('p_home'), 'line': m.get('line'),
            'quality': m.get('quality'), 'stakes': m.get('stakes_score'), 'juice': m.get('juice'),
            'odds': {'home': m['stakes'][m['home']], 'away': m['stakes'][m['away']]},
        }

    os.makedirs(f'{OUT}/pairs', exist_ok=True)
    index, changed = [], 0
    for (a, b), ms in meetings.items():
        ms.sort(key=lambda x: (x['season'], x['week'], x['date'] or ''))
        s = _summarize(a, b, ms, league_mean)
        s['current_names'] = [display_name(a, 9999), display_name(b, 9999)]
        if (a, b) in upcoming:
            s['next'] = {k: upcoming[(a, b)][k] for k in ('season', 'week', 'kickoff', 'date')}
        index.append(s)
        changed += _write_if_changed(f"{OUT}/pairs/{_slug(a)}__{_slug(b)}.json", {
            'a': a, 'b': b, 'summary': s, 'meetings': ms, 'upcoming': upcoming.get((a, b)),
        })

    index.sort(key=lambda s: -s['score'])
    for i, s in enumerate(index, 1):
        s['rank'] = i
    changed += _write_if_changed(f'{OUT}/index.json', {
        'pairs': index, 'shrink_k': SHRINK_K, 'high': HIGH, 'league_mean': {k: round(v, 1) for k, v in league_mean.items()},
        'first_season': int(g['season'].min()), 'metrics_from': min(int(s) for s in wm_all) if wm_all else None,
    })
    log(f"  {len(index)} rivalries, {changed} file(s) changed")
    return index


def _rec(w, l, t):
    return f"{w}-{l}" + (f"-{t}" if t else "")


def _summarize(a, b, ms, league_mean):
    def tally(rows):
        aw = bw = t = 0
        for x in rows:
            ap = x['home_pts'] if x['home'] == a else x['away_pts']
            bp = x['home_pts'] if x['home'] == b else x['away_pts']
            aw += ap > bp; bw += bp > ap; t += ap == bp
        return aw, bw, t

    aw, bw, t = tally(ms)
    ps = [x for x in ms if x['week'] >= 100]
    sb = [x for x in ms if x['week'] == 104]
    n = len(ms)
    balance = 1 - abs(aw - bw) / n
    score = (2 * math.log1p(n) + len(ps) + 2 * len(sb)) * math.sqrt(balance)

    # Current streak, newest meeting backward (a tie ends it).
    streak_team, streak = None, 0
    for x in reversed(ms):
        if x['home_pts'] == x['away_pts']:
            break
        w = x['home'] if x['home_pts'] > x['away_pts'] else x['away']
        if streak_team in (None, w):
            streak_team, streak = w, streak + 1
        else:
            break

    out = {
        'a': a, 'b': b, 'slug': f"{_slug(a)}__{_slug(b)}",
        'games': n, 'record': _rec(aw, bw, t), 'a_w': aw, 'b_w': bw, 'ties': t,
        'ps_games': len(ps), 'ps_record': _rec(*tally(ps)), 'sb_games': len(sb), 'sb_record': _rec(*tally(sb)),
        'first': ms[0]['season'], 'last': ms[-1]['season'],
        'one_score': round(sum(abs(x['home_pts'] - x['away_pts']) <= ONE_SCORE for x in ms) / n, 3),
        'balance': round(balance, 3), 'score': round(score, 2),
        'streak': {'team': streak_team, 'n': streak},
        'last_meeting': {k: ms[-1][k] for k in ('season', 'week', 'home', 'away', 'home_pts', 'away_pts', 'neutral')},
    }
    for key, field in (('quality', 'quality'), ('stakes', 'stakes_score'), ('juice', 'juice')):
        vals = [x[key] for x in ms if x.get(key) is not None]
        out[f'{key}_n'] = len(vals)
        out[f'{key}_avg'] = round(sum(vals) / len(vals), 1) if vals else None
        out[f'{key}_adj'] = round((sum(vals) + SHRINK_K * league_mean[field]) / (len(vals) + SHRINK_K), 1)
        out[f'{key}_high'] = sum(v > HIGH for v in vals)
    return out


if __name__ == '__main__':
    raise SystemExit('Run via generate_data.py (needs the Weekly Matchups build)')
