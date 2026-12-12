"""Rivalries tab (docs/data/rivalries/): every pair of franchises that has met.

index.json           the current season's table (through the latest games),
                     plus the list of seasons with a snapshot.
seasons/<S>.json     the table as of the end of season S (completed seasons;
                     frozen once the season is over).
scores.json          each pair's [Rivalry Score, rank] by season (pair-page season rows).
pairs/<A>__<B>.json  every meeting, chronological (the page reverses it), with
                     both teams' ratings going in and that game's Quality /
                     Stakes / Juice. Only changes when the pair plays.

Teams are DILLON's canonical franchises: a rename in the same city stays one
team (Redskins -> Commanders), a relocation starts a new one (Oakland Raiders
vs Las Vegas Raiders). Records cover every game from 1970; the Weekly Matchups
metrics start in 1971, so 1970 meetings carry no metrics.

Ratings, as of season S, each put on 0-100 among the pairs active in the
last 30 seasons (weakest 0, median 50, strongest 100, linear between), so
scaled within each season, not across all of history:
  Zeitgeist  recent seasons: each season's meeting events (one for the regular season, one per postseason
             matchup, one for a conference championship) at their weight, with their Juice, fading by half
             every Z_HALF_LIFE seasons (see the fleet ruleset below).
  Legacy     the whole series: 2 ln(1 + the sum of its events' weight x Quality / 50).
  Rivalry Score  BLEND_Z * Zeitgeist + (1 - BLEND_Z) * Legacy, rescaled the same way.

Quality / Stakes / Juice averages use the same weights, blended with SHRINK_K
average games; the 80+ columns count window meetings at 80 or more. Games,
series, playoff and Super Bowl records, streak and last meeting are all-time
through season S.
"""
import json
import math
import os
import re

import pandas as pd

WINDOW = 30
Z_HALF_LIFE = 2        # Zeitgeist: a season's weight halves every 2 seasons
Z_FLOOR = 0.01         # ...and stops counting below 1% (about 13 seasons back)
Z_BASE = 0.25          # a meeting's own weight in Zeitgeist: big games, not volume, drive it
Z_PLAYOFF, Z_SB, Z_JUICE = 2, 4, 2
CCG_AS_SB = True      # a Conference Championship counts like a Super Bowl (week 103 or 104)
BLEND_Z = 0.65         # Rivalry Score = 65% Zeitgeist + 35% Legacy
SHRINK_K = 10
HIGH = 80          # "80+" Quality / Stakes / Juice: 80 or more
ONE_SCORE = 8      # one-score game: final margin of 8 or fewer
OUT = 'docs/data/rivalries'


def _slug(name):
    """Same rule as generate_data.slug (the team-page slugs), so a pair's file
    name matches the slugs the page builds it from ("St. Louis Rams" -> St__Louis_Rams)."""
    return re.sub(r'[^\w]', '_', name).strip('_')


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


def _rec(w, l, t):
    return f"{w}-{l}" + (f"-{t}" if t else "")


def build(wm_all, display_name, games_csv='all_NFL_games.csv', log=print):
    """wm_all: Weekly Matchups seasons BEFORE display-name conversion (canonical
    team names; stakes keyed by team name)."""
    g = pd.read_csv(games_csv, low_memory=False)
    g['week'] = pd.to_numeric(g['week']).astype(int)
    g['season'] = g['season'].astype(int)
    metrics = _metrics_by_game(wm_all)
    cur = int(g['season'].max())
    first_season = int(g['season'].min())

    meetings = {}
    for r in g.itertuples(index=False):
        home, away = r.home_team_name, r.visitor_team_name
        a, b = sorted((home, away))
        m = metrics.get((r.season, r.week, frozenset((home, away))))
        row = {
            'season': r.season, 'week': r.week, 'date': _iso(r.date),
            'home': home, 'away': away,
            'home_name': display_name(home, r.season), 'away_name': display_name(away, r.season),
            'neutral': bool(int(r.is_neutral)), 'home_pts': int(r.home_pts), 'away_pts': int(r.visitor_pts),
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
    for ms in meetings.values():
        ms.sort(key=lambda x: (x['season'], x['week'], x['date'] or ''))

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
    os.makedirs(f'{OUT}/seasons', exist_ok=True)
    changed = 0
    written = set()
    for (a, b), ms in meetings.items():
        written.add(f"{_slug(a)}__{_slug(b)}.json")
        changed += _write_if_changed(f"{OUT}/pairs/{_slug(a)}__{_slug(b)}.json", {
            'a': a, 'b': b, 'slug': f"{_slug(a)}__{_slug(b)}", 'first': ms[0]['season'],
            'meetings': ms, 'upcoming': upcoming.get((a, b)),
        })

    for f in os.listdir(f'{OUT}/pairs'):       # pair files from an older naming, or pairs no longer present
        if f.endswith('.json') and f not in written:
            os.remove(f'{OUT}/pairs/{f}')
            changed += 1
    scores, seasons, prev_rank, current = {}, [], {}, None
    for S in range(first_season, cur + 1):
        rows = _season_table(meetings, S, display_name)
        if not rows:
            continue
        for r in rows:
            r['prev_rank'] = prev_rank.get(r['slug'])
            if r.get('score') is not None:
                scores.setdefault(r['slug'], {})[str(S)] = [r['score'], r['rank']]
        prev_rank = {r['slug']: r['rank'] for r in rows if r.get('rank') is not None}
        doc = {'season': S, 'complete': S < cur, 'window': [max(S - WINDOW + 1, first_season), S], 'pairs': rows}
        seasons.append(S)
        if S < cur:
            changed += _write_if_changed(f'{OUT}/seasons/{S}.json', doc)
        else:
            current = doc
    for (a, b), up in upcoming.items():
        for r in current['pairs']:
            if r['a'] == a and r['b'] == b:
                r['next'] = {k: up[k] for k in ('season', 'week', 'kickoff', 'date')}
    current.update({'seasons': sorted(seasons, reverse=True), 'current_season': cur, 'window_seasons': WINDOW,
                    'shrink_k': SHRINK_K, 'high': HIGH, 'metrics_from': min(int(s) for s in wm_all) if wm_all else None})
    changed += _write_if_changed(f'{OUT}/index.json', current)
    changed += _write_if_changed(f'{OUT}/scores.json', scores)
    log(f"  {len(meetings)} rivalries, {len(seasons)} seasons, {changed} file(s) changed")
    return current


# ── Fleet ruleset (Ronjan, 12/2026; research: power-rankings-research/rivalry-canvass-2026-12) ───────────
# The same rules on every site. A pair's regular-season meetings in a season are one event (its best game);
# each postseason matchup (a series or a single game) is one event at its round's weight; a conference
# championship is its own event at regular-season weight. Weights: 1 regular season, 3 playoff round,
# TITLE_W national semifinal or final. An event's Legacy value is its weight x its best game's Quality / 50
# (no Quality yet = 50); its Zeitgeist value is its weight x (F_BASE + F_JUICE x the best game's high-Juice
# share). Legacy = 2 ln(1 + the sum of the pair's event values through S); Zeitgeist = the event values
# fading by half every Z_HALF_LIFE seasons. No balance factor: Quality already says how competitive the
# games were.
TITLE_W = 8
F_BASE, F_JUICE = 0.125, 1.0


def _fleet_scores(ms, S):
    """(Legacy raw, Zeitgeist raw) for one pair's meetings through season S."""
    by = {}
    for x in ms:
        by.setdefault(x['season'], []).append(x)
    leg = zt = 0.0
    for season, xs in by.items():
        ev = {}
        for x in xs:
            w, k = _level(x)
            ev.setdefault(k, (w, []))[1].append(x)
        leg += sum(w * max(((x['quality'] if x.get('quality') is not None else 50) / 50) for x in g) for w, g in ev.values())
        d = 0.5 ** ((S - season) / Z_HALF_LIFE)
        if d >= Z_FLOOR:
            zt += d * sum(w * max(F_BASE + F_JUICE * (max(0.0, (x['juice'] - 50) / 50) if x.get('juice') is not None else 0.0) for x in g)
                          for w, g in ev.values())
    return 2 * math.log1p(leg), zt


def _level(x):
    """(weight, event) by week: 101-102 wild card and divisional games, 103-104 conference championships and
    Super Bowls (the national semifinal and final)."""
    wk = x.get('week')
    if wk in (101, 102):
        return 3, ('po', wk)
    if wk in (103, 104):
        return TITLE_W, ('po', wk)
    return 1, 'reg'


def _season_table(meetings, S, display_name):
    """Every pair that has met by the end of season S, as of then."""
    lo = S - WINDOW + 1
    pool = {k: [] for k in ('quality', 'stakes', 'juice')}
    rows = []
    for (a, b), all_ms in meetings.items():
        ms = [x for x in all_ms if x['season'] <= S]
        if not ms:
            continue
        r = _summarize(a, b, ms)
        r['current_names'] = [display_name(a, S), display_name(b, S)]
        G = PS = SB = wa = wb = 0.0
        wsum = {k: 0.0 for k in pool}
        wtot = {k: 0.0 for k in pool}
        high = {k: 0 for k in pool}
        for x in ms:
            if x['season'] < lo:
                continue
            w = (x['season'] - lo + 1) / WINDOW
            G += w
            PS += w * (x['week'] >= 100)
            SB += w * (x['week'] == 104)
            ap = x['home_pts'] if x['home'] == a else x['away_pts']
            bp = x['home_pts'] if x['home'] == b else x['away_pts']
            wa += w * (ap > bp)
            wb += w * (bp > ap)
            for k in pool:
                v = x.get(k)
                if v is not None:
                    wsum[k] += w * v
                    wtot[k] += w
                    high[k] += v >= HIGH
                    pool[k].append((w, v))
        r['active'] = G > 0
        # Legacy: the whole series through S, every meeting counted equally.
        n = r['games']
        big = r['sb_games'] + (sum(x['week'] == 103 for x in ms) if CCG_AS_SB else 0)
        r['_leg'], r['_zeit'] = _fleet_scores(ms, S)   # the fleet ruleset (below)
        r['_w'] = (wsum, wtot)
        for k in pool:
            r[f'{k}_high'] = high[k]
        rows.append(r)

    # League-wide weighted means for the blend, then the percentile score.
    mean = {k: (sum(w * v for w, v in pool[k]) / sum(w for w, _ in pool[k]) if pool[k] else 50.0) for k in pool}
    def stretch(vals):
        """0-100 among the active pairs: weakest 0, median 50, strongest 100, linear between."""
        v = sorted(vals.values())
        if not v:
            return {}
        n = len(v)
        med = (v[(n - 1) // 2] + v[n // 2]) / 2
        out = {}
        for k, x in vals.items():
            out[k] = 50 + 50 * (x - med) / ((v[-1] - med) or 1) if x >= med else 50 * (x - v[0]) / ((med - v[0]) or 1)
        return out

    act = [r for r in rows if r['active']]
    z = stretch({r['slug']: r['_zeit'] for r in act})
    lg = stretch({r['slug']: r['_leg'] for r in act})
    blend = stretch({k: BLEND_Z * z[k] + (1 - BLEND_Z) * lg[k] for k in z})
    for r in rows:
        wsum, wtot = r.pop('_w')
        for k in pool:
            r[f'{k}_adj'] = round((wsum[k] + SHRINK_K * mean[k]) / (wtot[k] + SHRINK_K), 1) if r['active'] else None
        r.pop('_zeit'); r.pop('_leg')
        if r['slug'] in blend:
            r['score'] = int(round(blend[r['slug']]))
            r['zeitgeist'] = int(round(z[r['slug']]))
            r['legacy'] = int(round(lg[r['slug']]))
            r['raw'] = blend[r['slug']]
        else:
            r['score'] = r['zeitgeist'] = r['legacy'] = None
    ranked = sorted((r for r in rows if r['score'] is not None), key=lambda r: (-r['raw'], r['slug']))
    for i, r in enumerate(ranked, 1):
        r['rank'] = i
    for r in rows:
        r.setdefault('rank', None)
        r.pop('raw', None)
    rows.sort(key=lambda r: (r['rank'] is None, r['rank'] or 0, r['slug']))
    return rows


def _summarize(a, b, ms):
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

    return {
        'a': a, 'b': b, 'slug': f"{_slug(a)}__{_slug(b)}",
        'games': n, 'record': _rec(aw, bw, t), 'a_w': aw, 'b_w': bw, 'ties': t,
        'ps_games': len(ps), 'ps_record': _rec(*tally(ps)), 'sb_games': len(sb), 'sb_record': _rec(*tally(sb)),
        'first': ms[0]['season'], 'last': ms[-1]['season'],
        'one_score': round(sum(abs(x['home_pts'] - x['away_pts']) <= ONE_SCORE for x in ms) / n, 3),
        'balance': round(1 - abs(aw - bw) / n, 3),
        'streak': {'team': streak_team, 'n': streak},
        'last_meeting': {k: ms[-1][k] for k in ('season', 'week', 'home', 'away', 'home_pts', 'away_pts', 'neutral')},
    }


if __name__ == '__main__':
    raise SystemExit('Run via generate_data.py (needs the Weekly Matchups build)')
