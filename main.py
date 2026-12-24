# main.py
import json
import sys
import numpy as np
import pandas as pd
from random import choice, random, seed

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

# =========================================================
# 0. КОНСТАНТЫ
# =========================================================
STATS = ['Скорость', 'Удар', 'Пас', 'Отбор', 'Верх', 'Тактика']

POS_TO_GROUP = {'З': 'DEF', 'П': 'MID', 'Н': 'ATT', 'В': 'GK', 'Т': 'COACH'}
GROUP = {
    'ЛЗ': 'DEF', 'ПЗ': 'DEF', 'ЦЗ': 'DEF', 'ОПЗ': 'DEF',
    'ЛПЗ': 'MID', 'ППЗ': 'MID', 'ЦПЗ': 'MID', 'АПЗ': 'MID',
    'ЦН': 'ATT', 'ОФ': 'ATT',
    'В': 'GK', 'Т': 'COACH',
}

PERK_UNIVERSAL_MID = 22
PERK_PRESS         = 26
PERK_WING          = 23

READINESS_MAX = 20
PHANTOM_NAME = 'Н.И.'

# =========================================================
# 1. ЗАГРУЗКА
# =========================================================
path_df = 'players.xlsx'

def load_data(path=path_df, sheet='Игроки'):
    frame = pd.read_excel(path, sheet_name=sheet)

    def parse_club(s):
        if pd.isna(s):
            return pd.Series([None, None])
        s = str(s).strip()
        if s.endswith(')') and '(' in s:
            name, code = s.rsplit('(', 1)
            return pd.Series([name.strip(), code[:-1].strip()])
        return pd.Series([s, None])

    frame[['клуб_название', 'клуб_страна']] = frame['клуб'].apply(parse_club)
    frame['Имя_чистое'] = frame['Имя'].str.replace(r'\s*\(В\)\s*$', '', regex=True)
    frame['Перки'] = frame['Перки'].fillna(0).astype(int)
    if 'Состояние' in frame.columns:
        frame['Состояние'] = frame['Состояние'].fillna(0).astype(int)
    else:
        frame['Состояние'] = 0
    return frame

# =========================================================
# 2. ГОТОВНОСТЬ (РАВНОМЕРНЫЙ РАНДОМ -20..+20)
# =========================================================
def roll_readiness(row):
    delta = int(np.random.randint(-READINESS_MAX, READINESS_MAX + 1))
    state = int(row.get('Состояние', 0) or 0)
    return int(np.clip(delta + state, -READINESS_MAX, READINESS_MAX))

def recalc_readiness(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame['Готовность'] = frame.apply(roll_readiness, axis=1)
    return frame

# =========================================================
# 3. ШТРАФЫ И ЭФФЕКТИВНЫЙ РЕЙТИНГ
# =========================================================
def _parse_perks(v):
    if pd.isna(v) or v == 0:
        return []
    return [int(x) for x in str(v).split(',') if x.strip().isdigit()]

def position_penalty(row, target_pos):
    perks = _parse_perks(row.get('Перки'))

    for i, col in enumerate(['спец1', 'спец2', 'спец3']):
        if row.get(col) == target_pos:
            return [0.0, 0.02, 0.05][i]

    base_group = POS_TO_GROUP.get(row.get('позиция'))
    tg = GROUP.get(target_pos)

    if PERK_UNIVERSAL_MID in perks and base_group == 'MID' and tg == 'MID':
        return 0.0
    if PERK_PRESS in perks and target_pos in ('ЦЗ', 'ОПЗ'):
        return 0.0
    if PERK_WING in perks and target_pos in ('ЛЗ', 'ПЗ', 'ЛПЗ', 'ППЗ'):
        return 0.0

    if tg == base_group:
        return 0.10
    return 0.90

def effective_rating(row, target_pos):
    penalty = position_penalty(row, target_pos)
    ready = int(row.get('Готовность', 0)) / 100.0
    base = row[STATS].astype(float).mean()
    return base * (1 - penalty) * (1 + ready)

# =========================================================
# 4. СХЕМЫ
# =========================================================
SCHEMAS_PATH = 'schemas.json'

def load_schemas(path=SCHEMAS_PATH):
    with open(path, 'r', encoding='utf-8') as f:
        schemas = json.load(f)

    filtered = {}
    for name, vec in schemas.items():
        cz, fz, opz, cpz, fp, apz, of, cn = vec
        if (of + cn) >= 1 and (cz + fz) <= 5 and sum(vec) == 10:
            filtered[name] = vec
        else:
            print(f'[warn] Схема {name} отфильтрована: '
                  f'нападающих={of + cn}, защитников={cz + fz}, сумма={sum(vec)}')
    return filtered

def schema_to_positions(vec):
    """Ровно 10 полевых позиций (без вратаря)."""
    cz, fz, opz, cpz, fp, apz, of, cn = vec
    out = []
    out += ['ЦЗ'] * cz
    out += ['ЛЗ', 'ПЗ'] * (fz // 2) + (['ЛЗ'] if fz % 2 else [])
    out += ['ОПЗ'] * opz + ['ЦПЗ'] * cpz
    out += ['ЛПЗ', 'ППЗ'] * (fp // 2) + (['ЛПЗ'] if fp % 2 else [])
    out += ['АПЗ'] * apz + ['ОФ'] * of + ['ЦН'] * cn

    if len(out) > 10:
        out = out[:10]
    while len(out) < 10:
        out.append('ЦПЗ')
    return out

# =========================================================
# 5. ДОБИВКА ФАНТОМАМИ
# =========================================================
def ensure_goalkeeper(team: pd.DataFrame, penalty: float = 0.5) -> pd.DataFrame:
    if len(team) == 0 or (team['позиция'] == 'В').any():
        return team

    field_players = team[team['позиция'] != 'Т']
    if len(field_players) == 0:
        return team

    avg_or = float(field_players['ОР'].mean())
    phantom_rating = avg_or * penalty
    meta = field_players.iloc[0]

    phantom_data = {
        'Имя': f'{PHANTOM_NAME} (В)',
        'Имя_чистое': f'{PHANTOM_NAME} (В)',
        'позиция': 'В',
        'спец1': 'В',
        'спец2': None,
        'спец3': None,
        'сборная': meta.get('сборная'),
        'клуб': meta.get('клуб'),
        'клуб_название': meta.get('клуб_название'),
        'клуб_страна': meta.get('клуб_страна'),
        'Готовность': 0,
        'Перки': 0,
        'Состояние': 0,
        'ОР': phantom_rating,
    }
    for s in STATS:
        phantom_data[s] = phantom_rating

    phantom = pd.DataFrame([phantom_data])
    base_idx = (team.index.max() + 1) if len(team) else 0
    phantom.index = [base_idx]

    return pd.concat([team, phantom], axis=0)


def augment_with_phantoms(team: pd.DataFrame,
                          max_total: int = 22,
                          penalty: float = 0.5) -> pd.DataFrame:
    if len(team) == 0:
        return team

    team = ensure_goalkeeper(team, penalty=penalty)

    field_players = team[(team['позиция'] != 'Т') & (team['позиция'] != 'В')]
    if len(field_players) == 0:
        field_players = team[team['позиция'] != 'Т']

    avg_or = float(field_players['ОР'].mean())
    phantom_rating = avg_or * penalty

    needed = max(0, max_total - len(team))
    if needed == 0:
        return team

    meta = field_players.iloc[0]
    rows = []
    for k in range(needed):
        phantom_data = {
            'Имя': f'{PHANTOM_NAME} {k + 1}',
            'Имя_чистое': f'{PHANTOM_NAME} {k + 1}',
            'позиция': 'П',
            'спец1': 'ЦПЗ',
            'спец2': None,
            'спец3': None,
            'сборная': meta.get('сборная'),
            'клуб': meta.get('клуб'),
            'клуб_название': meta.get('клуб_название'),
            'клуб_страна': meta.get('клуб_страна'),
            'Готовность': 0,
            'Перки': 0,
            'Состояние': 0,
            'ОР': phantom_rating,
        }
        for s in STATS:
            phantom_data[s] = phantom_rating
        rows.append(phantom_data)

    phantom_df = pd.DataFrame(rows)
    base_idx = (team.index.max() + 1) if len(team) else 0
    phantom_df.index = range(base_idx, base_idx + len(phantom_df))

    return pd.concat([team, phantom_df], axis=0)

def pick_lineup(players: pd.DataFrame, schema_vec, seed_val=None):
    if seed_val is not None:
        np.random.seed(seed_val)

    positions = schema_to_positions(schema_vec)
    N = len(players)

    lineup = {}
    used = set()

    pos_arr = players['позиция'].values
    or_arr = players['ОР'].astype(float).values

    gk_indices = np.where(pos_arr == 'В')[0]
    if len(gk_indices) > 0:
        best_gk_i = gk_indices[np.argmax(or_arr[gk_indices])]
        gk_best = players.iloc[best_gk_i]
        lineup['В'] = [gk_best]
        used.add(gk_best.name)

    # Предвычисляем базовый рейтинг с готовностью один раз на всех игроков (векторно)
    base_means = players[STATS].astype(float).values.mean(axis=1)
    ready_arr = players['Готовность'].astype(float).values / 100.0
    base_with_ready = base_means * (1.0 + ready_arr)

    # Считаем матрицу штрафов по уникальным позициям схемы
    unique_pos = list(set(positions))
    pen_map = {}
    for upos in unique_pos:
        pen_map[upos] = np.array([position_penalty(players.iloc[i], upos) for i in range(N)])

    R = np.zeros((N, len(positions)))
    for j, pos in enumerate(positions):
        R[:, j] = base_with_ready * (1.0 - pen_map[pos])

    pos_to_orig = {i: players.index[i] for i in range(N)}
    orig_to_pos = {v: k for k, v in pos_to_orig.items()}
    used_pos_idx = {orig_to_pos[idx] for idx in used if idx in orig_to_pos}

    is_phantom = np.array([str(x).startswith('Н.И.') for x in players['Имя_чистое']], dtype=bool)

    R = R * np.where(is_phantom[:, None], 0.7, 1.0)

    real_mask = ~is_phantom
    cnts = (R[real_mask, :] > 0).sum(axis=0)
    order = np.argsort(cnts).tolist()

    valid_field_mask = np.array([
        (i not in used_pos_idx) and (pos_arr[i] not in ('В', 'Т'))
        for i in range(N)
    ])

    chosen = {}
    taken_players = set()
    for j in order:
        avail = [i for i in range(N) if valid_field_mask[i] and i not in taken_players]
        if not avail:
            break
        scores = R[avail, j]
        mx = scores.max()
        tops = [i for i, s in zip(avail, scores) if abs(s - mx) < 1e-9]
        pick_i = int(np.random.choice(tops))
        chosen[j] = pick_i
        taken_players.add(pick_i)

    improved = True
    keys = list(chosen.keys())
    while improved:
        improved = False
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                j1, j2 = keys[a], keys[b]
                i1, i2 = chosen[j1], chosen[j2]
                if R[i1, j1] + R[i2, j2] < R[i1, j2] + R[i2, j1] - 1e-9:
                    chosen[j1], chosen[j2] = i2, i1
                    improved = True

    if len(chosen) > 10:
        sorted_j = sorted(chosen.keys(), key=lambda j: -R[chosen[j], j])[:10]
        chosen = {j: chosen[j] for j in sorted_j}

    for j, i in chosen.items():
        orig_idx = pos_to_orig[i]
        pos = positions[j]
        player = players.loc[orig_idx]
        lineup.setdefault(pos, []).append(player)
        used.add(orig_idx)

    total = 0.0
    for pos, plist in lineup.items():
        for pl in plist:
            if pos == 'В':
                total += float(pl['ОР'])
            else:
                total += effective_rating(pl, pos)

    return lineup, total, used


# =========================================================
# 7. СКАМЕЙКА
# =========================================================
def pick_bench(players: pd.DataFrame, schema_vec, used_idx, max_bench=10):
    positions = schema_to_positions(schema_vec)

    rest = players.drop(index=list(used_idx), errors='ignore').copy()
    rest = rest[rest['позиция'] != 'Т']
    rest_no_gk = rest[rest['позиция'] != 'В'].copy()

    real_mask = ~rest_no_gk['Имя_чистое'].astype(str).str.startswith('Н.И.')
    real_players = rest_no_gk[real_mask].copy()
    phantoms = rest_no_gk[~real_mask].copy()

    bench = []
    bench_idx = set()

    for pos in sorted(set(positions)):
        cand = real_players[~real_players.index.isin(bench_idx)]
        if len(cand) == 0:
            break
        cand = cand.copy()
        cand['score'] = cand.apply(lambda r: effective_rating(r, pos), axis=1)
        best = cand.sort_values('score', ascending=False).iloc[0]
        bench.append((pos, best))
        bench_idx.add(best.name)
        if len(bench) >= max_bench:
            break

    rest2 = real_players[~real_players.index.isin(bench_idx)].copy()
    rest2 = rest2.sort_values('ОР', ascending=False)
    for _, p in rest2.iterrows():
        if len(bench) >= max_bench:
            break
        real_pos = p.get('спец1') or p.get('позиция') or '—'
        bench.append((str(real_pos), p))

    if len(bench) < 5 and len(phantoms) > 0:
        ph_sorted = phantoms.sort_values('ОР', ascending=False).head(3)
        for _, p in ph_sorted.iterrows():
            if len(bench) >= max_bench:
                break
            real_pos = p.get('спец1') or p.get('позиция') or '—'
            bench.append((str(real_pos), p))

    coach_df = players[players['позиция'] == 'Т']
    coach = coach_df.sort_values('ОР', ascending=False).iloc[0] if len(coach_df) else None

    return bench, coach

# =========================================================
# 8. АВТО-ПОДБОР СХЕМЫ
# =========================================================
def pick_best_schema(players: pd.DataFrame, schemas: dict):
    results = {}
    for name, vec in schemas.items():
        _, total, _ = pick_lineup(players, vec)
        results[name] = total
    if not results:
        return None, {}
    best_val = max(results.values())
    tops = [k for k, v in results.items() if abs(v - best_val) < 1e-9]
    return choice(tops), results

# =========================================================
# 9. УТИЛИТЫ
# =========================================================
def get_team(frame: pd.DataFrame, kind: str, name: str) -> pd.DataFrame:
    if kind == 'сборная':
        return frame[frame['сборная'] == name].copy()
    if kind == 'клуб':
        return frame[frame['клуб_название'] == name].copy()
    raise ValueError(kind)

def perk_display(perk_value):
    try:
        p = int(perk_value)
    except Exception:
        return ''
    if p == 0:
        return ''
    return f'★{p}'

# =========================================================
# ТРЕНЕРСКОЕ СООТВЕТСТВИЕ
# =========================================================
F_MAX = 0.25

def _dominant_idx(player):
    vals = [float(player[s]) for s in STATS]
    return int(np.argmax(vals))

def coach_profile(coach):
    if coach is None:
        return None
    return {s: F_MAX * (float(coach[s]) / 100.0) for s in STATS}

def apply_coach(player, prof):
    base = {s: float(player[s]) for s in STATS}
    if prof is None:
        return base
    dom_i = _dominant_idx(player)
    boost = prof[STATS[dom_i]]
    return {s: base[s] * (1.0 + boost) for i, s in enumerate(STATS)}

def apply_coach_to_team(team: pd.DataFrame, coach) -> pd.DataFrame:
    prof = coach_profile(coach)
    if prof is None:
        return team.copy()

    out = team.copy()

    for s in STATS:
        out[f'{s}_база'] = out[s].astype(float)
    for s in STATS:
        out[s] = out[s].astype(float)
    out['ОР'] = out['ОР'].astype(float)

    field_mask = out['позиция'] != 'Т'
    field = out.loc[field_mask, STATS]

    dom_idx = field.values.argmax(axis=1)
    boost = np.array([prof[STATS[i]] for i in dom_idx])

    eff = field.values.copy()
    for i in range(len(STATS)):
        m = dom_idx != i
        eff[m, i] = field.values[m, i] * (1.0 + boost[m])

    out.loc[field_mask, STATS] = eff
    out['Тренер_буст'] = 0.0
    out.loc[field_mask, 'Тренер_буст'] = boost

    ready = out['Готовность'].astype(float) / 100.0
    out['ОР_эфф'] = out['ОР'].astype(float)
    out.loc[field_mask, 'ОР_эфф'] = eff.mean(axis=1) * (1.0 + ready[field_mask])

    return out

