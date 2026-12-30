# main.py
import json
import sys
import numpy as np
import pandas as pd
from random import choice, random, seed
from itertools import product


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
_SCHEMAS_CACHE = None

def generate_schemas():
    global _SCHEMAS_CACHE
    if _SCHEMAS_CACHE is not None:
        return _SCHEMAS_CACHE

    schemas = {}
    ranges = (
        (2, 3),        # ЦЗ: только 2 или 3 (никаких 1 ЦЗ!)
        (0, 2),        # КЗ (ЛЗ+ПЗ): 0 или 2
        range(0, 3),   # ОПЗ: от 0 до 2
        range(0, 5),   # ЦПЗ: от 0 до 4
        (0, 2),        # КПЗ (ЛПЗ+ППЗ): 0 или 2
        range(0, 3),   # АПЗ: от 0 до 2
        range(0, 3),   # ОФ: от 0 до 2
        range(1, 4),   # ЦН: от 1 до 3
    )

    for vec in product(*ranges):
        if sum(vec) != 10:
            continue

        cz, kz, opz, cpz, kpz, apz, of, cn = vec
        n_def = cz + kz
        n_mid = opz + cpz + kpz + apz
        n_att = of + cn

        # Базовые рамки линий
        if not (3 <= n_def <= 5 and 3 <= n_mid <= 6 and 1 <= n_att <= 3):
            continue
        # В центре поля всегда должен быть хотя бы 1 опорник или центральный полузащитник
        if (opz + cpz) == 0:
            continue
        # Если нет крайних защитников (3 ЦЗ), обязаны быть крайние полузащитники (2 КПЗ)
        if kz == 0 and kpz == 0:
            continue
        # Не больше 2 игроков на одной центральной оси (чтобы не было 2 ОПЗ + 3 ЦПЗ + 2 АПЗ)
        if (opz + cpz + apz) > 4:
            continue

        def_parts = [f"{cz}ЦЗ"] + ([f"{kz}КЗ"] if kz else [])
        mid_parts = (
            ([f"{opz}ОП"] if opz else []) +
            ([f"{cpz}ЦП"] if cpz else []) +
            ([f"{kpz}КП"] if kpz else []) +
            ([f"{apz}АП"] if apz else [])
        )
        att_parts = (
            ([f"{of}ОФ"] if of else []) +
            ([f"{cn}ЦН"] if cn else [])
        )

        base_code = f"{n_def}-{n_mid}-{n_att}"
        detail = f"{' '.join(def_parts)} | {' '.join(mid_parts)} | {' '.join(att_parts)}"
        schemas[f"{base_code} ({detail})"] = list(vec)

    _SCHEMAS_CACHE = schemas
    return schemas



def load_schemas(path=None):
    return generate_schemas()


def pick_best_schema(players: pd.DataFrame, schemas: dict):
    """Быстрый перебор всех схем за счёт однократного расчёта матрицы рейтингов команды."""
    field_df = players[~players['позиция'].isin(['В', 'Т'])].copy()
    if len(field_df) == 0:
        first_name = next(iter(schemas))
        return first_name, 0.0

    N = len(field_df)
    if 'ОР_эфф' in field_df.columns:
        eff_or = field_df['ОР_эфф'].astype(float).values
    else:
        eff_or = field_df[STATS].astype(float).values.mean(axis=1) * (1.0 + field_df['Готовность'].astype(float).values / 100.0)

    is_phantom = np.array([str(x).startswith('Н.И.') for x in field_df['Имя_чистое']], dtype=bool)
    phantom_mult = np.where(is_phantom, 0.7, 1.0)

    # Учитываем штраф перка 16 и бонусы элитных перков так же, как в pick_lineup
    perk_bonus = np.zeros(N)
    for i in range(N):
        for pk in _parse_perks(field_df.iloc[i].get('Перки')):
            if pk == 16:
                perk_bonus[i] -= 7.5
            elif pk in (10, 13, 14):
                perk_bonus[i] += 6.0
            elif pk in (1, 6, 7, 8, 20, 21, 24, 29, 30):
                perk_bonus[i] += 3.5
            elif pk > 0:
                perk_bonus[i] += 2.0

    # Предвычисляем рейтинг каждого полевого игрока на каждую из 10 полевых ролей ОДИН РАЗ
    field_roles = ['ЦЗ', 'ЛЗ', 'ПЗ', 'ОПЗ', 'ЦПЗ', 'ЛПЗ', 'ППЗ', 'АПЗ', 'ОФ', 'ЦН']
    role_to_idx = {r: idx for idx, r in enumerate(field_roles)}
    score_matrix = np.zeros((N, len(field_roles)))

    records = field_df.to_dict('records')
    for r_idx, role in enumerate(field_roles):
        pens = np.array([position_penalty(rec, role) for rec in records])
        score_matrix[:, r_idx] = np.maximum(0.0, eff_or * (1.0 - pens) + perk_bonus) * phantom_mult


    best_name = None
    best_total = -1e9

    for name, vec in schemas.items():
        positions = schema_to_positions(vec)
        col_indices = [role_to_idx[p] for p in positions if p in role_to_idx]
        if not col_indices:
            continue

        sub_mat = score_matrix[:, col_indices]
        n_slots = sub_mat.shape[1]

        # Быстрое назначение игроков на слоты на чистом numpy
        used_rows = set()
        chosen = {}
        # Сортируем слоты от самых дефицитных к массовым
        slot_order = np.argsort((sub_mat > 0).sum(axis=0))
        for s_idx in slot_order:
            col_vals = sub_mat[:, s_idx]
            best_r = -1
            best_v = -1e9
            for r_idx in range(N):
                if r_idx not in used_rows and col_vals[r_idx] > best_v:
                    best_v = col_vals[r_idx]
                    best_r = r_idx
            if best_r != -1:
                chosen[s_idx] = best_r
                used_rows.add(best_r)

        # Короткая 2-opt доводка пар для максимума суммы
        keys = list(chosen.keys())
        improved = True
        while improved:
            improved = False
            for a in range(len(keys)):
                for b in range(a + 1, len(keys)):
                    s1, s2 = keys[a], keys[b]
                    r1, r2 = chosen[s1], chosen[s2]
                    if sub_mat[r1, s1] + sub_mat[r2, s2] < sub_mat[r1, s2] + sub_mat[r2, s1] - 1e-9:
                        chosen[s1], chosen[s2] = r2, r1
                        improved = True

        total = float(sum(sub_mat[r_idx, s_idx] for s_idx, r_idx in chosen.items()))

        if total > best_total:
            best_total = total
            best_name = name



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

# =========================================================
# 6. ПОДБОР СОСТАВА ПО ОР_ЭФФ (С УЧЁТОМ ТРЕНЕРА, ГОТОВНОСТИ И ПЕРКА 16)
# =========================================================
def pick_lineup(players: pd.DataFrame, schema_vec, seed_val=None):
    if seed_val is not None:
        np.random.seed(seed_val)

    positions = schema_to_positions(schema_vec)
    N = len(players)
    records = players.to_dict('records')  # <-- Конвертируем таблицу в быстрый список словарей один раз

    lineup = {}
    used = set()

    pos_arr = players['позиция'].values

    if 'ОР_эфф' in players.columns:
        eff_or_arr = players['ОР_эфф'].astype(float).values
    else:
        base_means = players[STATS].astype(float).values.mean(axis=1)
        ready_arr = players['Готовность'].astype(float).values / 100.0
        eff_or_arr = base_means * (1.0 + ready_arr)

    # 1. Считаем бонусы/штрафы перков через быстрый records[i] вместо players.iloc[i]
    perk_priority_bonus = np.zeros(N)
    for i in range(N):
        p_list = _parse_perks(records[i].get('Перки'))
        for pk in p_list:
            if pk == 16:
                perk_priority_bonus[i] -= 7.5
            elif pk in (10, 13, 14):
                perk_priority_bonus[i] += 6.0
            elif pk in (1, 6, 7, 8, 20, 21, 24, 29, 30):
                perk_priority_bonus[i] += 3.5
            elif pk > 0:
                perk_priority_bonus[i] += 2.0

    # 2. Выбор вратаря
    gk_indices = np.where(pos_arr == 'В')[0]
    if len(gk_indices) > 0:
        gk_scores = eff_or_arr[gk_indices] + perk_priority_bonus[gk_indices]
        best_gk_i = gk_indices[np.argmax(gk_scores)]
        gk_best = players.iloc[best_gk_i]
        lineup['В'] = [gk_best]
        used.add(gk_best.name)

    # 3. Считаем штрафы позиций через быстрый records[i]
    unique_pos = list(set(positions))
    pen_map = {}
    for upos in unique_pos:
        pen_map[upos] = np.array([position_penalty(records[i], upos) for i in range(N)])


    R = np.zeros((N, len(positions)))
    for j, pos in enumerate(positions):
        R[:, j] = np.maximum(0.0, eff_or_arr * (1.0 - pen_map[pos]) + perk_priority_bonus)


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

    # 3. Суммарный рейтинг выбранного состава с учётом ценности перков для подбора схемы
    total = 0.0
    for pos, plist in lineup.items():
        for pl in plist:
            base_v = float(pl.get('ОР_эфф', pl['ОР']))
            if pos != 'В':
                base_v *= (1.0 - position_penalty(pl, pos))

            p_bonus = 0.0
            for pk in _parse_perks(pl.get('Перки')):
                if pk in (10, 13, 14):
                    p_bonus += 3.0
                elif pk in (1, 6, 7, 8, 20, 21, 24, 29, 30):
                    p_bonus += 1.8
                elif pk > 0 and pk != 16:
                    p_bonus += 1.0

            total += base_v + p_bonus

    return lineup, total, used



# =========================================================
# 7. СКАМЕЙКА (БАЛАНС ПО ЛИНИЯМ: ВРАТАРЬ + 3 ЗАЩ + 4 ПЗ + 3 НАП)
# =========================================================
def pick_bench(players: pd.DataFrame, schema_vec, used_idx, max_bench=11):
    rest = players.drop(index=list(used_idx), errors='ignore').copy()
    rest = rest[rest['позиция'] != 'Т']

    real_mask = ~rest['Имя_чистое'].astype(str).str.startswith('Н.И.')
    real_players = rest[real_mask].copy()
    phantoms = rest[~real_mask].copy()

    def _bench_priority(row):
        base = float(row.get('ОР_эфф', row.get('ОРЭ', row['ОР'])))
        perks = _parse_perks(row.get('Перки'))
        bonus = 0.0
        if 16 in perks:
            bonus += 10.0
        if any(p in perks for p in (22, 23, 26)) or pd.notna(row.get('спец2')):
            bonus += 3.0
        return base + bonus

    def _native_pos(p):
        sp1 = p.get('спец1')
        return str(sp1).strip() if pd.notna(sp1) and str(sp1).strip() else str(p.get('позиция', '—'))

    bench = []
    picked_indices = set()

    if len(real_players) > 0:
        real_players['_bscore'] = real_players.apply(_bench_priority, axis=1)
        real_players = real_players.sort_values('_bscore', ascending=False)

        # 1. Резервный вратарь (1 место)
        gks = real_players[real_players['позиция'] == 'В']
        if len(gks) > 0:
            gk_sub = gks.iloc[0]
            bench.append(('В', gk_sub))
            picked_indices.add(gk_sub.name)

        field_real = real_players[real_players['позиция'] != 'В']

        # Квоты по линиям: 3 защитника, 4 полузащитника, 3 нападающих
        quotas = [
            ('DEF', 3),
            ('MID', 4),
            ('ATT', 3),
        ]

        for grp, limit in quotas:
            cnt = 0
            for idx, p in field_real.iterrows():
                if idx in picked_indices:
                    continue
                p_grp = POS_TO_GROUP.get(p.get('позиция'), 'MID')
                if p_grp == grp:
                    bench.append((_native_pos(p), p))
                    picked_indices.add(idx)
                    cnt += 1
                    if cnt >= limit:
                        break

        # Если в какой-то линии не хватило игроков (например, в клубе всего 2 нападающих),
        # добиваем оставшиеся слоты до max_bench лучшими из оставшихся полевых игроков
        for idx, p in field_real.iterrows():
            if len(bench) >= max_bench:
                break
            if idx not in picked_indices:
                bench.append((_native_pos(p), p))
                picked_indices.add(idx)

    # Если реальных запасных меньше 6, добиваем фантомами разных линий
    if len(bench) < 6 and len(phantoms) > 0:
        ph_sorted = phantoms.sort_values('ОР', ascending=False).head(6 - len(bench))
        for _, p in ph_sorted.iterrows():
            bench.append((_native_pos(p), p))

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

