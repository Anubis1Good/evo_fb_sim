# match_sim.py
import numpy as np
from random import random, choice, randint, shuffle
import copy
import main as M

# =========================================================
# CONFIG — ВСЕ КОЭФФИЦИЕНТЫ В ОДНОМ МЕСТЕ
# =========================================================
CONFIG = {
    'home_strength_bonus': 0.10,
    'legendary_match_chance': 0.05,
    'legendary_match_mult': 1.50,

    # Вероятности случайных условий матча
    'env_modifier_chance': 0.30,
    'team_modifier_chance': 0.32,
    'player_modifier_chance': 0.25,

    'fatigue_threshold': 45,
    'injury_chance': 0.03,
    'max_subs': 5,

    'assist_chance': 0.75,
    'penalty_goal_base': 0.78,
    'penalty_from_foul': 0.022,
    'fk_goal_base': 0.05,
    'yellow_from_foul': 0.14,
    'red_from_foul': 0.02,

    'default_n_episodes_per_block': 15,
    'default_home_adv_on': True,
    'default_home_adv_strength': 1.0,
}

# =========================================================
# ПЕРКИ -> МОДИФИКАТОРЫ (СБАЛАНСИРОВАННЫЙ РЕЙТИНГ)
# =========================================================
PERK_MODS = {
    0:  {},
    # --- S-ТИР: ЭЛИТНЫЕ СИСТЕМНЫЕ ПЕРКИ (10, 13, 14) ---
    10: {'all_stats': 0.12, 'pass_': 0.08, 'shot': 0.08, 'dribble': 0.08, 'tackle': 0.08, 'intercept': 0.08, 'aura': 0.10},
    13: {'all_stats': 0.10, 'team_aura': 0.05, 'duel_debuff': 0.10, 'aura': 0.15},
    14: {'all_stats': 0.14, 'dribble': 0.14, 'goal': 0.14, 'pass_': 0.14, 'tackle': 0.12},

    # --- A-ТИР: КЛЮЧЕВЫЕ РОЛЕВЫЕ ПЕРКИ (6, 7, 8 И ОСТАЛЬНЫЕ) ---
    6:  {'header': 0.25, 'dribble': 0.15, 'foul_draw': 0.15},                  # Воздушный таран (навесы + корпус + фолы)
    7:  {'goal': 0.20, 'shot': 0.12, 'poacher': 0.22},                         # Бомбардир (завершение в штрафной)
    8:  {'assist': 0.25, 'pass_': 0.18, 'playmaker': 0.20},                    # Ассистент (голевые передачи)

    1:  {'shot': 0.24, 'goal': 0.06, 'range': 0.25},                           # Пушечный дальний удар
    21: {'shot': 0.10, 'goal': 0.18, 'range': 0.25},                           # Прицельный дальний удар
    2:  {'shot': 0.08, 'goal': 0.16},                                          # Завершитель атак
    3:  {'dribble': 0.20},                                                     # Дриблёр
    4:  {'dribble': 0.14, 'shot': 0.08},                                       # Технарь
    5:  {'shot': 0.10, 'goal': 0.10, 'dribble': 0.08},                         # Универсальный форвард
    9:  {'goal': 0.12, 'pass_': 0.12, 'assist': 0.12},                         # Форвард-комбинатор
    11: {'tackle': 0.14, 'card': 0.10, 'injury_inflict': 0.14},                # Жёсткий отбор + травмы сопернику
    12: {'chaos_min': -0.15, 'chaos_max': 0.25},                               # Непредсказуемый джокер
    15: {'pass_': 0.12, 'dribble': 0.08, 'shot': 0.14},                        # Атакующий диспетчер
    16: {'super_sub': 0.25},                                                   # Суперзамена
    17: {'assist': 0.16, 'pass_': 0.12},                                       # Тонкий пас
    18: {'intercept': 0.18, 'tackle': 0.12},                                   # Перехватчик
    19: {'dribble': 0.12, 'pass_': 0.10, 'penalty_earn': 0.15},                # Провокатор в штрафной
    20: {'rebound': 0.30},                                                     # Король добиваний
    22: {'pass_': 0.15},                                                       # Универсальный полузащитник
    23: {'dribble': 0.14, 'speed': 0.12},                                      # Фланговый универсал
    24: {'pass_': 0.22, 'assist': 0.14},                                       # Плеймейкер
    25: {'chaos_min': -0.25, 'chaos_max': 0.40},                               # Безумный хаос
    26: {'tackle': 0.14, 'intercept': 0.08},                                   # Центральный волнорез
    27: {'tackle': 0.20},                                                      # Мастер подкатов
    28: {'offside_trap': 0.24},                                                # Офсайдная ловушка
    29: {'set_piece_save': 0.32},                                              # Вратарь: мастер пенальти и штрафных
    30: {'sweeper_gk': 0.28},                                                  # Вратарь-чистильщик (выход 1-на-1)
    31: {'gk_playmaker': 0.18},                                                # Вратарь-распасовщик (ассисты/предассисты)
}

# =========================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =========================================================
def _parse_perks(v):
    if v is None:
        return []
    try:
        if isinstance(v, float) and np.isnan(v):
            return []
    except Exception:
        pass
    if v == 0:
        return []
    return [int(x) for x in str(v).split(',') if x.strip().isdigit()]

def _perk_sum(perks, key):
    return sum(PERK_MODS.get(p, {}).get(key, 0.0) for p in perks)

def _fatigue_mult(fatigue):
    return float(np.clip(1.0 - (fatigue / 100.0) ** 1.3, 0.55, 1.0))

def _ready_mult(player):
    return 1.0 + float(player.get('Готовность', 0)) / 100.0

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -15, 15)))

def _weighted_choice(candidates, weights):
    if not candidates:
        return None
    total = sum(weights)
    if total <= 0:
        return choice(candidates)
    r = random() * total
    acc = 0.0
    for c, w in zip(candidates, weights):
        acc += w
        if acc >= r:
            return c
    return candidates[-1]

def _roll_match_modifiers(lineup_home, lineup_away):
    """Генерирует погоду/судью, командные баффы/дебаффы и моменты славы/провала игроков."""
    mods = {
        'env': None,
        'home_team': None,
        'away_team': None,
        'players': [],
        'legendary_team': None,
    }

    if random() < CONFIG['env_modifier_chance']:
        env_pool = [
            {'code': 'rain', 'title': '🌧 Ливень и вязкое поле', 'type': 'info',
             'desc': 'Меньше моментов (-25%), ниже точность дриблинга, но чаще дальние удары.'},
            {'code': 'wind', 'title': '🌫 Сильный ветер и туман', 'type': 'info',
             'desc': 'Сложнее точно пасовать и бить (-20%), вратарям тяжелее брать дальние удары.'},
            {'code': 'heat', 'title': '☀️ Аномальная жара', 'type': 'warning',
             'desc': 'Игроки устают в 1.5 раза быстрее — критически важны замены во втором тайме.'},
            {'code': 'strict_ref', 'title': '🟥 Строгий арбитр', 'type': 'warning',
             'desc': 'Карточки за фолы выдаются в 2 раза чаще, выше шанс пенальти.'},
            {'code': 'soft_ref', 'title': '🟢 Либеральный судья', 'type': 'info',
             'desc': 'Арбитр даёт бороться — карточки выдаются крайне редко.'},
        ]
        mods['env'] = choice(env_pool)

    if random() < CONFIG['legendary_match_chance']:
        lt = choice(['home', 'away'])
        mods['legendary_team'] = lt
        mods[f'{lt}_team'] = {
            'code': 'legendary', 'title': '🌟 ЛЕГЕНДАРНЫЙ МАТЧ (+50%)', 'type': 'success',
            'desc': 'Команда играет на пределе возможностей — все характеристики увеличены на 50%!'
        }
    else:
        team_pool = [
            {'code': 'super_mot', 'title': '🔥 Супермотивация (+30%)', 'type': 'success',
             'desc': 'Бешеный настрой: +30% ко всем характеристикам игроков.'},
            {'code': 'anti_mot', 'title': '🪫 Антимотивация (-25%)', 'type': 'error',
             'desc': 'Недооценка соперника и выгорание: -25% ко всем характеристикам.'},
            {'code': 'blind_shot', 'title': '🎯 Прицел сбился: Мазилы (-50% точности)', 'type': 'error',
             'desc': 'Мяч упорно не идёт в створ: точность ударов снижена вдвое.'},
            {'code': 'gk_god', 'title': '🧤 Кураж вратаря (+40%)', 'type': 'success',
             'desc': 'Голкипер поймал кураж: +40% к рейтингу и спасениям.'},
            {'code': 'bus', 'title': '🚌 Глухой автобус в штрафной', 'type': 'info',
             'desc': 'Команда зацементировала штрафную: +30% к защите и вратарю, но -30% к атаке'},
            {'code': 'leaky_def', 'title': '🧀 Дырявая оборона (-25% защиты)', 'type': 'error',
             'desc': 'Защитники постоянно теряют позицию: -25% к отбору и тактике обороны.'},
        ]
        for side in ('home', 'away'):
            if random() < CONFIG['team_modifier_chance']:
                mods[f'{side}_team'] = choice(team_pool)

    all_starters = []
    for pos, plist in lineup_home.items():
        for p in plist:
            all_starters.append(('home', pos, p))
    for pos, plist in lineup_away.items():
        for p in plist:
            all_starters.append(('away', pos, p))

    if all_starters and random() < CONFIG['player_modifier_chance']:
        n_lucky = 1 if random() < 0.7 else 2
        shuffle(all_starters)
        for side, pos, p in all_starters[:n_lucky]:
            if random() < 0.55:
                mods['players'].append({
                    'team': side, 'name': p['Имя_чистое'], 'pos': pos,
                    'code': 'glory', 'title': '⚡ Момент славы (+50%)', 'mult': 1.50
                })
            else:
                mods['players'].append({
                    'team': side, 'name': p['Имя_чистое'], 'pos': pos,
                    'code': 'flop', 'title': '💀 Полный провал (-60%)', 'mult': 0.40
                })

    return mods

# =========================================================
# СИМУЛЯЦИЯ МАТЧА
# =========================================================
def simulate_match(lineup_home, coach_home,
                   lineup_away, coach_away,
                   bench_home=None, bench_away=None,
                   seed_val=None,
                   n_episodes_per_block=None,
                   home_adv_on=None,
                   home_adv_strength=None,
                   max_substitutions=None):
    if seed_val is not None:
        np.random.seed(seed_val)

    lineup_home = copy.deepcopy(lineup_home)
    lineup_away = copy.deepcopy(lineup_away)
    bench_home = copy.deepcopy(bench_home) if bench_home else []
    bench_away = copy.deepcopy(bench_away) if bench_away else []

    n_episodes_per_block = n_episodes_per_block or CONFIG['default_n_episodes_per_block']
    if home_adv_on is None:
        home_adv_on = CONFIG['default_home_adv_on']
    if home_adv_strength is None:
        home_adv_strength = CONFIG['default_home_adv_strength']
    if max_substitutions is None:
        max_substitutions = CONFIG['max_subs']

    mods = _roll_match_modifiers(lineup_home, lineup_away)
    env_code = mods['env']['code'] if mods['env'] else None
    tmod_code = {
        'home': mods['home_team']['code'] if mods['home_team'] else None,
        'away': mods['away_team']['code'] if mods['away_team'] else None,
    }
    player_mod_map = {pm['name']: pm for pm in mods['players']}

    home_adv_mult = (1.0 + CONFIG['home_strength_bonus'] * home_adv_strength) if home_adv_on else 1.0

    def get_team_base_mult(side):
        m = home_adv_mult if side == 'home' else 1.0
        c = tmod_code[side]
        if c == 'legendary':
            m *= CONFIG['legendary_match_mult']
        elif c == 'super_mot':
            m *= 1.30
        elif c == 'anti_mot':
            m *= 0.75
        return m

    team_mult = {
        'home': get_team_base_mult('home'),
        'away': get_team_base_mult('away'),
    }
    def _detect_tactic_style(lineup):
        # Веса каждой позиции: (Защита, Центр/Связка, Атака)
        pos_weights = {
            'ЦЗ':  (1.0, 0.0, 0.0),
            'ЛЗ':  (0.8, 0.2, 0.1),
            'ПЗ':  (0.8, 0.2, 0.1),
            'ОПЗ': (0.5, 0.7, 0.1),
            'ЦПЗ': (0.2, 1.0, 0.2),
            'ЛПЗ': (0.1, 0.7, 0.35),
            'ППЗ': (0.1, 0.7, 0.35),
            'АПЗ': (0.0, 0.6, 0.7),
            'ОФ':  (0.0, 0.3, 0.8),
            'ЦН':  (0.0, 0.0, 1.0),
        }

        w_def = w_mid = w_att = 0.0
        for pos, plist in lineup.items():
            cnt = len(plist)
            if cnt > 0 and pos in pos_weights:
                wd, wm, wa = pos_weights[pos]
                w_def += wd * cnt
                w_mid += wm * cnt
                w_att += wa * cnt

        w_def = round(w_def, 2)
        w_mid = round(w_mid, 2)
        w_att = round(w_att, 2)

        # 1. Оборона и контратаки:
        # либо плотный "автобус" в 5 защитников (w_def >= 5.2), либо защита при пустой связке (w_mid <= 2.9)
        is_bus = (w_def >= 5.2 and (w_def - w_att) >= 1.6)
        is_counter_gap = (w_def >= 4.8 and w_mid <= 2.9 and (w_def - w_att) >= 1.2)
        if is_bus or is_counter_gap:
            return 'defensive', '🛡 Оборона и контратаки'

        # 2. Тотальная атака: высокий вес атаки при слабой страховке сзади
        if w_att >= 4.0 and (w_att - w_def) >= 0.5:
            return 'attacking', '⚔️ Тотальная атака'

        # 3. Контроль центра: только насыщенная средняя линия из 5+ полузащитников
        n_mid_players = sum(len(lineup.get(p, [])) for p in ('ОПЗ', 'ЦПЗ', 'ЛПЗ', 'ППЗ', 'АПЗ'))
        if w_mid >= 4.5 and n_mid_players >= 5:
            return 'possession', '🎯 Контроль центра'


        # 4. Сбалансированный стиль
        return 'balanced', '⚖️ Сбалансированный стиль'




    style_h, style_label_h = _detect_tactic_style(lineup_home)
    style_a, style_label_a = _detect_tactic_style(lineup_away)
    tactic_style = {'home': style_h, 'away': style_a}
    counter_attack_side = {'active': None}

    fatigue = {}
    yellow_cards = {}
    active_subs = {'home': set(), 'away': set()}
    player_stats = {}

    def _team_aura_bonus(side):
        """Считает командный бонус от перка 13 (Великая аура) на поле (макс. +10%)."""
        l_curr = lineup_home if side == 'home' else lineup_away
        bonus = 0.0
        for plist in l_curr.values():
            for pl in plist:
                bonus += _perk_sum(_parse_perks(pl.get('Перки')), 'team_aura')
        return min(0.10, bonus)

    def eff_stat(player, stat, side, opponent_player=None):
        name = player['Имя_чистое']
        base = float(player.get(stat, 50.0))
        f = fatigue.get(name, 0.0)
        ready = 1.0 if stat == 'ОР_эфф' else _ready_mult(player)
        mult = ready * _fatigue_mult(f) * team_mult[side]

        perks = _parse_perks(player.get('Перки'))
        # Элитный бонус ко всем статам (перки 10, 13, 14)
        mult *= (1.0 + _perk_sum(perks, 'all_stats'))
        # Командная аура от лидеров с перком 13
        mult *= (1.0 + _team_aura_bonus(side))

        # Перки 12 и 25 (непредсказуемый разброс в эпизоде)
        c_min = _perk_sum(perks, 'chaos_min')
        c_max = _perk_sum(perks, 'chaos_max')
        if c_min != 0.0 or c_max != 0.0:
            mult *= (1.0 + float(np.random.uniform(c_min, c_max)))

        # Скорость и игра головой от профильных перков
        if stat == 'Скорость':
            mult *= (1.0 + _perk_sum(perks, 'speed'))
        elif stat == 'Верх':
            mult *= (1.0 + _perk_sum(perks, 'header'))

        # Дебафф на соперника в личной дуэли от перка 13
        if opponent_player is not None:
            opp_perks = _parse_perks(opponent_player.get('Перки'))
            debuff = _perk_sum(opp_perks, 'duel_debuff')
            if debuff > 0:
                mult *= (1.0 - min(0.20, debuff))

        # Суперзамена (перк 16)
        if name in active_subs[side] and 16 in perks:
            mult *= (1.0 + _perk_sum(perks, 'super_sub'))

        # Индивидуальный момент славы / полный провал
        if name in player_mod_map:
            mult *= player_mod_map[name]['mult']

        # Командные тактические модификаторы
        tc = tmod_code[side]
        if tc == 'bus':
            if stat in ('Отбор', 'Верх', 'Тактика'):
                mult *= 1.30
            elif stat in ('Удар', 'Скорость', 'Пас'):
                mult *= 0.70
            elif stat == 'ОР_эфф' and player.get('позиция') == 'В':
                mult *= 1.30
        elif tc == 'leaky_def':
            if stat in ('Отбор', 'Тактика') and player.get('позиция') in ('З', 'П'):
                mult *= 0.75
        elif tc == 'gk_god' and player.get('позиция') == 'В':
            mult *= 1.40
        # Тактическое влияние выбранной схемы (у каждого спецстиля есть и бафф, и дебафф)
        ts = tactic_style[side]
        if ts == 'defensive':
            if stat in ('Отбор', 'Верх'):
                mult *= 1.10
            elif stat == 'Пас':
                mult *= 0.92
            elif stat == 'Скорость' and counter_attack_side['active'] == side:
                mult *= 1.16  # Ускорение в быстрой контратаке
        elif ts == 'attacking':
            if stat in ('Удар', 'Скорость'):
                mult *= 1.10
            elif stat in ('Отбор', 'Тактика') and player.get('позиция') in ('З', 'П'):
                mult *= 0.90
        elif ts == 'possession':
            if stat == 'Пас':
                mult *= 1.10
            elif stat in ('Скорость', 'Удар'):
                mult *= 0.92  # Медленный розыгрыш, меньше резкости в завершении

        # Если в воротах вынужденно стоит полевой игрок — режем его вратарский рейтинг на 40%
        if stat == 'ОР_эфф' and player.get('позиция') != 'В':
            l_curr = lineup_home if side == 'home' else lineup_away
            if any(g['Имя_чистое'] == name for g in l_curr.get('В', [])):
                mult *= 0.60

        return base * mult

    def calc_lineup_eff_or(lineup, side):
        vals = []
        for pos, plist in lineup.items():
            for p in plist:
                vals.append(eff_stat(p, 'ОР_эфф', side))
        return float(np.mean(vals)) if vals else 60.0

    base_or_home = float(np.mean([float(p['ОР_эфф']) for plist in lineup_home.values() for p in plist]))
    base_or_away = float(np.mean([float(p['ОР_эфф']) for plist in lineup_away.values() for p in plist]))
    eff_or_home_start = calc_lineup_eff_or(lineup_home, 'home')
    eff_or_away_start = calc_lineup_eff_or(lineup_away, 'away')

    def init_player_stat(side, pos, p, sub_in_min=0):
        name = p['Имя_чистое']
        fatigue.setdefault(name, 0.0)
        yellow_cards.setdefault(name, 0)
        if name not in player_stats:
            start_rating = 6.0
            if name in player_mod_map:
                start_rating += 0.8 if player_mod_map[name]['code'] == 'glory' else -0.8
            player_stats[name] = {
                'team': side,
                'pos': pos,
                'played': True,
                'started': 1 if sub_in_min == 0 else 0,
                'subbed_in': 0 if sub_in_min == 0 else 1,
                'sub_in': sub_in_min,
                'sub_out': None,
                'minutes': 0,
                'goals': 0,
                'assists': 0,
                'shots': 0,
                'on_target': 0,
                'passes_ok': 0,
                'passes_fail': 0,
                'dribbles_ok': 0,
                'tackles_ok': 0,
                'saves': 0,
                'goals_conceded': 0,
                'yellow': 0,
                'red': 0,
                'rating': start_rating,
            }

    for pos, plist in lineup_home.items():
        for p in plist:
            init_player_stat('home', pos, p, sub_in_min=0)
    for pos, plist in lineup_away.items():
        for p in plist:
            init_player_stat('away', pos, p, sub_in_min=0)

    events = []
    score = {'home': 0, 'away': 0}
    stats = {
        'home': {'shots': 0, 'on_target': 0, 'corners': 0, 'fouls': 0,
                 'yellow': 0, 'red': 0, 'possession': 0,
                 'penalties': 0, 'free_kicks': 0, 'subs': 0,
                 'goals_from_pen': 0, 'goals_from_fk': 0,
                 'goals_from_corner': 0, 'injuries': 0},
        'away': {'shots': 0, 'on_target': 0, 'corners': 0, 'fouls': 0,
                 'yellow': 0, 'red': 0, 'possession': 0,
                 'penalties': 0, 'free_kicks': 0, 'subs': 0,
                 'goals_from_pen': 0, 'goals_from_fk': 0,
                 'goals_from_corner': 0, 'injuries': 0},
    }
    subs_made = {'home': 0, 'away': 0}
    possession_episodes = {'home': 0, 'away': 0}
    xg_acc = {'home': 0.0, 'away': 0.0}

    # ===================================================
    # УТИЛИТЫ УПРАВЛЕНИЯ ИГРОКАМИ НА ПОЛЕ
    # ===================================================
    def get_all_on_pitch(lineup, include_gk=False):
        res = []
        for pos, plist in lineup.items():
            if not include_gk and pos == 'В':
                continue
            for p in plist:
                res.append((pos, p))
        return res

    def remove_player_from_pitch(lineup, player_name):
        for pos in list(lineup.keys()):
            new_l = [p for p in lineup[pos] if p['Имя_чистое'] != player_name]
            if new_l:
                lineup[pos] = new_l
            else:
                lineup.pop(pos, None)

    def pick_gk(lineup):
        gks = lineup.get('В', [])
        return gks[0] if gks else None

    def pick_by_positions(lineup, pref_positions, fallback_all=True):
        cands = []
        for pos in pref_positions:
            for p in lineup.get(pos, []):
                cands.append((pos, p))
        if not cands and fallback_all:
            cands = get_all_on_pitch(lineup, include_gk=False)
        return cands
    
    def apply_conceded_goal_rating(def_lineup, gk_player, beaten_defender=None):
        if gk_player is not None:
            player_stats[gk_player['Имя_чистое']]['goals_conceded'] += 1
            player_stats[gk_player['Имя_чистое']]['rating'] -= 0.50
        for pos, plist in def_lineup.items():
            if pos in ('ЦЗ', 'ЛЗ', 'ПЗ', 'ОПЗ'):
                for p in plist:
                    player_stats[p['Имя_чистое']]['rating'] -= 0.15
        if beaten_defender is not None:
            player_stats[beaten_defender['Имя_чистое']]['rating'] -= 0.25

    # ===================================================
    # КАРТОЧКИ, ЗАМЕНЫ, ТРАВМЫ
    # ===================================================
    def _handle_gk_red_card(lineup, side, minute):
        """Обрабатывает удаление вратаря: либо выход запасного ГК вместо полевого, либо полевой в рамку."""
        bench = bench_home if side == 'home' else bench_away
        on_pitch_names = {p['Имя_чистое'] for _, p in get_all_on_pitch(lineup, include_gk=True)}
        avail_gks = [pl for _, pl in bench if pl.get('позиция') == 'В' and pl['Имя_чистое'] not in on_pitch_names]
        field_players = get_all_on_pitch(lineup, include_gk=False)

        if subs_made[side] < max_substitutions and avail_gks and field_players:
            # Жертвуем полевым игроком (самым уставшим/слабым), чтобы выпустить резервного вратаря
            sac_pos, sac_pl = min(
                field_players,
                key=lambda x: eff_stat(x[1], 'ОР_эфф', side) - fatigue.get(x[1]['Имя_чистое'], 0.0) * 0.5
            )
            sub_gk = avail_gks[0]

            # Убираем полевого игрока
            player_stats[sac_pl['Имя_чистое']]['sub_out'] = minute
            remove_player_from_pitch(lineup, sac_pl['Имя_чистое'])

            # Выпускаем запасного вратаря
            lineup['В'] = [sub_gk]
            subs_made[side] += 1
            stats[side]['subs'] += 1
            active_subs[side].add(sub_gk['Имя_чистое'])
            init_player_stat(side, 'В', sub_gk, sub_in_min=minute)

            events.append({
                'minute': minute, 'type': 'sub', 'team': side,
                'detail': f"Вынужденная замена после КК вратаря: {sub_gk['Имя_чистое']} (В) вышел вместо {sac_pl['Имя_чистое']}"
            })
        elif field_players:
            # Замен нет — в ворота вынужденно встаёт полевой игрок
            _, field_gk = max(field_players, key=lambda x: eff_stat(x[1], 'ОР_эфф', side))
            remove_player_from_pitch(lineup, field_gk['Имя_чистое'])
            lineup['В'] = [field_gk]
            player_stats[field_gk['Имя_чистое']]['pos'] = 'В (полевой)'
            events.append({
                'minute': minute, 'type': 'sub', 'team': side,
                'detail': f"Замен нет! Полевой игрок {field_gk['Имя_чистое']} вынужденно встал в ворота"
            })

    def _rebalance_defense_after_red(lineup, side, minute):
        """Если после удаления осталось меньше 3 защитников — меняет форварда/хавбека на защитника со скамейки."""
        def_on_pitch = get_all_on_pitch(lineup, include_gk=False)
        cur_defs = [x for x in def_on_pitch if x[0] in ('ЦЗ', 'ЛЗ', 'ПЗ')]
        if len(cur_defs) >= 3:
            return

        bench = bench_home if side == 'home' else bench_away
        if subs_made[side] >= max_substitutions or not bench:
            return

        on_pitch_names = {p['Имя_чистое'] for _, p in get_all_on_pitch(lineup, include_gk=True)}
        avail_defs = [(pos_in, pl) for pos_in, pl in bench if pl.get('позиция') == 'З' and pl['Имя_чистое'] not in on_pitch_names]
        if not avail_defs:
            return

        # Определяем, кого лучше убрать: сначала лишнего форварда (если их >= 2), иначе самого уставшего полузащитника
        att_cands = [x for x in def_on_pitch if x[0] in ('ЦН', 'ОФ')]
        mid_cands = [x for x in def_on_pitch if x[0] in ('АПЗ', 'ЛПЗ', 'ППЗ', 'ЦПЗ', 'ОПЗ')]

        if len(att_cands) >= 2:
            sac_pool = att_cands
        elif mid_cands:
            sac_pool = mid_cands
        elif att_cands:
            sac_pool = att_cands
        else:
            return

        # Убираем самого уставшего (или с меньшим рейтингом) игрока из выбранной группы
        sac_pos, sac_pl = min(
            sac_pool,
            key=lambda x: eff_stat(x[1], 'ОР_эфф', side) - fatigue.get(x[1]['Имя_чистое'], 0.0) * 0.5
        )

        # Определяем целевую позицию для нового защитника (если меньше 2 ЦЗ — ищем ЦЗ, иначе крайнего)
        n_cz = len(lineup.get('ЦЗ', []))
        target_def_pos = 'ЦЗ' if n_cz < 2 else ('ЛЗ' if len(lineup.get('ЛЗ', [])) == 0 else 'ПЗ')
        sub_def = _pick_best_bench_player(avail_defs, target_def_pos, side)
        if sub_def is None:
            return

        # Убираем форварда/хавбека с поля
        player_stats[sac_pl['Имя_чистое']]['sub_out'] = minute
        remove_player_from_pitch(lineup, sac_pl['Имя_чистое'])

        # Ставим защитника в линию обороны
        lineup.setdefault(target_def_pos, []).append(sub_def)
        subs_made[side] += 1
        stats[side]['subs'] += 1
        active_subs[side].add(sub_def['Имя_чистое'])
        init_player_stat(side, target_def_pos, sub_def, sub_in_min=minute)

        events.append({
            'minute': minute, 'type': 'sub', 'team': side,
            'detail': f"Тактическая перестройка после КК: {sub_def['Имя_чистое']} ({target_def_pos}) вышел вместо {sac_pl['Имя_чистое']} ({sac_pos})"
        })
        # Пересчитываем тактический стиль команды под обновлённый состав в меньшинстве
        new_st, _ = _detect_tactic_style(lineup)
        tactic_style[side] = new_st

    def give_card(lineup, side, player, minute, force_red=False):
        name = player['Имя_чистое']
        is_gk = (player.get('позиция') == 'В')

        if force_red:
            stats[side]['red'] += 1
            player_stats[name]['red'] += 1
            player_stats[name]['rating'] -= 2.0
            player_stats[name]['sub_out'] = minute
            remove_player_from_pitch(lineup, name)
            events.append({
                'minute': minute, 'type': 'red', 'team': side,
                'player': name, 'detail': f"Прямая КК — {name}"
            })
            if is_gk:
                _handle_gk_red_card(lineup, side, minute)
            else:
                _rebalance_defense_after_red(lineup, side, minute)
            return

        yellow_cards[name] = yellow_cards.get(name, 0) + 1
        stats[side]['yellow'] += 1
        player_stats[name]['yellow'] += 1
        player_stats[name]['rating'] -= 0.3

        if yellow_cards[name] >= 2:
            stats[side]['red'] += 1
            player_stats[name]['red'] += 1
            player_stats[name]['rating'] -= 1.7
            player_stats[name]['sub_out'] = minute
            remove_player_from_pitch(lineup, name)
            events.append({
                'minute': minute, 'type': 'red', 'team': side,
                'player': name, 'detail': f"Вторая ЖК и удаление — {name}"
            })
            if is_gk:
                _handle_gk_red_card(lineup, side, minute)
        else:
            events.append({
                'minute': minute, 'type': 'yellow', 'team': side,
                'player': name, 'detail': f"ЖК — {name}"
            })



    def do_replacement(lineup, side, pos_out, player_out, player_in, bench, reason, minute):
        new_list = []
        replaced = False
        for p in lineup.get(pos_out, []):
            if not replaced and p['Имя_чистое'] == player_out['Имя_чистое']:
                new_list.append(player_in)
                replaced = True
            else:
                new_list.append(p)
        if not replaced:
            lineup.setdefault(pos_out, []).append(player_in)
        else:
            lineup[pos_out] = new_list

        bench[:] = [(pos, pl) for pos, pl in bench if pl['Имя_чистое'] != player_in['Имя_чистое']]
        fatigue[player_in['Имя_чистое']] = 0.0
        active_subs[side].add(player_in['Имя_чистое'])

        player_stats[player_out['Имя_чистое']]['sub_out'] = minute
        init_player_stat(side, pos_out, player_in, sub_in_min=minute)

        subs_made[side] += 1
        stats[side]['subs'] += 1

        events.append({
            'minute': minute,
            'type': 'substitution' if reason == 'tactical' else 'injury_sub',
            'team': side,
            'player_out': player_out['Имя_чистое'],
            'player_in': player_in['Имя_чистое'],
            'detail': f"{player_out['Имя_чистое']} → {player_in['Имя_чистое']}"
                      + (' (травма)' if reason == 'injury' else '')
        })

        if 16 in _parse_perks(player_in.get('Перки')):
            events.append({
                'minute': minute, 'type': 'super_sub', 'team': side,
                'player': player_in['Имя_чистое'],
                'detail': f"{player_in['Имя_чистое']} выходит с бонусом суперзамены!"
            })

    def _pick_best_bench_player(avail_bench, target_pos, side):
        """Подбирает лучшего запасного именно под позицию target_pos с учётом всех спец. и перков."""
        best_pl = None
        best_score = -1.0

        for _, pl in avail_bench:
            # Считаем реальный штраф игрока на позиции target_pos (учитывает спец1, спец2, спец3 и перки 22/23/26)
            pen = M.position_penalty(pl, target_pos)
            base_val = float(pl.get('ОР_эфф', pl.get('ОРЭ', pl.get('ОР', 50.0))))
            perks = _parse_perks(pl.get('Перки'))

            # Небольшой приоритет игроку с перком суперзамены (16) и индивидуальным моментом славы
            sub_bonus = 1.0 + _perk_sum(perks, 'super_sub') * 0.5
            pm = player_mod_map.get(pl['Имя_чистое'])
            if pm:
                sub_bonus *= pm['mult']

            score_on_pos = base_val * (1.0 - pen) * sub_bonus
            if score_on_pos > best_score:
                best_score = score_on_pos
                best_pl = pl

        return best_pl

    def try_tactical_substitution(lineup, side, minute, bench):
        if subs_made[side] >= max_substitutions or not bench:
            return
        if minute < 55 or random() > 0.55:
            return

        cands_out = []
        for pos, p in get_all_on_pitch(lineup, include_gk=False):
            f = fatigue.get(p['Имя_чистое'], 0.0)
            if f >= CONFIG['fatigue_threshold']:
                cands_out.append((pos, p, f))
        if not cands_out:
            return

        cands_out.sort(key=lambda x: -x[2])
        pos_out, player_out, _ = cands_out[0]

        on_pitch_names = {p['Имя_чистое'] for _, p in get_all_on_pitch(lineup, include_gk=True)}
        avail = [(pos_in, pl) for pos_in, pl in bench if pl['Имя_чистое'] not in on_pitch_names]
        if not avail:
            return

        replacement = _pick_best_bench_player(avail, pos_out, side)
        if replacement is not None:
            do_replacement(lineup, side, pos_out, player_out, replacement, bench, 'tactical', minute)

    def try_injury(lineup, side, minute, bench):
        if random() > CONFIG['injury_chance']:
            return

        # В 95% случаев травму получает полевой игрок, в 5% — вратарь в стыке
        gk = pick_gk(lineup)
        if gk is not None and random() < 0.05:
            pos_out, player_out = 'В', gk
        else:
            field = get_all_on_pitch(lineup, include_gk=False)
            if not field:
                return
            weights = [1.0 + fatigue.get(p['Имя_чистое'], 0.0) / 50.0 for _, p in field]
            pos_out, player_out = _weighted_choice(field, weights)

        stats[side]['injuries'] += 1
        on_pitch_names = {p['Имя_чистое'] for _, p in get_all_on_pitch(lineup, include_gk=True)}
        avail = [(pos_in, pl) for pos_in, pl in bench if pl['Имя_чистое'] not in on_pitch_names]

        # Особая обработка травмы вратаря
        if pos_out == 'В':
            avail_gks = [pl for _, pl in avail if pl.get('позиция') == 'В']
            if subs_made[side] < max_substitutions and avail_gks:
                do_replacement(lineup, side, 'В', player_out, avail_gks[0], bench, 'injury', minute)
            else:
                # Замен или запасного вратаря нет — в ворота встаёт полевой игрок (команда в меньшинстве)
                player_stats[player_out['Имя_чистое']]['sub_out'] = minute
                remove_player_from_pitch(lineup, player_out['Имя_чистое'])
                field_left = get_all_on_pitch(lineup, include_gk=False)
                if field_left:
                    _, field_gk = max(field_left, key=lambda x: eff_stat(x[1], 'ОР_эфф', side))
                    remove_player_from_pitch(lineup, field_gk['Имя_чистое'])
                    lineup['В'] = [field_gk]
                    player_stats[field_gk['Имя_чистое']]['pos'] = 'В (полевой)'
                    events.append({
                        'minute': minute, 'type': 'injury_no_sub', 'team': side,
                        'player': player_out['Имя_чистое'],
                        'detail': f"{player_out['Имя_чистое']} (В) травмирован! Запасного вратаря/замен нет — в рамку встал {field_gk['Имя_чистое']}"
                    })
            return

        # Стандартная обработка травмы полевого игрока
        if subs_made[side] < max_substitutions and avail:
            replacement = _pick_best_bench_player(avail, pos_out, side)
            do_replacement(lineup, side, pos_out, player_out, replacement, bench, 'injury', minute)
        else:
            player_stats[player_out['Имя_чистое']]['sub_out'] = minute
            remove_player_from_pitch(lineup, player_out['Имя_чистое'])
            events.append({
                'minute': minute, 'type': 'injury_no_sub', 'team': side,
                'player': player_out['Имя_чистое'],
                'detail': f"{player_out['Имя_чистое']} получил травму, замен нет — команда в меньшинстве"
            })



    # ===================================================
    # ПОШАГОВАЯ СИМУЛЯЦИЯ ЭПИЗОДА (ПАС -> ЗОНА -> УДАР)
    # ===================================================
    def simulate_possession_episode(side, minute):
        opp = 'away' if side == 'home' else 'home'
        is_counter = (counter_attack_side['active'] == side)
        l_att = lineup_home if side == 'home' else lineup_away
        l_def = lineup_away if side == 'home' else lineup_home

        att_players = get_all_on_pitch(l_att, include_gk=False)
        def_players = get_all_on_pitch(l_def, include_gk=False)
        if not att_players or not def_players:
            return

        num_advantage = (len(att_players) - len(def_players)) * 0.06

        def _involvement_weight(p, base_w):
            pm = player_mod_map.get(p['Имя_чистое'])
            if pm:
                return base_w * (1.8 if pm['code'] == 'glory' else 0.35)
            return base_w

        # --- ШАГ 1: РОЗЫГРЫШ В ЦЕНТРЕ ПОЛЯ (ВВОД ВРАТАРЯ ИЛИ ПАС ПОЛЕВОГО) ---
        gk_att = pick_gk(l_att)
        gk_att_perks = _parse_perks(gk_att.get('Перки')) if gk_att is not None else []
        # Базовый шанс 3.5% для любого вратаря начать атаку пасом от ворот (+18% для перка ★31)
        gk_pass_chance = 0.035 + _perk_sum(gk_att_perks, 'gk_playmaker')

        if gk_att is not None and random() < gk_pass_chance:
            passer_pos, passer = 'В', gk_att
        else:
            pass_weights = []
            for p_pos, pl in att_players:
                if p_pos in ('ЦПЗ', 'ОПЗ', 'АПЗ'):
                    r_mult = 1.6
                elif p_pos in ('ЛПЗ', 'ППЗ', 'ЛЗ', 'ПЗ'):
                    r_mult = 1.1
                elif p_pos == 'ЦЗ':
                    r_mult = 0.65
                else:
                    r_mult = 0.45
                w = eff_stat(pl, 'Пас', side) * r_mult * (1.0 + _perk_sum(_parse_perks(pl.get('Перки')), 'playmaker'))
                pass_weights.append(_involvement_weight(pl, w))
            passer_pos, passer = _weighted_choice(att_players, pass_weights)



        # Умный выбор направления атаки в зависимости от наличия и силы фланговых игроков
        left_players = pick_by_positions(l_att, ('ЛПЗ', 'ЛЗ'))
        right_players = pick_by_positions(l_att, ('ППЗ', 'ПЗ'))
        center_players = pick_by_positions(l_att, ('АПЗ', 'ЦПЗ', 'ОФ', 'ЦН'))

        # Если на фланге никого нет, оставляем небольшой базовый вес (0.25) для смещений форвардов
        w_left = 0.25 + sum(eff_stat(p, 'Скорость', side) * 0.012 for _, p in left_players)
        w_right = 0.25 + sum(eff_stat(p, 'Скорость', side) * 0.012 for _, p in right_players)
        w_center = 0.60 + sum((eff_stat(p, 'Пас', side) + eff_stat(p, 'Тактика', side)) * 0.005 for _, p in center_players)

        zone = _weighted_choice(['left', 'right', 'center'], [w_left, w_right, w_center])
        wing_play_type = None  # 'cross' (навес), 'cutback' (прострел), 'pass' (передача/смещение)

        if zone == 'left':
            target_positions = ('ЛПЗ', 'ЛЗ', 'ОФ', 'ЦН')
            opp_def_positions = ('ПЗ', 'ППЗ', 'ЦЗ')
        elif zone == 'right':
            target_positions = ('ППЗ', 'ПЗ', 'ОФ', 'ЦН')
            opp_def_positions = ('ЛЗ', 'ЛПЗ', 'ЦЗ')
        else:
            # ОПЗ теперь тоже подключается вторым темпом при центральной атаке
            target_positions = ('АПЗ', 'ЦН', 'ОФ', 'ЦПЗ', 'ОПЗ')
            opp_def_positions = ('ОПЗ', 'ЦЗ', 'ЦПЗ')

        recv_cands = [x for x in pick_by_positions(l_att, target_positions) if x[1]['Имя_чистое'] != passer['Имя_чистое']]
        if not recv_cands:
            recv_cands = att_players
        recv_pos, receiver = _weighted_choice(
            recv_cands,
            [_involvement_weight(p, eff_stat(p, 'Тактика', side) + eff_stat(p, 'Скорость', side)) for _, p in recv_cands]
        )
        # Любой игрок на поле (включая вратаря!) с перком 1 или 21 может зарядить дальним ударом
        all_with_gk = get_all_on_pitch(l_att, include_gk=True)
        long_range_cands = [
            (p_pos, pl) for p_pos, pl in all_with_gk
            if _perk_sum(_parse_perks(pl.get('Перки')), 'range') > 0 and pl['Имя_чистое'] != passer['Имя_чистое']
        ]
        if long_range_cands and random() < 0.14:
            lr_weights = [
                _involvement_weight(pl, eff_stat(pl, 'Удар', side) * (0.35 if p_pos == 'В' else 1.0))
                for p_pos, pl in long_range_cands
            ]
            recv_pos, receiver = _weighted_choice(long_range_cands, lr_weights)

        # Прессинг и перехват: участвуют все полевые игроки, но у полузащиты и защиты базовый вес выше,
        # а форварды (ЦН, ОФ, АПЗ) активно подключаются при тотальной атаке или финальном штурме!
        is_high_press = (tactic_style[opp] == 'attacking') or (minute >= 80 and score[opp] < score[side])
        press_cands = get_all_on_pitch(l_def, include_gk=False)
        press_weights = []
        for p_pos, pl in press_cands:
            if p_pos in ('ОПЗ', 'ЦПЗ', 'ЛПЗ', 'ППЗ'):
                role_mult = 1.4
            elif p_pos in ('ЦЗ', 'ЛЗ', 'ПЗ'):
                role_mult = 1.1
            else:
                # Атакующая группа (ЦН, ОФ, АПЗ): прессингует впереди
                role_mult = 1.15 if is_high_press else 0.45
            w = (eff_stat(pl, 'Отбор', opp) * 0.7 + eff_stat(pl, 'Тактика', opp) * 0.3) * role_mult
            press_weights.append(w)

        inter_pos, interceptor = _weighted_choice(press_cands, press_weights)

        pass_val = eff_stat(passer, 'Пас', side, interceptor) * 0.7 + eff_stat(passer, 'Тактика', side, interceptor) * 0.3
        inter_val = eff_stat(interceptor, 'Отбор', opp, passer) * 0.6 + eff_stat(interceptor, 'Тактика', opp, passer) * 0.4

        passer_perks = _parse_perks(passer.get('Перки'))
        inter_perks = _parse_perks(interceptor.get('Перки'))

        p_pass_ok = 0.74 + 0.20 * (_sigmoid((pass_val - inter_val) / 45.0) - 0.5) * 2.0
        p_pass_ok *= (1.0 + _perk_sum(passer_perks, 'pass_'))
        p_pass_ok *= (1.0 - min(0.30, _perk_sum(inter_perks, 'intercept')))
        if env_code == 'wind':
            p_pass_ok *= 0.85
        p_pass_ok = float(np.clip(p_pass_ok + num_advantage, 0.25, 0.94))

        if random() > p_pass_ok:
            player_stats[passer['Имя_чистое']]['passes_fail'] += 1
            pen_rate = 0.12 if player_mod_map.get(passer['Имя_чистое'], {}).get('code') == 'flop' else 0.03
            player_stats[passer['Имя_чистое']]['rating'] -= pen_rate
            player_stats[interceptor['Имя_чистое']]['tackles_ok'] += 1
            player_stats[interceptor['Имя_чистое']]['rating'] += 0.16
            if random() < 0.15:
                events.append({
                    'minute': minute, 'type': 'interception', 'team': opp,
                    'detail': f"{interceptor['Имя_чистое']} перехватил пас ({passer['Имя_чистое']})"
                })

            # Если перехват совершила команда с оборонительной схемой — она сразу убегает в контратаку!
            if tactic_style[opp] == 'defensive' and random() < 0.40:
                counter_attack_side['active'] = opp
                simulate_possession_episode(opp, minute)
                counter_attack_side['active'] = None
            return



        player_stats[passer['Имя_чистое']]['passes_ok'] += 1
        player_stats[passer['Имя_чистое']]['rating'] += 0.04

        # --- ШАГ 2: ДУЭЛЬ В ЗОНЕ (ФЛАНГ ИЛИ ВХОД В ШТРАФНУЮ) ---
        duel_weights = []
        for d_pos, pl in def_players:
            if d_pos in opp_def_positions:
                zone_mult = 1.8  # Профильный защитник этой зоны
            elif d_pos in ('ОПЗ', 'ЦПЗ', 'ЦЗ', 'ЛЗ', 'ПЗ'):
                zone_mult = 0.65  # Подстраховка из соседней зоны
            else:
                zone_mult = 0.25  # Редкий отбор от форвардов/АПЗ в контрпрессинге
            duel_weights.append(eff_stat(pl, 'Отбор', opp) * zone_mult)
        _, defender = _weighted_choice(def_players, duel_weights)


        recv_perks = _parse_perks(receiver.get('Перки'))
        def_perks = _parse_perks(defender.get('Перки'))

        range_bonus = _perk_sum(recv_perks, 'range')
        long_shot_trigger = 0.20 + range_bonus + (0.12 if env_code == 'rain' else 0.0)
        is_long_shot = False
        if recv_pos == 'В' or ((range_bonus > 0 or env_code == 'rain') and random() < long_shot_trigger):
            is_long_shot = True
            shooter = receiver
            assister = passer if passer['Имя_чистое'] != shooter['Имя_чистое'] else None
        else:
            att_duel = (
                eff_stat(receiver, 'Скорость', side, defender) * 0.55 +
                eff_stat(receiver, 'Тактика', side, defender) * 0.25 +
                eff_stat(receiver, 'Пас', side, defender) * 0.20
            )
            def_duel = (
                eff_stat(defender, 'Отбор', opp, receiver) * 0.65 +
                eff_stat(defender, 'Тактика', opp, receiver) * 0.35
            )

            p_beat_def = 0.50 + 0.30 * (_sigmoid((att_duel - def_duel) / 40.0) - 0.5) * 2.0
            p_beat_def *= (1.0 + _perk_sum(recv_perks, 'dribble'))
            p_beat_def *= (1.0 - min(0.35, _perk_sum(def_perks, 'tackle')))
            if env_code == 'rain':
                p_beat_def *= 0.85
            p_beat_def = float(np.clip(p_beat_def + num_advantage, 0.15, 0.88))

            if random() > p_beat_def:
                player_stats[defender['Имя_чистое']]['tackles_ok'] += 1
                player_stats[defender['Имя_чистое']]['rating'] += 0.16

                # Перк 6 повышает шанс заработать фол при борьбе корпусом
                foul_prob = 0.28 + _perk_sum(recv_perks, 'foul_draw')
                if random() < foul_prob:
                    stats[opp]['fouls'] += 1
                    ref_card_mult = 2.0 if env_code == 'strict_ref' else (0.3 if env_code == 'soft_ref' else 1.0)
                    ref_pen_mult = 1.5 if env_code == 'strict_ref' else 1.0

                    card_risk = (CONFIG['yellow_from_foul'] + _perk_sum(def_perks, 'card') - _perk_sum(def_perks, 'card_receive')) * ref_card_mult
                    if random() < card_risk:
                        give_card(l_def, opp, defender, minute, force_red=False)
                    elif random() < CONFIG['red_from_foul'] * ref_card_mult:
                        give_card(l_def, opp, defender, minute, force_red=True)

                    # Перк 11: повышенный шанс нанести травму сопернику в жёстком стыке
                    inj_inflict = _perk_sum(def_perks, 'injury_inflict')
                    if inj_inflict > 0 and random() < inj_inflict:
                        stats[side]['injuries'] += 1
                        on_pitch_att = {p['Имя_чистое'] for _, p in get_all_on_pitch(l_att, include_gk=True)}
                        avail_att = [(pi, pl) for pi, pl in (bench_home if side == 'home' else bench_away) if pl['Имя_чистое'] not in on_pitch_att]
                        if subs_made[side] < max_substitutions and avail_att:
                            rep = _pick_best_bench_player(avail_att, recv_pos, side)
                            do_replacement(l_att, side, recv_pos, receiver, rep, bench_home if side == 'home' else bench_away, 'injury', minute)
                        else:
                            player_stats[receiver['Имя_чистое']]['sub_out'] = minute
                            remove_player_from_pitch(l_att, receiver['Имя_чистое'])
                            events.append({
                                'minute': minute, 'type': 'injury_no_sub', 'team': side,
                                'player': receiver['Имя_чистое'],
                                'detail': f"{receiver['Имя_чистое']} травмирован после жёсткого стыка ({defender['Имя_чистое']})"
                            })
                        return

                    # Пенальти (перк 29 у вратаря работает здесь)
                    pen_chance = (CONFIG['penalty_from_foul'] + _perk_sum(recv_perks, 'penalty_earn') + _perk_sum(recv_perks, 'foul_draw') * 0.25) * ref_pen_mult
                    if random() < pen_chance:
                        stats[side]['penalties'] += 1
                        gk = pick_gk(l_def)
                        pen_cands = get_all_on_pitch(l_att, include_gk=False)
                        _, pen_taker = max(
                            pen_cands,
                            key=lambda x: eff_stat(x[1], 'Удар', side) * (1.0 + _perk_sum(_parse_perks(x[1].get('Перки')), 'poacher'))
                        )
                        p_pen = CONFIG['penalty_goal_base']
                        if gk is not None:
                            gk_perks = _parse_perks(gk.get('Перки'))
                            p_pen *= (1.0 - min(0.45, _perk_sum(gk_perks, 'set_piece_save')))
                        stats[side]['shots'] += 1
                        xg_acc[side] += 0.78
                        if random() < p_pen:
                            score[side] += 1
                            stats[side]['on_target'] += 1
                            stats[side]['goals_from_pen'] += 1
                            player_stats[pen_taker['Имя_чистое']]['goals'] += 1
                            player_stats[pen_taker['Имя_чистое']]['shots'] += 1
                            player_stats[pen_taker['Имя_чистое']]['on_target'] += 1
                            player_stats[pen_taker['Имя_чистое']]['rating'] += 0.75
                            apply_conceded_goal_rating(l_def, gk)
                            events.append({
                                'minute': minute, 'type': 'goal', 'team': side,
                                'scorer': pen_taker['Имя_чистое'], 'assister': None,
                                'detail': 'с пенальти'
                            })
                        else:
                            player_stats[pen_taker['Имя_чистое']]['shots'] += 1
                            player_stats[pen_taker['Имя_чистое']]['rating'] -= 0.5
                            if gk is not None:
                                player_stats[gk['Имя_чистое']]['saves'] += 1
                                player_stats[gk['Имя_чистое']]['rating'] += 0.8
                            events.append({
                                'minute': minute, 'type': 'penalty_miss', 'team': side,
                                'player': pen_taker['Имя_чистое'],
                                'detail': f"{pen_taker['Имя_чистое']} не забил пенальти"
                            })
                    # Штрафной удар (перк 29 у вратаря работает и здесь)
                    elif random() < 0.16:
                        stats[side]['free_kicks'] += 1
                        fk_cands = get_all_on_pitch(l_att, include_gk=False)
                        _, fk_taker = max(fk_cands, key=lambda x: eff_stat(x[1], 'Удар', side))
                        gk = pick_gk(l_def)
                        sh_val = eff_stat(fk_taker, 'Удар', side)
                        gk_val = eff_stat(gk, 'ОР_эфф', opp) if gk is not None else 50.0
                        p_fk = CONFIG['fk_goal_base'] + 0.07 * _sigmoid((sh_val - gk_val) / 25.0)
                        if gk is not None:
                            gk_perks = _parse_perks(gk.get('Перки'))
                            p_fk *= (1.0 - min(0.45, _perk_sum(gk_perks, 'set_piece_save')))
                        stats[side]['shots'] += 1
                        xg_acc[side] += p_fk
                        if random() < p_fk:
                            score[side] += 1
                            stats[side]['on_target'] += 1
                            stats[side]['goals_from_fk'] += 1
                            player_stats[fk_taker['Имя_чистое']]['goals'] += 1
                            player_stats[fk_taker['Имя_чистое']]['shots'] += 1
                            player_stats[fk_taker['Имя_чистое']]['on_target'] += 1
                            player_stats[fk_taker['Имя_чистое']]['rating'] += 0.95
                            apply_conceded_goal_rating(l_def, gk)
                            events.append({
                                'minute': minute, 'type': 'goal', 'team': side,
                                'scorer': fk_taker['Имя_чистое'], 'assister': None,
                                'detail': 'прямым ударом со штрафного'
                            })
                return



            # Защитник обыгран!
            player_stats[receiver['Имя_чистое']]['dribbles_ok'] += 1
            player_stats[receiver['Имя_чистое']]['rating'] += 0.08

            # Перк 28: Офсайдная ловушка защитников при прорыве
            offside_prob = _perk_sum(def_perks, 'offside_trap')
            if offside_prob > 0 and random() < offside_prob:
                player_stats[defender['Имя_чистое']]['rating'] += 0.12
                if random() < 0.25:
                    events.append({
                        'minute': minute, 'type': 'interception', 'team': opp,
                        'detail': f"Офсайдная ловушка ({defender['Имя_чистое']}) сорвала атаку"
                    })
                return

            # Перк 30: Вратарь-чистильщик выбегает из ворот при прорыве 1-на-1
            gk_check = pick_gk(l_def)
            if gk_check is not None:
                gk_sweep_prob = _perk_sum(_parse_perks(gk_check.get('Перки')), 'sweeper_gk')
                if gk_sweep_prob > 0 and random() < gk_sweep_prob:
                    player_stats[gk_check['Имя_чистое']]['saves'] += 1
                    player_stats[gk_check['Имя_чистое']]['rating'] += 0.18
                    if random() < 0.35:
                        events.append({
                            'minute': minute, 'type': 'save', 'team': opp,
                            'detail': f"{gk_check['Имя_чистое']} выбежал из ворот и перехватил мяч 1-на-1"
                        })
                    return

            # Атака с фланга: навес верхом, резкий прострел низом или пас под удар
            is_wing_attack = (zone in ('left', 'right') or recv_pos in ('ЛПЗ', 'ППЗ', 'ЛЗ', 'ПЗ'))
            if is_wing_attack:
                is_final_storm = (minute >= 80 and score[side] < score[opp])
                if is_final_storm or random() < 0.05:
                    box_cands = pick_by_positions(l_att, ('ЦН', 'ОФ', 'АПЗ', 'ЦПЗ', 'ЦЗ'))
                else:
                    box_cands = pick_by_positions(l_att, ('ЦН', 'ОФ', 'АПЗ', 'ЦПЗ'))

                # Проверяем, есть ли в штрафной сильный таранный игрок (★6 или высокий Верх)
                has_target_man = any(
                    _perk_sum(_parse_perks(p.get('Перки')), 'header') > 0 or float(p.get('Верх', 50)) >= 75
                    for _, p in box_cands
                )
                w_cross = 0.55 if (has_target_man or is_final_storm) else 0.40
                w_cutback = 0.35
                w_wing_pass = 0.25
                wing_play_type = _weighted_choice(['cross', 'cutback', 'pass'], [w_cross, w_cutback, w_wing_pass])

                if wing_play_type == 'cross':
                    # 1. НАВЕС ВЕРХОМ (решает Верх и ★6)
                    box_weights = []
                    for b_pos, p in box_cands:
                        p_perks = _parse_perks(p.get('Перки'))
                        w = eff_stat(p, 'Верх', side) * 1.2 + eff_stat(p, 'Тактика', side) * 0.8
                        w *= (1.0 + _perk_sum(p_perks, 'header') * 1.5 + _perk_sum(p_perks, 'poacher') * 0.5)
                        if b_pos == 'ЦЗ':
                            w *= (1.25 if is_final_storm else 0.6)
                        w = _involvement_weight(p, w)
                        if p['Имя_чистое'] == receiver['Имя_чистое']:
                            w *= 0.3
                        box_weights.append(w)
                    _, shooter = _weighted_choice(box_cands, box_weights)
                    assister = receiver if shooter['Имя_чистое'] != receiver['Имя_чистое'] else passer

                elif wing_play_type == 'cutback':
                    # 2. ПРОСТРЕЛ НИЗОМ НА ОПЕРЕЖЕНИЕ (решает Скорость, Тактика и ★7)
                    cut_cands = pick_by_positions(l_att, ('ЦН', 'ОФ', 'АПЗ'))
                    box_weights = []
                    for _, p in cut_cands:
                        p_perks = _parse_perks(p.get('Перки'))
                        w = eff_stat(p, 'Скорость', side) * 0.9 + eff_stat(p, 'Тактика', side) * 1.1
                        w *= (1.0 + _perk_sum(p_perks, 'poacher') * 1.3)
                        w = _involvement_weight(p, w)
                        if p['Имя_чистое'] == receiver['Имя_чистое']:
                            w *= 0.25
                        box_weights.append(w)
                    _, shooter = _weighted_choice(cut_cands, box_weights)
                    assister = receiver if shooter['Имя_чистое'] != receiver['Имя_чистое'] else passer

                else:
                    # 3. ПЕРЕДАЧА ВТОРЫМ ТЕМПОМ ПОД УДАР ИЛИ СМЕЩЕНИЕ ВИНГЕРА В ЦЕНТР
                    if random() < 0.70:
                        edge_cands = [x for x in pick_by_positions(l_att, ('АПЗ', 'ЦПЗ', 'ОФ', 'ОПЗ')) if x[1]['Имя_чистое'] != receiver['Имя_чистое']]
                        if edge_cands:
                            _, shooter = _weighted_choice(
                                edge_cands,
                                [_involvement_weight(p, eff_stat(p, 'Удар', side) + eff_stat(p, 'Пас', side) * 0.5) for _, p in edge_cands]
                            )
                            assister = receiver
                        else:
                            shooter = receiver
                            assister = passer
                    else:
                        # Вингер сам сместился с фланга под удар
                        shooter = receiver
                        assister = passer
            else:
                if random() < 0.40:
                    box_cands = [x for x in pick_by_positions(l_att, ('ЦН', 'ОФ', 'АПЗ')) if x[1]['Имя_чистое'] != receiver['Имя_чистое']]
                    if box_cands:
                        box_weights = [
                            _involvement_weight(p, eff_stat(p, 'Удар', side) * (1.0 + _perk_sum(_parse_perks(p.get('Перки')), 'poacher')))
                            for _, p in box_cands
                        ]
                        _, shooter = _weighted_choice(box_cands, box_weights)
                        assister = receiver
                    else:
                        shooter = receiver
                        assister = passer
                else:
                    shooter = receiver
                    assister = passer

        # --- ШАГ 3: УДАР ПО ВОРОТАМ ---
        gk = pick_gk(l_def)
        sh_perks = _parse_perks(shooter.get('Перки'))
        gk_perks = _parse_perks(gk.get('Перки')) if gk is not None else []

        if not is_long_shot and wing_play_type == 'cross':
            shot_stat = eff_stat(shooter, 'Верх', side, defender) * 0.75 + eff_stat(shooter, 'Удар', side, defender) * 0.25
            def_pressure = eff_stat(defender, 'Верх', opp, shooter)
        else:
            shot_stat = eff_stat(shooter, 'Удар', side, defender)
            shot_stat *= (1.0 + _perk_sum(sh_perks, 'shot'))
            if wing_play_type == 'cutback':
                shot_stat *= 1.08
            if is_long_shot:
                shot_stat *= (0.85 + _perk_sum(sh_perks, 'range') * 0.4)
            def_pressure = eff_stat(defender, 'Отбор', opp, shooter)



        gk_stat = eff_stat(gk, 'ОР_эфф', opp, shooter) if gk is not None else 50.0

        stats[side]['shots'] += 1
        player_stats[shooter['Имя_чистое']]['shots'] += 1

        p_on_target = 0.40 + 0.22 * (_sigmoid((shot_stat - def_pressure * 0.7 - gk_stat * 0.3) / 45.0) - 0.5) * 2.0
        if tmod_code[side] == 'blind_shot':
            p_on_target *= 0.50
        if env_code == 'wind':
            p_on_target *= 0.85
        p_on_target = float(np.clip(p_on_target, 0.10, 0.68))

        roll = random()
        if roll > p_on_target:
            if roll < p_on_target + 0.15:
                stats[side]['corners'] += 1
                events.append({'minute': minute, 'type': 'corner', 'team': side, 'detail': 'угловой'})
                _, air_att = max(att_players, key=lambda x: eff_stat(x[1], 'Верх', side))
                _, air_def = max(def_players, key=lambda x: eff_stat(x[1], 'Верх', opp))
                a_air = eff_stat(air_att, 'Верх', side)
                d_air = eff_stat(air_def, 'Верх', opp)
                p_corner_goal = float(np.clip(0.035 * (a_air / max(1.0, d_air)), 0.015, 0.10))
                xg_acc[side] += p_corner_goal
                if random() < p_corner_goal:
                    score[side] += 1
                    stats[side]['shots'] += 1
                    stats[side]['on_target'] += 1
                    stats[side]['goals_from_corner'] += 1

                    # Выбираем подающего угловой с лучшим пасом
                    corner_takers = [p for _, p in att_players if p['Имя_чистое'] != air_att['Имя_чистое']]
                    corner_assister_name = None
                    if corner_takers:
                        c_taker = max(corner_takers, key=lambda p: eff_stat(p, 'Пас', side))
                        corner_assister_name = c_taker['Имя_чистое']
                        player_stats[corner_assister_name]['assists'] += 1
                        player_stats[corner_assister_name]['rating'] += 0.85

                    player_stats[air_att['Имя_чистое']]['goals'] += 1
                    player_stats[air_att['Имя_чистое']]['shots'] += 1
                    player_stats[air_att['Имя_чистое']]['on_target'] += 1
                    player_stats[air_att['Имя_чистое']]['rating'] += 0.95
                    apply_conceded_goal_rating(l_def, gk)
                    events.append({
                        'minute': minute, 'type': 'goal', 'team': side,
                        'scorer': air_att['Имя_чистое'], 'assister': corner_assister_name,
                        'detail': 'головой после углового'
                    })

            else:
                player_stats[shooter['Имя_чистое']]['rating'] -= 0.06
                events.append({
                    'minute': minute, 'type': 'miss', 'team': side,
                    'detail': f"{shooter['Имя_чистое']} пробил мимо"
                })
            return

        # Удар в створ!
        stats[side]['on_target'] += 1
        player_stats[shooter['Имя_чистое']]['on_target'] += 1
        player_stats[shooter['Имя_чистое']]['rating'] += 0.06

        p_goal = 0.16 + 0.18 * (_sigmoid((shot_stat - gk_stat) / 45.0) - 0.5) * 2.0
        p_goal *= (1.0 + _perk_sum(sh_perks, 'goal'))
        if assister is not None:
            ass_perks = _parse_perks(assister.get('Перки'))
            p_goal *= (1.0 + _perk_sum(ass_perks, 'assist') * 0.4)
        if gk is not None and tmod_code[opp] == 'gk_god':
            p_goal *= 0.72
        if tmod_code[opp] == 'bus':
            p_goal *= 0.68
        if is_long_shot:
            p_goal *= (0.85 if env_code == 'wind' else 0.65)
        if is_counter:
            p_goal *= 1.15
        goal_lead = score[side] - score[opp]
        has_crush_buff = (tmod_code[side] == 'legendary' or tmod_code[opp] in ('anti_mot', 'leaky_def'))
        if goal_lead >= 3 and not has_crush_buff:
            p_goal *= 0.45

        p_goal = float(np.clip(p_goal, 0.03, 0.48))
        xg_acc[side] += p_goal

        if random() < p_goal:
            score[side] += 1
            assister_name = None
            is_direct_wing_assist = (wing_play_type in ('cross', 'cutback') or (wing_play_type == 'pass' and assister is not None and assister['Имя_чистое'] == receiver['Имя_чистое']))
            if assister is not None and assister['Имя_чистое'] != shooter['Имя_чистое']:
                if is_direct_wing_assist or random() < CONFIG['assist_chance']:
                    assister_name = assister['Имя_чистое']
                    player_stats[assister_name]['assists'] += 1
                    player_stats[assister_name]['rating'] += 0.85


            if passer['Имя_чистое'] not in (shooter['Имя_чистое'], assister_name):
                player_stats[passer['Имя_чистое']]['rating'] += 0.25

            player_stats[shooter['Имя_чистое']]['goals'] += 1
            player_stats[shooter['Имя_чистое']]['rating'] += 0.95
            apply_conceded_goal_rating(l_def, gk, beaten_defender=None if is_long_shot else defender)

            if is_long_shot:
                detail_txt = 'дальним ударом'
            elif wing_play_type == 'cross':
                detail_txt = 'головой после навеса'
            elif wing_play_type == 'cutback':
                detail_txt = 'после прострела с фланга'
            elif wing_play_type == 'pass':
                if shooter['Имя_чистое'] == receiver['Имя_чистое']:
                    detail_txt = 'после смещения с фланга'
                else:
                    detail_txt = 'после передачи с фланга'
            else:
                detail_txt = 'гол' if assister_name else 'индивидуальный проход'



            events.append({
                'minute': minute, 'type': 'goal', 'team': side,
                'scorer': shooter['Имя_чистое'], 'assister': assister_name,
                'detail': detail_txt
            })
        else:
            if gk is not None:
                player_stats[gk['Имя_чистое']]['saves'] += 1
                player_stats[gk['Имя_чистое']]['rating'] += 0.10
            events.append({
                'minute': minute, 'type': 'shot_on', 'team': side,
                'shooter': shooter['Имя_чистое'],
                'detail': f"{shooter['Имя_чистое']} бьёт в створ — сэйв ({gk['Имя_чистое'] if gk is not None else 'вратарь'})"
            })

            # Перк 20: Король добиваний после сэйва вратаря!
            rebound_cands = [
                p for _, p in get_all_on_pitch(l_att, include_gk=False)
                if _perk_sum(_parse_perks(p.get('Перки')), 'rebound') > 0
            ]
            if rebound_cands:
                reb_player = choice(rebound_cands)
                reb_prob = _perk_sum(_parse_perks(reb_player.get('Перки')), 'rebound')
                if random() < reb_prob:
                    stats[side]['shots'] += 1
                    stats[side]['on_target'] += 1
                    player_stats[reb_player['Имя_чистое']]['shots'] += 1
                    player_stats[reb_player['Имя_чистое']]['on_target'] += 1
                    xg_acc[side] += 0.45
                    if random() < 0.55:
                        score[side] += 1
                        player_stats[reb_player['Имя_чистое']]['goals'] += 1
                        player_stats[reb_player['Имя_чистое']]['rating'] += 0.95
                        apply_conceded_goal_rating(l_def, gk)
                        events.append({
                            'minute': minute, 'type': 'goal', 'team': side,
                            'scorer': reb_player['Имя_чистое'], 'assister': None,
                            'detail': 'на добивании после сэйва вратаря'
                        })



    # ===================================================
    # ОСНОВНОЙ ЦИКЛ МАТЧА ПО БЛОКАМ
    # ===================================================
    blocks = [(1, 15), (16, 30), (31, 45), (46, 60), (61, 75), (76, 90)]

    for (m_start, m_end) in blocks:
        for side, lineup in (('home', lineup_home), ('away', lineup_away)):
            for pos, plist in lineup.items():
                for p in plist:
                    name = p['Имя_чистое']
                    base_fat = randint(2, 4) if pos == 'В' else randint(9, 15)
                    if m_end > 75:
                        base_fat *= 1.15
                    if env_code == 'heat':
                        base_fat *= 1.50
                    aura = float(p.get('Аура', 50))
                    aura_factor = float(np.clip(1.0 - max(0.0, aura - 50.0) / 500.0, 0.85, 1.05))
                    fatigue[name] = min(100.0, fatigue.get(name, 0.0) + base_fat * aura_factor)

        # Фиксируем минимальную минуту для эпизодов блока, чтобы события не шли раньше замен
        ep_min_bound = m_start

        if m_end >= 55:
            n_attempts = 2 if m_end < 75 else 3
            sub_lower = max(55, m_start)
            sub_upper = min(m_end, sub_lower + 5)
            for _ in range(n_attempts):
                sub_minute = randint(sub_lower, sub_upper)
                try_tactical_substitution(lineup_home, 'home', sub_minute, bench_home)
                try_tactical_substitution(lineup_away, 'away', sub_minute, bench_away)
                ep_min_bound = max(ep_min_bound, sub_minute)


        inj_minute = randint(ep_min_bound, m_end)
        try_injury(lineup_home, 'home', inj_minute, bench_home)
        try_injury(lineup_away, 'away', inj_minute, bench_away)

        def mid_control(lineup, s):
            mids = pick_by_positions(lineup, ('ЦПЗ', 'ОПЗ', 'АПЗ', 'ЛПЗ', 'ППЗ'))
            if not mids:
                return 40.0
            vals = [
                eff_stat(p, 'Пас', s) * 0.6 + eff_stat(p, 'Тактика', s) * 0.4
                for _, p in mids
            ]
            count_factor = len(get_all_on_pitch(lineup, include_gk=True)) / 11.0
            return float(np.mean(vals)) * count_factor

        ctrl_h = mid_control(lineup_home, 'home')
        ctrl_a = mid_control(lineup_away, 'away')
        if tactic_style['home'] == 'defensive':
            ctrl_h *= 0.88
        elif tactic_style['home'] == 'possession':
            ctrl_h *= 1.10

        if tactic_style['away'] == 'defensive':
            ctrl_a *= 0.88
        elif tactic_style['away'] == 'possession':
            ctrl_a *= 1.10
        # Штраф к контролю мяча (-12% за каждого удаленного/недостающего игрока)
        n_field_h = len(get_all_on_pitch(lineup_home, include_gk=False))
        n_field_a = len(get_all_on_pitch(lineup_away, include_gk=False))
        if n_field_h < 10:
            ctrl_h *= max(0.40, 1.0 - 0.12 * (10 - n_field_h))
        if n_field_a < 10:
            ctrl_a *= max(0.40, 1.0 - 0.12 * (10 - n_field_a))

        p_home_poss = float(np.clip(0.50 + 0.25 * (_sigmoid((ctrl_h - ctrl_a) / 40.0) - 0.5) * 2.0, 0.25, 0.75))

        base_ep = int(round(n_episodes_per_block * 0.75)) if env_code == 'rain' else n_episodes_per_block
        n_ep = max(4, base_ep + randint(-2, 2))
        if tactic_style['home'] == 'attacking' or tactic_style['away'] == 'attacking':
            n_ep += 2
        elif tactic_style['home'] == 'defensive' and tactic_style['away'] == 'defensive':
            n_ep = max(4, n_ep - 2)

        # Финальный штурм в концовке (76-90 мин) при разнице в 1 гол у близких по силе команд
        if m_start >= 76 and abs(score['home'] - score['away']) == 1 and abs(eff_or_home_start - eff_or_away_start) <= 18.0:
            n_ep += 3
            if score['home'] < score['away']:
                p_home_poss = max(p_home_poss, 0.70)
            else:
                p_home_poss = min(p_home_poss, 0.30)

        n_ep_home = int(round(n_ep * p_home_poss))
        n_ep_away = n_ep - n_ep_home
        ep_sides = ['home'] * n_ep_home + ['away'] * n_ep_away
        shuffle(ep_sides)

        # Эпизоды начинаются строго не раньше ep_min_bound (после всех замен в блоке)
        ep_minutes = sorted(randint(ep_min_bound, m_end) for _ in range(len(ep_sides)))

        for side_ep, ep_min in zip(ep_sides, ep_minutes):
            possession_episodes[side_ep] += 1
            simulate_possession_episode(side_ep, ep_min)


    # ---- Точный расчёт сыгранных минут ----
    for st in player_stats.values():
        end_m = st['sub_out'] if st['sub_out'] is not None else 90
        st['minutes'] = max(1, end_m - st['sub_in'])

    # ---- Бонус сухого матча по линиям (пропорционально сыгранным минутам) ----
    clean_sheet_bonus = {
        'В': 0.80,
        'ЦЗ': 0.75,
        'ЛЗ': 0.70, 'ПЗ': 0.70,
        'ОПЗ': 0.60,
        'ЦПЗ': 0.45,
        'ЛПЗ': 0.35, 'ППЗ': 0.35,
        'АПЗ': 0.25,
        'ОФ': 0.15,
        'ЦН': 0.10,
    }
    for side, opp in (('home', 'away'), ('away', 'home')):
        if score[opp] == 0:
            for name, st in player_stats.items():
                if st['team'] == side and st['minutes'] > 0:
                    time_share = min(1.0, st['minutes'] / 90.0)
                    st['rating'] += clean_sheet_bonus.get(st['pos'], 0.25) * time_share

    for st in player_stats.values():
        st['rating'] = round(max(0.0, float(st['rating'])), 1)

    total_eps = possession_episodes['home'] + possession_episodes['away']
    if total_eps > 0:
        stats['home']['possession'] = int(round(possession_episodes['home'] / total_eps * 100))
        stats['away']['possession'] = 100 - stats['home']['possession']
    else:
        stats['home']['possession'] = 50
        stats['away']['possession'] = 50

    events.sort(key=lambda e: e['minute'])

    return {
        'score': score,
        'events': events,
        'stats': stats,
        'player_stats': player_stats,
        'modifiers': mods,
        'lineups': {'home': lineup_home, 'away': lineup_away},
        'fatigue': fatigue,
        'expected': {
            'or_home': base_or_home,
            'or_away': base_or_away,
            'eff_or_home': eff_or_home_start,
            'eff_or_away': eff_or_away_start,
            'or_diff': base_or_home - base_or_away,
            'or_diff_eff': eff_or_home_start - eff_or_away_start,
            'home_strength_mult': home_adv_mult,
            'away_strength_mult': team_mult['away'],
            'xg_home': xg_acc['home'],
            'xg_away': xg_acc['away'],
            'home_adv_on': home_adv_on,
            'home_adv_strength': home_adv_strength,
            'motivation_home': team_mult['home'] / home_adv_mult,
            'motivation_away': team_mult['away'],
            'legendary_match': mods['legendary_team'] is not None,
            'legendary_team': mods['legendary_team'],
            'style_home': style_label_h,
            'style_away': style_label_a,

        },
    }


# =========================================================
# СЕРИЯ ПЕНАЛЬТИ
# =========================================================
def simulate_penalty_shootout(lineup_home, coach_home,
                              lineup_away, coach_away,
                              seed_val=None,
                              n_shots=5):
    if seed_val is not None:
        np.random.seed(seed_val)

    def shooters(lineup):
        cands = []
        for pos in ('ЦН', 'ОФ', 'АПЗ', 'ЛПЗ', 'ППЗ', 'ЦПЗ', 'ОПЗ'):
            for p in lineup.get(pos, []):
                cands.append(p)
        cands.sort(key=lambda p: -(float(p['Удар']) * _ready_mult(p) + float(p['Тактика']) * _ready_mult(p) + float(p['Аура']) * 0.5))
        return cands

    shooters_home = shooters(lineup_home)
    shooters_away = shooters(lineup_away)

    gk_home = lineup_home.get('В', [None])[0]
    gk_away = lineup_away.get('В', [None])[0]

    def p_score(shooter, gk):
        sh = float(shooter['Удар']) * _ready_mult(shooter)
        tactics = float(shooter['Тактика']) * _ready_mult(shooter)
        if gk is not None:
            g = float(gk['ОР_эфф']) * _ready_mult(gk)
            save_bonus = _perk_sum(_parse_perks(gk.get('Перки')), 'set_piece_save')
        else:
            g = 50.0
            save_bonus = 0.0
        base = 0.75 + 0.10 * _sigmoid((sh + tactics * 0.3 - g) / 20)
        base *= (1 - min(0.25, save_bonus))
        perks = _parse_perks(shooter.get('Перки'))
        base *= (1 + _perk_sum(perks, 'goal') * 0.3)
        return float(np.clip(base, 0.45, 0.95))

    shots = []
    home_score = 0
    away_score = 0

    for i in range(n_shots):
        if i < len(shooters_home):
            sh = shooters_home[i]
            p = p_score(sh, gk_away)
            scored = random() < p
            home_score += int(scored)
            shots.append({'team': 'home', 'order': i + 1, 'scorer': sh['Имя_чистое'], 'scored': scored, 'probability': round(p, 2)})
        if i < len(shooters_away):
            sh = shooters_away[i]
            p = p_score(sh, gk_home)
            scored = random() < p
            away_score += int(scored)
            shots.append({'team': 'away', 'order': i + 1, 'scorer': sh['Имя_чистое'], 'scored': scored, 'probability': round(p, 2)})

    max_rounds = 20
    r = 0
    while home_score == away_score and r < max_rounds:
        idx = n_shots + r
        if idx < len(shooters_home):
            sh = shooters_home[idx]
            p = p_score(sh, gk_away)
            scored = random() < p
            home_score += int(scored)
            shots.append({'team': 'home', 'order': idx + 1, 'scorer': sh['Имя_чистое'], 'scored': scored, 'probability': round(p, 2)})
        if idx < len(shooters_away):
            sh = shooters_away[idx]
            p = p_score(sh, gk_home)
            scored = random() < p
            away_score += int(scored)
            shots.append({'team': 'away', 'order': idx + 1, 'scorer': sh['Имя_чистое'], 'scored': scored, 'probability': round(p, 2)})
        r += 1

    winner = 'home' if home_score > away_score else ('away' if away_score > home_score else None)
    return {'home_score': home_score, 'away_score': away_score, 'winner': winner, 'shots': shots}


