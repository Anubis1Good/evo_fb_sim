# scout.py
import streamlit as st
import pandas as pd
import numpy as np
import main as M

st.set_page_config(layout='wide', page_title='Скаут-анализ состава')

ALL_POSITIONS = ['В', 'ЦЗ', 'ЛЗ', 'ПЗ', 'ОПЗ', 'ЦПЗ', 'ЛПЗ', 'ППЗ', 'АПЗ', 'ОФ', 'ЦН']
POS_NAMES = {
    'В': 'Вратарь',
    'ЦЗ': 'Центральный защитник',
    'ЛЗ': 'Левый защитник',
    'ПЗ': 'Правый защитник',
    'ОПЗ': 'Опорный полузащитник',
    'ЦПЗ': 'Центральный полузащитник',
    'ЛПЗ': 'Левый полузащитник',
    'ППЗ': 'Правый полузащитник',
    'АПЗ': 'Атакующий полузащитник',
    'ОФ': 'Оттянутый форвард',
    'ЦН': 'Центральный нападающий',
}

@st.cache_data(show_spinner=False)
def load_clean_df():
    df = M.load_data()
    df['Готовность'] = 0
    return df

df = load_clean_df()

st.title('🔍 Скаут-анализ и глубина состава')
if st.button('🔄 Обновить базу из players.xlsx'):
    load_clean_df.clear()
    st.rerun()

# =========================================================
# ВЫБОР КОМАНДЫ
# =========================================================
col1, col_prev, col2, col_next, col3 = st.columns([1.1, 0.35, 2.0, 0.35, 1.5])

with col1:
    kind = st.radio('Тип команды', ['клуб', 'сборная'], horizontal=True, key='scout_kind')

if kind == 'клуб':
    names = sorted(df['клуб_название'].dropna().unique())
else:
    names = sorted(df['сборная'].dropna().unique())

sel_key = f'scout_team_{kind}'
if sel_key not in st.session_state or st.session_state[sel_key] not in names:
    st.session_state[sel_key] = names[0] if names else None

def _switch_team(step):
    if names:
        idx = names.index(st.session_state[sel_key])
        st.session_state[sel_key] = names[(idx + step) % len(names)]
        st.session_state.scout_candidates = None

with col_prev:
    st.write('')
    st.write('')
    st.button('⬅️', help='Предыдущая команда', use_container_width=True, on_click=_switch_team, args=(-1,))

with col2:
    team_name = st.selectbox('Выберите команду', names, key=sel_key)

with col_next:
    st.write('')
    st.write('')
    st.button('➡️', help='Следующая команда', use_container_width=True, on_click=_switch_team, args=(1,))

with col3:
    st.write('')
    use_coach = st.checkbox('Учитывать буст главного тренера', value=True)


team_full = M.get_team(df, kind, team_name)

if len(team_full) == 0:
    st.warning('В выбранной команде нет игроков.')
    st.stop()

coaches = team_full[team_full['позиция'] == 'Т']
coach = coaches.sort_values('ОРЭ', ascending=False).iloc[0] if len(coaches) else None
players = team_full[team_full['позиция'] != 'Т'].copy()
players['Готовность'] = 0

if use_coach and coach is not None:
    players = M.apply_coach_to_team(players, coach)
    # Масштабируем ОРЭ пропорционально бусту тренера
    players['ОРЭ_итог'] = players['ОРЭ'].astype(float) * (1.0 + players['Тренер_буст'])
else:
    players['ОРЭ_итог'] = players['ОРЭ'].astype(float)
    players['Тренер_буст'] = 0.0

def pos_ore_rating(row, target_pos):
    if target_pos == 'В':
        return float(row['ОРЭ_итог'])
    pen = M.position_penalty(row, target_pos)
    return float(row['ОРЭ_итог']) * (1.0 - pen)

# =========================================================
# СВОДКА ПО КОМАНДЕ
# =========================================================
st.markdown('---')
m1, m2, m3, m4 = st.columns([1, 1, 1, 1.8])
m1.metric('Всего игроков (без тренера)', len(players))
m2.metric('Средний ОРЭ', f"{players['ОРЭ_итог'].mean():.1f}")
m3.metric('Макс. ОРЭ в команде', f"{players['ОРЭ_итог'].max():.1f}")
if coach is not None:
    m4.metric('Тренер', coach['Имя_чистое'], delta=f"ОРЭ {float(coach['ОРЭ']):.1f}", delta_color='off')
else:
    m4.metric('Тренер', 'Отсутствует')


# =========================================================
# АНАЛИЗ ПО ПОЗИЦИЯМ
# =========================================================
st.markdown('### 📋 Анализ по позициям и глубина состава')

team_avg_ore = float(players['ОРЭ_итог'].mean())
pos_rows = []
weak_spots = []

for pos in ALL_POSITIONS:
    if pos == 'В':
        primary_df = players[players['позиция'] == 'В']
        universal_df = players.iloc[0:0]
    else:
        primary_df = players[(players['позиция'] != 'В') & (players['спец1'] == pos)]
        can_play_mask = players.apply(
            lambda r: (r['позиция'] != 'В') and (r['спец1'] != pos) and (M.position_penalty(r, pos) <= 0.05),
            axis=1
        )
        universal_df = players[can_play_mask]

    all_capable = pd.concat([primary_df, universal_df])
    if len(all_capable) > 0:
        all_capable = all_capable.copy()
        all_capable['_r'] = [pos_ore_rating(r, pos) for _, r in all_capable.iterrows()]
        all_capable = all_capable.sort_values('_r', ascending=False)

        ratings_on_pos = all_capable['_r'].tolist()
        best_r = ratings_on_pos[0]
        avg_all_r = float(np.mean(ratings_on_pos))
        avg_top2_r = float(np.mean(ratings_on_pos[:2]))
        best_names = ', '.join(
            f"{r['Имя_чистое']} ({r['_r']:.1f})" for _, r in all_capable.head(3).iterrows()
        )
    else:
        best_r = 0.0
        avg_all_r = 0.0
        avg_top2_r = 0.0
        best_names = '—'

    cnt_primary = len(primary_df)
    cnt_total = len(all_capable)

    if cnt_total == 0:
        status = '🔴 Пусто (нужен трансфер!)'
        weak_spots.append(f"**{pos} ({POS_NAMES[pos]})** — вообще нет игроков")
    elif cnt_total == 1:
        status = '🟠 Нет дублёра (1 игрок)'
        weak_spots.append(f"**{pos} ({POS_NAMES[pos]})** — всего 1 игрок на позицию")
    elif best_r < team_avg_ore - 6.0:
        status = '🟡 Слабый уровень основы'
        weak_spots.append(f"**{pos} ({POS_NAMES[pos]})** — лидер ({best_r:.1f}) заметно слабее среднего ОРЭ команды ({team_avg_ore:.1f})")
    else:
        status = '🟢 Укомплектована'

    pos_rows.append({
        'Поз': pos,
        'Роль': POS_NAMES[pos],
        'Профильных (спец1)': cnt_primary,
        'Универсалов (спец2/3/перк)': len(universal_df),
        'Всего на позицию': cnt_total,
        'Лучший ОРЭ': round(best_r, 1) if best_r > 0 else 0.0,
        'Средний ОРЭ (Топ-2)': round(avg_top2_r, 1) if avg_top2_r > 0 else 0.0,
        'Средний ОРЭ (все)': round(avg_all_r, 1) if avg_all_r > 0 else 0.0,
        'Статус': status,
        'Топ игроки на позиции': best_names,
    })

df_pos = pd.DataFrame(pos_rows)
st.dataframe(df_pos, hide_index=True, use_container_width=True)

if weak_spots:
    st.warning('**🎯 Критические проблемы состава:**\n\n' + '\n'.join(f'- {w}' for w in weak_spots))
else:
    st.success('✅ Критических дыр по количеству игроков нет.')

# Топ-3 самых слабых позиции по силе игроков (даже если формально они заполнены)
top_weak_by_rating = sorted(
    pos_rows,
    key=lambda x: (x['Лучший ОРЭ'], x['Средний ОРЭ (Топ-2)'])
)[:3]

weak_lines = []
for item in top_weak_by_rating:
    diff_from_avg = item['Лучший ОРЭ'] - team_avg_ore
    weak_lines.append(
        f"**{item['Поз']} ({item['Роль']})** — лучший ОРЭ: **{item['Лучший ОРЭ']}** "
        f"({diff_from_avg:+.1f} от среднего по команде), средний Топ-2: **{item['Средний ОРЭ (Топ-2)']}**"
    )

st.info(
    '**📈 Топ-3 позиции для приоритетного усиления (самые низкие по рейтингу):**\n\n'
    + '\n'.join(f'{idx + 1}. {line}' for idx, line in enumerate(weak_lines))
)
# Топ-3 кандидата на продажу (лишние игроки с низким рейтингом на перегруженных позициях)
# Сначала считаем, сколько всего человек закрывает каждую позицию
pos_counts = {row['Поз']: row['Всего на позицию'] for row in pos_rows}

sell_candidates = {}  # name -> {'player': row, 'reason': str, 'score': float}

for pos in ALL_POSITIONS:
    if pos_counts[pos] <= 2:
        continue

    if pos == 'В':
        cap_df = players[players['позиция'] == 'В'].copy()
    else:
        mask = players.apply(
            lambda r: (r['позиция'] != 'В') and (M.position_penalty(r, pos) <= 0.05),
            axis=1
        )
        cap_df = players[mask].copy()

    if len(cap_df) <= 2:
        continue

    cap_df['_r'] = [pos_ore_rating(r, pos) for _, r in cap_df.iterrows()]
    cap_df = cap_df.sort_values('_r', ascending=False)
    best_on_pos = cap_df.iloc[0]['_r']

    # Берем игроков ниже топ-2 на этой позиции
    for rank_idx, (_, p) in enumerate(cap_df.iloc[2:].iterrows(), start=3):
        p_name = p['Имя_чистое']
        p_ore = float(p['ОРЭ_итог'])

        # Проверяем, не является ли игрок единственным/вторым на другой дефицитной позиции
        needed_elsewhere = False
        for other_pos in ALL_POSITIONS:
            if other_pos != pos and pos_counts[other_pos] <= 2:
                if other_pos == 'В' and p['позиция'] == 'В':
                    needed_elsewhere = True
                elif other_pos != 'В' and p['позиция'] != 'В' and M.position_penalty(p, other_pos) <= 0.05:
                    needed_elsewhere = True
        if needed_elsewhere:
            continue

        # Считаем индекс "лишнего" игрока: чем больше перебор на позиции и ниже рейтинг, тем выше приоритет продажи
        excess_bonus = (pos_counts[pos] - 2) * 5.0
        gap_from_best = best_on_pos - p['_r']
        sell_priority = excess_bonus + gap_from_best - (p_ore - team_avg_ore)

        if p_name not in sell_candidates or sell_priority > sell_candidates[p_name]['priority']:
            cits = [str(p[c]).strip() for c in ('гражд1', 'гражд2') if c in p.index and pd.notna(p.get(c)) and str(p[c]).strip()]
            sell_candidates[p_name] = {
                'name': p_name,
                'pos': p['спец1'] if pd.notna(p.get('спец1')) else p['позиция'],
                'cit': ', '.join(cits) if cits else 'без гражданства',
                'ore': p_ore,
                'reason': f"{rank_idx}-й выбор на **{pos}** (всего игроков на позиции: {pos_counts[pos]}, отставание от лидера: -{gap_from_best:.1f})",
                'priority': sell_priority,
            }


top_sell = sorted(sell_candidates.values(), key=lambda x: -x['priority'])[:3]

if top_sell:
    sell_lines = [
        f"**{c['name']}** ({c['pos']}, {c['cit']}, ОРЭ **{c['ore']:.1f}**) — {c['reason']}"
        for c in top_sell
    ]
    st.error(
        '**💰 Топ-3 кандидата на продажу (разгрузка перегруженных позиций):**\n\n'
        + '\n'.join(f'{idx + 1}. {line}' for idx, line in enumerate(sell_lines))
    )

else:
    st.success('💼 Лишних игроков на перегруженных позициях нет — продавать никого не требуется.')


# =========================================================
# АНАЛИЗ ПО ГРАЖДАНСТВУ (гражд1 и гражд2) И ПОЛНЫЙ РОСТЕР
# =========================================================
st.markdown('---')
colLeft, colRight = st.columns([1.3, 2.2])

with colLeft:
    st.markdown('### 🌍 Гражданство игроков (гражд1 + гражд2)')
    g1 = players['гражд1'].dropna().astype(str).str.strip() if 'гражд1' in players.columns else pd.Series(dtype=str)
    g2 = players['гражд2'].dropna().astype(str).str.strip() if 'гражд2' in players.columns else pd.Series(dtype=str)
    g1 = g1[g1 != '']
    g2 = g2[g2 != '']

    all_citizenships = pd.concat([g1, g2], ignore_index=True)
    if len(all_citizenships) > 0:
        nat_df = all_citizenships.value_counts().reset_index()
        nat_df.columns = ['Гражданство', 'Игроков с паспортом']
        nat_df['% от состава'] = (nat_df['Игроков с паспортом'] / len(players) * 100).round(1)
        st.dataframe(nat_df, hide_index=True, use_container_width=True)
    else:
        st.info('Данные в колонках гражд1 / гражд2 не заполнены.')

with colRight:
    st.markdown('### 👥 Весь ростер команды (по ОРЭ, без случайности)')
    roster_rows = []
    for _, p in players.sort_values('ОРЭ_итог', ascending=False).iterrows():
        specs = [str(p[c]) for c in ('спец1', 'спец2', 'спец3') if pd.notna(p.get(c)) and str(p[c]).strip()]
        cits = [str(p[c]).strip() for c in ('гражд1', 'гражд2') if c in p.index and pd.notna(p.get(c)) and str(p[c]).strip()]
        roster_rows.append({
            'Имя': p['Имя_чистое'],
            'Поз': p['позиция'],
            'Спец.': ' / '.join(specs) if specs else '—',
            'Гражданство': ', '.join(cits) if cits else '—',
            'ОРЭ': round(float(p['ОРЭ']), 1),
            'ОРЭ с тренером': round(float(p['ОРЭ_итог']), 1),
            'Перк': M.perk_display(p['Перки']),
            'Сост': int(p.get('Состояние', 0)),
            'Аура': int(p['Аура']),
            'Скор': int(p['Скорость']),
            'Удар': int(p['Удар']),
            'Пас': int(p['Пас']),
            'Отбор': int(p['Отбор']),
            'Верх': int(p['Верх']),
            'Такт': int(p['Тактика']),
        })
    st.dataframe(pd.DataFrame(roster_rows), hide_index=True, use_container_width=True)

# =========================================================
# ТРАНСФЕРНЫЙ ПОИСК ИГРОКОВ ПО БАЗЕ
# =========================================================
st.markdown('---')
st.markdown('## 🔎 Поиск усиления на позицию')

colF1, colF2, colF3, colF4 = st.columns([1.2, 1.5, 1.5, 1.3])

with colF1:
    search_pos = st.selectbox('Целевая позиция', ALL_POSITIONS + ['Т'], index=0)
    include_univ = st.checkbox('Учитывать универсалов (спец2/3/перк)', value=True, disabled=(search_pos == 'Т'))


with colF2:
    # Собираем все доступные гражданства из всей базы
    all_g1 = df['гражд1'].dropna().astype(str).str.strip() if 'гражд1' in df.columns else pd.Series(dtype=str)
    all_g2 = df['гражд2'].dropna().astype(str).str.strip() if 'гражд2' in df.columns else pd.Series(dtype=str)
    unique_cits = sorted(set(all_g1[all_g1 != '']).union(set(all_g2[all_g2 != ''])))

    use_cit_filter = st.checkbox('Фильтр по гражданству', value=False)
    selected_cits = st.multiselect(
        'Выберите гражданство',
        unique_cits,
        disabled=not use_cit_filter,
        placeholder='Любое гражданство'
    )

with colF3:
    use_ore_filter = st.checkbox(
        f'Фильтр по ОРЭ команды ({team_avg_ore:.1f} ± Δ)',
        value=True
    )
    ore_delta = st.slider(
        'Допуск ± от среднего ОРЭ команды',
        min_value=1.0, max_value=40.0, value=10.0, step=0.5,
        disabled=not use_ore_filter
    )

with colF4:
    exclude_own = st.checkbox('Исключить игроков текущей команды', value=True)
    st.markdown('**Статус (`НаТран`):**')
    tr_2 = st.checkbox('2 — Свободный агент', value=True)
    tr_1 = st.checkbox('1 — На трансфере', value=True)
    tr_0 = st.checkbox('0 — Можно купить', value=True)
    tr_m1 = st.checkbox('-1 — Нельзя купить', value=False)
    tr_m2 = st.checkbox('-2 — Тренер (нельзя назначить)', value=False)
    tr_m3 = st.checkbox('-3 — Тренер в сборной', value=False)


if 'scout_candidates' not in st.session_state:
    st.session_state.scout_candidates = None

if st.button('🔍 Найти кандидатов на позицию'):
    if search_pos == 'Т':
        pool = df[df['позиция'] == 'Т'].copy()
    else:
        pool = df[df['позиция'] != 'Т'].copy()
    pool['Готовность'] = 0

    # 1. Исключаем свою команду при необходимости
    if exclude_own:
        if kind == 'клуб':
            pool = pool[pool['клуб_название'] != team_name]
        else:
            pool = pool[pool['сборная'] != team_name]

    # 2. Фильтр по всем кодам в колонке "НаТран"
    # 2. Ищем колонку, начинающуюся на "НаТран" (на случай обрезанного имени или пробелов)
    nt_col = next((c for c in pool.columns if str(c).strip().startswith('НаТран')), None)
    if nt_col is not None:
        allowed_codes = []
        if tr_2:
            allowed_codes.append(2)
        if tr_1:
            allowed_codes.append(1)
        if tr_0:
            allowed_codes.append(0)
        if tr_m1:
            allowed_codes.append(-1)
        if tr_m2:
            allowed_codes.append(-2)
        if tr_m3:
            allowed_codes.append(-3)

        raw_nt = pool[nt_col].astype(str).str.strip().str.replace(',', '.')
        nt_numeric = pd.to_numeric(raw_nt, errors='coerce').fillna(999).astype(int)
        pool = pool[nt_numeric.isin(allowed_codes)]
    else:
        st.warning(f"Колонка 'НаТран' не найдена в таблице! Доступные колонки: {list(pool.columns)}")


    # 3. Фильтр по гражданству (проверяем оба паспорта: гражд1 и гражд2)
    if use_cit_filter and selected_cits:
        g1_col = pool['гражд1'].fillna('').astype(str).str.strip() if 'гражд1' in pool.columns else pd.Series('', index=pool.index)
        g2_col = pool['гражд2'].fillna('').astype(str).str.strip() if 'гражд2' in pool.columns else pd.Series('', index=pool.index)
        cit_mask = g1_col.isin(selected_cits) | g2_col.isin(selected_cits)
        pool = pool[cit_mask]

    # 4. Примеряем буст тренера (только для игроков)
    if search_pos != 'Т' and use_coach and coach is not None:
        pool = M.apply_coach_to_team(pool, coach)
        pool['ОРЭ_база_тренер'] = pool['ОРЭ'].astype(float) * (1.0 + pool['Тренер_буст'])
    else:
        pool['ОРЭ_база_тренер'] = pool['ОРЭ'].astype(float)

    # 5. Отбор по позиции и расчёт ОРЭ
    if search_pos in ('В', 'Т'):
        if search_pos == 'В':
            pool = pool[pool['позиция'] == 'В'].copy()
        pool['ОРЭ_на_поз'] = pool['ОРЭ_база_тренер']
    else:
        pool = pool[pool['позиция'] != 'В'].copy()
        if include_univ:
            pen_series = pool.apply(lambda r: M.position_penalty(r, search_pos), axis=1)
            pool = pool[pen_series <= 0.05].copy()
            pool['ОРЭ_на_поз'] = pool['ОРЭ_база_тренер'] * (1.0 - pen_series[pool.index])
        else:
            pool = pool[pool['спец1'] == search_pos].copy()
            pool['ОРЭ_на_поз'] = pool['ОРЭ_база_тренер']



    # 5. Фильтр по диапазону ОРЭ относительно среднего рейтинга команды
    if use_ore_filter and len(pool) > 0:
        min_ore = team_avg_ore - ore_delta
        max_ore = team_avg_ore + ore_delta
        pool = pool[(pool['ОРЭ_на_поз'] >= min_ore) & (pool['ОРЭ_на_поз'] <= max_ore)]

    if len(pool) == 0:
         st.session_state.scout_candidates = pd.DataFrame()
    else:
        res_rows = []
        for _, p in pool.sort_values('ОРЭ_на_поз', ascending=False).iterrows():
            specs = [str(p[c]) for c in ('спец1', 'спец2', 'спец3') if pd.notna(p.get(c)) and str(p[c]).strip()]
            cits = [str(p[c]).strip() for c in ('гражд1', 'гражд2') if c in p.index and pd.notna(p.get(c)) and str(p[c]).strip()]

            row_dict = {
                'Имя': p['Имя_чистое'],
                'Клуб': p['клуб_название'] if pd.notna(p.get('клуб_название')) else 'Свободный агент',
                'Сборная': str(p['сборная']).strip() if pd.notna(p.get('сборная')) and str(p['сборная']).strip() else '—',
                'Гражданство': ', '.join(dict.fromkeys(cits)) if cits else '—',
                'Спец.': ' / '.join(specs) if specs else '—',
                'ОР': round(float(p['ОР']), 1),
                'Сост': int(p.get('Состояние', 0)),
                'ОРЭ': round(float(p['ОРЭ']), 1),
                f'ОРЭ ({search_pos})': round(float(p['ОРЭ_на_поз']), 1),
                'Перк': M.perk_display(p['Перки']),
            }
            for extra_col in ('Стоимос', 'ЭфСтои', 'ЗП', 'НаТран'):
                if extra_col in p.index and pd.notna(p.get(extra_col)):
                    val = p[extra_col]
                    if isinstance(val, (int, float)) and extra_col in ('Стоимос', 'ЭфСтои', 'ЗП'):
                        row_dict[extra_col] = f"{int(round(val)):,}".replace(',', ' ')
                    else:
                        row_dict[extra_col] = val

            row_dict.update({
                'Аура': int(p['Аура']) if pd.notna(p.get('Аура')) else 0,
                'Скор': int(p['Скорость']),
                'Удар': int(p['Удар']),
                'Пас': int(p['Пас']),
                'Отбор': int(p['Отбор']),
                'Верх': int(p['Верх']),
                'Такт': int(p['Тактика']),
            })
            res_rows.append(row_dict)
        st.session_state.scout_candidates = pd.DataFrame(res_rows)

# Выводим сохранённую таблицу (не пропадает при нажатии других кнопок)
cand_df = st.session_state.scout_candidates
if cand_df is not None:
    if len(cand_df) == 0:
        st.info('По заданным фильтрам кандидатов не найдено. Попробуйте расширить допуск ±ОРЭ или отключить часть фильтров.')
    else:
        st.success(f'Найдено кандидатов: **{len(cand_df)}**')
        st.dataframe(cand_df, hide_index=True, use_container_width=True)
# =========================================================
# БЫСТРЫЙ РАНДОМАЙЗЕР (-20 .. +20) ОДНОЙ КНОПКОЙ
# =========================================================
import time

st.markdown('---')
st.markdown('### 🎲 Генератор случайного значения (-20 .. +20)')

if 'scout_rand_val' not in st.session_state:
    st.session_state.scout_rand_val = int(np.random.randint(-20, 21))
    st.session_state.scout_roll_num = 1

colR1, colR2, _ = st.columns([1.2, 2.0, 3.0])

with colR1:
    num_placeholder = st.empty()
    num_placeholder.metric(
        'Выпавшее число',
        f"{st.session_state.scout_rand_val:+d}",
        delta=f"бросок #{st.session_state.scout_roll_num}",
        delta_color='off'
    )

with colR2:
    st.write('')
    if st.button('🎲 Сгенерировать и скопировать'):
        # Короткое минималистичное мигание при обновлении
        num_placeholder.metric('Выпавшее число', '...', delta='обновление...', delta_color='off')
        time.sleep(0.08)

        final_val = int(np.random.randint(-20, 21))
        st.session_state.scout_rand_val = final_val
        st.session_state.scout_roll_num += 1

        num_placeholder.metric(
            'Выпавшее число',
            f"{final_val:+d}",
            delta=f"бросок #{st.session_state.scout_roll_num}",
            delta_color='off'
        )

        try:
            pd.Series([final_val]).to_clipboard(index=False, header=False)
            st.toast(f"Скопировано: {final_val}")
        except Exception as err:
            st.error(f"Ошибка копирования: {err}")


