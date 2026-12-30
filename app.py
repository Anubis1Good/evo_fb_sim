# app.py
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np

import main as M
import match_sim

st.set_page_config(layout='wide', page_title='Составы')

# ---------- CSS: растягиваем контейнер ----------
st.markdown("""
<style>
.block-container {
    padding-left: 1rem !important;
    padding-right: 1rem !important;
    max-width: 100% !important;
}
.js-plotly-plot, .plot-container {
    width: 100% !important;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# КЭШ
# =========================================================
@st.cache_data(show_spinner=False)
def get_base_df():
    return M.load_data()

@st.cache_data(show_spinner=False)
def get_schemas():
    return M.load_schemas()

@st.cache_data(show_spinner=False)
def cached_build_team(kind, name, readiness_hash):
    df = st.session_state.df
    team_full = M.get_team(df, kind, name)
    if len(team_full) == 0:
        return None

    # Отделяем тренера от полевых
    coaches = team_full[team_full['позиция'] == 'Т']
    coach = coaches.sort_values('ОР', ascending=False).iloc[0] if len(coaches) else None
    field = team_full[team_full['позиция'] != 'Т'].copy()

    field = M.augment_with_phantoms(field, max_total=22, penalty=0.5)
    field = M.apply_coach_to_team(field, coach)
    # Добиваем только полевых (тренера уже выделили)

    schemas = get_schemas()
    schema_name, _ = M.pick_best_schema(field, schemas)
    vec = schemas[schema_name]
    lineup, total, used = M.pick_lineup(field, vec)
    bench, _coach2 = M.pick_bench(field, vec, used)

    return dict(
        team=field, schema=schema_name, vec=vec,
        lineup=lineup, total=total, bench=bench, coach=coach,
    )

# =========================================================
# ИНИЦИАЛИЗАЦИЯ SESSION STATE
# =========================================================
if 'df' not in st.session_state:
    st.session_state.df = M.recalc_readiness(get_base_df())

if 'match_result' not in st.session_state:
    st.session_state.match_result = None

if 'penalty_result' not in st.session_state:
    st.session_state.penalty_result = None

if 'prev_pair' not in st.session_state:
    st.session_state.prev_pair = None

if 'series_result' not in st.session_state:
    st.session_state.series_result = None

if 'league_table' not in st.session_state:
    st.session_state.league_table = None

schemas = get_schemas()
df = st.session_state.df

# =========================================================
# КООРДИНАТЫ ПОЛЯ
# =========================================================
POS_COORDS_REL = {
    'В':   (0.06, 0.50),
    'ЦЗ':  (0.28, 0.50),
    'ЛЗ':  (0.35, 0.10),
    'ПЗ':  (0.35, 0.9),
    'ОПЗ': (0.5, 0.50),
    'ЦПЗ': (0.6, 0.50),
    'ЛПЗ': (0.7, 0.1),
    'ППЗ': (0.7, 0.9),
    'АПЗ': (0.75, 0.50),
    'ОФ':  (0.85, 0.50),
    'ЦН':  (0.95, 0.50),
}

def rel_to_abs(x_rel, y, half):
    if half == 'home':
        return x_rel * 0.5, y
    return 1.0 - x_rel * 0.5, y

def spread_group(items, base_y, dy=0.28):
    n = len(items)
    if n == 0:
        return []
    if n == 1:
        return [(items[0][0], items[0][1], base_y)]
    ys = np.linspace(base_y - dy * (n - 1) / 2,
                     base_y + dy * (n - 1) / 2, n)
    return [(items[i][0], items[i][1], ys[i]) for i in range(n)]

def lineup_to_points(lineup, half):
    groups = {}
    for pos, plist in lineup.items():
        groups.setdefault(pos, []).extend(plist)

    points = []
    for pos, plist in groups.items():
        bx_rel, by = POS_COORDS_REL.get(pos, (0.5, 0.5))
        rows = spread_group([(pos, p) for p in plist], by)
        for _, p, y in rows:
            x, y_abs = rel_to_abs(bx_rel, y, half=half)
            points.append((x, y_abs, pos, p))
    return points

# =========================================================
# РИСОВАНИЕ ПОЛЯ
# =========================================================
def _stat_line(p):
    base = {s: float(p.get(f'{s}_база', p[s])) for s in M.STATS}
    eff  = {s: float(p[s]) for s in M.STATS}
    dom = M.STATS[M._dominant_idx(p)]
    parts = []
    for s in M.STATS:
        if s == dom:
            parts.append(f"{s}: {eff[s]:.0f} (дом)")
        else:
            parts.append(f"{s}: {base[s]:.0f}→{eff[s]:.0f}")
    return '<br>'.join(parts)

def draw_pitch(lineup_home, lineup_away, title=''):
    fig = go.Figure()

    fig.add_shape(type='rect', x0=0, y0=0, x1=1, y1=1,
                  line=dict(color='white', width=2),
                  fillcolor='#1e5631', layer='below')
    fig.add_shape(type='line', x0=0.5, y0=0, x1=0.5, y1=1,
                  line=dict(color='white', width=2))
    fig.add_shape(type='circle',
                  x0=0.5 - 0.10, y0=0.5 - 0.10,
                  x1=0.5 + 0.10, y1=0.5 + 0.10,
                  line=dict(color='white', width=2))
    fig.add_shape(type='rect', x0=0.0, y0=0.20, x1=0.17, y1=0.80,
                  line=dict(color='white', width=2))
    fig.add_shape(type='rect', x0=0.0, y0=0.36, x1=0.06, y1=0.64,
                  line=dict(color='white', width=2))
    fig.add_shape(type='rect', x0=0.83, y0=0.20, x1=1.0, y1=0.80,
                  line=dict(color='white', width=2))
    fig.add_shape(type='rect', x0=0.94, y0=0.36, x1=1.0, y1=0.64,
                  line=dict(color='white', width=2))

    for lineup, half, color in [(lineup_home, 'home', '#1f6feb'),
                                 (lineup_away, 'away', '#d13438')]:
        for x, y, pos, p in lineup_to_points(lineup, half=half):
            name = p['Имя_чистое']
            perk = M.perk_display(p['Перки'])
            base_rating = float(p['ОР'])
            rating = float(p.get('ОР_эфф', base_rating))
            ready = int(p['Готовность'])
            boost = float(p.get('Тренер_буст', 0.0))

            hover = (f"<b>{name}</b><br>"
                    f"Позиция: {pos}<br>"
                    f"ОР: {base_rating:.1f} → <b>{rating:.1f}</b><br>"
                    f"Готовность: {ready:+d}"
                    + (f"<br>Буст тренера: +{boost*100:.1f}%" if boost > 0 else "")
                    + (f"<br>Перк: {perk}" if perk else "")
                    + "<br><br>" + _stat_line(p))

            label = f"<b>{name}</b><br>{rating:.0f} ({ready:+d})"
            if perk:
                label += f"<br>{perk}"

            fig.add_trace(go.Scatter(
                x=[x], y=[y], mode='markers+text',
                marker=dict(
                    size=64,
                    color=color,
                    line=dict(color='#0b0b0b', width=3),
                ),
                text=[label],
                textposition='middle center',
                textfont=dict(size=12, color='#ffe066', family='Arial'),
                hovertext=[hover], hoverinfo='text',
                showlegend=False
            ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=26, color='white')),
        xaxis=dict(range=[-0.02, 1.02], showgrid=False, zeroline=False,
                   showticklabels=False, visible=False, fixedrange=True),
        yaxis=dict(range=[-0.02, 1.02], showgrid=False, zeroline=False,
                   showticklabels=False, visible=False, fixedrange=True),
        plot_bgcolor='#1e5631',
        paper_bgcolor='#0e1a12',
        autosize=True,
        height=900,
        margin=dict(l=10, r=10, t=60, b=10)
    )
    return fig

# =========================================================
# ТАБЛИЦЫ
# =========================================================
def lineup_to_records(lineup):
    rows = []
    for pos, plist in lineup.items():
        for pl in plist:
            boost = float(pl.get('Тренер_буст', 0.0))
            base_or = float(pl['ОР'])
            eff_or = float(pl.get('ОР_эфф', base_or))
            rows.append(dict(
                Поз=pos,
                Имя=pl['Имя_чистое'],
                ОР=round(base_or, 1),
                ОР_эфф=round(eff_or, 1),
                Буст=f"+{boost*100:.1f}%" if boost > 0 else "—",
                Гот=int(pl['Готовность']),
                Перк=M.perk_display(pl['Перки']),
            ))
    return rows

def bench_to_records(bench):
    rows = []
    for pos, pl in bench:
        boost = float(pl.get('Тренер_буст', 0.0))
        base_or = float(pl['ОР'])
        eff_or = float(pl.get('ОР_эфф', base_or))
        rows.append(dict(
            Поз=pos,
            Имя=pl['Имя_чистое'],
            ОР=round(base_or, 1),
            ОР_эфф=round(eff_or, 1),
            Буст=f"+{boost*100:.1f}%" if boost > 0 else "—",
            Гот=int(pl['Готовность']),
            Перк=M.perk_display(pl['Перки']),
        ))
    return rows

def coach_line(coach, prof=None):
    if coach is None:
        return None
    name = coach['Имя_чистое']
    rating = float(coach['ОР'])
    ready = int(coach.get('Готовность', 0))
    eff_rating = float(coach.get('ОР_эфф', rating * (1.0 + ready / 100.0)))
    perk = M.perk_display(coach['Перки'])
    s = f"**Тренер:** {name} — ОР {rating:.1f} → **{eff_rating:.1f}** ({ready:+d})"
    if perk:
        s += f" {perk}"
    if prof is not None:
        doms = sorted(M.STATS, key=lambda x: -prof[x])[:3]
        best = ', '.join(f"{d} +{prof[d]*100:.0f}%" for d in doms if prof[d] > 0)
        if best:
            s += f"\n\n**Сильные стороны:** {best}"
    return s


# =========================================================
# UI
# =========================================================
st.title('⚽ Составы команд')

colA, colB, _ = st.columns([1, 1, 4])
with colA:
    if st.button('🎲 Пересчитать готовность'):
        st.session_state.df = M.recalc_readiness(get_base_df())
        cached_build_team.clear()
        st.session_state.match_result = None
        st.session_state.penalty_result = None
        st.rerun()
with colB:
    if st.button('🔁 Пересчитать схемы'):
        cached_build_team.clear()
        st.session_state.match_result = None
        st.session_state.penalty_result = None
        st.rerun()

# =========================================================
# ВЫБОР КОМАНД
# =========================================================
left, right = st.columns(2)

with left:
    st.subheader('🏠 Домашняя')
    kind_home = st.radio('Тип', ['сборная', 'клуб'],
                         key='kind_home', horizontal=True)
    if kind_home == 'сборная':
        names_home = sorted(df['сборная'].dropna().unique())
    else:
        names_home = sorted(df['клуб_название'].dropna().unique())
    team_home = st.selectbox('Команда', names_home, key='team_home')

with right:
    st.subheader('✈️ Гостевая')
    kind_away = st.radio('Тип ', ['сборная', 'клуб'],
                         key='kind_away', horizontal=True)
    if kind_away == 'сборная':
        names_away = sorted(df['сборная'].dropna().unique())
    else:
        names_away = sorted(df['клуб_название'].dropna().unique())
    team_away = st.selectbox('Команда ', names_away, key='team_away')

# сброс результатов при смене пары
current_pair = (kind_home, team_home, kind_away, team_away)
if st.session_state.prev_pair != current_pair:
    st.session_state.prev_pair = current_pair
    st.session_state.match_result = None
    st.session_state.penalty_result = None
    st.session_state.series_result = None


def team_readiness_hash(kind, name):
    t = M.get_team(st.session_state.df, kind, name)
    if len(t) == 0:
        return 'empty'
    return str(int(t['Готовность'].sum()) * 1000 + len(t))

res_home = cached_build_team(kind_home, team_home,
                             team_readiness_hash(kind_home, team_home))
res_away = cached_build_team(kind_away, team_away,
                             team_readiness_hash(kind_away, team_away))

# =========================================================
# КНОПКИ СИМУЛЯЦИИ + ДОМАШНЕЕ ПРЕИМУЩЕСТВО
# =========================================================
if res_home and res_away:
    st.markdown('---')
    st.markdown('### ⚔️ Симуляция матча')

    colH1, colH2 = st.columns([1, 3])
    with colH1:
        home_adv_on = st.checkbox('🏟 Домашнее преимущество', value=True)
    with colH2:
        home_adv_strength = st.slider(
            'Сила домашнего преимущества', 0.0, 2.0, 1.0, 0.1,
            disabled=not home_adv_on,
        )

    colM1, colM2, colM3, _ = st.columns([1.2, 1.2, 1.4, 2])
    with colM1:
        if st.button('⚔️ Симулировать матч'):
            st.session_state.match_result = match_sim.simulate_match(
                res_home['lineup'], res_home['coach'],
                res_away['lineup'], res_away['coach'],
                bench_home=res_home['bench'],
                bench_away=res_away['bench'],
                home_adv_on=home_adv_on,
                home_adv_strength=home_adv_strength,
            )
            st.session_state.penalty_result = None
            st.session_state.series_result = None
    with colM2:
        if st.button('🎯 Серия пенальти'):
            st.session_state.penalty_result = match_sim.simulate_penalty_shootout(
                res_home['lineup'], res_home['coach'],
                res_away['lineup'], res_away['coach'],
            )
            st.session_state.match_result = None
            st.session_state.series_result = None
    with colM3:
        if st.button('📊 Серия из 100 матчей'):
            N_SIMS = 100
            wins_h = wins_a = draws = 0
            goals_h = goals_a = 0
            xg_h = xg_a = 0.0
            scores_count = {}

            for _ in range(N_SIMS):
                r = match_sim.simulate_match(
                    res_home['lineup'], res_home['coach'],
                    res_away['lineup'], res_away['coach'],
                    bench_home=res_home['bench'],
                    bench_away=res_away['bench'],
                    home_adv_on=home_adv_on,
                    home_adv_strength=home_adv_strength,
                )
                sh, sa = r['score']['home'], r['score']['away']
                goals_h += sh
                goals_a += sa
                xg_h += r['expected']['xg_home']
                xg_a += r['expected']['xg_away']

                if sh > sa:
                    wins_h += 1
                elif sa > sh:
                    wins_a += 1
                else:
                    draws += 1

                sc_str = f"{sh}:{sa}"
                scores_count[sc_str] = scores_count.get(sc_str, 0) + 1

            st.session_state.series_result = {
                'n': N_SIMS,
                'wins_h': wins_h,
                'draws': draws,
                'wins_a': wins_a,
                'avg_gh': goals_h / N_SIMS,
                'avg_ga': goals_a / N_SIMS,
                'avg_xgh': xg_h / N_SIMS,
                'avg_xga': xg_a / N_SIMS,
                'scores': sorted(scores_count.items(), key=lambda x: -x[1]),
            }
            st.session_state.match_result = None
            st.session_state.penalty_result = None


    # =========================================================
    # РЕЗУЛЬТАТ МАТЧА
    # =========================================================
    result = st.session_state.get('match_result')
    if result:
        sh, sa = result['score']['home'], result['score']['away']
        st.markdown(f"## 🏁 {team_home} **{sh} : {sa}** {team_away}")

        exp = result.get('expected', {})
        if exp:
            eff_home = exp.get('eff_or_home', exp['or_home'] * exp['home_strength_mult'] * exp['motivation_home'])
            eff_away = exp.get('eff_or_away', exp['or_away'] * exp['away_strength_mult'])
            st_h_txt = exp.get('style_home', '')
            st_a_txt = exp.get('style_away', '')
            st.caption(
                f"Базовый ОР: {exp['or_home']:.1f} vs {exp['or_away']:.1f}  |  "
                f"Итоговый ОР в матче: {eff_home:.1f} vs {eff_away:.1f} (Δ = {eff_home - eff_away:+.1f})  |  "
                f"Накопленный xG: {exp['xg_home']:.2f} vs {exp['xg_away']:.2f}\n\n"
                f"Тактика: **{st_h_txt}** vs **{st_a_txt}**"
            )



        # ---- ВЫВОД МОДИФИКАТОРОВ МАТЧА ----
        mods = result.get('modifiers', {})
        if mods:
            def _show_mod_box(box_type, text):
                if box_type == 'success':
                    st.success(text)
                elif box_type == 'error':
                    st.error(text)
                elif box_type == 'warning':
                    st.warning(text)
                else:
                    st.info(text)

            if mods.get('env'):
                e_mod = mods['env']
                _show_mod_box(e_mod['type'], f"**{e_mod['title']}:** {e_mod['desc']}")

            for side_key, t_name in (('home_team', team_home), ('away_team', team_away)):
                if mods.get(side_key):
                    t_mod = mods[side_key]
                    _show_mod_box(t_mod['type'], f"**[{t_name}] {t_mod['title']}:** {t_mod['desc']}")

            for pm in mods.get('players', []):
                t_name = team_home if pm['team'] == 'home' else team_away
                box_t = 'success' if pm['code'] == 'glory' else 'error'
                _show_mod_box(box_t, f"**[{t_name}] {pm['title']}:** {pm['name']} ({pm['pos']})")

        stats = result['stats']
        st.markdown(
            f"**Владение:** {stats['home']['possession']}% — "
            f"{stats['away']['possession']}%  |  "
            f"**Удары:** {stats['home']['shots']} — {stats['away']['shots']}  |  "
            f"**В створ:** {stats['home']['on_target']} — {stats['away']['on_target']}  |  "
            f"**Углы:** {stats['home']['corners']} — {stats['away']['corners']}  |  "
            f"**Фолы:** {stats['home']['fouls']} — {stats['away']['fouls']}  |  "
            f"**ЖК:** {stats['home']['yellow']} — {stats['away']['yellow']}  |  "
            f"**КК:** {stats['home']['red']} — {stats['away']['red']}  |  "
            f"**Пенальти:** {stats['home']['penalties']} — {stats['away']['penalties']} "
            f"(забито {stats['home']['goals_from_pen']} — {stats['away']['goals_from_pen']})  |  "
            f"**Травмы:** {stats['home']['injuries']} — {stats['away']['injuries']}"
        )

        # ---- ГОЛЫ ----
        goals = [e for e in result['events'] if e['type'] == 'goal']
        st.markdown('### ⚽ Голы')
        if goals:
            for e in goals:
                team_name = team_home if e['team'] == 'home' else team_away
                assister = e.get('assister')
                assist_str = f"  (пас: {assister})" if assister else "  (без передачи)"
                st.markdown(
                    f"**{e['minute']}'** — {team_name}: "
                    f"**{e['scorer']}**{assist_str}  —  _{e.get('detail','')}_"
                )
        else:
            st.markdown('_Без голов._')

        # ---- НЕРЕАЛИЗОВАННЫЕ ПЕНАЛЬТИ ----
        pen_miss = [e for e in result['events'] if e['type'] == 'penalty_miss']
        if pen_miss:
            st.markdown('### ❌ Нереализованные пенальти')
            for e in pen_miss:
                team_name = team_home if e['team'] == 'home' else team_away
                st.markdown(f"**{e['minute']}'** — {team_name}: {e['detail']}")

        # ---- ТАБЛИЦА ИГРОКОВ И КПД ----
        st.markdown('### 📊 Статистика игроков и КПД')
        p_stats = result.get('player_stats', {})
        if p_stats:
            max_kpd = max(st_data['rating'] for st_data in p_stats.values())
            p_rows = []
            for p_name, st_data in p_stats.items():
                team_name = team_home if st_data['team'] == 'home' else team_away
                total_passes = st_data['passes_ok'] + st_data['passes_fail']
                p_rows.append({
                    'Команда': team_name,
                    'Поз': st_data['pos'],
                    'Игрок': p_name,
                    'Мин': st_data['minutes'],
                    'MVP': 1 if st_data['rating'] == max_kpd else 0,
                    'КПД': st_data['rating'],
                    'Голы': st_data['goals'],
                    'Ассисты': st_data['assists'],
                    'Удары': st_data['shots'],
                    'В створ': st_data['on_target'],
                    'Пасы': total_passes,
                    'Точпасы': st_data['passes_ok'],
                    'Отборы': st_data['tackles_ok'],
                    'Сэйвы': st_data['saves'] if st_data['pos'] == 'В' else 0,
                    'Пропущено': st_data.get('goals_conceded', 0) if st_data['pos'] == 'В' else 0,
                    'ЖК': st_data['yellow'],
                    'КК': st_data['red'],
                    'Старт': st_data.get('started', 1),
                    'Замена': st_data.get('subbed_in', 0),
                })
            df_pstats = pd.DataFrame(p_rows).sort_values(
                by=['Команда', 'КПД'], ascending=[True, False]
            )
            colCopy1, colCopy2, _ = st.columns([1.8, 1.8, 3])
            with colCopy1:
                if st.button('📋 Скопировать без шапки (для Excel)'):
                    try:
                        df_pstats.to_clipboard(index=False, header=False, sep='\t', decimal='.')
                        st.toast('✅ Строки скопированы! Вставляйте в Excel (Ctrl+V).')
                    except Exception as err:
                        st.error(f'Не удалось скопировать: {err}')
            with colCopy2:
                if st.button('📑 Скопировать только шапку'):
                    try:
                        df_pstats.iloc[0:0].to_clipboard(index=False, header=True, sep='\t')
                        st.toast('✅ Шапка таблицы скопирована в буфер обмена!')
                    except Exception as err:
                        st.error(f'Не удалось скопировать: {err}')

            st.dataframe(df_pstats, hide_index=True, use_container_width=True)

        # ---- ЗАМЕНЫ ----
        subs = [e for e in result['events']
        if e['type'] in ('substitution', 'injury_sub')]
        if subs:
            st.markdown('### ↔ Замены')
            for e in subs:
                team_name = team_home if e['team'] == 'home' else team_away
                detail = e['detail']
                
                # Проверяем, есть ли суперзамена на той же минуте
                super_sub = next((s for s in result['events'] 
                                if s['type'] == 'super_sub' 
                                and s['minute'] == e['minute'] 
                                and s['team'] == e['team']), None)
                if super_sub:
                    detail += " ⭐ СУПЕРЗАМЕНА!"
                
                st.markdown(f"**{e['minute']}'** — {team_name}: {detail}")

        # ---- ТРАВМЫ ----
        injs = [e for e in result['events']
                if e['type'] in ('injury_sub', 'injury_no_sub')]
        if injs:
            st.markdown('### 🚑 Травмы')
            for e in injs:
                team_name = team_home if e['team'] == 'home' else team_away
                st.markdown(f"**{e['minute']}'** — {team_name}: {e['detail']}")

        # ---- КАРТОЧКИ ----
        cards = [e for e in result['events']
                 if e['type'] in ('yellow', 'red')]
        if cards:
            st.markdown('### 🟨🟥 Карточки')
            for e in cards:
                team_name = team_home if e['team'] == 'home' else team_away
                emoji = '🟨' if e['type'] == 'yellow' else '🟥'
                st.markdown(f"**{e['minute']}'** — {team_name}: {emoji} {e['detail']}")

        # ---- УСТАЛОСТЬ ----
        if 'fatigue' in result:
            fat = result['fatigue']
            nonzero = {k: v for k, v in fat.items() if v > 0.5}
            if nonzero:
                st.markdown('### 😮 Усталость (конец матча)')
                fat_rows = [{'Игрок': name, 'Усталость': round(v, 1)}
                            for name, v in sorted(nonzero.items(), key=lambda x: -x[1])]
                st.dataframe(pd.DataFrame(fat_rows),
                             hide_index=True, use_container_width=True)

        # ---- ВСЕ СОБЫТИЯ ----
        with st.expander('Все события матча'):
            for e in result['events']:
                team_name = team_home if e['team'] == 'home' else team_away
                line = f"{e['minute']:>3}'  [{team_name}]  "
                if e['type'] == 'shot_on':
                    line += f"🥅 {e['detail']}"
                elif e['type'] == 'goal':
                    assist = f" (пас: {e['assister']})" if e.get('assister') else ""
                    line += f"⚽ ГОЛ — {e['scorer']}{assist}  — {e.get('detail','')}"
                elif e['type'] == 'yellow':
                    line += f"🟨 ЖК — {e['detail']}"
                elif e['type'] == 'red':
                    line += f"🟥 КК — {e['detail']}"
                elif e['type'] == 'save':
                    line += f"🧤 {e['detail']}"
                elif e['type'] == 'corner':
                    line += "🚩 угловой"
                elif e['type'] == 'interception':
                    line += f"🛡 {e['detail']}"
                elif e['type'] == 'miss':
                    line += f"❌ {e['detail']}"
                elif e['type'] in ('substitution', 'injury_sub'):
                    line += f"↔ {e['detail']}"
                elif e['type'] == 'injury_no_sub':
                    line += f"🚑 {e['detail']}"
                elif e['type'] == 'penalty_miss':
                    line += f"❌ {e['detail']}"
                else:
                    line += f"{e['detail']}"
                st.write(line)

    # =========================================================
    # РЕЗУЛЬТАТ ПЕНАЛЬТИ
    # =========================================================
    pres = st.session_state.get('penalty_result')
    if pres:
        st.markdown(
            f"### 🎯 Серия пенальти: {team_home} "
            f"**{pres['home_score']} : {pres['away_score']}** {team_away}"
        )
        if pres['winner'] == 'home':
            st.success(f'Победа {team_home}')
        elif pres['winner'] == 'away':
            st.success(f'Победа {team_away}')
        else:
            st.info('Ничья — sudden death без лимита, быть не должно')

        st.markdown('**Удары:**')
        for s in pres['shots']:
            team_name = team_home if s['team'] == 'home' else team_away
            mark = '✅' if s['scored'] else '❌'
            st.write(
                f"{s['order']:>2}. {mark}  [{team_name}]  "
                f"{s['scorer']}  (шанс {s['probability']:.2f})"
            )
    # =========================================================
    # РЕЗУЛЬТАТ СЕРИИ ИЗ 100 МАТЧЕЙ
    # =========================================================
    sres = st.session_state.get('series_result')
    if sres:
        st.markdown(f"### 📊 Итоги серии из {sres['n']} матчей: {team_home} vs {team_away}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Победы {team_home}", f"{sres['wins_h']}%")
        m2.metric("Ничьи", f"{sres['draws']}%")
        m3.metric(f"Победы {team_away}", f"{sres['wins_a']}%")
        m4.metric("Средний тотал голов", f"{sres['avg_gh'] + sres['avg_ga']:.2f}")

        st.markdown(
            f"**Средний счёт:** {sres['avg_gh']:.2f} : {sres['avg_ga']:.2f}  |  "
            f"**Средний xG:** {sres['avg_xgh']:.2f} : {sres['avg_xga']:.2f}"
        )

        st.markdown('**Распределение счетов (Топ-10):**')
        top_scores = [
            {'Счёт': sc, 'Количество матчей': cnt, 'Доля, %': f"{cnt}%"}
            for sc, cnt in sres['scores'][:10]
        ]
        st.dataframe(pd.DataFrame(top_scores), hide_index=True, use_container_width=True)

# =========================================================
# ПОЛЕ И СОСТАВЫ
# =========================================================
if res_home and res_away:
    st.markdown('---')
    fig = draw_pitch(
        res_home['lineup'], res_away['lineup'],
        title=(f"{team_home}   {res_home['total']:.1f}   vs   "
               f"{res_away['total']:.1f}   {team_away}")
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={'displayModeBar': False, 'responsive': True},
    )

    c1, c2 = st.columns(2)
    LINEUP_HEIGHT = 42 * 11 + 40
    BENCH_HEIGHT = 42 * 11 + 40

    with c1:
        st.markdown(
            f"### 🏠 {team_home} — схема **{res_home['schema']}** "
            f"(Σ ОР = {res_home['total']:.1f})"
        )
        st.dataframe(
            pd.DataFrame(lineup_to_records(res_home['lineup'])),
            hide_index=True, use_container_width=True,
            height=LINEUP_HEIGHT
        )
        st.markdown('**Запасные:**')
        st.dataframe(
            pd.DataFrame(bench_to_records(res_home['bench'])),
            hide_index=True, use_container_width=True,
            height=BENCH_HEIGHT
        )
        cl = coach_line(res_home['coach'], M.coach_profile(res_home['coach']))
        if cl:
            st.markdown(cl)


    with c2:
        st.markdown(
            f"### ✈️ {team_away} — схема **{res_away['schema']}** "
            f"(Σ ОР = {res_away['total']:.1f})"
        )
        st.dataframe(
            pd.DataFrame(lineup_to_records(res_away['lineup'])),
            hide_index=True, use_container_width=True,
            height=LINEUP_HEIGHT
        )
        st.markdown('**Запасные:**')
        st.dataframe(
            pd.DataFrame(bench_to_records(res_away['bench'])),
            hide_index=True, use_container_width=True,
            height=BENCH_HEIGHT
        )
        cl = coach_line(res_away['coach'], M.coach_profile(res_away['coach']))
        if cl:
            st.markdown(cl)


else:
    st.warning('В одной из команд нет игроков.')

@st.cache_data(show_spinner=False)
def build_all_teams_cached(kind, readiness_seed):
    df_local = st.session_state.df
    if kind == 'сборная':
        all_t = sorted(df_local['сборная'].dropna().unique())
    else:
        all_t = sorted(df_local['клуб_название'].dropna().unique())

    built = {}
    for t_name in all_t:
        team_full = M.get_team(df_local, kind, t_name)
        if len(team_full) == 0:
            continue
        coaches = team_full[team_full['позиция'] == 'Т']
        coach = coaches.sort_values('ОР', ascending=False).iloc[0] if len(coaches) else None
        field = team_full[team_full['позиция'] != 'Т'].copy()
        if len(field) == 0:
            continue
        field = M.augment_with_phantoms(field, max_total=22, penalty=0.5)
        field = M.apply_coach_to_team(field, coach)
        schema_name, _ = M.pick_best_schema(field, schemas)
        vec = schemas[schema_name]
        lineup, total, used = M.pick_lineup(field, vec)
        bench, _ = M.pick_bench(field, vec, used)
        built[t_name] = dict(lineup=lineup, bench=bench, coach=coach)
    return built

# =========================================================
# ТУРНИРНАЯ ТАБЛИЦА (ВЫБОР УЧАСТНИКОВ)
# =========================================================
st.markdown('---')
st.markdown('## 🏆 Рейтинг и турнир команд')

league_kind = st.radio('Категория турнира', ['сборная', 'клуб'], horizontal=True, key='league_kind')

if league_kind == 'сборная':
    all_teams = sorted(df['сборная'].dropna().unique())
else:
    all_teams = sorted(df['клуб_название'].dropna().unique())

# Кнопки быстрого выбора
colSel1, colSel2, _ = st.columns([1, 1, 4])
with colSel1:
    if st.button('✅ Выбрать все', key='sel_all_teams'):
        for t in all_teams:
            st.session_state[f'chk_{league_kind}_{t}'] = True
with colSel2:
    if st.button('❌ Снять все', key='desel_all_teams'):
        for t in all_teams:
            st.session_state[f'chk_{league_kind}_{t}'] = False

# Список всех команд с чекбоксами в 4 колонки (по алфавиту сверху вниз)
with st.expander(f'📋 Выберите участников турнира (всего доступно: {len(all_teams)})', expanded=True):
    cols = st.columns(4)
    selected_teams = []
    chunk_size = int(np.ceil(len(all_teams) / 4)) if all_teams else 1

    for col_idx in range(4):
        start = col_idx * chunk_size
        end = start + chunk_size
        with cols[col_idx]:
            for offset, t_name in enumerate(all_teams[start:end]):
                global_idx = start + offset
                chk_key = f'chk_{league_kind}_{t_name}'
                if chk_key not in st.session_state:
                    st.session_state[chk_key] = (global_idx < 8)
                if st.checkbox(t_name, key=chk_key):
                    selected_teams.append(t_name)


st.caption(f'Выбрано команд: **{len(selected_teams)}**')

colL1, colL2, colL3 = st.columns([1.2, 1.2, 1.5])
with colL1:
    n_rounds = st.number_input('Матчей каждой пары', min_value=1, max_value=20, value=2, step=1)
with colL2:
    league_home_adv = st.checkbox('Учитывать домашнее поле', value=True, key='league_home_adv')
with colL3:
    league_home_str = st.slider('Сила домашнего поля', 0.0, 2.0, 1.0, 0.1, key='league_home_str', disabled=not league_home_adv)

if st.button('🚀 Запустить турнир выбранных команд'):
    if len(selected_teams) < 2:
        st.warning('Выберите хотя бы 2 команды для проведения турнира.')
    else:
        built_teams = {}
        with st.spinner(f'Подготовка составов ({len(selected_teams)} команд)...'):
            for t_name in selected_teams:
                t_data = cached_build_team(league_kind, t_name, team_readiness_hash(league_kind, t_name))
                if t_data is not None:
                    built_teams[t_name] = t_data

        valid_teams = list(built_teams.keys())
        n_t = len(valid_teams)

        if n_t < 2:
            st.warning('У выбранных команд недостаточно игроков.')
        else:
            table = {
                t: {'Команда': t, 'И': 0, 'В': 0, 'Н': 0, 'П': 0, 'ЗМ': 0, 'ПМ': 0, 'РМ': 0, 'Очки': 0}
                for t in valid_teams
            }

            total_matches = (n_t * (n_t - 1) // 2) * int(n_rounds)
            progress_bar = st.progress(0, text=f'Симуляция турнира: 0 / {total_matches} матчей...')
            done = 0

            for i in range(n_t):
                for j in range(i + 1, n_t):
                    t1, t2 = valid_teams[i], valid_teams[j]
                    for r in range(int(n_rounds)):
                        if r % 2 == 0:
                            h_name, a_name = t1, t2
                        else:
                            h_name, a_name = t2, t1

                        res_h = built_teams[h_name]
                        res_a = built_teams[a_name]

                        sim = match_sim.simulate_match(
                            res_h['lineup'], res_h['coach'],
                            res_a['lineup'], res_a['coach'],
                            bench_home=res_h['bench'],
                            bench_away=res_a['bench'],
                            home_adv_on=league_home_adv,
                            home_adv_strength=league_home_str,
                        )

                        gh, ga = sim['score']['home'], sim['score']['away']

                        table[h_name]['И'] += 1
                        table[a_name]['И'] += 1
                        table[h_name]['ЗМ'] += gh
                        table[h_name]['ПМ'] += ga
                        table[a_name]['ЗМ'] += ga
                        table[a_name]['ПМ'] += gh

                        if gh > ga:
                            table[h_name]['В'] += 1
                            table[h_name]['Очки'] += 3
                            table[a_name]['П'] += 1
                        elif ga > gh:
                            table[a_name]['В'] += 1
                            table[a_name]['Очки'] += 3
                            table[h_name]['П'] += 1
                        else:
                            table[h_name]['Н'] += 1
                            table[a_name]['Н'] += 1
                            table[h_name]['Очки'] += 1
                            table[a_name]['Очки'] += 1

                        done += 1
                        if done % max(1, total_matches // 40) == 0 or done == total_matches:
                            progress_bar.progress(done / total_matches, text=f'Симуляция турнира: {done} / {total_matches} матчей...')

            progress_bar.empty()

            for t in valid_teams:
                table[t]['РМ'] = table[t]['ЗМ'] - table[t]['ПМ']

            df_table = pd.DataFrame(list(table.values())).sort_values(
                by=['Очки', 'РМ', 'ЗМ'], ascending=[False, False, False]
            ).reset_index(drop=True)
            df_table.insert(0, 'Место', range(1, len(df_table) + 1))

            st.session_state.league_table = {
                'kind': league_kind,
                'rounds': int(n_rounds),
                'df': df_table,
            }

lt_res = st.session_state.get('league_table')
if lt_res:
    st.markdown(f"### 📋 Итоговая таблица ({lt_res['kind']}, кругов: {lt_res['rounds']})")
    st.dataframe(
        lt_res['df'],
        hide_index=True,
        use_container_width=True,
        height=min(800, 40 * len(lt_res['df']) + 45)
    )
