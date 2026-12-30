from collections import Counter
from itertools import product

def count_schema_styles():
    ranges = (
        (2, 3),        # ЦЗ
        (0, 2),        # КЗ
        range(0, 3),   # ОПЗ
        range(0, 5),   # ЦПЗ
        (0, 2),        # КПЗ
        range(0, 3),   # АПЗ
        range(0, 3),   # ОФ
        range(1, 4),   # ЦН
    )

    pos_weights = {
        'ЦЗ':  (1.0, 0.0, 0.0),
        'КЗ':  (1.6, 0.4, 0.2),  # ЛЗ + ПЗ (сразу за двоих)
        'ОПЗ': (0.5, 0.7, 0.1),
        'ЦПЗ': (0.2, 1.0, 0.2),
        'КПЗ': (0.2, 1.4, 0.7),  # ЛПЗ + ППЗ (сразу за двоих)
        'АПЗ': (0.0, 0.6, 0.7),
        'ОФ':  (0.0, 0.3, 0.8),
        'ЦН':  (0.0, 0.0, 1.0),
    }

    styles = Counter()
    grouped = {
        '🛡 Оборона и контратаки': [],
        '⚔️ Тотальная атака': [],
        '🎯 Контроль центра': [],
        '⚖️ Сбалансированный стиль': [],
    }

    for vec in product(*ranges):
        if sum(vec) != 10:
            continue
        cz, kz, opz, cpz, kpz, apz, of, cn = vec
        n_def, n_mid, n_att = cz + kz, opz + cpz + kpz + apz, of + cn

        if not (3 <= n_def <= 5 and 3 <= n_mid <= 6 and 1 <= n_att <= 3):
            continue
        if (opz + cpz) == 0 or (kz == 0 and kpz == 0) or (opz + cpz + apz) > 4:
            continue

        # Считаем веса
        counts = {'ЦЗ': cz, 'КЗ': kz // 2, 'ОПЗ': opz, 'ЦПЗ': cpz, 'КПЗ': kpz // 2, 'АПЗ': apz, 'ОФ': of, 'ЦН': cn}
        w_def = round(sum(pos_weights[p][0] * c for p, c in counts.items()), 2)
        w_mid = round(sum(pos_weights[p][1] * c for p, c in counts.items()), 2)
        w_att = round(sum(pos_weights[p][2] * c for p, c in counts.items()), 2)

        is_bus = (w_def >= 5.2 and (w_def - w_att) >= 1.6)
        is_counter_gap = (w_def >= 4.8 and w_mid <= 2.9 and (w_def - w_att) >= 1.2)


        if is_bus or is_counter_gap:
            st = '🛡 Оборона и контратаки'
        elif w_att >= 4.0 and (w_att - w_def) >= 0.5:
            st = '⚔️ Тотальная атака'
        elif w_mid >= 4.5 and n_mid >= 5:
            st = '🎯 Контроль центра'
        else:
            st = '⚖️ Сбалансированный стиль'


        styles[st] += 1
        grouped[st].append(f"{n_def}-{n_mid}-{n_att} ({cz}ЦЗ {kz}КЗ | {opz}ОП {cpz}ЦП {kpz}КП {apz}АП | {of}ОФ {cn}ЦН)")

    print(f"Всего адекватных схем: {sum(styles.values())}\n")
    for st, cnt in styles.items():
        pct = cnt / sum(styles.values()) * 100
        print(f"{st}: {cnt} шт. ({pct:.1f}%)")
        for s in grouped[st][:4]:  # покажем первые 4 примера каждого стиля
            print(f"   • {s}")
        print()

count_schema_styles()
