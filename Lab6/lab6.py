import math
from fractions import Fraction

import matplotlib.pyplot as plt
from scipy import stats

from collections import Counter

DATA_PATH = "data.txt"
DIGITS_DIFF = 1
THRESHOLD_PCT = 2


def read_data(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return [int(line.strip()) for line in f if line.strip()]


def get_discrete_values(data):
    return sorted(Counter(data).keys())


def get_discrete_freqs(data, discrete_values):
    counter = Counter(data)
    return [counter[v] for v in discrete_values]


def _rhu(value, digits):
    m = 10 ** digits
    sign = 1 if value >= 0 else -1
    return sign * math.floor(abs(value) * m + 0.5) / m


def linear_interp(xs, ys, x0):
    if x0 <= xs[0]:
        return ys[0]
    if x0 >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x0 <= xs[i + 1]:
            if x0 == xs[i]:
                return ys[i]
            return ys[i] + (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) * (x0 - xs[i])
    raise ValueError("Не удалось найти интервал для интерполяции.")


def equal_step_series(xs, ys):
    grid = list(range(int(xs[0]), int(xs[-1]) + 1))
    return grid, [_rhu(linear_interp(xs, ys, g), DIGITS_DIFF) for g in grid]


def next_difference(values):
    return [_rhu(abs(values[i + 1] - values[i]), DIGITS_DIFF)
            for i in range(len(values) - 1)]


def find_poly_degree(xs, ys):
    _, current = equal_step_series(xs, ys)
    limit = THRESHOLD_PCT / 100 * sum(ys)
    k = 0
    while len(current) > 1:
        k += 1
        current = next_difference(current)
        maximum = max(current)
        if maximum < THRESHOLD_PCT:
            break
        if maximum <= limit:
            return k
    return None


raw_data = read_data(DATA_PATH)
x_age = get_discrete_values(raw_data)
y_freq = get_discrete_freqs(raw_data, x_age)
POLY_DEGREE_N = find_poly_degree(x_age, y_freq)
if POLY_DEGREE_N is None:
    raise ValueError("Степень многочлена по критерию ЛР 5.1 не определена.")
print(f"Степень многочлена из ЛР 5.1: N = {POLY_DEGREE_N}")

SIG = 6              # значащих цифр в выводимых величинах
ALPHA_MODEL = 0.05   # уровень значимости для F_кр, t_кр и доверительных интервалов
ALPHA_STEP = 0.1     # α шагового отбора 
P_ROUND_DIGITS = 1   # p-значения при шаговом отборе округляются до десятых
R_MIN = 0.5          # порог |r(xj, y)| для исключения факторов 
R_COLLINEAR = 0.7    # порог |r| для признака мультиколлинеарности


# ----------------------------------------------------------------------
# Округление
# ----------------------------------------------------------------------
def round_half_up(value, digits):
    """Математическое округление до digits знаков после запятой."""
    m = 10 ** digits
    sign = 1 if value >= 0 else -1
    return sign * math.floor(abs(value) * m + 0.5) / m


def round_sig(value, sig=SIG):
    """Округление до sig значащих цифр (подходит и для 1e-9, и для 1e+5)."""
    value = float(value)
    if value == 0 or not math.isfinite(value):
        return value
    digits = sig - 1 - math.floor(math.log10(abs(value)))
    return round_half_up(value, digits)


# ----------------------------------------------------------------------
# Матричные операции (точные, на дробях)
# ----------------------------------------------------------------------
def to_frac(v):
    return Fraction(str(v))


def transpose(A):
    return [list(r) for r in zip(*A)]


def mat_mul(A, B):
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def mat_inverse(A):
    """Обратная матрица методом Гаусса-Жордана (точная арифметика)."""
    n = len(A)
    M = [list(row) + [Fraction(int(i == j)) for j in range(n)]
         for i, row in enumerate(A)]
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            raise ValueError("Матрица CᵀC вырождена: факторы линейно зависимы "
                             "или наблюдений слишком мало.")
        M[col], M[piv] = M[piv], M[col]
        p = M[col][col]
        M[col] = [v / p for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [a - f * b for a, b in zip(M[r], M[col])]
    return [row[n:] for row in M]


def determinant(A):
    """Определитель методом Гаусса с выбором главного элемента."""
    n = len(A)
    M = [list(map(float, row)) for row in A]
    det = 1.0
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-15:
            return 0.0
        if p != c:
            M[c], M[p] = M[p], M[c]
            det = -det
        det *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for k in range(c, n):
                M[r][k] -= f * M[c][k]
    return det


# ----------------------------------------------------------------------
# ЛР 6.1, задание 1. МНК-алгоритм: θ = (CᵀC)⁻¹ Cᵀ y
# ----------------------------------------------------------------------
def _fit(m, X, y):
    """Возвращает (θ, (CᵀC)⁻¹) в точной арифметике."""
    if len(X) != len(y):
        raise ValueError("Число строк X и длина y должны совпадать.")
    if any(len(row) != m for row in X):
        raise ValueError(f"В каждой строке X должно быть m = {m} значений.")
    if len(y) < m + 1:
        raise ValueError("Наблюдений должно быть не меньше m + 1.")
    C = [[Fraction(1)] + [to_frac(v) for v in row] for row in X]   # матрица измерений
    Ct = transpose(C)
    inv = mat_inverse(mat_mul(Ct, C))                              # (CᵀC)⁻¹
    yv = [[to_frac(v)] for v in y]
    theta = mat_mul(inv, mat_mul(Ct, yv))                          # (CᵀC)⁻¹ Cᵀ y
    return [t[0] for t in theta], inv


def mnk(m, X, y):
    """
    МНК-алгоритм.
    m - количество факторов; X - n строк по m значений (x ∈ R^m); y - n значений.
    Возвращает вектор θ = (θ0, θ1, ..., θm) (числа float без округления).
    """
    theta, _ = _fit(m, X, y)
    return [float(t) for t in theta]


def predict(theta, X):
    """ŷ = θ0 + θ1·x1 + ... + θm·xm для каждой строки X."""
    return [theta[0] + sum(t * v for t, v in zip(theta[1:], row)) for row in X]


def sums_of_squares(y, y_hat):
    """Sy, Sфакт, Se (Л.12, ф. 1.2-1.4)."""
    y_mean = sum(y) / len(y)
    Sy = sum((v - y_mean) ** 2 for v in y)
    Sf = sum((h - y_mean) ** 2 for h in y_hat)
    Se = sum((v - h) ** 2 for v, h in zip(y, y_hat))
    return Sy, Sf, Se


def r_squared(y, y_hat):
    """R² = 1 - ξᵀξ / δᵀδ (Л.11, ф. 3.6)."""
    Sy, _, Se = sums_of_squares(y, y_hat)
    return 1 - Se / Sy


def r_squared_adj(R2, n, m):
    """R²adj = 1 - (n-1)/(n-m-1) * (1 - R²) (Л.12, ф. 3.2)."""
    return 1 - (n - 1) / (n - m - 1) * (1 - R2)


def equation(theta, names, y_name="y"):
    """Строка уравнения вида y = θ0 + θ1*x - θ2*x^2 ..."""
    s = f"{y_name} = {theta[0]}"
    for t, nm in zip(theta[1:], names):
        s += f" {'+' if t >= 0 else '-'} {abs(t)}*{nm}"
    return s


# ----------------------------------------------------------------------
# ЛР 6.2, задание 3. Функции анализа регрессионной модели
# ----------------------------------------------------------------------
def anova(m, X, y, alpha=ALPHA_MODEL):
    """
    1) Дисперсионный анализ (Л.12, п. 1).
    Возвращает факторную и остаточную дисперсии, F и его p-значение.
    """
    theta, _ = _fit(m, X, y)
    y_hat = predict([float(t) for t in theta], X)
    n = len(y)
    df_f, df_e = m, n - m - 1
    if df_e <= 0:
        raise ValueError("Нет степеней свободы для остатка (n - m - 1 <= 0).")
    Sy, Sf, Se = sums_of_squares(y, y_hat)
    s2_f, s2_e = Sf / df_f, Se / df_e                 # (1.12), (1.13)
    F = s2_f / s2_e                                   # (1.14)
    return {
        "df_fact": df_f, "df_res": df_e, "df_total": n - 1,
        "S_fact": round_sig(Sf), "S_res": round_sig(Se), "S_total": round_sig(Sy),
        "s2_fact": round_sig(s2_f), "s2_res": round_sig(s2_e),
        "F": round_sig(F),
        "p": round_sig(stats.f.sf(F, df_f, df_e)),
        "F_crit": round_sig(stats.f.ppf(1 - alpha, df_f, df_e)),
    }


def coef_significance(m, X, y, alpha=ALPHA_MODEL):
    """
    2) Значимость коэффициентов (Л.12, п. 2).
    Возвращает θj, стандартные ошибки sj, критерии Tj, p-значения
    (а также доверительные интервалы и t_кр).
    """
    theta, inv = _fit(m, X, y)
    th = [float(t) for t in theta]
    y_hat = predict(th, X)
    n = len(y)
    df_e = n - m - 1
    if df_e <= 0:
        raise ValueError("Нет степеней свободы для остатка (n - m - 1 <= 0).")
    _, _, Se = sums_of_squares(y, y_hat)
    s = math.sqrt(Se / df_e)                                      # (2.3)
    s_j = [s * math.sqrt(float(inv[j][j])) for j in range(m + 1)]  # (2.2)
    T = [th[j] / s_j[j] for j in range(m + 1)]                    # (2.1)
    p = [2 * stats.t.sf(abs(t), df_e) for t in T]
    t_crit = stats.t.ppf(1 - alpha / 2, df_e)
    return {
        "theta": [round_sig(v) for v in th],
        "s": [round_sig(v) for v in s_j],
        "T": [round_sig(v) for v in T],
        "p": [round_sig(v) for v in p],
        "low": [round_sig(th[j] - t_crit * s_j[j]) for j in range(m + 1)],   # (2.4)
        "high": [round_sig(th[j] + t_crit * s_j[j]) for j in range(m + 1)],
        "t_crit": round_sig(t_crit),
    }


def general_analysis(m, X, y):
    """
    3) Общий анализ модели (Л.12, п. 3).
    Возвращает R², R²adj, множественный R и стандартную ошибку s.
    """
    theta, _ = _fit(m, X, y)
    y_hat = predict([float(t) for t in theta], X)
    n = len(y)
    df_e = n - m - 1
    if df_e <= 0:
        raise ValueError("Нет степеней свободы для остатка (n - m - 1 <= 0).")
    _, _, Se = sums_of_squares(y, y_hat)
    R2 = r_squared(y, y_hat)                                      # (3.1)
    return {
        "R2": round_sig(R2),
        "R2_adj": round_sig(r_squared_adj(R2, n, m)),             # (3.2)
        "R": round_sig(math.sqrt(R2)),                            # (3.3)
        "s": round_sig(math.sqrt(Se / df_e)),                     # (3.4)
    }


def pearson(a, b):
    """Коэффициент корреляции Пирсона (Л.12, ф. 1.6; аналог r_xy из ЛР 4.1)."""
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((u - ma) * (v - mb) for u, v in zip(a, b)) / n
    sa = math.sqrt(sum((u - ma) ** 2 for u in a) / n)
    sb = math.sqrt(sum((v - mb) ** 2 for v in b) / n)
    return cov / (sa * sb)


# ======================================================================
# ======================== ЛР 6.1 ======================================
# ======================================================================
print("#" * 78)
print("ЛР 6.1. МНК: полиномиальные модели")
print("#" * 78)

pairs = sorted(zip(x_age, y_freq))
x_age = [p[0] for p in pairs]
y_freq = [p[1] for p in pairs]
n_obs = len(x_age)


def poly_names(degree):
    return ["x"] + [f"x^{k}" for k in range(2, degree + 1)]


def fit_polynomial(xs, ys, degree):
    """
    Полином степени degree. Линеаризация: u_k = x^k, k = 1..degree, после чего
    задача сводится к множественной регрессии y = θ0 + θ1·u1 + ... + θd·ud.
    """
    X = [[v ** k for k in range(1, degree + 1)] for v in xs]
    theta = mnk(degree, X, ys)
    y_hat = predict(theta, X)
    R2 = r_squared(ys, y_hat)
    R2_adj = r_squared_adj(R2, len(ys), degree) if len(ys) - degree - 1 > 0 else None
    return {
        "degree": degree,
        "theta_raw": theta,                              # для графика (без округления)
        "theta": [round_sig(t) for t in theta],
        "R2": round_sig(R2),
        "R2_adj": round_sig(R2_adj) if R2_adj is not None else None,
    }


def poly_value(theta, x):
    return sum(t * x ** k for k, t in enumerate(theta))


# --- Задание 1: проверка МНК-функции на линейной модели (m = 1), см. ЛР 5.2 ---
lin = fit_polynomial(x_age, y_freq, 1)
print("\nЗАДАНИЕ 1. Проверка функции mnk(m, X, y) на линейной модели (m = 1):")
print(equation(lin["theta"], poly_names(1)))
print(f"R² = {lin['R2']}  (должно совпасть с ЛР 5.2)")

# --- Задание 2: полиномы (а) степени N из ЛР 5, (б) 3-й степени ---
print("\n" + "=" * 78)
print("ЗАДАНИЕ 2. Параметрическая идентификация полиномов")
print("=" * 78)

models = []
for label, degree in [("а", POLY_DEGREE_N), ("б", 3)]:
    if degree >= n_obs - 1:
        print(f"\nМодель ({label}): степень {degree} при {n_obs} наблюдениях - "
              f"не хватает степеней свободы, пропущена.")
        continue
    res = fit_polynomial(x_age, y_freq, degree)
    res["label"] = label
    models.append(res)
    print(f"\nМодель ({label}): полином степени {degree}")
    print(f"Линеаризация: u_k = x^k, k = 1..{degree} "
          f"(множественная регрессия с m = {degree} факторами)")
    print(equation(res["theta"], poly_names(degree)))
    print(f"R²    = {res['R2']}")
    print(f"R²adj = {res['R2_adj']}")

if POLY_DEGREE_N == 3:
    print("\nСтепень из ЛР 5 равна 3, модели (а) и (б) совпадают.")

if len(models) == 2:
    a, b = models
    print("\nСравнение качества:")
    print(f"  (а) степень {a['degree']}: R² = {a['R2']}, R²adj = {a['R2_adj']}")
    print(f"  (б) степень {b['degree']}: R² = {b['R2']}, R²adj = {b['R2_adj']}")
    better = max(models, key=lambda r: r["R2_adj"])
    print(f"  По R²adj лучше модель ({better['label']}) - степень {better['degree']}. "
          f"R² с ростом степени растёт всегда, поэтому корректно сравнивать R²adj,"
          f" который штрафует за лишние параметры.")

# --- Задание 3: графики на корреляционном поле ---
x_grid = [min(x_age) + (max(x_age) - min(x_age)) * i / 300 for i in range(301)]
plt.figure(figsize=(10, 6))
plt.scatter(x_age, y_freq, color="black", zorder=3, label="Наблюдения (x, y)")
colors = {"а": "tab:red", "б": "tab:green"}
for res in models:
    plt.plot(x_grid, [poly_value(res["theta_raw"], v) for v in x_grid],
             color=colors[res["label"]], linewidth=2,
             label=f"({res['label']}) степень {res['degree']}, R² = {res['R2']}")
plt.xlabel("Возраст, x")
plt.ylabel("Частота преступлений, y")
plt.title("Полиномиальные модели на корреляционном поле")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("lab6_1_polynomials.png", dpi=150)
plt.show()


# ======================================================================
# ======================== ЛР 6.2 ======================================
# ======================================================================
print("\n\n" + "#" * 78)
print("ЛР 6.2. Модель множественной регрессии")
print("#" * 78)

# Таблица 1 - Статистика РФ (по годам 2011-2021): x1..x6, y
years = [2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021]
data = [
    # x1      x2     x3      x4        x5    x6     y
    [4922.4, 23369, 1865.9, 24951.2,  12.7, 669.4, 2404.8],
    [4130.7, 26629, 1807.9, 14648.1,  10.7, 644.1, 2302.2],
    [4137.4, 29792, 1749.5, 39558.7,  10.8, 668.0, 2206.2],
    [3889.4, 32495, 1690.0, 32365.0,  11.3, 693.7, 2190.6],
    [4263.9, 34030, 1577.0, 46568.8,  13.4, 611.6, 2388.5],
    [4243.5, 36709, 1444.5, 27929.6,  13.2, 608.3, 2160.1],
    [3966.5, 39167, 1304.6, 37218.5,  12.9, 611.4, 2058.5],
    [3657.0, 43724, 1208.6, 51418.1,  12.6, 583.9, 1991.5],
    [3461.2, 47867, 1126.7, 116166.5, 12.3, 620.7, 2024.3],
    [4316.0, 51344, 1102.8, 126304.8, 12.1, 564.7, 2044.2],
    [3624.6, 57244, 1077.7, 159875.4, 11.0, 644.2, 2004.4],
]
factor_names = ["x1", "x2", "x3", "x4", "x5", "x6"]
rows_X = [r[:6] for r in data]
y_crime = [r[6] for r in data]
n = len(y_crime)


def subset(rows, cols):
    return [[r[j] for j in cols] for r in rows]


def param_names(cols):
    return ["θ0"] + [f"θ({factor_names[j]})" for j in cols]


def print_matrix(names, M):
    w = 10
    print(" " * 6 + "".join(f"{nm:>{w}}" for nm in names))
    for nm, row in zip(names, M):
        print(f"{nm:<6}" + "".join(f"{round_half_up(v, 4):>{w}}" for v in row))


def print_report(title, cols):
    """Результаты по п. 3: дисперсионный анализ, значимость, общий анализ."""
    X = subset(rows_X, cols)
    m = len(cols)
    sig = coef_significance(m, X, y_crime)
    av = anova(m, X, y_crime)
    gen = general_analysis(m, X, y_crime)

    print("\n" + "-" * 78)
    print(title)
    print("-" * 78)
    print("Уравнение:", equation(sig["theta"], [factor_names[j] for j in cols], "ŷ"))

    print("\n1) Дисперсионный анализ")
    print(f"{'':<12}{'df':>5}{'S':>14}{'s² (MS)':>14}{'F':>10}{'p-значение':>14}")
    print(f"{'Факторная':<12}{av['df_fact']:>5}{av['S_fact']:>14}{av['s2_fact']:>14}"
          f"{av['F']:>10}{av['p']:>14}")
    print(f"{'Остаточная':<12}{av['df_res']:>5}{av['S_res']:>14}{av['s2_res']:>14}")
    print(f"{'Общая':<12}{av['df_total']:>5}{av['S_total']:>14}")
    print(f"F_кр(α={ALPHA_MODEL}; {av['df_fact']}; {av['df_res']}) = {av['F_crit']}  ->  "
          f"{'уравнение значимо' if av['F'] > av['F_crit'] else 'уравнение НЕ значимо'}")

    print("\n2) Значимость коэффициентов")
    print(f"{'':<10}{'θj':>14}{'sj':>14}{'Tj':>12}{'p-значение':>14}"
          f"{'нижняя':>14}{'верхняя':>14}")
    for nm, t, s, T, p, lo, hi in zip(param_names(cols), sig["theta"], sig["s"],
                                      sig["T"], sig["p"], sig["low"], sig["high"]):
        print(f"{nm:<10}{t:>14}{s:>14}{T:>12}{p:>14}{lo:>14}{hi:>14}")
    print(f"t_кр(α={ALPHA_MODEL}; {av['df_res']}) = {sig['t_crit']}")

    print("\n3) Общий анализ")
    print(f"Множественный R       = {gen['R']}")
    print(f"Коэффициент R²        = {gen['R2']}")
    print(f"Нормированный R²adj   = {gen['R2_adj']}")
    print(f"Стандартная ошибка s  = {gen['s']}")
    return sig


# --- Задание 1: линейная модель по всем факторам ---
print("\n" + "=" * 78)
print("ЗАДАНИЕ 1. Линейная модель по всем факторам x1..x6 (функция mnk)")
print("=" * 78)
all_cols = list(range(6))
print_report("Модель со всеми факторами", all_cols)

# --- Задание 2: матрица парных корреляций, мультиколлинеарность ---
print("\n" + "=" * 78)
print("ЗАДАНИЕ 2. Матрица парных корреляций и мультиколлинеарность")
print("=" * 78)
columns = [[r[j] for r in data] for j in range(7)]       # x1..x6, y
names7 = factor_names + ["y"]
corr = [[pearson(columns[i], columns[j]) for j in range(7)] for i in range(7)]
print_matrix(names7, corr)

print(f"\nПары факторов с |r| > {R_COLLINEAR} (признак мультиколлинеарности):")
collinear = [(factor_names[i], factor_names[j], round_half_up(corr[i][j], 4))
             for i in range(6) for j in range(i + 1, 6) if abs(corr[i][j]) > R_COLLINEAR]
for a_, b_, r_ in collinear:
    print(f"  {a_} - {b_}: r = {r_}")
if not collinear:
    print("  нет")

R_x = [row[:6] for row in corr[:6]]
det_all = round_sig(determinant(R_x))
print(f"\ndet Rx (все факторы) = {det_all}")
if collinear:
    print("Вывод: есть пары сильно коррелированных факторов и det Rx близок к нулю - "
          "в модели присутствует мультиколлинеарность.")
else:
    print("Вывод: сильно коррелированных пар факторов нет, мультиколлинеарность "
          "не выявлена.")

print(f"\nКорреляция факторов с откликом (исключаются факторы с |r| < {R_MIN}):")
kept, dropped = [], []
for j in range(6):
    r_jy = round_half_up(corr[j][6], 4)
    (kept if abs(corr[j][6]) >= R_MIN else dropped).append(j)
    print(f"  r({factor_names[j]}, y) = {r_jy}")
print("Исключены:", [factor_names[j] for j in dropped] or "нет")
print("Остались: ", [factor_names[j] for j in kept])
if len(kept) >= 2:
    R_kept = [[corr[i][j] for j in kept] for i in kept]
    print(f"det Rx (оставшиеся факторы) = {round_sig(determinant(R_kept))}")

# --- Задание 4: шаговый регрессионный анализ (удаление факторов) ---
print("\n" + "=" * 78)
print(f"ЗАДАНИЕ 4. Шаговый анализ: исключаем факторы, пока p-значения "
      f"(округлённые до десятых) не станут <= {ALPHA_STEP}")
print("=" * 78)

active = list(kept)
step = 0
while True:
    step += 1
    sig = print_report(f"Шаг {step}: факторы {[factor_names[j] for j in active]}", active)
    p_factors = sig["p"][1:]                      # свободный член не исключаем
    bad = [(p, j) for p, j in zip(p_factors, active)
           if round_half_up(p, P_ROUND_DIGITS) > ALPHA_STEP]
    if not bad:
        print(f"\nВсе p-значения факторов (округлённые до десятых) <= {ALPHA_STEP}. "
              f"Отбор завершён.")
        break
    if len(active) == 1:
        print("\nОстался один фактор, и он незначим - дальнейшее исключение невозможно.")
        break
    p_worst, j_drop = max(bad)
    print(f"\nНаименее значимый фактор: {factor_names[j_drop]} "
          f"(p = {p_worst}, после округления {round_half_up(p_worst, P_ROUND_DIGITS)} "
          f"> {ALPHA_STEP}). Исключаем.")
    active.remove(j_drop)

print("\nИтоговая модель:")
final_sig = coef_significance(len(active), subset(rows_X, active), y_crime)
print(equation(final_sig["theta"], [factor_names[j] for j in active], "ŷ"))