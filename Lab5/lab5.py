# -*- coding: utf-8 -*-
"""
ЛР 5. Идентификация статистических зависимостей
  5.1 - структурная идентификация
  5.2 - параметрическая идентификация (линейная модель, МНК)

Данные: дискретный ряд распределения возраста людей, совершивших
преступления в г. Москве в 2021 году (x - возраст, y - частота).

Новое из лекций Л.9 и Л.10 (метод средних точек, ряды разностей, линейная
интерполяция, МНК по формулам 2.5-2.6, коэффициент детерминации 2.8)
реализовано вручную. Из библиотек: math (корни), numpy (средние, дисперсия),
matplotlib (график).
"""
import math

import numpy as np
import matplotlib.pyplot as plt

# ======================================================================
# ====== ВСТАВИТЬ из ЛР 1: дискретный ряд (возраст x, частота y) ======
# Списки одинаковой длины, возраст - целые числа.
# Сейчас стоят данные из примера лекции, чтобы код запускался.
x = [13, 15, 18, 20, 23, 26, 31]
y = [19, 14, 15, 10, 12, 8, 5]
# ======================================================================

# ======================================================================
# ====== ВСТАВИТЬ из ЛР 4.1 функцию r_xy(x, y) - коэффициент корреляции Пирсона ======
# Ниже ЗАГЛУШКА, чтобы код запускался. Замените её своей функцией из ЛР 4.1
# (имя и порядок аргументов оставьте r_xy(x, y), возвращает число r).
def r_xy(x, y):
    xa, ya = np.array(x, dtype=float), np.array(y, dtype=float)
    cov = np.mean(xa * ya) - np.mean(xa) * np.mean(ya)
    return cov / (np.std(xa) * np.std(ya))
# ======================================================================

# Сортируем по возрасту на случай, если ряд пришёл не по порядку
_pairs = sorted(zip(x, y))
x = [p[0] for p in _pairs]
y = [p[1] for p in _pairs]
n = len(x)
sum_y = sum(y)


# ----------------------------------------------------------------------
# Вспомогательные функции
# ----------------------------------------------------------------------
def round_half_up(value, digits):
    """Математическое округление (round() в Python округляет к чётному)."""
    m = 10 ** digits
    return math.floor(value * m + 0.5) / m


def linear_interp(xs, ys, x0):
    """Линейная интерполяция: ys = y_i + (y_{i+1}-y_i)/(x_{i+1}-x_i)*(xs-x_i)."""
    if x0 <= xs[0]:
        return ys[0]
    if x0 >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x0 <= xs[i + 1]:
            if x0 == xs[i]:
                return ys[i]
            return ys[i] + (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) * (x0 - xs[i])


# ######################################################################
#                       ЛР 5.1. СТРУКТУРНАЯ ИДЕНТИФИКАЦИЯ
# ######################################################################

# ----------------------------------------------------------------------
# Задание 1. Метод средних точек (Таблица 1 лекции Л.9)
# ----------------------------------------------------------------------
def arithmetic(a, b):
    return (a + b) / 2


def geometric(a, b):
    return math.sqrt(a * b)


def harmonic(a, b):
    return 2 * a * b / (a + b)


# (название, правило для x̄s, правило для ȳs)
STRUCTURES = [
    ("1. y = a + b*x",     arithmetic, arithmetic),
    ("2. y = a*x^b",       geometric,  geometric),
    ("3. y = a*b^x",       arithmetic, geometric),
    ("4. y = a + b/x",     harmonic,   arithmetic),
    ("5. y = 1/(a + b*x)", arithmetic, harmonic),
    ("6. y = x/(a + b*x)", harmonic,   harmonic),
    ("7. y = a*ln(x) + b", geometric,  arithmetic),
]


def structural_identification(xs, ys):
    x1, xn = xs[0], xs[-1]
    y1, yn = ys[0], ys[-1]
    total = sum(ys)
    rows = []
    for name, fx, fy in STRUCTURES:
        xs_bar = fx(x1, xn)                     # x̄s по правилу вида зависимости
        ys_bar = fy(y1, yn)                     # ȳs по правилу вида зависимости
        ys_exp = linear_interp(xs, ys, xs_bar)  # ys при xs = x̄s (шаг 3 алгоритма)

        # округление до десятых; Δ считаем по округлённым значениям
        xs_bar_r = round_half_up(xs_bar, 1)
        ys_bar_r = round_half_up(ys_bar, 1)
        ys_exp_r = round_half_up(ys_exp, 1)
        delta = round_half_up(abs(ys_bar_r - ys_exp_r), 1)
        delta_pct = round_half_up(delta / total * 100, 2)   # % от суммы частот
        rows.append((name, xs_bar_r, ys_bar_r, ys_exp_r, delta, delta_pct))
    return rows


print("=" * 78)
print("ЛР 5.1, ЗАДАНИЕ 1. Структурная идентификация (метод средних точек)")
print("=" * 78)
print(f"Крайние точки: (x1, y1) = ({x[0]}, {y[0]}), (xn, yn) = ({x[-1]}, {y[-1]});"
      f" сумма частот = {sum_y}\n")

rows = structural_identification(x, y)
header = f"{'Структура':<22}{'x̄s':>8}{'ȳs':>8}{'ys':>8}{'Δs':>8}{'Δs, %':>9}"
print(header)
print("-" * len(header))
for name, xb, yb, ye, d, dp in rows:
    print(f"{name:<22}{xb:>8.1f}{yb:>8.1f}{ye:>8.1f}{d:>8.1f}{dp:>9.2f}")

best = min(rows, key=lambda r: r[4])
print(f"\nmin Δs = {best[4]:.1f} ({best[5]:.2f} % от суммы частот)")
print(f"Наилучшая аппроксимирующая кривая: {best[0]}")

# ----------------------------------------------------------------------
# Задание 2. Степень аппроксимирующего многочлена (ряды разностей)
# ----------------------------------------------------------------------
THRESHOLD_PCT = 2.0      # порог: 2 % от суммы частот
MAX_ORDER = 8            # максимальный порядок разностей (чтобы таблица не разрасталась)
USE_ABS_LIKE_LECTURE = False
# False - разности со знаком (максимум ищем по модулю);
# True  - как в таблице лекции: разности берутся по модулю на каждом шаге.

# Если ряд Δk ≈ 0 ваш преподаватель считает степенью k-1, а не k - поставьте -1.
DEGREE_SHIFT = 0


def equal_step_series(xs, ys):
    """Значения функции для равноотстоящих x (Δx = 1), пропуски - интерполяцией."""
    grid = list(range(int(xs[0]), int(xs[-1]) + 1))
    return grid, [linear_interp(xs, ys, g) for g in grid]


def next_difference(values):
    d = [values[i + 1] - values[i] for i in range(len(values) - 1)]
    if USE_ABS_LIKE_LECTURE:
        d = [abs(v) for v in d]
    return d


grid, values = equal_step_series(x, y)
limit = THRESHOLD_PCT / 100 * sum_y

print("\n" + "=" * 78)
print("ЛР 5.1, ЗАДАНИЕ 2. Показатель степени аппроксимирующего многочлена")
print("=" * 78)
print(f"Порог: {THRESHOLD_PCT}% от суммы частот = {limit:.2f}\n")

diffs = []          # diffs[k-1] - ряд k-й разности
found_k = None
current = values
for k in range(1, min(len(values), MAX_ORDER + 1)):
    current = next_difference(current)
    if not current:
        break
    diffs.append(current)
    if max(abs(v) for v in current) <= limit:
        found_k = k
        break

# Таблица: Δk выровнена по строке с последним x, участвующим в разности
cols = len(diffs)
head = f"{'x':>5}{'y':>10}" + "".join(f"{'Δ' + str(k):>10}" for k in range(1, cols + 1))
print(head)
print("-" * len(head))
for i, (gx, gy) in enumerate(zip(grid, values)):
    line = f"{gx:>5}{gy:>10.2f}"
    for k in range(1, cols + 1):
        j = i - k
        line += f"{diffs[k - 1][j]:>10.2f}" if j >= 0 else f"{'':>10}"
    print(line)

print("\nМаксимальные значения |Δk| по рядам разностей:")
for k, d in enumerate(diffs, start=1):
    mx = max(abs(v) for v in d)
    mark = "  <= порога" if mx <= limit else ""
    print(f"  Δ{k}: {mx:.2f}{mark}")

if found_k is None:
    print("\nРяда разностей с максимумом не выше порога не найдено.")
else:
    print(f"\nПервый ряд с максимумом не выше {THRESHOLD_PCT}% суммы частот: Δ{found_k}")
    print(f"Показатель степени аппроксимирующего многочлена: {found_k + DEGREE_SHIFT}")


# ######################################################################
#                ЛР 5.2. ПАРАМЕТРИЧЕСКАЯ ИДЕНТИФИКАЦИЯ
# ######################################################################
xa = np.array(x, dtype=float)
ya = np.array(y, dtype=float)

# ----------------------------------------------------------------------
# Задание 1. Линейная структура y = a + b*x (МНК)
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("ЛР 5.2, ЗАДАНИЕ 1. Линейная модель y = a + b*x (МНК)")
print("=" * 78)

# Суммы (как в таблице лекции)
sum_x = sum(x)
sum_x2 = sum(v * v for v in x)
sum_y2 = sum(v * v for v in y)
sum_xy = sum(xi * yi for xi, yi in zip(x, y))

mean_x = sum_x / n
mean_y = sum_y / n
mean_x2 = sum_x2 / n
mean_y2 = sum_y2 / n
mean_xy = sum_xy / n

print(f"{'Величина':<10}{'Сумма':>14}{'Среднее':>14}")
for name, s, m in [("X", sum_x, mean_x), ("Y", sum_y, mean_y),
                   ("X^2", sum_x2, mean_x2), ("Y^2", sum_y2, mean_y2),
                   ("XY", sum_xy, mean_xy)]:
    print(f"{name:<10}{s:>14.2f}{m:>14.4f}")

# Дисперсия D*(X) - из библиотеки (ddof=0, как x̄² - (x̄)² в лекции)
D_x = np.var(xa)
print(f"\nD*(X) = {D_x:.4f}")

# Формулы (2.5) и (2.6)
b = (mean_xy - mean_y * mean_x) / D_x
a = mean_y - b * mean_x

sign = "+" if b >= 0 else "-"
print(f"b = (mean(XY) - mean(Y)*mean(X)) / D*(X) = {b:.4f}")
print(f"a = mean(Y) - b*mean(X) = {a:.4f}")
print(f"\nУравнение модели: y = {a:.4f} {sign} {abs(b):.4f}*x")

# ----------------------------------------------------------------------
# Задание 2. Коэффициент детерминации R^2 и сравнение с r_xy из ЛР 4
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("ЛР 5.2, ЗАДАНИЕ 2. Коэффициент детерминации")
print("=" * 78)

y_hat = [a + b * xi for xi in x]
ss_res = sum((yi - yh) ** 2 for yi, yh in zip(y, y_hat))
ss_tot = sum((yi - mean_y) ** 2 for yi in y)
R2 = 1 - ss_res / ss_tot          # формула (2.8)
sqrt_R2 = R2 ** 0.5

r_lab4 = r_xy(x, y)               # коэффициент корреляции из ЛР 4.1

print(f"Σ(y - ŷ)^2 = {ss_res:.4f}")
print(f"Σ(y - ȳ)^2 = {ss_tot:.4f}")
print(f"R^2        = {R2:.4f}")
print(f"√R^2       = {sqrt_R2:.4f}")
print(f"r_xy (ЛР4) = {r_lab4:.4f}")
print(f"|r_xy|     = {abs(r_lab4):.4f}")
print(f"Разность √R^2 - |r_xy| = {sqrt_R2 - abs(r_lab4):.2e}")

if abs(sqrt_R2 - abs(r_lab4)) < 1e-6:
    print("√R^2 совпадает с |r_xy|: для парной линейной регрессии R^2 = r_xy^2.")
else:
    print("√R^2 не совпадает с |r_xy| - проверьте данные и функцию r_xy из ЛР 4.1.")
print(f"Знак r_xy {'совпадает' if (r_lab4 >= 0) == (b >= 0) else 'НЕ совпадает'}"
      f" со знаком углового коэффициента b = {b:.4f}"
      f" (√R^2 всегда неотрицателен, знак связи даёт b).")

# ----------------------------------------------------------------------
# Задание 3. Прямая на корреляционном поле
# ----------------------------------------------------------------------
x_line = [min(x), max(x)]
y_line = [a + b * v for v in x_line]

plt.figure(figsize=(9, 6))
plt.scatter(x, y, color="tab:blue", zorder=3, label="Наблюдения (x, y)")
plt.plot(x_line, y_line, color="tab:red", linewidth=2,
         label=f"y = {a:.2f} {sign} {abs(b):.2f}x,  R² = {R2:.4f}")
plt.xlabel("Возраст, x")
plt.ylabel("Частота преступлений, y")
plt.title("Корреляционное поле и линия регрессии")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("lab5_2_regression.png", dpi=150)