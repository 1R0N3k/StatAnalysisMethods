import math
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt


DATA_PATH = "data.txt"

DIGITS_TENTH = 1      # Абсолютные величины ЛР 5.1.
DIGITS_PCT = 3        # Относительные отклонения в процентах.
DIGITS_DIFF = 1       # Значения функции и разности.
DIGITS = 4           # Величины ЛР 5.2.

THRESHOLD_PCT = 2


def read_data(filename: str) -> list[int]:
    """Читает исходные возраста: по одному целому числу в строке."""
    with open(filename, "r", encoding="utf-8") as file:
        return [
            int(line.strip())
            for line in file
            if line.strip()
        ]


def get_discrete_values(data: list[int]) -> list[int]:
    """Возвращает различные возраста по возрастанию."""
    counter = Counter(data)
    return sorted(counter.keys())


def get_discrete_freqs(
    data: list[int],
    discrete_values: list[int],
) -> list[int]:
    """Возвращает частоты различных возрастов."""
    counter = Counter(data)
    return [counter[value] for value in discrete_values]


def covariance(x, y):
    """Ковариация с делителем n."""
    x_mean = np.mean(x)
    y_mean = np.mean(y)

    total = 0.0

    for x_value, y_value in zip(x, y):
        total += (x_value - x_mean) * (y_value - y_mean)

    return total / len(x)


def pearson(x, y):
    """Коэффициент линейной корреляции Пирсона из ЛР 4.1."""
    cov = covariance(x, y)
    sigma_x = np.std(x)
    sigma_y = np.std(y)

    r = cov / (sigma_x * sigma_y)

    return cov, sigma_x, sigma_y, r


def r_xy(x, y):
    """Возвращает только коэффициент корреляции r."""
    _, _, _, r = pearson(x, y)
    return r


def round_half_up(value, digits):
    """Округляет половины от нуля."""
    multiplier = 10 ** digits
    sign = 1 if value >= 0 else -1

    return (
        sign
        * math.floor(abs(value) * multiplier + 0.5)
        / multiplier
    )


def linear_interp(xs, ys, x0):
    """Выполняет линейную интерполяцию между соседними точками."""
    if x0 <= xs[0]:
        return ys[0]

    if x0 >= xs[-1]:
        return ys[-1]

    for i in range(len(xs) - 1):
        if xs[i] <= x0 <= xs[i + 1]:
            if x0 == xs[i]:
                return ys[i]

            return (
                ys[i]
                + (ys[i + 1] - ys[i])
                / (xs[i + 1] - xs[i])
                * (x0 - xs[i])
            )

    raise ValueError("Не удалось найти интервал для интерполяции.")


# ======================================================================
#                     ПОДГОТОВКА ИСХОДНЫХ ДАННЫХ
# ======================================================================
raw_data = read_data(DATA_PATH)

if not raw_data:
    raise ValueError("Файл data.txt пуст: отсутствуют исходные возраста.")

x = get_discrete_values(raw_data)
y = get_discrete_freqs(raw_data, x)

if len(x) < 2:
    raise ValueError(
        "Для выполнения лабораторной нужны хотя бы два различных возраста."
    )

if any(value <= 0 for value in x):
    raise ValueError(
        "Для рассматриваемых структур возраста должны быть положительными."
    )

if len(set(y)) < 2:
    raise ValueError(
        "Все частоты одинаковы: коэффициент корреляции и R² "
        "в используемых формулах не определены."
    )

pairs = sorted(zip(x, y))
x = [pair[0] for pair in pairs]
y = [pair[1] for pair in pairs]

n = len(x)
sum_y = sum(y)

print("=" * 78)
print("ИСХОДНЫЕ ДАННЫЕ ИЗ ЛР 1")
print("=" * 78)
print(f"Файл исходных данных: {DATA_PATH}")
print(f"Количество исходных наблюдений N = {len(raw_data)}")
print(f"Количество различных возрастов n = {n}")
print(f"Сумма частот = {sum_y}")
print()

print(f"{'Возраст x':>12}{'Частота y':>14}")
print("-" * 26)

for xi, yi in zip(x, y):
    print(f"{xi:>12}{yi:>14}")


# ######################################################################
#                       ЛР 5.1. СТРУКТУРНАЯ ИДЕНТИФИКАЦИЯ
# ######################################################################

# ----------------------------------------------------------------------
# Задание 1. Метод средних точек
# ----------------------------------------------------------------------
def arithmetic(a, b):
    """Среднее арифметическое."""
    return (a + b) / 2


def geometric(a, b):
    """Среднее геометрическое."""
    return math.sqrt(a * b)


def harmonic(a, b):
    """Среднее гармоническое."""
    return 2 * a * b / (a + b)


# Название структуры, правило для средней x, правило для средней y.
STRUCTURES = [
    ("1. y = a + b*x", arithmetic, arithmetic),
    ("2. y = a*x^b", geometric, geometric),
    ("3. y = a*b^x", arithmetic, geometric),
    ("4. y = a + b/x", harmonic, arithmetic),
    ("5. y = 1/(a + b*x)", arithmetic, harmonic),
    ("6. y = x/(a + b*x)", harmonic, harmonic),
    ("7. y = a*ln(x) + b", geometric, arithmetic),
]


def structural_identification(xs, ys):
    """Вычисляет средние точки и отклонения для семи структур."""
    x1, xn = xs[0], xs[-1]
    y1, yn = ys[0], ys[-1]
    total = sum(ys)

    rows = []

    for name, fx, fy in STRUCTURES:
        # Сначала вычисляем и округляем средние до десятых.
        xs_bar = round_half_up(
            fx(x1, xn),
            DIGITS_TENTH,
        )

        ys_bar = round_half_up(
            fy(y1, yn),
            DIGITS_TENTH,
        )

        # Интерполяция по уже округлённой средней абсциссе.
        ys_exp = round_half_up(
            linear_interp(xs, ys, xs_bar),
            DIGITS_TENTH,
        )

        # Абсолютное отклонение — до десятых.
        delta = round_half_up(
            abs(ys_bar - ys_exp),
            DIGITS_TENTH,
        )

        # Относительное отклонение в процентах — до тысячных.
        delta_pct = round_half_up(
            delta / total * 100,
            DIGITS_PCT,
        )

        rows.append(
            (name, xs_bar, ys_bar, ys_exp, delta, delta_pct)
        )

    return rows


print("\n" + "=" * 78)
print("ЛР 5.1, ЗАДАНИЕ 1. Структурная идентификация (метод средних точек)")
print("=" * 78)

print(
    f"Крайние точки: (x1, y1) = ({x[0]}, {y[0]}), "
    f"(xn, yn) = ({x[-1]}, {y[-1]}); "
    f"сумма частот = {sum_y}\n"
)

rows = structural_identification(x, y)

header = (
    f"{'Структура':<24}"
    f"{'x̄s':>10}"
    f"{'ȳs':>10}"
    f"{'ys':>10}"
    f"{'Δs':>10}"
    f"{'Δs, %':>12}"
)

print(header)
print("-" * len(header))

for name, xb, yb, ye, delta, delta_pct in rows:
    print(
        f"{name:<24}"
        f"{xb:>10}"
        f"{yb:>10}"
        f"{ye:>10}"
        f"{delta:>10}"
        f"{delta_pct:>12}"
    )

best = min(rows, key=lambda row: row[4])

print(
    f"\nmin Δs = {best[4]} "
    f"({best[5]} % от суммы частот)"
)
print(f"Наилучшая аппроксимирующая кривая: {best[0]}")


# ----------------------------------------------------------------------
# Задание 2. Степень аппроксимирующего многочлена
# ----------------------------------------------------------------------
def equal_step_series(xs, ys):
    """Создаёт сетку с шагом 1 и заполняет пропуски интерполяцией."""
    grid = list(range(int(xs[0]), int(xs[-1]) + 1))

    values = [
        round_half_up(
            linear_interp(xs, ys, grid_value),
            DIGITS_DIFF,
        )
        for grid_value in grid
    ]

    return grid, values


def next_difference(values):
    """Вычисляет модули разностей соседних элементов текущего ряда."""
    return [
        round_half_up(
            abs(values[i + 1] - values[i]),
            DIGITS_DIFF,
        )
        for i in range(len(values) - 1)
    ]


grid, values = equal_step_series(x, y)

# Для проверки условия используется точный порог.
limit = THRESHOLD_PCT / 100 * sum_y

# Для вывода абсолютная величина округляется до десятых.
limit_display = round_half_up(limit, DIGITS_TENTH)

print("\n" + "=" * 78)
print("ЛР 5.1, ЗАДАНИЕ 2. Показатель степени аппроксимирующего многочлена")
print("=" * 78)

print(
    f"Порог: {THRESHOLD_PCT}% от суммы частот = "
    f"{limit_display} (до десятых)"
)
print("На каждом шаге вычисляются модули разностей.\n")

# diffs[k - 1] — ряд модулей разностей порядка k.
diffs = []
max_differences = []

found_k = None
current = values
k = 0

while len(current) > 1:
    k += 1

    # Новый ряд строится из предыдущего:
    # Δ1[i] = |y[i+1] - y[i]|
    # Δ2[i] = |Δ1[i+1] - Δ1[i]| и т. д.
    current = next_difference(current)

    diffs.append(current)

    maximum = max(current)
    if maximum < THRESHOLD_PCT:
        break
    max_differences.append(maximum)

    if maximum <= limit:
        found_k = k
        break


# Вывод таблицы последовательных разностей.
cols = len(diffs)

head = (
    f"{'x':>5}"
    f"{'y':>12}"
    + "".join(
        f"{'Δ' + str(order):>12}"
        for order in range(1, cols + 1)
    )
)

print(head)
print("-" * len(head))

# Разности выравниваются по последнему участвующему x.
for i, (gx, gy) in enumerate(zip(grid, values)):
    line = f"{gx:>5}{gy:>12}"

    for order in range(1, cols + 1):
        j = i - order

        if j >= 0:
            line += f"{diffs[order - 1][j]:>12}"
        else:
            line += f"{'':>12}"

    print(line)


print("\nМаксимальные значения по рядам модулей разностей:")

for order, maximum in enumerate(max_differences, start=1):
    mark = "  <= порога" if maximum <= limit else ""
    print(f"  Δ{order}: {maximum}{mark}")


if found_k is None:
    print(
        f"\nДо Δ{MAX_ORDER} включительно ряд разностей "
        f"с максимумом не выше {THRESHOLD_PCT}% "
        "суммы частот не найден."
    )
    print(
        "Степень аппроксимирующего многочлена "
        "по заданному критерию не определена."
    )
else:
    print(
        "\nПервый ряд разностей, удовлетворяющий условию: "
        f"Δ{found_k}"
    )
    print(
        "Показатель степени аппроксимирующего многочлена: "
        f"{found_k}"
    )


# ######################################################################
#                ЛР 5.2. ПАРАМЕТРИЧЕСКАЯ ИДЕНТИФИКАЦИЯ
# ######################################################################
xa = np.array(x, dtype=float)


# ----------------------------------------------------------------------
# Задание 1. Линейная структура y = a + b*x (МНК)
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("ЛР 5.2, ЗАДАНИЕ 1. Линейная модель y = a + b*x (МНК)")
print("=" * 78)

sum_x = sum(x)
sum_x2 = sum(value * value for value in x)
sum_y2 = sum(value * value for value in y)
sum_xy = sum(xi * yi for xi, yi in zip(x, y))

mean_x = round_half_up(sum_x / n, DIGITS)
mean_y = round_half_up(sum_y / n, DIGITS)
mean_x2 = round_half_up(sum_x2 / n, DIGITS)
mean_y2 = round_half_up(sum_y2 / n, DIGITS)
mean_xy = round_half_up(sum_xy / n, DIGITS)

print(f"{'Величина':<10}{'Сумма':>14}{'Среднее':>14}")

for name, total, mean in [
    ("X", sum_x, mean_x),
    ("Y", sum_y, mean_y),
    ("X^2", sum_x2, mean_x2),
    ("Y^2", sum_y2, mean_y2),
    ("XY", sum_xy, mean_xy),
]:
    print(f"{name:<10}{total:>14}{mean:>14}")

# Дисперсия с делителем n.
D_x = round_half_up(np.var(xa), DIGITS)

print(f"\nD*(X) = {D_x}")

if D_x == 0:
    raise ValueError(
        "Дисперсия X после округления равна нулю: "
        "невозможно вычислить коэффициент наклона."
    )

# Формула (2.5).
b = round_half_up(
    (mean_xy - mean_y * mean_x) / D_x,
    DIGITS,
)

# Формула (2.6).
a = round_half_up(
    mean_y - b * mean_x,
    DIGITS,
)

sign = "+" if b >= 0 else "-"

print(f"b = (mean(XY) - mean(Y)*mean(X)) / D*(X) = {b}")
print(f"a = mean(Y) - b*mean(X) = {a}")
print(f"\nУравнение модели: y = {a} {sign} {abs(b)}*x")


# ----------------------------------------------------------------------
# Задание 2. Коэффициент детерминации и сравнение с r из ЛР 4
# ----------------------------------------------------------------------
print("\n" + "=" * 78)
print("ЛР 5.2, ЗАДАНИЕ 2. Коэффициент детерминации")
print("=" * 78)

y_hat = [a + b * xi for xi in x]

ss_res = round_half_up(
    sum(
        (yi - yh) ** 2
        for yi, yh in zip(y, y_hat)
    ),
    DIGITS,
)

ss_tot = round_half_up(
    sum((yi - mean_y) ** 2 for yi in y),
    DIGITS,
)

if ss_tot == 0:
    raise ValueError(
        "Сумма квадратов отклонений Y после округления равна нулю: "
        "невозможно вычислить R²."
    )

# Формула (2.8).
R2 = round_half_up(
    1 - ss_res / ss_tot,
    DIGITS,
)

r_lab4 = round_half_up(
    r_xy(x, y),
    DIGITS,
)

print(f"Σ(y - ŷ)^2 = {ss_res}")
print(f"Σ(y - ȳ)^2 = {ss_tot}")
print(f"R^2        = {R2}")
print(f"r_xy (ЛР4) = {r_lab4}")
print(f"|r_xy|     = {abs(r_lab4)}")

if R2 >= 0:
    sqrt_R2 = round_half_up(
        math.sqrt(R2),
        DIGITS,
    )

    diff_r = round_half_up(
        sqrt_R2 - abs(r_lab4),
        DIGITS,
    )

    print(f"√R^2       = {sqrt_R2}")
    print(f"Разность √R^2 - |r_xy| = {diff_r}")

    if abs(diff_r) <= 2 * 10 ** (-DIGITS):
        print(
            "√R^2 совпадает с |r_xy| с точностью округления: "
            "для парной линейной регрессии, рассчитанной без "
            "промежуточного округления, R^2 = r_xy^2."
        )
    else:
        print(
            "√R^2 не совпадает с |r_xy| в пределах принятого допуска. "
            "Проверьте влияние промежуточного округления, "
            "исходные данные и функцию r_xy."
        )
else:
    print(
        "R² отрицателен: действительный квадратный корень не определён. "
        "Проверьте влияние промежуточного округления коэффициентов модели."
    )

print(
    f"Знак r_xy "
    f"{'совпадает' if (r_lab4 >= 0) == (b >= 0) else 'НЕ совпадает'} "
    f"со знаком углового коэффициента b = {b} "
    "(√R² при его существовании неотрицателен, знак связи даёт b)."
)


# ----------------------------------------------------------------------
# Задание 3. Прямая на корреляционном поле
# ----------------------------------------------------------------------
x_line = [min(x), max(x)]
y_line = [a + b * value for value in x_line]

plt.figure(figsize=(9, 6))

plt.scatter(
    x,
    y,
    color="tab:blue",
    zorder=3,
    label="Наблюдения (x, y)",
)

plt.plot(
    x_line,
    y_line,
    color="tab:red",
    linewidth=2,
    label=f"y = {a} {sign} {abs(b)}x,  R² = {R2}",
)

plt.xlabel("Возраст, x")
plt.ylabel("Частота преступлений, y")
plt.title("Корреляционное поле и линия регрессии")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig("lab5_2_regression.png", dpi=150)

print("\nГрафик сохранён в файл: lab5_2_regression.png")