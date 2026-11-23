import math
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


# ======================================================================
#                                 НАСТРОЙКИ
# ======================================================================
DATA_PATH = "data.txt"   
NUM_GROUPS = 7               # число групп интервального ряда из ЛР 1
ALPHA = 0.05


# ======================================================================
#                    ЧТЕНИЕ ДАННЫХ И ПОСТРОЕНИЕ РЯДОВ
# ======================================================================
def read_data(filename):
    """Читает исходные возраста из ЛР 1: по одному числу в строке."""
    with open(filename, encoding="utf-8") as file:
        return [int(line.strip()) for line in file if line.strip()]


def get_discrete_values(data):
    """Различные значения возраста, отсортированные по возрастанию."""
    counter = Counter(data)
    return sorted(counter.keys())


def get_discrete_freqs(data, discrete_values):
    """Частоты для каждого различного значения возраста."""
    counter = Counter(data)
    return [counter[value] for value in discrete_values]


def build_discrete_series(data):
    """
    Формирует дискретный ряд из исходных данных ЛР 1.

    Возвращает:
        ages  — различные возраста;
        freqs — частоты этих возрастов.
    """
    ages = get_discrete_values(data)
    freqs = get_discrete_freqs(data, ages)

    return np.array(ages, dtype=float), np.array(freqs, dtype=float)


def get_intervals_and_frequencies(data, num_groups):
    """Строит интервальный ряд так же, как в ЛР 1."""
    x_min = min(data)
    x_max = max(data)
    h = math.ceil((x_max - x_min) / num_groups)

    intervals = []
    frequencies = []
    midpoints = []

    current_min = x_min

    for _ in range(num_groups):
        current_max = current_min + h - 1
        count = sum(1 for value in data if current_min <= value <= current_max)
        midpoint = (current_min + current_max) / 2

        intervals.append((current_min, current_max))
        frequencies.append(count)
        midpoints.append(midpoint)

        current_min = current_max + 1

    return intervals, frequencies, midpoints, h


def print_initial_data(data):
    """Выводит исходные данные и интервальный ряд из ЛР 1."""
    n = len(data)
    mean = sum(data) / n
    variance = sum((value - mean) ** 2 for value in data) / n

    intervals, frequencies, midpoints, h = get_intervals_and_frequencies(
        data, NUM_GROUPS
    )

    print("=" * 70)
    print("ИСХОДНЫЕ ДАННЫЕ ИЗ ЛР 1")
    print("=" * 70)
    print(f"Объём генеральной совокупности N = {n}")
    print(f"Средний возраст = {mean:.6f}")
    print(f"Дисперсия генеральной совокупности sigma0^2 = {variance:.6f}")
    print("Делитель при расчёте sigma0^2: N.")
    print()

    print("=" * 70)
    print(f"ИНТЕРВАЛЬНЫЙ РЯД РАСПРЕДЕЛЕНИЯ ({NUM_GROUPS} ГРУПП)")
    print("=" * 70)
    print(f"Ширина интервала h = {h}")
    print()

    total_count = sum(frequencies)
    number_of_groups = len(intervals)

    for index in range(number_of_groups):
        left, right = intervals[index]
        frequency = frequencies[index]
        midpoint = midpoints[index]

        closing_bracket = "]" if index == number_of_groups - 1 else ")"

        print(
            f"Группа {index + 1}: [{int(left)}; {int(right) + 1}{closing_bracket} "
            f"— частота: {frequency}, середина: {midpoint:.1f}"
        )

    print()
    print(f"Сумма частот = {sum(frequencies)}")
    print()

    return intervals, frequencies, midpoints, h


# ======================================================================
#                                 ЛР 4.1
# ======================================================================
def interpret_r(r):
    """Интерпретация коэффициента корреляции по шкале из лекции."""
    absolute_r = abs(r)

    if absolute_r == 0:
        return "корреляции нет"
    if absolute_r <= 0.3:
        strength = "слабая"
    elif absolute_r <= 0.5:
        strength = "умеренная"
    elif absolute_r <= 0.7:
        strength = "заметная"
    elif absolute_r < 1:
        strength = "сильная"
    else:
        strength = "функциональная (линейная)"

    direction = "прямая" if r > 0 else "обратная"
    return f"{strength}, {direction} зависимость"


def covariance(x, y):
    """Ковариация: cov = 1/n * sum((x_i - x_mean)(y_i - y_mean))."""
    x_mean = np.mean(x)
    y_mean = np.mean(y)

    total = 0.0

    for x_value, y_value in zip(x, y):
        total += (x_value - x_mean) * (y_value - y_mean)

    return total / len(x)


def pearson(x, y):
    """Коэффициент линейной корреляции Пирсона."""
    cov = covariance(x, y)
    sigma_x = np.std(x)
    sigma_y = np.std(y)

    r = cov / (sigma_x * sigma_y)

    return cov, sigma_x, sigma_y, r


def significance_test(r, n, alpha=ALPHA):
    """Проверка H0: rho = 0 против H1: rho != 0."""
    degrees_of_freedom = n - 2
    t_observed = r * math.sqrt(degrees_of_freedom) / math.sqrt(1 - r ** 2)
    t_critical = stats.t.ppf(1 - alpha / 2, degrees_of_freedom)

    return t_observed, t_critical, degrees_of_freedom


def plot_correlation_field(x, y):
    """Строит корреляционное поле."""
    plt.figure(figsize=(9, 5))
    plt.scatter(x, y, s=25, color="tab:blue")
    plt.title("Корреляционное поле: возраст и частота преступлений")
    plt.xlabel("Возраст X")
    plt.ylabel("Частота Y")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("correlation_field.png", dpi=150)


def lab_4_1(ages, freqs):
    """ЛР 4.1: линейная корреляция между возрастом и частотой."""
    print("=" * 70)
    print("ЛР 4.1. ЛИНЕЙНАЯ КОРРЕЛЯЦИЯ МЕЖДУ ВОЗРАСТОМ И ЧАСТОТОЙ")
    print("=" * 70)

    n = len(ages)
    cov, sigma_x, sigma_y, r = pearson(ages, freqs)

    print(f"Число наблюдений (различных возрастов) n = {n}")
    print(f"Ковариация cov(X, Y) = {cov:.6f}")
    print(f"СКО возраста sigma_x = {sigma_x:.6f}")
    print(f"СКО частоты sigma_y = {sigma_y:.6f}")
    print(f"Коэффициент корреляции r_xy = {r:.6f}")
    print(f"Интерпретация: {interpret_r(r)}")
    print()

    t_observed, t_critical, degrees_of_freedom = significance_test(r, n, ALPHA)

    print("ПРОВЕРКА ЗНАЧИМОСТИ КОЭФФИЦИЕНТА КОРРЕЛЯЦИИ")
    print("H0: rho = 0")
    print("H1: rho != 0")
    print(f"Уровень значимости alpha = {ALPHA}")
    print(f"Число степеней свободы k = n - 2 = {degrees_of_freedom}")
    print(f"t_набл = {t_observed:.6f}")
    print(f"t_кр = {t_critical:.6f}")

    if abs(t_observed) < t_critical:
        print("|t_набл| < t_кр: нет оснований отвергнуть H0.")
        print("Коэффициент корреляции статистически незначим.")
        conclusion = "нет оснований отвергнуть H0"
    else:
        print("|t_набл| > t_кр: H0 отвергается.")
        print("Коэффициент корреляции статистически значим.")
        conclusion = "H0 отвергается"

    print()
    print("ВЫВОД ПО ЛР 4.1")
    print(f"Получен коэффициент корреляции Пирсона r_xy = {r:.6f}.")
    print(f"Интерпретация: {interpret_r(r)}.")
    print(f"При уровне значимости alpha = {ALPHA} получено: {conclusion}.")
    print()

    plot_correlation_field(ages, freqs)

    return r


# ======================================================================
#                                 ЛР 4.2
# ======================================================================
def variance_decomposition(raw_data, intervals):
    """
    Вычисляет внутригрупповую, межгрупповую и общую дисперсии.

    Группировка выполняется по интервалам, полученным в ЛР 1.
    Для каждого интервала используются фактические значения возрастов,
    поэтому внутригрупповая дисперсия не равна нулю.
    """
    total_frequency = len(raw_data)

    general_mean = sum(raw_data) / total_frequency

    total_variance = sum(
        (value - general_mean) ** 2 for value in raw_data
    ) / total_frequency

    rows = []
    within_variance = 0.0
    between_variance = 0.0

    for left, right in intervals:
        group_values = [
            value for value in raw_data if left <= value <= right
        ]

        group_frequency = len(group_values)

        if group_frequency == 0:
            continue

        group_mean = sum(group_values) / group_frequency

        group_variance = sum(
            (value - group_mean) ** 2 for value in group_values
        ) / group_frequency

        rows.append(
            (left, right, group_frequency, group_mean, group_variance)
        )

        within_variance += (
            group_variance * group_frequency / total_frequency
        )

        between_variance += (
            (group_mean - general_mean) ** 2 * group_frequency / total_frequency
        )

    return (
        general_mean,
        total_variance,
        within_variance,
        between_variance,
        rows,
        total_frequency,
    )


def correlation_ratio(between_variance, total_variance):
    """Корреляционное отношение: eta = sqrt(D_межгр / D_общ)."""
    return math.sqrt(between_variance / total_variance)


def average_ranks(values):
    """Ранги по возрастанию; одинаковым значениям присваивается средний ранг."""
    n = len(values)
    order = sorted(range(n), key=lambda index: values[index])

    ranks = [0.0] * n
    index = 0

    while index < n:
        end = index

        while end + 1 < n and values[order[end + 1]] == values[order[index]]:
            end += 1

        average_rank = (index + end) / 2 + 1

        for position in range(index, end + 1):
            ranks[order[position]] = average_rank

        index = end + 1

    return ranks


def spearman(x, y):
    """Коэффициент ранговой корреляции Спирмена."""
    ranks_x = average_ranks(list(x))
    ranks_y = average_ranks(list(y))

    n = len(x)
    sum_squared_differences = sum(
        (rank_x - rank_y) ** 2
        for rank_x, rank_y in zip(ranks_x, ranks_y)
    )

    coefficient = 1 - 6 * sum_squared_differences / (n * (n ** 2 - 1))

    return coefficient, ranks_x, ranks_y


def lab_4_2(raw_data, intervals, ages, freqs):
    """ЛР 4.2: исследование нелинейной зависимости."""
    print("=" * 70)
    print("ЛР 4.2. ИССЛЕДОВАНИЕ НЕЛИНЕЙНОЙ ЗАВИСИМОСТИ")
    print("=" * 70)

    (
        general_mean,
        total_variance,
        within_variance,
        between_variance,
        rows,
        total_frequency,
    ) = variance_decomposition(raw_data, intervals)

    print(f"Объём совокупности N = {int(total_frequency)}")
    print(f"Общая средняя = {general_mean:.6f}")
    print()

    print("Расчёт дисперсий по интервальному ряду:")
    print(
        f"{'Интервал':<15}"
        f"{'N_j':>10}"
        f"{'x_j':>12}"
        f"{'D_j':>12}"
        f"{'D_j*N_j/N':>15}"
        f"{'(x_j-x)^2*N_j/N':>20}"
    )

    number_of_groups = len(rows)

    for index, (left, right, frequency, group_mean, group_variance) in enumerate(rows):
        closing_bracket = "]" if index == number_of_groups - 1 else ")"

        interval_text = f"[{int(left)}; {int(right) + 1}{closing_bracket}"

        print(
            f"{interval_text:<15}"
            f"{int(frequency):>10}"
            f"{group_mean:>12.4f}"
            f"{group_variance:>12.4f}"
            f"{group_variance * frequency / total_frequency:>15.4f}"
            f"{(group_mean - general_mean) ** 2 * frequency / total_frequency:>20.4f}"
        )
        
    print()
    print(f"Внутригрупповая дисперсия D_внгр = {within_variance:.6f}")
    print(f"Межгрупповая дисперсия D_межгр = {between_variance:.6f}")
    print(f"Сумма D_внгр + D_межгр = {within_variance + between_variance:.6f}")
    print(f"Общая дисперсия D_общ = {total_variance:.6f}")

    if np.isclose(total_variance, within_variance + between_variance):
        print("Формула D_общ = D_внгр + D_межгр выполняется.")
    else:
        print("Формула D_общ = D_внгр + D_межгр не выполняется.")

    print()

    eta = correlation_ratio(between_variance, total_variance)
    print("КОРРЕЛЯЦИОННОЕ ОТНОШЕНИЕ")
    print(f"eta = sqrt(D_межгр / D_общ) = {eta:.6f}")
    print()

    R, ranks_x, ranks_y = spearman(ages, freqs)
    print("КОЭФФИЦИЕНТ РАНГОВОЙ КОРРЕЛЯЦИИ СПИРМЕНА")
    print(f"R = {R:.6f}")
    print(f"Интерпретация: {interpret_r(R)}")
    print()

    print("ВЫВОД ПО ЛР 4.2")
    print(f"Получено корреляционное отношение eta = {eta:.6f}.")
    print(f"Получен коэффициент ранговой корреляции Спирмена R = {R:.6f}.")
    print(f"Интерпретация R: {interpret_r(R)}.")
    print()

    return eta, R


# ======================================================================
#                              ОБЩИЙ ВЫВОД
# ======================================================================
def print_general_conclusion(r, eta, R):
    print("=" * 70)
    print("ОБЩИЙ ВЫВОД")
    print("=" * 70)

    print(f"Коэффициент линейной корреляции Пирсона r_xy = {r:.6f}.")
    print(f"Интерпретация: {interpret_r(r)}.")
    print()

    print(f"Корреляционное отношение eta = {eta:.6f}.")
    print("Оно характеризует связь между возрастной группой и частотой")
    print("совершаемых преступлений и позволяет учитывать нелинейную зависимость.")
    print()

    print(f"Коэффициент ранговой корреляции Спирмена R = {R:.6f}.")
    print(f"Интерпретация: {interpret_r(R)}.")
    print()


def main():
    raw_data = read_data(DATA_PATH)

    intervals, frequencies, midpoints, h = print_initial_data(raw_data)

    ages, freqs = build_discrete_series(raw_data)

    r = lab_4_1(ages, freqs)
    eta, R = lab_4_2(raw_data, intervals, ages, freqs)

    print_general_conclusion(r, eta, R)


if __name__ == "__main__":
    main()