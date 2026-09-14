import math
from collections import Counter


def read_data(filename: str) -> list[int]:
    with open(filename, 'r', encoding='utf-8') as f:
        return [int(x.strip()) for x in f.readlines() if x.strip()]


def get_discrete_values(data: list[int]) -> list[int]:
    counter = Counter(data)
    return sorted(counter.keys())


def get_discrete_freqs(data: list[int], discrete_values: list[int]) -> list[int]:
    counter = Counter(data)
    return [counter[x] for x in discrete_values]


def calculate_mean(values: list[float], freqs: list[int]) -> float:
    n = sum(freqs)
    return sum(v * f for v, f in zip(values, freqs)) / n


def calculate_variance(values: list[float], freqs: list[int], mean: float) -> float:
    n = sum(freqs)
    return sum((v - mean)**2 * f for v, f in zip(values, freqs)) / n


def calculate_std_dev(variance: float) -> float:
    return math.sqrt(variance)


def calculate_variation_coefficient(std_dev: float, mean: float) -> float:
    return (std_dev / mean) * 100


def calculate_mode(values: list[float], freqs: list[int]) -> tuple[float, int]:
    max_freq = max(freqs)
    mode_idx = freqs.index(max_freq)
    return values[mode_idx], max_freq


def calculate_median_discrete(values: list[float], freqs: list[int]) -> float:
    n = sum(freqs)
    cumulative = 0
    for v, f in zip(values, freqs):
        cumulative += f
        if cumulative >= n / 2:
            return v
    return values[len(values) // 2]


def calculate_skewness(values: list[float], freqs: list[int], mean: float, std_dev: float) -> float:
    n = sum(freqs)
    third_moment = sum((v - mean)**3 * f for v, f in zip(values, freqs)) / n
    return third_moment / (std_dev ** 3)


def calculate_kurtosis(values: list[float], freqs: list[int], mean: float, std_dev: float) -> float:
    n = sum(freqs)
    fourth_moment = sum((v - mean)**4 * f for v, f in zip(values, freqs)) / n
    return (fourth_moment / (std_dev ** 4)) - 3


def calculate_discrete_statistics(data: list[int]):
    discrete_values = get_discrete_values(data)
    discrete_freqs = get_discrete_freqs(data, discrete_values)
    n = len(data)
    x_min = min(data)
    x_max = max(data)

    mean_d = calculate_mean(discrete_values, discrete_freqs)
    variance_d = calculate_variance(discrete_values, discrete_freqs, mean_d)
    std_d = calculate_std_dev(variance_d)
    var_coeff_d = calculate_variation_coefficient(std_d, mean_d)
    mode_d, max_freq_d = calculate_mode(discrete_values, discrete_freqs)
    median_d = calculate_median_discrete(discrete_values, discrete_freqs)
    skewness_d = calculate_skewness(discrete_values, discrete_freqs, mean_d, std_d)
    kurtosis_d = calculate_kurtosis(discrete_values, discrete_freqs, mean_d, std_d)

    print("=" * 70)
    print("ДИСКРЕТНЫЙ РЯД РАСПРЕДЕЛЕНИЯ")
    print("=" * 70)
    print(f"Средняя арифметическая: {mean_d:.2f}")
    print(f"Дисперсия: {variance_d:.2f}")
    print(f"Среднее квадратическое отклонение: {std_d:.2f}")
    print(f"Коэффициент вариации: {var_coeff_d:.2f}%")
    print(f"Мода: {mode_d} (частота: {max_freq_d})")
    print(f"Медиана: {median_d}")
    print(f"Минимальное значение: {x_min}")
    print(f"Максимальное значение: {x_max}")
    print(f"Размах: {x_max - x_min}")
    print(f"Асимметрия: {skewness_d:.4f}")
    print(f"Эксцесс: {kurtosis_d:.4f}")

    return {
        'mean': mean_d,
        'variance': variance_d,
        'std_dev': std_d,
        'var_coeff': var_coeff_d,
        'mode': mode_d,
        'mode_freq': max_freq_d,
        'median': median_d,
        'min': x_min,
        'max': x_max,
        'skewness': skewness_d,
        'kurtosis': kurtosis_d
    }


def get_intervals_and_frequencies(data: list[int], num_groups: int):
    x_min = min(data)
    x_max = max(data)
    h = math.ceil((x_max - x_min) / num_groups)

    intervals = []
    frequencies = []
    midpoints = []

    current_min = x_min
    for i in range(num_groups):
        current_max = current_min + h - 1
        count = sum(1 for x in data if current_min <= x <= current_max)
        midpoint = (current_min + current_max) / 2

        intervals.append((current_min, current_max))
        frequencies.append(count)
        midpoints.append(midpoint)

        current_min = current_max + 1

    return intervals, frequencies, midpoints, h


def calculate_median_interval(intervals: list[tuple[int, int]], frequencies: list[int]) -> float:
    n = sum(frequencies)
    cumulative = 0
    for i in range(len(frequencies)):
        cumulative += frequencies[i]
        if cumulative >= n / 2:
            lower = intervals[i][0]
            freq_before = cumulative - frequencies[i]
            width = intervals[i][1] - intervals[i][0] + 1
            return lower + width * (n/2 - freq_before) / frequencies[i]
    return 0


def calculate_interval_statistics(data: list[int], num_groups: int = 7):
    intervals, frequencies, midpoints, h = get_intervals_and_frequencies(data, num_groups)
    n = len(data)
    x_min = min(data)
    x_max = max(data)

    mean_i = calculate_mean(midpoints, frequencies)
    variance_i = calculate_variance(midpoints, frequencies, mean_i)
    std_i = calculate_std_dev(variance_i)
    var_coeff_i = calculate_variation_coefficient(std_i, mean_i)
    mode_i, max_freq_i = calculate_mode(midpoints, frequencies)
    median_i = calculate_median_interval(intervals, frequencies)
    skewness_i = calculate_skewness(midpoints, frequencies, mean_i, std_i)
    kurtosis_i = calculate_kurtosis(midpoints, frequencies, mean_i, std_i)

    print("\n" + "=" * 70)
    print(f"ИНТЕРВАЛЬНЫЙ РЯД РАСПРЕДЕЛЕНИЯ ({num_groups} групп)")
    print("=" * 70)
    print(f"Ширина интервала (h): {h}")
    print()
    for i in range(num_groups):
        print(f"Группа {i+1}: [{intervals[i][0]}, {intervals[i][1]}] - частота: {frequencies[i]}")
    print()
    print(f"Средняя арифметическая: {mean_i:.2f}")
    print(f"Дисперсия: {variance_i:.2f}")
    print(f"Среднее квадратическое отклонение: {std_i:.2f}")
    print(f"Коэффициент вариации: {var_coeff_i:.2f}%")
    print(f"Мода: {mode_i} (частота: {max_freq_i})")
    print(f"Медиана: {median_i:.2f}")
    print(f"Минимальное значение: {x_min}")
    print(f"Максимальное значение: {x_max}")
    print(f"Размах: {x_max - x_min}")
    print(f"Асимметрия: {skewness_i:.4f}")
    print(f"Эксцесс: {kurtosis_i:.4f}")

    return {
        'mean': mean_i,
        'variance': variance_i,
        'std_dev': std_i,
        'var_coeff': var_coeff_i,
        'mode': mode_i,
        'mode_freq': max_freq_i,
        'median': median_i,
        'min': x_min,
        'max': x_max,
        'skewness': skewness_i,
        'kurtosis': kurtosis_i,
        'intervals': intervals,
        'frequencies': frequencies,
        'midpoints': midpoints,
        'h': h
    }


def check_three_sigma_rule(data: list[int], mean: float, std_dev: float):
    n = len(data)

    count_1sigma = sum(1 for x in data if mean - std_dev <= x <= mean + std_dev)
    count_2sigma = sum(1 for x in data if mean - 2*std_dev <= x <= mean + 2*std_dev)
    count_3sigma = sum(1 for x in data if mean - 3*std_dev <= x <= mean + 3*std_dev)

    percent_1sigma = (count_1sigma / n) * 100
    percent_2sigma = (count_2sigma / n) * 100
    percent_3sigma = (count_3sigma / n) * 100

    print("\n" + "=" * 70)
    print("ПРОВЕРКА ПРАВИЛА ТРЕХ СИГМ")
    print("=" * 70)
    print(f"Среднее (μ): {mean:.2f}")
    print(f"Среднеквадратическое отклонение (σ): {std_dev:.2f}")
    print()

    print(f"Интервал (μ ± 1σ): [{mean - std_dev:.2f}, {mean + std_dev:.2f}]")
    print(f"  Фактически: {count_1sigma} значений ({percent_1sigma:.2f}%)")
    print(f"  Ожидается для нормального: ~68.27%")
    print(f"  Отклонение: {abs(percent_1sigma - 68.27):.2f}%")
    print()

    print(f"Интервал (μ ± 2σ): [{mean - 2*std_dev:.2f}, {mean + 2*std_dev:.2f}]")
    print(f"  Фактически: {count_2sigma} значений ({percent_2sigma:.2f}%)")
    print(f"  Ожидается для нормального: ~95.45%")
    print(f"  Отклонение: {abs(percent_2sigma - 95.45):.2f}%")
    print()

    print(f"Интервал (μ ± 3σ): [{mean - 3*std_dev:.2f}, {mean + 3*std_dev:.2f}]")
    print(f"  Фактически: {count_3sigma} значений ({percent_3sigma:.2f}%)")
    print(f"  Ожидается для нормального: ~99.73%")
    print(f"  Отклонение: {abs(percent_3sigma - 99.73):.2f}%")
    print("=" * 70)

    return {
        '1_sigma': {'count': count_1sigma, 'percent': percent_1sigma},
        '2_sigma': {'count': count_2sigma, 'percent': percent_2sigma},
        '3_sigma': {'count': count_3sigma, 'percent': percent_3sigma}
    }


def main():
    data = read_data("data.txt")

    discrete_stats = calculate_discrete_statistics(data)

    interval_stats = calculate_interval_statistics(data, num_groups=7)

    check_three_sigma_rule(data, interval_stats['mean'], interval_stats['std_dev'])

    print(f"\nАсимметрия (интервальный ряд): {interval_stats['skewness']:.4f}")
    print(f"Эксцесс (интервальный ряд): {interval_stats['kurtosis']:.4f}")


if __name__ == "__main__":
    main()