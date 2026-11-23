from collections import Counter

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------
# НАСТРОЙКИ
# ----------------------------------------------------------------------
DATA_FILE = "data.txt"

ALPHA = 0.05

# Параметры определения объёма выборки из ЛР 2
GAMMA = 0.95
DELTA = 3.0

NUM_SAMPLES = 36

# 0 — первая выборка, 1 — вторая и т. д.
SAMPLE_INDEX = 0

# None — новые выборки при каждом запуске.
# Для воспроизводимости можно поставить целое число, например 42.
RANDOM_SEED = None


# ----------------------------------------------------------------------
# ЛР 1: ХАРАКТЕРИСТИКИ ИСХОДНОЙ ГЕНЕРАЛЬНОЙ СОВОКУПНОСТИ
# ----------------------------------------------------------------------
def read_data(filename: str) -> list[int]:
    """Читает возраста из файла: одно значение в строке."""
    with open(filename, "r", encoding="utf-8") as f:
        return [
            int(line.strip())
            for line in f
            if line.strip()
        ]


def get_discrete_values(data: list[int]) -> list[int]:
    return sorted(Counter(data).keys())


def get_discrete_freqs(
    data: list[int],
    discrete_values: list[int],
) -> list[int]:
    counter = Counter(data)
    return [counter[value] for value in discrete_values]


def calculate_mean(
    values: list[float],
    freqs: list[int],
) -> float:
    n = sum(freqs)
    return sum(
        value * freq
        for value, freq in zip(values, freqs)
    ) / n


def calculate_population_variance(
    values: list[float],
    freqs: list[int],
    mean: float,
) -> float:
    population_size = sum(freqs)

    return sum(
        (value - mean) ** 2 * freq
        for value, freq in zip(values, freqs)
    ) / population_size


# ----------------------------------------------------------------------
# ЛР 2: ОПРЕДЕЛЕНИЕ ОБЪЁМА И ФОРМИРОВАНИЕ ВЫБОРОК
# ----------------------------------------------------------------------
def calculate_sample_size(
    sigma2_0: float,
    gamma: float = 0.95,
    delta: float = 3.0,
) -> int:
    """Определяет объём выборки по формуле из ЛР 2."""
    if not np.isfinite(sigma2_0) or sigma2_0 <= 0:
        raise ValueError(
            "Дисперсия генеральной совокупности должна быть положительной."
        )

    if not 0 < gamma < 1:
        raise ValueError("GAMMA должна находиться между 0 и 1.")

    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("DELTA должна быть положительной.")

    z = stats.norm.ppf(1 - (1 - gamma) / 2)
    n = int(np.ceil(z**2 * sigma2_0 / delta**2))

    if n < 2:
        raise ValueError(
            f"По формуле ЛР 2 получен объём n = {n}. "
            "Для расчёта исправленной дисперсии нужно n >= 2."
        )

    return n


def generate_samples(
    data: list[int],
    n: int,
    num_samples: int = 36,
    seed: int | None = None,
) -> list[np.ndarray]:
    """Формирует случайные выборки с возвращением."""
    if n < 2:
        raise ValueError("Объём каждой выборки должен быть не меньше 2.")

    if num_samples < 1:
        raise ValueError("Количество выборок должно быть положительным.")

    rng = np.random.default_rng(seed)

    return [
        rng.choice(data, size=n, replace=True)
        for _ in range(num_samples)
    ]


# ----------------------------------------------------------------------
# ЛР 3.3: ИСПРАВЛЕННАЯ ДИСПЕРСИЯ ВЫБОРКИ
# ----------------------------------------------------------------------
def corrected_variance(sample):


    x = np.asarray(sample, dtype=float)

    if x.ndim != 1 or x.size < 2:
        raise ValueError(
            "Выборка должна быть одномерной "
            "и содержать не менее двух значений."
        )

    if not np.all(np.isfinite(x)):
        raise ValueError("Выборка содержит некорректные значения.")

    n = len(x)
    mean = float(x.mean())

    s2 = float(x.var(ddof=1))

    return n, mean, s2


# ----------------------------------------------------------------------
# ЛР 3.3: ПРОВЕРКА ГИПОТЕЗ
# ----------------------------------------------------------------------
def test_variance(n, s2, sigma2_0, alpha=0.05):

    if n < 2:
        raise ValueError("Объём выборки должен быть не меньше 2.")

    if not np.isfinite(s2) or s2 < 0:
        raise ValueError(
            "Исправленная выборочная дисперсия "
            "должна быть неотрицательной."
        )

    if not np.isfinite(sigma2_0) or sigma2_0 <= 0:
        raise ValueError(
            "Заданная генеральная дисперсия должна быть положительной."
        )

    if not 0 < alpha < 1:
        raise ValueError(
            "Уровень значимости должен находиться между 0 и 1."
        )

    k = n - 1
    chi2_obs = k * s2 / sigma2_0

    # Критические значения
    right_crit = float(stats.chi2.ppf(1 - alpha, k))
    two_left = float(stats.chi2.ppf(alpha / 2, k))
    two_right = float(stats.chi2.ppf(1 - alpha / 2, k))
    left_crit = float(stats.chi2.ppf(alpha, k))

    # p-value
    p_right = float(stats.chi2.sf(chi2_obs, k))
    p_left = float(stats.chi2.cdf(chi2_obs, k))
    p_two = min(1.0, 2 * min(p_left, p_right))

    results = {
        "а": {
            "label": "а) H1: D(x) > sigma0^2",
            "reject": bool(chi2_obs > right_crit),
            "p_value": p_right,
            "critical": right_crit,
        },
        "б": {
            "label": "б) H1: D(x) != sigma0^2",
            "reject": bool(
                chi2_obs < two_left or chi2_obs > two_right
            ),
            "p_value": p_two,
            "critical_left": two_left,
            "critical_right": two_right,
        },
        "в": {
            "label": "в) H1: D(x) < sigma0^2",
            "reject": bool(chi2_obs < left_crit),
            "p_value": p_left,
            "critical": left_crit,
        },
    }

    print("\n" + "=" * 70)
    print("ПРОВЕРКА ГИПОТЕЗЫ О ГЕНЕРАЛЬНОЙ ДИСПЕРСИИ")
    print("=" * 70)
    print(f"H0: D(x) = sigma0^2 = {sigma2_0:.6f}")
    print(f"Объём выборки n = {n}")
    print(f"Число степеней свободы k = n - 1 = {k}")
    print(f"Исправленная выборочная дисперсия s^2 = {s2:.6f}")
    print(f"Заданная генеральная дисперсия sigma0^2 = {sigma2_0:.6f}")
    print(f"Уровень значимости alpha = {alpha:g}")
    print(
        "chi2_набл = (n - 1) * s^2 / sigma0^2 "
        f"= {chi2_obs:.6f}"
    )
    print(
        "Проверка проводится при предположении "
        "нормальности распределения возрастов."
    )

    for key, result in results.items():
        print("\n" + "-" * 70)
        print(result["label"])

        if key == "а":
            critical = result["critical"]

            print(
                f"Критическое значение chi2(1 - alpha; {k}) "
                f"= {critical:.6f}"
            )
            print(
                f"Критическая область: chi2_набл > {critical:.6f}"
            )

            sign = ">" if result["reject"] else "<="
            comparison = (
                f"{chi2_obs:.6f} {sign} {critical:.6f}"
            )

        elif key == "б":
            left = result["critical_left"]
            right = result["critical_right"]

            print(
                f"Левая граница chi2(alpha / 2; {k}) "
                f"= {left:.6f}"
            )
            print(
                f"Правая граница chi2(1 - alpha / 2; {k}) "
                f"= {right:.6f}"
            )
            print(
                f"Критическая область: chi2_набл < {left:.6f} "
                f"или chi2_набл > {right:.6f}"
            )

            if chi2_obs < left:
                comparison = (
                    f"{chi2_obs:.6f} < {left:.6f}"
                )
            elif chi2_obs > right:
                comparison = (
                    f"{chi2_obs:.6f} > {right:.6f}"
                )
            else:
                comparison = (
                    f"{left:.6f} <= {chi2_obs:.6f} <= {right:.6f}"
                )

        else:
            critical = result["critical"]

            print(
                f"Критическое значение chi2(alpha; {k}) "
                f"= {critical:.6f}"
            )
            print(
                f"Критическая область: chi2_набл < {critical:.6f}"
            )

            sign = "<" if result["reject"] else ">="
            comparison = (
                f"{chi2_obs:.6f} {sign} {critical:.6f}"
            )

        print(f"Сравнение: {comparison}")
        print(f"p-value = {result['p_value']:.6g}")

        if result["reject"]:
            print(
                "Вывод: chi2_набл находится в критической области "
                "→ H0 отвергается."
            )
        else:
            print(
                "Вывод: chi2_набл не находится в критической области "
                "→ нет оснований отвергнуть H0."
            )

    # ------------------------------------------------------------------
    # ОБЩИЙ ВЫВОД
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("ОБЩИЙ ВЫВОД")
    print("=" * 70)

    print(
        f"Для выборки объёма n = {n} получена исправленная "
        f"выборочная дисперсия s^2 = {s2:.6f}."
    )
    print(
        f"Заданная генеральная дисперсия из ЛР 1: "
        f"sigma0^2 = {sigma2_0:.6f}."
    )
    print(
        f"При уровне значимости alpha = {alpha:g} "
        "получены следующие результаты:"
    )

    conclusions = {
        "а": (
            "Есть основания считать генеральную дисперсию "
            "больше заданного значения.",
            "Недостаточно оснований считать генеральную дисперсию "
            "больше заданного значения.",
        ),
        "б": (
            "Обнаружено статистически значимое отличие "
            "генеральной дисперсии от заданного значения.",
            "Статистически значимое отличие генеральной дисперсии "
            "от заданного значения не обнаружено.",
        ),
        "в": (
            "Есть основания считать генеральную дисперсию "
            "меньше заданного значения.",
            "Недостаточно оснований считать генеральную дисперсию "
            "меньше заданного значения.",
        ),
    }

    for key, result in results.items():
        verdict = (
            "H0 отвергается"
            if result["reject"]
            else "нет оснований отвергнуть H0"
        )

        conclusion = conclusions[key][
            0 if result["reject"] else 1
        ]

        print(
            f"\n{key}) {verdict}; "
            f"p-value = {result['p_value']:.6g}."
        )
        print(f"   {conclusion}")

    print(
        "\nКаждая альтернатива проверялась отдельно "
        "при указанном уровне значимости."
    )
    print(
        "Отсутствие оснований отвергнуть H0 "
        "не доказывает точное равенство дисперсий."
    )

    return chi2_obs, results


# ----------------------------------------------------------------------
# ОСНОВНАЯ ПРОГРАММА
# ----------------------------------------------------------------------
def main():
    data = read_data(DATA_FILE)

    if len(data) < 2:
        raise ValueError(
            "Файл должен содержать не менее двух значений возраста."
        )

    # 1. Дисперсия генеральной совокупности из ЛР 1
    discrete_values = get_discrete_values(data)
    discrete_freqs = get_discrete_freqs(data, discrete_values)

    mean_gen = calculate_mean(
        discrete_values,
        discrete_freqs,
    )

    sigma2_0 = calculate_population_variance(
        discrete_values,
        discrete_freqs,
        mean_gen,
    )

    if not np.isfinite(sigma2_0) or sigma2_0 <= 0:
        raise ValueError(
            "Дисперсия исходных данных должна быть положительной."
        )

    print("=" * 70)
    print("ИСХОДНЫЕ ДАННЫЕ ИЗ ЛР 1")
    print("=" * 70)
    print(f"Объём генеральной совокупности N = {len(data)}")
    print(f"Средний возраст = {mean_gen:.6f}")
    print(
        f"Дисперсия генеральной совокупности sigma0^2 "
        f"= {sigma2_0:.6f}"
    )
    print("Делитель при расчёте sigma0^2: N.")

    # 2. Формирование выборок по алгоритму ЛР 2
    n = calculate_sample_size(
        sigma2_0,
        GAMMA,
        DELTA,
    )

    samples = generate_samples(
        data=data,
        n=n,
        num_samples=NUM_SAMPLES,
        seed=RANDOM_SEED,
    )

    if not 0 <= SAMPLE_INDEX < len(samples):
        raise ValueError(
            f"SAMPLE_INDEX должен быть от 0 до {len(samples) - 1}."
        )

    sample = samples[SAMPLE_INDEX]

    print("\n" + "=" * 70)
    print("ВЫБОРКА ПО АЛГОРИТМУ ЛР 2")
    print("=" * 70)
    print(f"Доверительная вероятность gamma = {GAMMA}")
    print(f"Точность delta = {DELTA}")
    print(f"Количество сформированных выборок = {NUM_SAMPLES}")
    print(f"Объём каждой выборки n = {n}")
    print(f"Выбрана выборка № {SAMPLE_INDEX + 1}")
    print("Значения возраста:")
    print(sample)

    # 3. Исправленная дисперсия выбранной выборки
    n_sample, mean_sample, s2 = corrected_variance(sample)

    print(f"\nВыборочное среднее = {mean_sample:.6f}")
    print(f"Исправленная выборочная дисперсия s^2 = {s2:.6f}")
    print(
        f"Делитель при расчёте s^2: n - 1 = {n_sample - 1} "
        "(используется ddof=1)."
    )

    # 4. Проверка трёх альтернатив и общий вывод
    test_variance(
        n=n_sample,
        s2=s2,
        sigma2_0=sigma2_0,
        alpha=ALPHA,
    )


if __name__ == "__main__":
    main()