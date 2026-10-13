import math
import numpy as np
import pandas as pd
from scipy import stats


# ======================================================================
# чтение данных и интервальный ряд возраста
# ======================================================================
def read_data(filename: str) -> list[int]:
    with open(filename, "r", encoding="utf-8") as f:
        return [int(x.strip()) for x in f.readlines() if x.strip()]


def get_intervals_and_frequencies(data: list[int], num_groups: int):
    x_min = min(data)
    x_max = max(data)
    h = math.ceil((x_max - x_min) / num_groups)

    intervals, frequencies, midpoints = [], [], []
    current_min = x_min
    for _ in range(num_groups):
        current_max = current_min + h - 1
        count = sum(1 for x in data if current_min <= x <= current_max)
        intervals.append((current_min, current_max + 1))
        frequencies.append(count)
        midpoints.append((current_min + current_max) / 2)
        current_min = current_max + 1
    return intervals, frequencies, midpoints, h


# ======================================================================
# случайные выборки и интервальный ряд выборочных средних
# ======================================================================
def generate_samples(data, gamma=0.95, delta=3.0, num_samples=36, seed=None):
    data = np.asarray(data)
    std_gen = np.std(data)                       # смещённое СКО
    t = stats.norm.ppf(1 - (1 - gamma) / 2)
    n = int(np.ceil((t ** 2 * std_gen ** 2) / delta ** 2))
    rng = np.random.default_rng(seed)
    samples = [rng.choice(data, size=n, replace=True) for _ in range(num_samples)]
    return samples, n


def means_interval_series(samples):
    sample_means = np.array([np.mean(s) for s in samples])
    bins = np.arange(np.floor(sample_means.min()), np.ceil(sample_means.max()) + 1, 1)
    hist, edges = np.histogram(sample_means, bins=bins)
    return edges[:-1], edges[1:], hist, sample_means


# ======================================================================
# Критерий Пирсона
# ======================================================================
def laplace(z):
    return stats.norm.cdf(z) - 0.5


def pearson_normality_test(lower, upper, freq, alpha=0.05, verbose=True, title=""):
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    n_i = np.asarray(freq, float)
    n = n_i.sum()

    # середины интервалов
    x_mid = (lower + upper) / 2

    # выборочная средняя и СКО 
    mean = np.sum(x_mid * n_i) / n
    sigma = np.sqrt(np.sum(n_i * (x_mid - mean) ** 2) / n)

    # нормированные границы
    z_lo = (lower - mean) / sigma
    z_hi = (upper - mean) / sigma
    z_lo[0] = -np.inf
    z_hi[-1] = np.inf

    # вероятности и теоретические частоты
    phi_lo = laplace(z_lo)
    phi_hi = laplace(z_hi)
    p_i = phi_hi - phi_lo
    n_theor = n * p_i

    table = pd.DataFrame({
        "x_i": lower, "x_i+1": upper,
        "z_i": z_lo, "z_i+1": z_hi,
        "Ф(z_i)": phi_lo, "Ф(z_i+1)": phi_hi,
        "p_i": p_i,
        "n_i (эмпир.)": n_i,
        "n_i' (теор.)": n_theor,
    })
    table.index = np.arange(1, len(table) + 1)
    table.index.name = "i"

    # малочисленные группы НЕ объединяем: используем все интервалы как есть
    emp = n_i
    th = n_theor

    # критерий Пирсона
    s = len(emp)
    r = 2                                  
    k = s - 1 - r

    if verbose:
        print("=" * 100)
        print(f"Критерий Пирсона. {title}")
        print("=" * 100)
        print(f"n = {n:.0f};  x̄* = {mean:.4f};  σ* = {sigma:.4f}")
        print(table.round(4).to_string())
        print(f"Σ p_i = {p_i.sum():.4f};  Σ n_i' = {n_theor.sum():.2f}")

    if k < 1:
        msg = (f"После объединения групп осталось s = {s}, k = s - 1 - r = {k} < 1: "
               "критерий Пирсона применить нельзя (слишком мало интервалов).")
        if verbose:
            print("\n" + msg)
        return {"table": table, "mean": mean, "sigma": sigma, "n": n, "k": k,
                "chi2_obs": None, "chi2_crit": None, "p_value": None,
                "reject": None}

    chi2_terms = (emp - th) ** 2 / th
    chi2_obs = chi2_terms.sum()
    chi2_check = (emp ** 2 / th).sum() - n    # контроль 
    chi2_crit = stats.chi2.ppf(1 - alpha, k)  # правосторонняя область
    p_value = stats.chi2.sf(chi2_obs, k)
    reject = chi2_obs > chi2_crit

    if verbose:
        print(pd.DataFrame({"n_i": emp, "n_i'": th.round(3),
                            "(n_i-n_i')²/n_i'": chi2_terms.round(4)},
                           index=np.arange(1, s + 1)).to_string())
        print(f"\nЧисло групп s = {s}, число параметров r = {r}, "
              f"число степеней свободы k = s - 1 - r = {k}")
        print(f"χ²_набл = {chi2_obs:.4f}   (контроль Σn_i²/n_i' − n = {chi2_check:.4f})")
        print(f"χ²_кр(α={alpha}; k={k}) = {chi2_crit:.4f};   p-value = {p_value:.4f}")
        if reject:
            print("Вывод: χ²_набл > χ²_кр → H0 отвергается: распределение "
                  "НЕ является нормальным (на уровне значимости %s)." % alpha)
        else:
            print("Вывод: χ²_набл < χ²_кр → нет оснований отвергнуть H0: данные "
                  "согласуются с нормальным распределением.")

    return {"table": table, "mean": mean, "sigma": sigma, "n": n, "k": k,
            "chi2_obs": chi2_obs, "chi2_crit": chi2_crit, "p_value": p_value,
            "reject": reject}

# ======================================================================
# F-критерий
# ======================================================================
def f_test_variances(x, y, alpha=0.05, verbose=True):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return f_test_from_stats(x.var(ddof=1), len(x), y.var(ddof=1), len(y),
                             alpha, verbose)


def f_test_from_stats(s1_sq, n1, s2_sq, n2, alpha=0.05, verbose=True):
    # определяем большую и меньшую дисперсии
    if s1_sq >= s2_sq:
        big, small = 1, 2
        s_big, n_big, s_small, n_small = s1_sq, n1, s2_sq, n2
    else:
        big, small = 2, 1
        s_big, n_big, s_small, n_small = s2_sq, n2, s1_sq, n1

    k1, k2 = n_big - 1, n_small - 1
    F_obs = s_big / s_small                      # всегда >= 1

    # а) H1: D1 > D2
    Fcr_a = stats.f.ppf(1 - alpha, k1, k2)
    p_a = stats.f.sf(F_obs, k1, k2)
    # б) H1: D1 != D2
    Fcr_b = stats.f.ppf(1 - alpha / 2, k1, k2)
    p_b = min(1.0, 2 * p_a)

    out = {
        "big": big, "small": small,
        "a": dict(F_obs=F_obs, F_crit=Fcr_a, k1=k1, k2=k2, p_value=p_a,
                  reject=F_obs > Fcr_a),
        "b": dict(F_obs=F_obs, F_crit=Fcr_b, k1=k1, k2=k2, p_value=p_b,
                  reject=F_obs > Fcr_b),
    }

    if verbose:
        print("=" * 100)
        print("F-критерий: проверка равенства дисперсий")
        print("=" * 100)
        print(f"Выборка 1: n1 = {n1}, s1² = {s1_sq:.4f}")
        print(f"Выборка 2: n2 = {n2}, s2² = {s2_sq:.4f}")
        print(f"Большая дисперсия у выборки {big} (в числитель), "
              f"меньшая у выборки {small} (в знаменатель).")
        print(f"F_набл = s{big}² / s{small}² = {s_big:.4f} / {s_small:.4f} = {F_obs:.4f}")
        print(f"k1 = n{big} - 1 = {k1},  k2 = n{small} - 1 = {k2}")
        if big == 2:
            print("Замечание: s1² < s2², оценки не подтверждают D1 > D2; "
                  "проверяется значимость превышения дисперсии выборки 2.")

        for key, label, alpha_used in (("a", "а) H1: D1 > D2", alpha),
                                       ("b", "б) H1: D1 ≠ D2", alpha / 2)):
            r = out[key]
            print(f"\n{label}")
            print(f"  F_набл = {r['F_obs']:.4f};  "
                  f"F_кр({alpha_used:g}; {r['k1']}; {r['k2']}) = {r['F_crit']:.4f};  "
                  f"p-value = {r['p_value']:.4f}")
            if r["reject"]:
                print(f"  Вывод: F_набл > F_кр → H0 отвергается "
                      f"(различие дисперсий значимо: {r['F_obs']:.4f} > {r['F_crit']:.4f}, "
                      f"p = {r['p_value']:.4f} < α = {alpha:g}).")
            else:
                print(f"  Вывод: F_набл < F_кр → нет оснований отвергнуть H0 "
                      f"(различие дисперсий незначимо: {r['F_obs']:.4f} < {r['F_crit']:.4f}, "
                      f"p = {r['p_value']:.4f} > α = {alpha:g}).")
    return out


# ======================================================================
# Запуск
# ======================================================================
if __name__ == "__main__":
    ALPHA = 0.05
    NUM_GROUPS = 7
    SEED = None


    data = read_data("Lab3/data.txt")

    #  интервальный ряд ВОЗРАСТА 
    intervals, frequencies, _, _ = get_intervals_and_frequencies(data, NUM_GROUPS)
    age_lower = [iv[0] for iv in intervals]
    age_upper = [iv[1] for iv in intervals]
    age_freq = frequencies
    if sum(age_freq) != len(data):
        print(f"В интервальный ряд попало {sum(age_freq)} из {len(data)} "
              "значений (при h = ceil((max-min)/k) последний интервал может не "
              "доставать до максимума).")

    samples, n_sample = generate_samples(data, gamma=0.95, delta=3.0,
                                         num_samples=36, seed=SEED)
    mean_lower, mean_upper, mean_freq, sample_means = means_interval_series(samples)

    # две случайные выборки возраста 
    sample1, sample2 = samples[0], samples[1]

    # ------------------------------------------------------------------
    # Критерий Пирсона
    # ------------------------------------------------------------------
    res1 = pearson_normality_test(age_lower, age_upper, age_freq, ALPHA,
                                  title="1) Возраст")

    res2 = pearson_normality_test(mean_lower, mean_upper, mean_freq, ALPHA,
                                  title="2) Средний возраст (36 выборок по %d)" % n_sample)

    # ------------------------------------------------------------------
    # F-критерий
    # ------------------------------------------------------------------
    f_test_variances(sample1, sample2, ALPHA)