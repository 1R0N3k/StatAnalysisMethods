"""
ЛР 3. Проверка статистических гипотез (МСАД)
  3.1  Критерий согласия Пирсона: гипотеза о нормальном распределении
  3.2  F-критерий: гипотеза о равенстве дисперсий двух нормальных совокупностей

Формулы и обозначения — по лекциям Л.5 и Л.6.
Зависимости: numpy, scipy, pandas (matplotlib — по желанию, для графика).
"""
import numpy as np
import pandas as pd
from scipy import stats

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


# ======================================================================
# ЛР 3.1. Критерий Пирсона
# ======================================================================
def laplace(z):
    """Функция Лапласа Ф(z) = (1/sqrt(2pi)) * int_0^z exp(-t^2/2) dt  (Ф(∞)=0,5)."""
    return stats.norm.cdf(z) - 0.5


def pearson_normality_test(lower, upper, freq, alpha=0.05, min_expected=5.0,
                           verbose=True, title=""):
    """
    Проверка H0: «генеральная совокупность распределена нормально».

    lower, upper : левые и правые границы интервалов (равной длины)
    freq         : эмпирические частоты n_i
    alpha        : уровень значимости
    min_expected : группы с теоретической частотой меньше этого порога
                   объединяются с соседними (в лекции рекомендуется 5-8)

    Возвращает словарь с таблицей и результатами критерия.
    """
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    n_i = np.asarray(freq, float)
    n = n_i.sum()

    # 1. середины интервалов
    x_mid = (lower + upper) / 2

    # 2. выборочная средняя и СКО (σ* — смещённое, как в лекции)
    mean = np.sum(x_mid * n_i) / n
    sigma = np.sqrt(np.sum(n_i * (x_mid - mean) ** 2) / n)

    # 3. нормированные границы; первая = -∞, последняя = +∞
    z_lo = (lower - mean) / sigma
    z_hi = (upper - mean) / sigma
    z_lo[0] = -np.inf
    z_hi[-1] = np.inf

    # 4. вероятности и теоретические частоты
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

    # --- объединение малочисленных групп (замечание 1 лекции) ---
    emp = list(n_i)
    th = list(n_theor)
    groups = [[i + 1] for i in range(len(emp))]   # номера исходных интервалов
    changed = True
    while changed and len(emp) > 1:
        changed = False
        for j, t in enumerate(th):
            if t < min_expected:
                k = j + 1 if j + 1 < len(th) else j - 1   # сосед
                a, b = sorted((j, k))
                emp[a] += emp[b]
                th[a] += th[b]
                groups[a] += groups[b]
                del emp[b], th[b], groups[b]
                changed = True
                break
    emp = np.array(emp)
    th = np.array(th)
    merged = len(emp) != len(n_i)

    # 5. критерий Пирсона
    s = len(emp)
    r = 2                                  # параметры нормального закона: a и σ
    k = s - 1 - r
    if k < 1:
        raise ValueError("Слишком мало групп после объединения: k = %d" % k)

    chi2_terms = (emp - th) ** 2 / th
    chi2_obs = chi2_terms.sum()
    chi2_check = (emp ** 2 / th).sum() - n    # контроль (замечание 3 лекции)
    chi2_crit = stats.chi2.ppf(1 - alpha, k)  # правосторонняя область
    p_value = stats.chi2.sf(chi2_obs, k)
    reject = chi2_obs > chi2_crit

    if verbose:
        print("=" * 100)
        print(f"Критерий Пирсона. {title}")
        print("=" * 100)
        print(f"n = {n:.0f};  x̄* = {mean:.4f};  σ* = {sigma:.4f}")
        print(table.round(4).to_string())
        print(f"Σ p_i = {p_i.sum():.4f};  Σ n_i' = {n_theor.sum():.2f}")
        if merged:
            print(f"\nОбъединены малочисленные группы (n_i' < {min_expected}). "
                  f"Группы (по номерам исходных интервалов): {groups}")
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
            "reject": reject, "merged": merged}


def plot_fit(res, lower, upper, freq, path, title=""):
    """Гистограмма эмпирических частот + теоретическая нормальная кривая."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    h = upper[0] - lower[0]
    mid = (lower + upper) / 2
    xs = np.linspace(lower[0], upper[-1], 300)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(mid, freq, width=h, edgecolor="k", alpha=0.6, label="эмпирические частоты")
    ax.plot(xs, res["n"] * h * stats.norm.pdf(xs, res["mean"], res["sigma"]),
            "r-", lw=2, label="нормальная кривая")
    ax.plot(mid, res["table"]["n_i' (теор.)"], "ko", label="теоретические частоты")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ======================================================================
# ЛР 3.2. F-критерий
# ======================================================================
def f_test_variances(x, y, alpha=0.05, verbose=True):
    """
    Проверка H0: D(X) = D(Y) (нормальные совокупности, независимые выборки).
    Вариант а) H1: D1 > D2   — правосторонняя область, F = s1²/s2²
    Вариант б) H1: D1 != D2  — двусторонняя область; в числителе большая
                               дисперсия, критическая точка F_кр(α/2; k1; k2)
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return f_test_from_stats(x.var(ddof=1), len(x), y.var(ddof=1), len(y),
                             alpha, verbose)


def f_test_from_stats(s1_sq, n1, s2_sq, n2, alpha=0.05, verbose=True):
    out = {}

    # --- а) H1: D1 > D2 ---
    k1, k2 = n1 - 1, n2 - 1
    F_a = s1_sq / s2_sq
    Fcr_a = stats.f.ppf(1 - alpha, k1, k2)
    out["a"] = dict(F_obs=F_a, F_crit=Fcr_a, k1=k1, k2=k2,
                    p_value=stats.f.sf(F_a, k1, k2), reject=F_a > Fcr_a)

    # --- б) H1: D1 != D2 ---
    if s1_sq >= s2_sq:
        s_big, n_big, s_small, n_small = s1_sq, n1, s2_sq, n2
    else:
        s_big, n_big, s_small, n_small = s2_sq, n2, s1_sq, n1
    kb1, kb2 = n_big - 1, n_small - 1
    F_b = s_big / s_small
    Fcr_b = stats.f.ppf(1 - alpha / 2, kb1, kb2)
    out["b"] = dict(F_obs=F_b, F_crit=Fcr_b, k1=kb1, k2=kb2,
                    p_value=min(1.0, 2 * stats.f.sf(F_b, kb1, kb2)),
                    reject=F_b > Fcr_b)

    if verbose:
        print("=" * 100)
        print("F-критерий: проверка равенства дисперсий")
        print("=" * 100)
        print(f"Выборка 1: n1 = {n1}, s1² = {s1_sq:.4f}")
        print(f"Выборка 2: n2 = {n2}, s2² = {s2_sq:.4f}")
        for key, label, alpha_used in (("a", "а) H1: D1 > D2", alpha),
                                       ("b", "б) H1: D1 ≠ D2", alpha / 2)):
            r = out[key]
            print(f"\n{label}")
            print(f"  степени свободы: k1 = {r['k1']}, k2 = {r['k2']}")
            print(f"  F_набл = {r['F_obs']:.4f};  "
                  f"F_кр({alpha_used:g}; {r['k1']}; {r['k2']}) = {r['F_crit']:.4f};  "
                  f"p-value = {r['p_value']:.4f}")
            if r["reject"]:
                print("  Вывод: F_набл > F_кр → H0 отвергается, дисперсии различаются значимо.")
            else:
                print("  Вывод: F_набл < F_кр → нет оснований отвергнуть H0 "
                      "(различие дисперсий незначимо).")
    return out


# ======================================================================
# Запуск
# ======================================================================
if __name__ == "__main__":
    # ------------------------------------------------------------------
    # КОНТРОЛЬНЫЕ ПРИМЕРЫ ИЗ ЛЕКЦИЙ (проверка правильности функций)
    # ------------------------------------------------------------------
    # Пример 4.1 (Л.5): n = 200, ожидаем x̄* = 12,63; σ* = 4,695; χ²_набл ≈ 13,07; χ²_кр = 12,59
    lo = np.arange(4, 22, 2)
    hi = lo + 2
    fr = [15, 26, 25, 30, 26, 21, 24, 20, 13]
    pearson_normality_test(lo, hi, fr, 0.05, title="Контрольный пример 4.1 из лекции Л.5")

    # Пример 5.1 (Л.6): n1=12, n2=15, s1²=11,41, s2²=6,52 → F_набл=1,75; F_кр = 2,565 и 3,095
    f_test_from_stats(11.41, 12, 6.52, 15, 0.05)

    # ------------------------------------------------------------------
    # ВАШИ ДАННЫЕ — ЗАМЕНИТЕ БЛОК ЗАГЛУШЕК НА РЕЗУЛЬТАТЫ ЛР №1 и ЛР №2
    # ------------------------------------------------------------------
    ALPHA = 0.05

    # ЛР 3.1.1: интервальный ряд ВОЗРАСТА (ЛР №1): границы интервалов и частоты
    age_lower = ...   # например: [14, 20, 26, ...]
    age_upper = ...
    age_freq = ...

    # ЛР 3.1.2: интервальный ряд СРЕДНЕГО ВОЗРАСТА (ЛР №2)
    mean_lower = ...
    mean_upper = ...
    mean_freq = ...

    # ЛР 3.2: две выборки возраста (из ЛР №2)
    sample1 = ...     # напр. np.loadtxt("sample1.txt")  или  df["age"].sample(n, random_state=1)
    sample2 = ...

    if age_lower is not ...:
        res1 = pearson_normality_test(age_lower, age_upper, age_freq, ALPHA,
                                      title="1) Возраст")
        plot_fit(res1, age_lower, age_upper, age_freq, "fit_age.png", "Возраст")
    if mean_lower is not ...:
        res2 = pearson_normality_test(mean_lower, mean_upper, mean_freq, ALPHA,
                                      title="2) Средний возраст")
        plot_fit(res2, mean_lower, mean_upper, mean_freq, "fit_mean_age.png", "Средний возраст")
    if sample1 is not ... and sample2 is not ...:
        f_test_variances(sample1, sample2, ALPHA)