import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
from collections import Counter

# 1. Загрузка данных
with open('data.txt', 'r') as f:
    data = [int(line.strip()) for line in f if line.strip()]
data = np.array(data)
N = len(data)
print(f"Объём генеральной совокупности: {N}")

# 2. Основные статистики генеральной совокупности
mean_gen = np.mean(data)
std_gen = np.std(data, ddof=1)  # несмещённое СКО
print(f"Средний возраст (генеральная): {mean_gen:.3f}")
print(f"СКО (генеральная): {std_gen:.3f}")
print(f"Минимум: {data.min()}, Максимум: {data.max()}")

# 3. Определение необходимого объёма выборки для ЛР 2.1
gamma = 0.95
delta = 3.0
t = stats.norm.ppf(1 - (1 - gamma) / 2)  # квантиль нормального распределения
n = int(np.ceil((t**2 * std_gen**2) / delta**2))
print(f"Необходимый объём выборки n = {n}")

# 4. Генерация 36 выборок объёма n (повторная выборка)
np.random.seed(42)  # для воспроизводимости
num_samples = 36
sample_means = []
samples = []
for _ in range(num_samples):
    sample = np.random.choice(data, size=n, replace=True)
    samples.append(sample)
    sample_means.append(np.mean(sample))

sample_means = np.array(sample_means)
print(f"Выборочные средние (36 значений):\n{sample_means}")

# 5. Интервальный ряд для выборочных средних (ЛР 2.1, п.2)
min_mean = np.floor(sample_means.min())
max_mean = np.ceil(sample_means.max())
bins = np.arange(min_mean, max_mean + 1, 1)  # шаг 1 год
hist, bin_edges = np.histogram(sample_means, bins=bins)
frequencies = hist / num_samples  # относительные частоты

print("\nИнтервальный ряд выборочных средних:")
for i in range(len(hist)):
    print(f"[{bin_edges[i]:.0f}, {bin_edges[i+1]:.0f}): частота = {hist[i]}, относительная = {frequencies[i]:.3f}")

# Гистограмма
plt.figure(figsize=(10, 5))
plt.bar(bin_edges[:-1], frequencies, width=1, align='edge', edgecolor='black', alpha=0.7)
plt.xlabel('Выборочная средняя (годы)')
plt.ylabel('Относительная частота')
plt.title('Гистограмма распределения выборочных средних')
plt.grid(axis='y', alpha=0.3)

plt.savefig('graphics1.png', dpi=300, bbox_inches='tight')

# 6. ЛР 2.2: Выравнивание нормальным законом для выборочных средних
# Оценки параметров методом моментов
mean_means = np.mean(sample_means)
std_means = np.std(sample_means, ddof=1)
print(f"\nСреднее выборочных средних: {mean_means:.3f}")
print(f"СКО выборочных средних: {std_means:.3f}")

# Построение кривой Гаусса
x = np.linspace(min_mean, max_mean, 100)
pdf = stats.norm.pdf(x, mean_means, std_means)
plt.figure(figsize=(10, 5))
plt.bar(bin_edges[:-1], frequencies, width=1, align='edge', edgecolor='black', alpha=0.5, label='Гистограмма')
plt.plot(x, pdf, 'r-', linewidth=2, label='Нормальная кривая')
plt.xlabel('Выборочная средняя (годы)')
plt.ylabel('Плотность вероятности')
plt.title('Выравнивание распределения выборочных средних нормальным законом')
plt.legend()
plt.grid(alpha=0.3)

plt.savefig('graphics2.png', dpi=300, bbox_inches='tight')

# 7. Доверительный интервал для одной из выборок (ЛР 2.2, п.2)
# Возьмём первую выборку
sample = samples[0]
n_sample = len(sample)
mean_sample = np.mean(sample)
std_sample = np.std(sample, ddof=1)  # несмещённое СКО
alpha = 1 - 0.95
t_student = stats.t.ppf(1 - alpha/2, df=n_sample-1)
margin = t_student * std_sample / np.sqrt(n_sample)
ci_low = mean_sample - margin
ci_high = mean_sample + margin

print("\nДоверительный интервал для первой выборки:")
print(f"Объём выборки: {n_sample}")
print(f"Точечная оценка среднего: {mean_sample:.3f}")
print(f"Выборочное СКО: {std_sample:.3f}")
print(f"Квантиль Стьюдента t(0.025, {n_sample-1}): {t_student:.3f}")
print(f"Точность (полуширина): {margin:.3f}")
print(f"Доверительный интервал: ({ci_low:.3f}; {ci_high:.3f})")
