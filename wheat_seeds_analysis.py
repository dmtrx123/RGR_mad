"""Расчёты и графики для РГР по кластеризации Wheat Seeds.

Команды для Python 3.12 из папки репозитория

    python -m pip install -r requirements.txt
    python wheat_seeds_analysis.py

По умолчанию скрипт загружает Wheat Seeds с Kaggle. Для работы с локальной
копией файла используйте `--input seeds_dataset.txt`. В папке `results/`
появятся `results.json` с метриками, `cluster_assignments.csv` с номерами
кластеров и восемь графиков PNG. Папку можно задать через `--output-dir`.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_samples,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


KAGGLE_DATASET = 'https://www.kaggle.com/datasets/dilijorwen/wheat-seeds'
KAGGLE_DOWNLOAD = (
    'https://www.kaggle.com/api/v1/datasets/download/'
    'dilijorwen/wheat-seeds?datasetVersionNumber=1'
)
DATASET_FILE = 'seeds_dataset.txt'
DATASET_SHA256 = 'aaef0c431a20decaa16e8d1cd2ffa3586e13be2e1ad8f39cfe7e9352fe080d1e'
# Поиск в VS Code: @K: — k-средних, @W: — Вард, @KW: — общие настройки.
CLUSTER_COUNT = 3  # @KW: Число кластеров в основном сравнении.
# @KW: Список и порядок признаков для отбора.
FEATURES = ['A', 'P', 'C', 'L', 'B', 'As', 'G']
NAMES = {
    'A': 'Площадь', 'P': 'Периметр', 'C': 'Компактность',
    'L': 'Длина зерна', 'B': 'Ширина зерна', 'As': 'Асимметрия',
    'G': 'Длина бороздки',
}
CLASSES = ['Kama', 'Rosa', 'Canadian']
PALETTE = ['#00766e', '#ae501f', '#385a98']
MARKERS = ['o', '^', 's']
INK, MUTED, GRID = '#17262e', '#46555c', '#e0e6e7'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': '#92a0a4',
    'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.axisbelow': True,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'legend.frameon': False, 'axes.unicode_minus': True,
})


def comma(value, places=2):
    return f'{value:.{places}f}'.replace('.', ',').replace('-', '−')


def axes_ticks(axis, xplaces=1, yplaces=1, nbins=5):
    axis.xaxis.set_major_locator(MaxNLocator(nbins=nbins, integer=xplaces == 0, steps=[1, 2, 4, 5, 10]))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=nbins, integer=yplaces == 0, steps=[1, 2, 4, 5, 10]))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: comma(x, xplaces)))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda y, _: comma(y, yplaces)))
    axis.grid(color=GRID, linewidth=0.55)
    axis.tick_params(length=2.5, labelsize=8)


def places(feature):
    return {'A': 0, 'C': 2}.get(feature, 1)


def save(fig, output_dir, name, tight=True):
    if tight:
        fig.tight_layout(pad=0.30)
    fig.savefig(output_dir / f'{name}.png', dpi=290, facecolor='white')
    plt.close(fig)


def load_data(input_path):
    if input_path is None:
        with urlopen(KAGGLE_DOWNLOAD, timeout=30) as response:
            archive_bytes = response.read()
        with ZipFile(BytesIO(archive_bytes)) as archive:
            content = archive.read(DATASET_FILE)
        if sha256(content).hexdigest() != DATASET_SHA256:
            raise ValueError('Контрольная сумма файла Kaggle отличается от версии 1.')
    else:
        content = input_path.read_bytes()

    data = pd.read_csv(BytesIO(content), sep=r'\s+', header=None)
    if data.shape != (210, 8):
        raise ValueError('Ожидается 210 строк и 8 столбцов без заголовка.')
    data.columns = FEATURES + ['Type']
    data = data.apply(pd.to_numeric)
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError('В файле есть пропуски или бесконечные значения.')
    if data.duplicated(FEATURES).any():
        raise ValueError('В файле есть повторяющиеся строки измерений.')
    if data['Type'].value_counts().to_dict() != {1: 70, 2: 70, 3: 70}:
        raise ValueError('Для каждого кода сорта 1, 2 и 3 требуется по 70 наблюдений.')
    if data[FEATURES].nunique().le(1).any():
        raise ValueError('Каждый признак должен изменяться хотя бы в двух наблюдениях.')
    return data


def describe_features(x):
    """Описательные статистики, правило Тьюки и поправка Холма."""
    summary = x.describe().T
    q1, q3 = x.quantile(.25), x.quantile(.75)
    iqr = q3 - q1
    extremes = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
    summary['outside'] = extremes.sum(axis=0)

    tests = [stats.shapiro(x[feature]) for feature in FEATURES]
    p_values = np.array([test.pvalue for test in tests])
    order = np.argsort(p_values)
    scaled_p = p_values[order] * np.arange(len(p_values), 0, -1)
    holm = np.empty_like(p_values)
    holm[order] = np.minimum(1., np.maximum.accumulate(scaled_p))
    normality = {
        feature: {'w': test.statistic, 'p': test.pvalue, 'holm': adjusted}
        for feature, test, adjusted in zip(FEATURES, tests, holm)
    }
    outlier_rows = (np.flatnonzero(extremes.any(axis=1)) + 1).tolist()
    return summary.to_dict(orient='index'), normality, outlier_rows


# @K: n_init — число инициализаций, seed — начальное состояние генератора.
def fit_kmeans(z, k, n_init=50, seed=42):
    return KMeans(n_clusters=k, init='k-means++', n_init=n_init,  # @K: Способ и число инициализаций.
                  algorithm='lloyd', random_state=seed,  # @K: Реализация и seed.
                  max_iter=300, tol=1e-4).fit(z)  # @K: Лимит итераций и допуск.


def label_by_area(labels, z):
    tags = sorted(np.unique(labels), key=lambda tag: z[labels == tag, 0].mean())
    by_area = {tag: j for j, tag in enumerate(tags)}
    return np.array([by_area[tag] for tag in labels])


def assessment(z, labels, original, ref):
    silhouettes = silhouette_samples(z, labels)
    centers, profiles, sizes = [], [], []
    for tag in range(len(np.unique(labels))):
        mask = labels == tag
        part = z[mask]
        center = part.mean(axis=0)
        n = len(part)
        squares = np.sum((part - center) ** 2, axis=1)
        pair_distances = pdist(part)
        centers.append(center)
        sizes.append(n)
        profiles.append({
            'n': n, 'centroid': original[mask].mean(axis=0).tolist(),
            'centroid_z': center.tolist(), 'rms': np.sqrt(squares.mean()),
            'within': pair_distances.mean() if pair_distances.size else None,
            'sse': squares.sum(),
            'silhouette': silhouettes[mask].mean(),
            'negative': int(np.count_nonzero(silhouettes[mask] < 0)),
        })
    return {
        'silhouette': silhouettes.mean(), 'negative': int(np.count_nonzero(silhouettes < 0)),
        'sse': sum(item['sse'] for item in profiles),
        'ch': calinski_harabasz_score(z, labels), 'db': davies_bouldin_score(z, labels),
        'ari': adjusted_rand_score(ref, labels), 'nmi': normalized_mutual_info_score(ref, labels),
        'clusters': profiles, 'distances': pdist(np.array(centers)).tolist(),
        'contingency': pd.crosstab(ref, labels).to_numpy().tolist(),
        'eta2': (np.array(sizes) @ (np.array(centers) - z.mean(axis=0)) ** 2
                 / ((z - z.mean(axis=0)) ** 2).sum(axis=0)).tolist(),
    }


def draw_qq(x, output_dir):
    fig, panels = plt.subplots(1, 2, figsize=(6.45, 2.38))
    for axis, name in zip(panels, ['A', 'As']):
        (theoretical, observed), (slope, intercept, _) = stats.probplot(x[name])
        axis.plot(theoretical, intercept + slope * theoretical, '--', color='#aa512c', lw=1.05)
        axis.scatter(theoretical, observed, s=11, color=PALETTE[2], alpha=0.77, linewidths=0)
        axes_ticks(axis, 0, places(name))
        axis.set_xlabel('Теоретические квантили N(0, 1)')
        axis.set_ylabel(NAMES[name])
    save(fig, output_dir, 'fig_qq')


def draw_correlation(corr, output_dir):
    fig, axis = plt.subplots(figsize=(5.20, 3.18))
    cmap = colors.LinearSegmentedColormap.from_list('corr', ['#936030', '#f5f6f4', '#126b68'])
    heat = axis.imshow(corr, vmin=-1, vmax=1, cmap=cmap, aspect='auto')
    n = len(corr)
    axis.set_xticks(range(n), FEATURES)
    axis.set_yticks(range(n), FEATURES)
    axis.set_xticks(np.arange(-.5, n, 1), minor=True)
    axis.set_yticks(np.arange(-.5, n, 1), minor=True)
    axis.grid(which='minor', color='white', linewidth=0.8)
    axis.tick_params(which='both', length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for i in range(n):
        for j in range(n):
            value = corr.iloc[i, j]
            axis.text(j, i, comma(value), ha='center', va='center',
                      color='white' if abs(value) > .67 else INK, fontsize=9)
    colorbar = fig.colorbar(heat, ax=axis, fraction=.04, pad=.035, ticks=[-1, -.5, 0, .5, 1])
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: comma(x, 1)))
    colorbar.outline.set_visible(False)
    save(fig, output_dir, 'fig_correlation')


def draw_scatter(x, ref, output_dir):
    fig, panels = plt.subplots(2, 3, figsize=(6.57, 3.74))
    pairs = [('A', 'G'), ('A', 'C'), ('A', 'As'), ('G', 'C'), ('G', 'As'), ('C', 'As')]
    for axis, (u, v) in zip(panels.flat, pairs):
        axis.scatter(x[u], x[v], color='#3b626e', s=12, alpha=.57, linewidths=0)
        axes_ticks(axis, places(u), places(v), nbins=4)
        axis.set_xlabel(NAMES[u], fontsize=8.5)
        axis.set_ylabel(NAMES[v], fontsize=8.5)
    save(fig, output_dir, 'fig_scatter')

    fig, panels = plt.subplots(1, 2, figsize=(6.55, 2.35))
    for axis, (u, v) in zip(panels, [('A', 'G'), ('C', 'As')]):
        for j, name in enumerate(CLASSES):
            mask = ref == j + 1
            axis.scatter(x.loc[mask, u], x.loc[mask, v], marker=MARKERS[j], s=15,
                         color=PALETTE[j], alpha=.79, linewidths=.0, label=f'{j+1} {name}')
        axes_ticks(axis, places(u), places(v), nbins=5)
        axis.set_xlabel(NAMES[u])
        axis.set_ylabel(NAMES[v])
    handles, names = panels[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=3, bbox_to_anchor=(.5, -.01))
    fig.tight_layout(rect=(0, .13, 1, 1), pad=.28, w_pad=1.25)
    save(fig, output_dir, 'fig_classes', tight=False)


def draw_tree(tree, output_dir):
    fig, axis = plt.subplots(figsize=(6.5, 2.60))
    # @W: Пунктир для трёх групп. При смене k используй tree[[-CLUSTER_COUNT, 1 - CLUSTER_COUNT], 2].
    threshold = float(np.mean(tree[-3:-1, 2]))
    dendrogram(tree, truncate_mode='lastp', p=16, show_leaf_counts=True,  # @W: Число ветвей на рисунке.
               leaf_rotation=0, leaf_font_size=8, color_threshold=threshold,
               above_threshold_color='#43515c', ax=axis,
               link_color_func=lambda _: '#385a6a')
    axis.axhline(threshold, color='#b5542a', linewidth=1.15, linestyle='--')
    axis.set_ylabel('Высота объединения')
    axis.set_xlabel('Конечные ветви (число зёрен в скобках)')
    axis.tick_params(axis='both', length=2.5, labelsize=8)
    axis.grid(axis='y', color=GRID, linewidth=.55)
    save(fig, output_dir, 'fig_ward')
    return threshold


def draw_silhouettes(z, partitions, output_dir):
    fig, panels = plt.subplots(1, 2, figsize=(6.54, 2.76), sharey=True)
    for axis, (title, prefix, groups) in zip(panels, partitions):
        scores = silhouette_samples(z, groups)
        axis.grid(axis='x', color=GRID, linewidth=.55)
        row = 0
        # @KW: Для другого k перебирай np.unique(groups) и выбирай цвет/маркер по модулю длины списка.
        for j, color in enumerate(PALETTE):
            values = np.sort(scores[groups == j])
            y = np.arange(row, row + len(values))
            axis.fill_betweenx(y, 0, values, color=color, alpha=.85)
            axis.text(-.36, row + (len(values) - 1) / 2, f'{prefix}{j+1}',
                      fontsize=8, ha='left', va='center')
            row += len(values) + 5
        axis.axvline(0, color='#73888c', linewidth=.75)
        axis.axvline(scores.mean(), color=INK, linewidth=1., linestyle='--')
        axis.set_title(title, fontsize=10)
        axis.set_yticks([])
        axis.set_xticks([-.4, -.2, 0, .2, .4, .6])
        axis.set_xlim(-.4, .69)
        axis.set_ylim(-2, row - 2)
        axis.set_xlabel('Индивидуальный силуэт')
        axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: comma(x, 1)))
        axis.tick_params(length=2.5, labelsize=8)
    save(fig, output_dir, 'fig_silhouette')


def draw_pca(z, partitions, output_dir):
    pca = PCA().fit(z)
    points = pca.transform(z)
    fig, panels = plt.subplots(1, 2, figsize=(6.56, 2.81), sharex=True, sharey=True)
    for axis, (title, prefix, groups) in zip(panels, partitions):
        # @KW: Для другого k перебирай np.unique(groups) и выбирай цвет/маркер по модулю длины списка.
        for j, color in enumerate(PALETTE):
            members = points[groups == j]
            axis.scatter(members[:, 0], members[:, 1], s=14, c=color, alpha=.75,
                         linewidths=0, marker=MARKERS[j], label=f'{prefix}{j+1}')
            center = members.mean(axis=0)
            axis.scatter(*center[:2], marker='X', s=72, color=color, edgecolors='white', linewidths=1)
        axes_ticks(axis, 0, 0, nbins=5)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel(f'ГК1 ({comma(100*pca.explained_variance_ratio_[0], 1)} %)')
        axis.legend(loc='upper center', bbox_to_anchor=(.5, -.19), ncol=3,
                    handletextpad=.28, columnspacing=1.1, fontsize=8)
    panels[0].set_ylabel(f'ГК2 ({comma(100*pca.explained_variance_ratio_[1], 1)} %)')
    save(fig, output_dir, 'fig_pca')
    return pca.explained_variance_ratio_.tolist()


def draw_k_grid(grid, output_dir):
    fig, panels = plt.subplots(1, 2, figsize=(6.45, 1.74))
    k = [row['k'] for row in grid]
    index = k.index(CLUSTER_COUNT)
    for axis, key, label in zip(panels, ['sse', 'silhouette'],
                                ['Сумма квадратов W', 'Средний силуэт']):
        values = [row['kmeans'][key] for row in grid]
        axis.plot(k, values, 'o-', color=PALETTE[2], markersize=4.0, linewidth=1.35)
        axis.scatter(CLUSTER_COUNT, values[index], s=47, facecolor='white', edgecolor=PALETTE[2],
                     linewidth=1.6, zorder=4)
        axis.axvline(CLUSTER_COUNT, linestyle='--', color='#97a5aa', linewidth=.8, zorder=0)
        axes_ticks(axis, 0, 0 if key == 'sse' else 2)
        axis.set_xticks(k)
        axis.set_xlabel('Число кластеров k')
        axis.set_ylabel(label)
    save(fig, output_dir, 'fig_k_grid')


def analyze(data, output_dir):
    # Метка сорта нужна только для внешней оценки кластеров.
    x, ref = data[FEATURES], data['Type']
    summary, normality, outlier_rows = describe_features(x)

    # Отбор по Пирсону и z-стандартизация по ddof=0.
    corr = x.corr()
    selected = []
    for feature in FEATURES:
        # @KW: Порог корреляции. Проверка ниже фиксирует набор признаков из отчёта.
        if all(abs(corr.loc[feature, existing]) < .90 for existing in selected):
            selected.append(feature)
    if selected != ['A', 'C', 'As', 'G']:
        raise ValueError('Набор признаков отличается от версии Wheat Seeds в отчёте.')
    original = x[selected].to_numpy()
    scaler = StandardScaler()  # @KW: Масштабирование для обоих методов.
    z = scaler.fit_transform(original)
    np.testing.assert_allclose(z.mean(axis=0), 0., atol=1e-12)
    np.testing.assert_allclose(z.std(axis=0, ddof=0), 1., atol=1e-12)

    # Одно и то же стандартизированное пространство для обоих методов.
    # @W: Правило объединения и метрика. Ward требует euclidean.
    tree = linkage(z, method='ward', metric='euclidean')
    grid = []
    labels_by_k = {}
    for k in range(2, 9):  # @KW: Диапазон k. Правая граница исключена.
        model = fit_kmeans(z, k)  # @K: k — число центров.
        means = label_by_area(model.labels_, z)
        ward = label_by_area(cut_tree(tree, n_clusters=k).ravel(), z)  # @W: k — число групп при срезе.
        labels_by_k[k] = (means, ward)
        grid.append({'k': k, 'kmeans': assessment(z, means, original, ref),
                     'ward': assessment(z, ward, original, ref)})
        np.testing.assert_allclose(grid[-1]['kmeans']['sse'], model.inertia_)
    k = CLUSTER_COUNT
    km, wd = labels_by_k[k]
    primary = next(row for row in grid if row['k'] == k)

    # Устойчивость кластеров при удалении каждого из отобранных признаков.
    stability = {}
    for j, feature in enumerate(selected):
        other = np.delete(z, j, axis=1)
        dropped_k = fit_kmeans(other, k).labels_
        # @W: При смене правила или метрики выше повтори настройки здесь.
        dropped_w = cut_tree(linkage(other, method='ward'), n_clusters=k).ravel()
        stability[feature] = {
            'ari_km': adjusted_rand_score(km, dropped_k),
            'ari_ward': adjusted_rand_score(wd, dropped_w),
            'sil_km_full': silhouette_samples(z, dropped_k).mean(),
            'sil_ward_full': silhouette_samples(z, dropped_w).mean(),
        }
    # Влияние количества инициализаций при фиксированном k=3.
    start_grid = []
    for n_init in [1, 5, 50]:  # @K: Сравниваемые числа инициализаций.
        fits = [fit_kmeans(z, k, n_init, seed) for seed in range(30)]  # @K: Число повторов и значения seed.
        inertias = np.array([fit.inertia_ for fit in fits])
        sils = np.array([silhouette_samples(z, fit.labels_).mean() for fit in fits])
        start_grid.append({
            'n_init': n_init, 'sse_min': inertias.min(), 'sse_max': inertias.max(),
            'sse_median': np.median(inertias), 'sil_min': sils.min(), 'sil_max': sils.max(),
            'best_count': int(np.isclose(inertias, primary['kmeans']['sse'], atol=1e-8, rtol=0.).sum()),
        })

    partitions = [('Метод k-средних', 'K', km), ('Метод Варда', 'W', wd)]
    draw_qq(x, output_dir)
    draw_correlation(corr, output_dir)
    draw_scatter(x, ref, output_dir)
    cut = draw_tree(tree, output_dir)
    draw_silhouettes(z, partitions, output_dir)
    pca = draw_pca(z, partitions, output_dir)
    draw_k_grid(grid, output_dir)

    assignments = data.assign(
        kmeans_cluster=[f'K{tag+1}' for tag in km],
        ward_cluster=[f'W{tag+1}' for tag in wd],
    )
    assignments.index = pd.RangeIndex(1, len(data) + 1, name='row')
    assignments.to_csv(output_dir / 'cluster_assignments.csv')
    results = {
        'dataset': KAGGLE_DATASET, 'sample_size': len(data), 'primary_k': k,
        'descriptive': summary, 'normality': normality,
        'corr': corr.to_dict(orient='index'), 'selected': selected,
        'outlier_rows': outlier_rows,
        'scaler_mean': scaler.mean_.tolist(), 'scaler_sd': scaler.scale_.tolist(),
        'first_z': z[0].tolist(), 'grid': grid, 'stability': stability,
        'starts': start_grid, 'ari_between': adjusted_rand_score(km, wd),
        'match_by_area': int(np.sum(km == wd)), 'merge_heights': tree[-6:, 2].tolist(),
        'ward_cut': cut, 'pca': pca,
    }
    (output_dir / 'results.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )

    print(f'Обработано {len(data)} зёрен по признакам {", ".join(selected)}.')
    for name, key in [('k-средних', 'kmeans'), ('Вард', 'ward')]:
        metrics = primary[key]
        print(f'{name} (k={k}): силуэт {comma(metrics["silhouette"], 3)}, '
              f'ARI {comma(metrics["ari"], 3)}, W {comma(metrics["sse"])}.')
    print(f'Графики и результаты сохранены в {output_dir.resolve()}')


def main():
    parser = argparse.ArgumentParser(description='Кластеризация данных Wheat Seeds.')
    parser.add_argument('--input', type=Path, help=f'Локальный файл {DATASET_FILE}.')
    parser.add_argument('--output-dir', type=Path, default=Path('results'),
                        help='Папка для результатов (по умолчанию results).')
    args = parser.parse_args()
    try:
        data = load_data(args.input)
    except (OSError, ValueError, BadZipFile, KeyError) as error:
        parser.error(f'Не удалось прочитать набор данных: {error} '
                     f'Используйте файл {DATASET_FILE} с {KAGGLE_DATASET}.')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        analyze(data, args.output_dir)


if __name__ == '__main__':
    main()
