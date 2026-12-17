"""Render the HEA methods and results figures from formal fold metrics."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
BLUE, TEAL, ORANGE, INK = '#0072B2', '#007F73', '#C45816', '#182838'
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                     'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'svg.fonttype': 'none', 'pdf.fonttype': 42, 'text.color': INK,
                     'axes.linewidth': .65, 'axes.labelcolor': INK})


def save(fig, name):
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, facecolor='white')
    plt.close(fig)


def methods():
    fig, ax = plt.subplots(figsize=(7.2, 4.45))
    fig.subplots_adjust(left=.025, right=.975, bottom=.04, top=.96)
    ax.set(xlim=(-1, 101), ylim=(-1, 100))
    ax.axis('off')

    def box(x, y, w, h, title, body, tone=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.18,rounding_size=1.2',
                                   facecolor=mpl.colors.to_rgba(tone, .075),
                                   edgecolor=mpl.colors.to_rgba(tone, .45), linewidth=.75))
        ax.text(x + 1.45, y + h - 2.3, title, va='top', weight='bold', color=tone, size=7.8)
        ax.text(x + 1.45, y + h - 6.2, body, va='top', linespacing=1.25, size=7.1)

    def arrow(x1, y1, x2, y2, color='#607080', style='-'):
        ax.annotate('', (x2, y2), (x1, y1), arrowprops={
            'arrowstyle': '-|>', 'lw': .82, 'color': color, 'linestyle': style,
            'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 9})

    ax.text(0, 98, 'a', weight='bold', size=11, va='top')
    ax.text(4, 98, 'Dataset and grouped validation', weight='bold', size=10, va='top')
    box(0, 73, 27, 17, 'Curated HEA dataset', '1,135 alloy records\nCanonical mixing enthalpy')
    box(33, 73, 28, 17, 'Connected groups', 'Shared exact composition or\nshared known literature source')
    box(67, 73, 33, 17, 'Frozen outer splits', '5-fold CV × 5 seeds\nEach group stays in one fold')
    arrow(27.3, 81.5, 32.7, 81.5)
    arrow(61.3, 81.5, 66.7, 81.5)
    ax.text(0, 65, 'b', weight='bold', size=11, va='top')
    ax.text(4, 65, 'P³-MTL-FiLM architecture', weight='bold', size=10, va='top')
    box(0, 43, 24, 15, 'Composition', 'Fractions and elemental\nproperty vectors')
    box(0, 24, 24, 15, 'Physics descriptors', 'Composition-derived\nfeatures')
    box(0, 5, 24, 15, 'Processing', 'Numeric inputs and\ncategory embeddings', TEAL)
    box(29, 43, 20, 15, 'Element encoder', 'Masked attention\nand learned pooling')
    box(29, 24, 20, 15, 'Physics encoder', 'Descriptor MLP')
    box(29, 5, 20, 15, 'Process encoder', 'Processing MLP', TEAL)
    for y in (50.5, 31.5, 12.5):
        arrow(24.3, y, 28.7, y)
        arrow(49.3, y, 63.7, 31.5 + (y - 31.5) * .23)
    # The separate route indicates processing-conditioned element features.
    arrow(50.4, 13.7, 50.4, 49, TEAL, '--')
    ax.text(51.2, 40, 'FiLM', color=TEAL, size=7, va='top')
    box(64, 23, 14, 17, 'Shared MLP', 'Concatenate\nand fuse')
    arrow(78.3, 31.5, 81.7, 31.5)
    box(82, 12, 18, 39, 'Task outputs', 'log YS\nlog UTS¹\nlog(1 + EL)\nPhase (4 labels)', ORANGE)
    ax.text(82, 8.5, '¹ log YS + softplus(Δ)', size=6.6, color=INK)
    ax.text(0, 0, 'Training uses a weighted loss with masks for missing mechanical labels.', size=7)
    save(fig, 'fig01_methods')


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def collect_source():
    classical = ROOT / 'results/raven_formal/viper_extra_trees/fold_metrics.csv'
    neural = ROOT / 'results/viper_mtl_formal'
    source = OUT / 'fold_source.csv'
    if not classical.exists():
        return read_csv(source)
    rows = [row for row in read_csv(classical) if row['feature_set'] == 'full']
    for folder, label in [('mtl_stl_concat', 'STL'), ('mtl_mtl_concat', 'MTL'),
                          ('mtl_phase_concat', 'MTL + phase'), ('mtl_film', 'P³-MTL-FiLM')]:
        rows.extend(dict(row, target='YS', model=label, split_protocol='grouped')
                    for row in read_csv(neural / folder / 'fold_metrics.csv'))
    fields = ['model', 'target', 'split_protocol', 'repeat', 'fold', 'n_test', 'r2', 'mae']
    with source.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return rows


def results(rows):
    fig = plt.figure(figsize=(7.2, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[.83, 1.15], left=.22, right=.975,
                          bottom=.11, top=.93, hspace=.75, wspace=.23)
    split = fig.add_subplot(gs[0, :])
    r2 = fig.add_subplot(gs[1, 0])
    mae = fig.add_subplot(gs[1, 1])
    rng = np.random.default_rng(53)

    def values(model, target, protocol, metric):
        selected = [row for row in rows if (row['model'], row['target'], row['split_protocol'])
                    == (model, target, protocol)]
        assert len(selected) == len({(row['repeat'], row['fold']) for row in selected}) == 25
        return np.array([float(row[metric]) for row in selected])

    def dot(ax, x, y, color, marker, label=None):
        ax.errorbar(x.mean(), y, xerr=x.std(ddof=1), fmt=marker, color=color,
                    markersize=4.6, capsize=2.2, lw=1.1, label=label, zorder=4)

    for i, target in enumerate(('YS', 'UTS', 'elongation_pct')):
        for protocol, offset, color, marker in [('grouped', -.14, BLUE, 'o'),
                                                ('random', .14, ORANGE, 's')]:
            x = values('extra_trees__raw', target, protocol, 'r2')
            dot(split, x, i + offset, color, marker, protocol.title() if i == 0 else None)
    split.set_yticks(range(3), ['YS', 'UTS', 'Elongation'])
    split.set_ylim(2.6, -.6)
    split.set_xlabel('Test-fold R²')
    split.legend(frameon=False, loc='upper left', fontsize=7, ncols=2, bbox_to_anchor=(0, 1.04))
    split.set_title('a   ExtraTrees across split protocols', loc='left', weight='bold', pad=12)

    models = [('STL', 'STL-concat'), ('MTL', 'MTL-concat'), ('MTL + phase', 'MTL + phase'),
              ('P³-MTL-FiLM', 'P³-MTL-FiLM'), ('extra_trees__raw', 'ExtraTrees (raw)'),
              ('extra_trees__log1p', 'ExtraTrees (log1p)')]
    for ax, metric in [(r2, 'r2'), (mae, 'mae')]:
        for i, (model, _) in enumerate(models):
            x = values(model, 'YS', 'grouped', metric)
            color, marker = (ORANGE, 's') if i >= 4 else (BLUE, 'o')
            ax.scatter(x, i + rng.uniform(-.16, .16, x.size), marker=marker,
                       color=color, alpha=.27, s=8, linewidths=0, zorder=3)
            dot(ax, x, i, color, marker)
        ax.set_ylim(5.6, -.6)
        if metric == 'r2':
            ax.set_yticks(range(6), [label for _, label in models])
        else:
            ax.set_yticks([])
        ax.axhline(3.5, color='#D2DADF', lw=.7)
    r2.set_title('b   Yield strength under grouped CV', loc='left', weight='bold', size=9)
    mae.set_title('c   Grouped CV: absolute error', loc='left', weight='bold', size=9)
    r2.set_xlabel('YS test-fold R²')
    mae.set_xlabel('YS test-fold MAE (MPa)')
    for ax in (split, r2, mae):
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color='#E2E8ED', linewidth=.6)
        ax.set_axisbelow(True)
    for ax in (split, r2):
        ax.axvline(0, color='#798693', lw=.8, linestyle='--')
    fig.text(.22, .022, 'Large symbols show mean ± SD across 25 folds (5 repeats × 5 folds).', size=7)
    save(fig, 'fig02_results')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    methods()
    results(collect_source())
