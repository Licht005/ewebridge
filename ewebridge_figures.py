# Builds the EweBridge figures. Set the input paths, then run the whole file.
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D

SCORED, FLORES, AUDIT, OUT = 'scored.csv', 'flores.csv', 'audit_sheet_filled.csv.xlsx', '.'
AUDIT_PUBLIC, RESULTS = 'audit_ratings_public.csv', 'results.csv'
CI, SENT = 'flores_ci.csv', 'flores_sentence_chrf.csv'

BLUE, ORANGE, GREY, INK, MUTED = '#257de0', '#f47230', '#8a8a8a', '#191919', '#5c5c5c'
SEQ = ['#d9d9d9', '#b5d3f5', '#6aa7ea', '#1b5fae']
mpl.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'Tinos'],
    'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 9, 'legend.fontsize': 8.5, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7,
    'axes.edgecolor': MUTED, 'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': 0.7,
    'ytick.major.width': 0.7, 'text.color': INK, 'axes.labelcolor': INK, 'savefig.dpi': 400})


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png', bbox_inches='tight', pad_inches=0.04, facecolor='white')
    plt.close(fig)


def tag(ax, letter, text):
    ax.set_title(f'({letter}) {text}', loc='left', pad=6)


def pipeline():
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.set(xlim=(-0.5, 100.5), ylim=(-13.5, 58)); ax.axis('off')

    def node(x, y, head, body, w=21, h=9.5, fc='white', ec=MUTED):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=1', fc=fc, ec=ec, lw=0.8))
        n = body.count('\n') + 1
        ax.text(x, y + 1.35 * n, head, ha='center', va='center', fontsize=8.6, weight='bold')
        ax.text(x, y - 1.7, body, ha='center', va='center', fontsize=7.8, color=MUTED, linespacing=1.15)

    def path(pts, color=MUTED):
        xs, ys = zip(*pts)
        ax.plot(xs[:-1], ys[:-1], color=color, lw=1, solid_joinstyle='round')
        ax.annotate('', pts[-1], pts[-2], arrowprops=dict(arrowstyle='-|>', color=color, lw=1, mutation_scale=8, shrinkA=0, shrinkB=0))
    X = (11, 37, 63, 89)
    y1, y2, y3, y4, y5 = 52, 32, 14.8, 3.3, -8.2
    node(X[0], y1, 'Tatoeba English', '20,000 sampled')
    node(X[1], y1, 'Gemini 3.8 Flash', '16,720 Ewe outputs')
    node(X[2], y1, 'NLLB-600M', 'back-translate, score')
    node(X[3], y1, 'Selection by score', 'no filter; \u2265 30, 50 or 60;\nor below 50', w=22, h=11.5, fc='#e4effb', ec=BLUE)
    path([(X[0] + 10.5, y1), (X[1] - 10.5, y1)]); path([(X[1] + 10.5, y1), (X[2] - 10.5, y1)]); path([(X[2] + 10.5, y1), (X[3] - 11, y1)])
    node(X[0], y2, 'Human pairs', '3,156 training')
    node(X[1], y2, 'Stage 1', '5,000 synthetic pairs\n2 epochs, lr 2e-4', h=11.5)
    node(X[2], y2, 'Stage 2', '3,156 human, 500 synth.\n2 epochs, lr 1e-4', w=24, h=11.5)
    node(X[2], y3, 'Human only', '3 epochs, lr 2e-4', w=24, h=8.8)
    node(X[2], y4, 'Human matched', 'human data, two stages', w=24, h=8.8)
    node(X[2], y5, 'Zero-shot', 'base model, untrained', w=24, h=8.8)
    ax.add_patch(FancyBboxPatch((81, -12.6), 19, 50.35, boxstyle='round,pad=0,rounding_size=1', fc='white', ec=MUTED, lw=0.8))
    ax.text(90.5, 32, 'Evaluation', ha='center', va='center', fontsize=8.6, weight='bold')
    for y, a, b in ((22, 'Validation', '300 pairs'), (9, 'FLORES-200', '2,009 sentences'), (-4, 'Blinded audit', '30 sentences')):
        ax.text(90.5, y + 1.4, a, ha='center', va='center', fontsize=8.2)
        ax.text(90.5, y - 1.8, b, ha='center', va='center', fontsize=7.8, color=MUTED)
    path([(X[3], y1 - 5.75), (X[3], 42.5), (X[1], 42.5), (X[1], y2 + 5.75)], BLUE)
    path([(X[2], 42.5), (X[2], y2 + 5.75)], BLUE)
    path([(X[1] + 10.5, y2), (X[2] - 12, y2)], BLUE)
    path([(X[0], y2 - 4.75), (X[0], 22.7), (X[2], 22.7), (X[2], y2 - 5.75)], INK)
    path([(X[0], 22.7), (X[0], y3), (X[2] - 12, y3)], INK)
    path([(X[0], y3), (X[0], y4), (X[2] - 12, y4)], INK)
    for y in (y2, y3, y4, y5):
        path([(X[2] + 12, y), (81, y)])
    save(fig, 'figure1_pipeline')


def filtering():
    s = pd.read_csv(SCORED)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw={'width_ratios': [1.4, 1], 'wspace': 0.42})
    edges = np.arange(0, 102, 2)
    n, _ = np.histogram(s.chrf, edges)
    col = [SEQ[0] if e < 30 else SEQ[1] if e < 50 else SEQ[2] if e < 60 else SEQ[3] for e in edges[:-1]]
    a.bar(edges[:-1], n, width=2, align='edge', color=col, edgecolor='white', linewidth=0.5)
    top = n.max()
    for c, side, dx in ((30, 'center', 0), (50, 'right', 1.5), (60, 'left', -1.5)):
        a.axvline(c, ymax=0.86, color=INK, lw=0.8, ls=(0, (4, 3)))
        a.text(c + dx, top * 1.17, f'{c}\n{(s.chrf >= c).mean() * 100:.1f}%', ha=side, va='bottom', fontsize=8.3, linespacing=1.1)
    a.text(1, top * 1.17, 'Cutoff\nShare kept', ha='left', va='bottom', fontsize=8.3, color=MUTED, linespacing=1.1)
    a.set(xlim=(0, 100), ylim=(0, top * 1.35), xlabel='Back-translation chrF++', ylabel='Candidate pairs')
    a.set_yticks([0, 200, 400, 600, 800]); a.set_yticklabels(['0', '200', '400', '600', '800'])
    a.spines['left'].set_bounds(0, 800)
    tag(a, 'a', 'Scores of the 16,720 candidates')
    w = s.en.str.split().str.len()
    names = ['8 to 10', '11 to 13', '14 to 17', '18 to 22', '23 to 40']
    g = s.groupby(pd.cut(w, [7, 10, 13, 17, 22, 40], labels=names), observed=True).chrf
    q = g.quantile([.25, .5, .75]).unstack()
    y = np.arange(5)[::-1]
    b.hlines(y, q[.25], q[.75], color=SEQ[1], lw=6)
    b.plot(q[.5], y, 'o', color=SEQ[3], ms=6)
    for yy, m, k in zip(y, q[.5], g.size()):
        b.text(m, yy + 0.24, f'{m:.1f}', ha='center', va='bottom', fontsize=8.2)
        b.text(82, yy, f'{k:,}', ha='right', va='center', fontsize=8.2, color=MUTED)
    b.text(82, 4.62, 'pairs', ha='right', va='center', fontsize=8.2, color=MUTED)
    b.set_yticks(y); b.set_yticklabels(names); b.tick_params(axis='y', length=0)
    b.set(xlim=(20, 83), ylim=(-0.5, 4.8), xlabel='Back-translation chrF++', ylabel='English source length (words)')
    tag(b, 'b', 'Median, quartiles by length')
    save(fig, 'figure2_filter_scores')


def flores():
    f = pd.read_csv(FLORES)
    rows = [('zeroshot', 'Zero-shot'), ('human', 'Human only'), ('human2stage', 'Human matched'), ('unfiltered', 'Unfiltered'),
            ('c30', 'Cutoff 30'), ('c50', 'Cutoff 50'), ('c60', 'Cutoff 60'), ('below50', 'Below 50')]
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.2), sharey=True, gridspec_kw={'hspace': 0.46, 'wspace': 0.08})
    panels = [('en2ee_chrf', 'English to Ewe', 'chrF++'), ('ee2en_chrf', 'Ewe to English', 'chrF++'),
              ('en2ee_bleu', 'English to Ewe', 'BLEU'), ('ee2en_bleu', 'Ewe to English', 'BLEU')]
    for ax, (c, d, m), L in zip(axs.flat, panels, 'abcd'):
        h = f[f.run == 'human'][c]
        ax.axvspan(h.min(), h.max(), color='#ececec', lw=0, zorder=0)
        for i, (r, _) in enumerate(rows):
            v = f[f.run == r][c].values; y = 7 - i
            k = GREY if r in ('zeroshot', 'human', 'human2stage') else BLUE
            if len(v) == 3:
                ax.scatter(v, [y] * 3, s=16, color=k, alpha=0.55, lw=0, zorder=3)
                ax.plot([v.mean()] * 2, [y - .28, y + .28], color=INK, lw=1.5, zorder=4)
            else:
                ax.scatter(v, [y], s=26, facecolor='white', edgecolor=k, lw=1.3, zorder=3)
        lo, hi = f[c].min(), f[c].max()  # full range
        ax.set_xlim(lo - .06 * (hi - lo), hi + .22 * (hi - lo))
        for i, (r, _) in enumerate(rows):
            ax.annotate(f'{f[f.run == r][c].mean():.2f}', (1.0, 7 - i), xycoords=('axes fraction', 'data'),
                        ha='right', va='center', fontsize=8.2, color=INK)
        ax.set(ylim=(-0.6, 7.6), xlabel=f'FLORES-200 {m}')
        ax.set_yticks(range(7, -1, -1)); ax.set_yticklabels([n for _, n in rows])
        ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
        tag(ax, L, f'{d}, {m}')
    fig.legend(handles=[Line2D([], [], marker='o', ls='', ms=4.5, color=BLUE, alpha=.6, label='One seed of three'),
                        Line2D([], [], marker='|', ls='', ms=9, mew=1.5, color=INK, label='Mean of three seeds'),
                        Line2D([], [], marker='o', ls='', ms=5, mfc='white', mec=BLUE, mew=1.3, label='Single run'),
                        Patch(color='#ececec', label='Human-only seed range')],
               loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.045), handletextpad=0.4, columnspacing=1.6)
    save(fig, 'figure3_flores')


def scaling():
    f = pd.read_csv(FLORES)
    runs = [(1250, 'c30_1250'), (2500, 'c30_2500'), (5000, 'c30'), (10000, 'c30_10000')]
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.2), sharex=True, gridspec_kw={'hspace': 0.3, 'wspace': 0.24})
    panels = [('en2ee_chrf', 'English to Ewe', 'chrF++'), ('ee2en_chrf', 'Ewe to English', 'chrF++'),
              ('en2ee_bleu', 'English to Ewe', 'BLEU'), ('ee2en_bleu', 'Ewe to English', 'BLEU')]
    for ax, (c, d, m), L in zip(axs.flat, panels, 'abcd'):
        h = f[f.run == 'human'][c]; h0 = f[(f.run == 'human') & (f.seed == 0)][c].iloc[0]
        ax.axhspan(h.min(), h.max(), color='#ececec', lw=0, zorder=0)
        ax.axhline(h0, color=GREY, lw=1.1, ls=(0, (4, 3)))
        v = [f[(f.run == r) & (f.seed == 0)][c].iloc[0] for _, r in runs]
        ax.plot(range(4), v, '-o', color=BLUE, lw=1.6, ms=5.5, zorder=3)
        ax.scatter([2, 2], f[(f.run == 'c30') & (f.seed > 0)][c], s=20, color=BLUE, alpha=.45, lw=0, zorder=2)
        g = f[f.run.str.startswith('c30') | (f.run == 'human')][c]; mid = (g.min() + g.max()) / 2
        ax.set_ylim(mid - .42, mid + .42); ax.set_xlim(-.3, 3.3)
        ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(.2)); ax.yaxis.set_major_formatter('{x:.1f}')
        ax.set_xticks(range(4)); ax.set_xticklabels(['1,250', '2,500', '5,000', '10,000'])
        ax.set_ylabel(m); tag(ax, L, f'{d}, {m}')
    for ax in axs[1]: ax.set_xlabel('Synthetic pairs in Stage 1')
    fig.legend(handles=[Line2D([], [], marker='o', color=BLUE, lw=1.6, ms=5.5, label='Cutoff 30, seed 0'),
                        Line2D([], [], marker='o', ls='', ms=4.5, color=BLUE, alpha=.45, label='Seeds 1 and 2'),
                        Line2D([], [], color=GREY, lw=1.1, ls=(0, (4, 3)), label='Human only, seed 0'),
                        Patch(color='#ececec', label='Human-only seed range')],
               loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.055), handletextpad=0.5, columnspacing=1.5)
    save(fig, 'figure5_scaling')


def audit():
    s = pd.read_csv(AUDIT_PUBLIC)
    s['sentence'] = pd.read_excel(AUDIT).english.values
    order = [('zeroshot', 'Zero-shot'), ('human', 'Human only'), ('c30', 'Cutoff 30')]
    bands = ['1 to 2.5', '3 to 3.5', '4', '4.5 to 5']
    fig = plt.figure(figsize=(6.5, 3.75)); gs = fig.add_gridspec(2, 2, hspace=0.75, wspace=0.08, height_ratios=[1, 1.05])
    first = None
    for j, m in enumerate(('adequacy', 'fluency')):
        ax = fig.add_subplot(gs[0, j])
        for i, (k, _) in enumerate(order):
            c = pd.cut(s[s.system == k][m], [0, 2.75, 3.75, 4.25, 5], labels=bands).value_counts().reindex(bands)
            left = 0
            for b, n, col in zip(bands, c, SEQ):
                ax.barh(2 - i, n, left=left, color=col, height=.62, edgecolor='white', linewidth=1.2)
                if n: ax.text(left + n / 2, 2 - i, int(n), ha='center', va='center', fontsize=8.5, color='white' if col == SEQ[3] else INK)
                left += n
        ax.set(xlim=(0, 30), xlabel='Sentences rated (of 30)'); ax.set_yticks([2, 1, 0])
        ax.set_yticklabels([n for _, n in order] if j == 0 else []); ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False); tag(ax, 'ab'[j], m.capitalize())
    fig.legend(handles=[Patch(color=c, label=b) for c, b in zip(SEQ, bands)], loc='upper center', ncol=4,
               bbox_to_anchor=(0.51, 1.04), title='Rating on the 1 to 5 scale', title_fontsize=8.5, handlelength=1.2)
    pairs = [('human', 'zeroshot', 'Human only minus zero-shot'), ('c30', 'zeroshot', 'Cutoff 30 minus zero-shot'),
             ('c30', 'human', 'Cutoff 30 minus human only')]
    for j, m in enumerate(('adequacy', 'fluency')):
        ax = fig.add_subplot(gs[1, j]); P = s.pivot(index='sentence', columns='system', values=m)
        ax.axvline(0, color=MUTED, lw=0.8)
        for i, (x, y, _) in enumerate(pairs):
            d = (P[x] - P[y]).values
            lo, hi = np.percentile(np.random.default_rng(0).choice(d, (10000, len(d))).mean(1), [2.5, 97.5])
            ax.plot([lo, hi], [2 - i] * 2, color=BLUE, lw=1.8); ax.plot(d.mean(), 2 - i, 'o', color=BLUE, ms=6)
            ax.text(d.mean(), 2 - i + .2, f'{d.mean():+.2f}', ha='center', va='bottom', fontsize=8.3,
                    bbox=dict(fc='white', ec='none', pad=0.6))
        ax.set(xlim=(-.45, .95), ylim=(-.5, 2.65), xlabel='Paired difference in mean rating (95% CI)'); ax.set_yticks([2, 1, 0])
        ax.set_yticklabels([n for *_, n in pairs] if j == 0 else []); ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False); tag(ax, 'cd'[j], f'{m.capitalize()}, paired by sentence')
    save(fig, 'figure7_audit')


def domain():
    v, f = pd.read_csv(RESULTS), pd.read_csv(FLORES)
    runs = [('human2stage', 'Human matched'), ('unfiltered', 'Unfiltered'), ('c30', 'Cutoff 30'), ('c50', 'Cutoff 50'), ('c60', 'Cutoff 60'), ('below50', 'Below 50')]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.3), sharex=True, sharey=True, gridspec_kw={'wspace': 0.08})
    for j, (ax, d, c) in enumerate(zip(axs, ('English to Ewe', 'Ewe to English'), ('en2ee_chrf', 'ee2en_chrf'))):
        ax.axvline(0, color=MUTED, lw=0.8)
        for i, (r, _) in enumerate(runs):
            y, m = 5 - i, []
            for t, mk, col in ((v, 's', ORANGE), (f, 'o', BLUE)):
                x = (t[t.run == r][c] - t[t.run == 'human'][c].mean()).values
                m.append(x.mean())
                if len(x) == 3: ax.scatter(x, [y - .27] * 3, marker=mk, s=9, color=col, alpha=.6, lw=0)
                ax.plot(m[-1], y, mk, color=col, ms=6, mfc=col if len(x) == 3 else 'white', mew=1.3)
            ax.plot(m, [y, y], color='#d0d0d0', lw=2, zorder=1)
            for k, x in enumerate(m):
                right = x > m[1 - k]
                ax.text(x + (.12 if right else -.12), y, f'{x:+.2f}'.replace('-', '\u2212'), ha='left' if right else 'right', va='center', fontsize=8.3)
        ax.set(xlim=(-2.5, 1.75), ylim=(-.6, 5.5), xlabel='Change in chrF++ from human only'); ax.set_yticks(range(5, -1, -1))
        ax.set_yticklabels([n for _, n in runs]); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); tag(ax, 'ab'[j], d)
    fig.legend(handles=[Line2D([], [], marker='s', ls='', color=ORANGE, ms=6, label='Validation (300 pairs)'),
                        Line2D([], [], marker='o', ls='', color=BLUE, ms=6, label='FLORES-200 (2,009 sentences)'),
                        Line2D([], [], marker='o', ls='', color=MUTED, ms=3, alpha=.7, label='Single seeds'),
                        Line2D([], [], marker='o', ls='', color=MUTED, mfc='white', ms=6, mew=1.3, label='One run only')],
               loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.12), handletextpad=0.3, columnspacing=1.4)
    save(fig, 'figure6_validation_vs_flores')


def forest():
    c = pd.read_csv(CI)
    rows = [('unfiltered', 'human2stage', 'Unfiltered'), ('c30', 'human2stage', 'Cutoff 30'), ('c50', 'human2stage', 'Cutoff 50'),
            ('c60', 'human2stage', 'Cutoff 60'), ('below50', 'human2stage', 'Below 50'), None,
            ('c30', 'unfiltered', 'Cutoff 30'), ('c50', 'unfiltered', 'Cutoff 50'), ('c60', 'unfiltered', 'Cutoff 60'), ('below50', 'unfiltered', 'Below 50')]
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 6.1), sharex=True, sharey=True, gridspec_kw={'hspace': 0.22, 'wspace': 0.06})
    ys = [10, 9, 8, 7, 6, None, 3.6, 2.6, 1.6, .6]
    panels = [('en2ee', 'English to Ewe', 'chrF++'), ('ee2en', 'Ewe to English', 'chrF++'), ('en2ee', 'English to Ewe', 'BLEU'), ('ee2en', 'Ewe to English', 'BLEU')]
    for ax, (d, dn, m), L in zip(axs.flat, panels, 'abcd'):
        ax.axvline(0, color=MUTED, lw=0.8)
        for r, y in zip(rows, ys):
            if r is None: continue
            q = c[(c.system == r[0]) & (c.baseline == r[1]) & (c.direction == d) & (c.metric == m)].iloc[0]
            clear = q.ci_low > 0 or q.ci_high < 0
            col = BLUE if clear else GREY
            ax.plot([q.ci_low, q.ci_high], [y, y], color=col, lw=1.8, solid_capstyle='butt')
            ax.plot(q['diff'], y, 'o', color=col, ms=6, mfc=col if q.seeds_system == 3 else 'white', mew=1.4)
        for y, s in ((10.95, 'Compared with human matched'), (4.55, 'Compared with unfiltered')):
            ax.text(-.44, y, s, fontsize=8.3, style='italic', color=MUTED, va='center', bbox=dict(fc='white', ec='none', pad=1.2))
        ax.set(xlim=(-.45, .95), ylim=(0, 11.5)); ax.set_yticks([y for y in ys if y]); ax.set_yticklabels([r[2] for r in rows if r])
        ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); tag(ax, L, f'{dn}, {m}')
    for ax in axs[1]: ax.set_xlabel('Difference in score (points)')
    fig.legend(handles=[Line2D([], [], color=BLUE, marker='o', lw=1.8, ms=6, label='95% CI excludes zero'),
                        Line2D([], [], color=GREY, marker='o', lw=1.8, ms=6, label='95% CI includes zero'),
                        Line2D([], [], color=MUTED, marker='o', ls='', mfc='white', mew=1.4, ms=6, label='System has one seed')],
               loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.02))
    save(fig, 'figure4_forest')


def length():
    s = pd.read_csv(SENT)
    a = s.groupby(['run', 'direction', 'sentence']).agg(chrf=('chrf', 'mean'), words=('words', 'first')).reset_index()
    names = ['6 to 12', '13 to 17', '18 to 22', '23 to 27', '28 to 60']
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.4), sharex=True, sharey='row', gridspec_kw={'hspace': 0.32, 'wspace': 0.08})
    comps = [('human', 'zeroshot', 'Human only minus\nzero-shot (chrF++)'), ('unfiltered', 'human', 'Unfiltered minus\nhuman only (chrF++)')]
    for i, (p, q, yl) in enumerate(comps):
        for j, (d, dn) in enumerate((('en2ee', 'English to Ewe'), ('ee2en', 'Ewe to English'))):
            ax, x = axs[i, j], a[a.direction == d]
            P = x.pivot(index='sentence', columns='run', values='chrf'); w = x.drop_duplicates('sentence').set_index('sentence').words
            g = (P[p] - P[q]).groupby(pd.cut(w, [0, 12, 17, 22, 27, 60], labels=names), observed=True)
            ax.axhline(0, color=MUTED, lw=0.8)
            for k, (_, v) in enumerate(g):
                b = np.random.default_rng(0).choice(v.values, (5000, len(v))).mean(1)
                ax.plot([k, k], np.percentile(b, [2.5, 97.5]), color=BLUE, lw=1.8); ax.plot(k, v.mean(), 'o', color=BLUE, ms=6)
            ax.set_xticks(range(5)); ax.set_xticklabels([f'{n}\n({k})' for n, k in zip(names, g.size())]); ax.set_xlim(-.5, 4.5)
            tag(ax, 'abcd'[2 * i + j], dn)
            if j == 0: ax.set_ylabel(yl)
            if i == 1: ax.set_xlabel('English length in words (sentences)')
    fig.align_ylabels(axs[:, 0])
    save(fig, 'figureA1_gain_by_length')


if __name__ == '__main__':
    for fn in (pipeline, filtering, flores, scaling, audit, domain, forest, length): fn()
