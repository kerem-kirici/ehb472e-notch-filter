"""Week 2 figures and saved intermediate stages (DEV images only).

Run from the code folder:   python3 figures.py
Writes ../fig/*.pdf (report figures) and ../stages/<image>_<stage>.png (every key stage).
"""

import os
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import notchlib as nl

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'fig')
STG = os.path.join(HERE, '..', 'stages')
os.makedirs(FIG, exist_ok=True)
os.makedirs(STG, exist_ok=True)
# Figures are drawn at their printed width (text width 17.4 cm = 6.85 in) so 8 pt stays 8 pt.
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.titlepad': 2})
TW = 6.85

DEV = {n: nl.load(n) for n in nl.DEV}
S_TWO = [(40, 0, 0.15), (10.5, 25.5, 0.15)]
D0 = 5  # preferred value (section D of experiments.py)
SIGMA = 10  # best low-pass sigma for the 2-tone case (section C)
c = nl.N // 2
E = 0.15  # colour range of error maps
E2 = 0.05  # tighter range for the comparison error maps (border saturates)


def gray(ax, im, title, vmin=0, vmax=1):
    ax.imshow(im, cmap='gray', vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_title(title)
    ax.axis('off')


def err(ax, im, title, e=E):
    h = ax.imshow(im, cmap='RdBu', vmin=-e, vmax=e, interpolation='nearest')
    ax.set_title(title)
    ax.axis('off')
    return h


def save_png(name, im, lo=0, hi=1):
    plt.imsave(
        os.path.join(STG, name + '.png'),
        np.clip((im - lo) / (hi - lo), 0, 1),
        cmap='gray',
        vmin=0,
        vmax=1,
    )


# ------------------------------------------------------------ 1. stages on coffee
f = DEV['coffee']
r = nl.evaluate(f, S_TWO, 'gauss', D0=D0)
L = np.log1p(np.abs(r['S']))
P = nl.prominence(r['S'])
fig, ax = plt.subplots(1, 6, figsize=(6.65, 1.6))
gray(ax[0], np.clip(r['g'], 0, 1), '(a) corrupted $g$')
ax[1].imshow(L, cmap='magma', interpolation='nearest')
ax[1].set_title('(b) $\\log(1+|G|)$')
ax[1].axis('off')
ax[2].imshow(P, cmap='viridis', vmin=0, vmax=6, interpolation='nearest')
ax[2].set_title('(c) $P$; peaks $P>%.0f$' % nl.TAU)
ax[2].axis('off')
for p in r['peaks']:
    for q in (p, (2 * c - p[0], 2 * c - p[1])):
        for a in (ax[1], ax[2]):
            a.add_patch(Circle((q[1], q[0]), 13, fill=False, ec='cyan', lw=1.1))
gray(ax[3], r['H'], '(d) $H_G$, $D_0=%d$' % D0)
ax[3].axis('on')
ax[3].set_xticks([])
ax[3].set_yticks([])
err(ax[4], r['detail_err'], '(e) detail loss')
hh = err(ax[5], r['resid'], '(f) residual interf.')
plt.tight_layout(w_pad=0.15)
cb = fig.colorbar(hh, ax=ax[4:], shrink=0.85, pad=0.02, ticks=[-0.15, 0, 0.15])
cb.ax.tick_params(labelsize=8)
plt.savefig(os.path.join(FIG, 'stages.pdf'), bbox_inches='tight')
plt.close()
print(
    'stages (coffee, 2 tones, Gaussian D0=%d): in %.2f out '
    '%.2f, peaks %s, RMS detail %.4f, RMS residual %.4f'
    % (
        D0,
        r['p_in'],
        r['p_out'],
        r['peaks'],
        np.sqrt(np.mean(r['detail_err'] ** 2)),
        np.sqrt(np.mean(r['resid'] ** 2)),
    )
)

# every key stage, every dev image, as PNG
for n, f in DEV.items():
    for m in ('lowpass', 'ideal', 'gauss'):
        r = nl.evaluate(f, S_TWO, m, D0=D0, sigma=SIGMA)
        if m == 'gauss':
            save_png('%s_1_clean' % n, f)
            save_png('%s_2_corrupted' % n, r['g'])
            Ls = np.log1p(np.abs(r['S']))
            save_png('%s_3_logspectrum' % n, Ls, Ls.min(), Ls.max())
            save_png('%s_4_prominence' % n, nl.prominence(r['S']), 0, 6)
        save_png('%s_5_mask_%s' % (n, m), r['H'])
        save_png('%s_6_restored_%s' % (n, m), r['fh'])
        save_png('%s_7_error_%s' % (n, m), r['fh'] - f, -E, E)

# ------------------------------------------------------------ 2. comparison on all dev images
cols = [
    ('corrupted $g$', 'none'),
    ('low-pass $\\sigma=%d$' % SIGMA, 'lowpass'),
    ('ideal notch', 'ideal'),
    ('Gaussian', 'gauss'),
]
fig, ax = plt.subplots(3, 6, figsize=(6.6, 4.5))
for i, (n, f) in enumerate(DEV.items()):
    res = {m: nl.evaluate(f, S_TWO, m, D0=D0, sigma=SIGMA) for _, m in cols}
    for j, (t, m) in enumerate(cols):
        gray(
            ax[i, j],
            res[m]['fh'] if m != 'none' else np.clip(res[m]['g'], 0, 1),
            '%s\n%.1f dB, %.2f' % (t, res[m]['p_out'], res[m]['ssim']),
        )
    for j, m in ((4, 'ideal'), (5, 'gauss')):
        hh = err(
            ax[i, j],
            res[m]['fh'] - f,
            'err. %s\nRMS %.3f'
            % ('ideal' if m == 'ideal' else 'Gauss.', np.sqrt(np.mean((res[m]['fh'] - f) ** 2))),
            e=E2,
        )
    ax[i, 0].text(
        -10, nl.N / 2, n, rotation=90, va='center', ha='right', fontsize=8, fontweight='bold'
    )
plt.tight_layout(h_pad=1.1, w_pad=0.15)
cb = fig.colorbar(hh, ax=ax[:, 4:], shrink=0.5, pad=0.02, ticks=[-E2, 0, E2])
cb.ax.tick_params(labelsize=8)
plt.savefig(os.path.join(FIG, 'compare.pdf'), bbox_inches='tight')
plt.close()

# ------------------------------------------------------------ 3. D0 = 3, 5, 8 on coffee
f = DEV['coffee']
fig, ax = plt.subplots(2, 3, figsize=(3.45, 2.75))
for j, d in enumerate((3, 5, 8)):
    r = nl.evaluate(f, S_TWO, 'gauss', D0=d)
    gray(ax[0, j], r['fh'], '$D_0=%d$\n%.1f dB' % (d, r['p_out']))
    hh = err(ax[1, j], r['fh'] - f, 'error')
plt.tight_layout(h_pad=0.3, w_pad=0.15)
cb = fig.colorbar(hh, ax=ax[1, :], shrink=0.9, pad=0.02, ticks=[-E, 0, E])
cb.ax.tick_params(labelsize=8)
plt.savefig(os.path.join(FIG, 'd0.pdf'), bbox_inches='tight')
plt.close()

# -------------------- 4. failure: texture at a notch (brick)
f = DEV['brick']
Lf = np.log1p(np.abs(nl.spectrum(f)))
fig, ax = plt.subplots(1, 4, figsize=(TW, 1.8))
gray(ax[0], f, '(a) clean brick')
ax[1].imshow(
    Lf[c - 64 : c + 64, c - 64 : c + 64],
    cmap='magma',
    interpolation='nearest',
    extent=(-64.5, 63.5, 63.5, -64.5),
)
ax[1].set_title('(b) $\\log(1+|F|)$, clean;\ncircles = notches, $D_0=%d$' % D0)
for pr, pc in nl.true_centres(S_TWO):
    for q in ((pr - c, pc - c), (c - pr, c - pc)):
        ax[1].add_patch(Circle((q[1], q[0]), D0, fill=False, ec='cyan', lw=1.2))
ax[1].axis('off')
for k, (tl, t) in enumerate(
    (([(40, 0, 0.15)], 'notch (40,0)'), ([(10.5, 25.5, 0.15)], 'notch (10.5,25.5)'))
):
    r = nl.evaluate(f, tl, 'gauss', D0=D0)
    hh = err(
        ax[2 + k],
        r['detail_err'],
        '(%s) %s\ndetail-PSNR %.1f dB' % ('cd'[k], t, r['dpsnr']),
        e=0.08,
    )
plt.tight_layout(w_pad=0.2)
cb = fig.colorbar(hh, ax=ax[2:], shrink=0.8, pad=0.02, ticks=[-0.08, 0, 0.08])
cb.ax.tick_params(labelsize=8)
plt.savefig(os.path.join(FIG, 'failure.pdf'), bbox_inches='tight')
plt.close()
for n, f in DEV.items():
    print(
        '%-6s detail-PSNR Gaussian D0=%d: (40,0) alone %.1f | (10.5,25.5) alone %.1f'
        % (
            n,
            D0,
            nl.evaluate(f, [(40, 0, 0.15)], 'gauss', D0=D0)['dpsnr'],
            nl.evaluate(f, [(10.5, 25.5, 0.15)], 'gauss', D0=D0)['dpsnr'],
        )
    )
print('figures written to ../fig, stages written to ../stages')
