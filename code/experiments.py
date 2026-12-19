"""Week 2 experiments (DEV images only). Prints every number used in the report.

Run from the code folder:   python3 experiments.py | tee ../results/results.txt
Deterministic: no random numbers except the DFT check, which uses seed 0.
"""

import numpy as np
import notchlib as nl

DEV = {n: nl.load(n) for n in nl.DEV}

# Scenarios (u, v, A): u, v in cycles/image; .5 = off-bin
S_ON = [(30, 20, 0.20)]
S_OFF = [(30.5, 20.5, 0.20)]
S_TWO = [(40, 0, 0.15), (10.5, 25.5, 0.15)]
SCEN = {'1 tone on-bin': S_ON, '1 tone off-bin': S_OFF, '2 tones': S_TWO}
D0_SET = (3, 5, 8)  # the one parameter varied in activity 4
SIGMAS = (10, 20, 30, 40, 60)


def mean_of(rs, key):
    return float(np.mean([r[key] for r in rs]))


def row(rs, keys=('gain', 'ssim', 'rie', 'dpsnr')):
    return '  '.join('%s %.4f' % (k, mean_of(rs, k)) for k in keys)


def per_img(rs, key, fmt='%.2f'):
    return ' '.join(fmt % r[key] for r in rs)


def criteria(rs):
    """Week 1 success criteria on the dev mean (A >= 0.10)."""
    m = {k: mean_of(rs, k) for k in ('gain', 'rie', 'ssim', 'dpsnr')}
    ok = [m['gain'] >= 10, m['rie'] <= 0.10, m['ssim'] >= 0.85, m['dpsnr'] >= 40]
    return ''.join('Y' if o else 'n' for o in ok)


def detect_week1(S, K, r_dc=6, nbhd=4):
    """Week 1 detector (feasibility.py): K largest values of raw log(1+|G|), oracle K."""
    c = nl.N // 2
    y, x = np.mgrid[: nl.N, : nl.N]
    L = np.log1p(np.abs(S))
    L[np.hypot(y - c, x - c) <= r_dc] = 0
    peaks = []
    for _ in range(K):
        p = np.unravel_index(np.argmax(L), L.shape)
        peaks.append(p)
        for q in (p, (2 * c - p[0], 2 * c - p[1])):
            L[max(q[0] - nbhd, 0) : q[0] + nbhd + 1, max(q[1] - nbhd, 0) : q[1] + nbhd + 1] = 0
    return peaks


def best_lowpass(tl):
    res = {s: [nl.evaluate(f, tl, 'lowpass', sigma=s) for f in DEV.values()] for s in SIGMAS}
    s = max(res, key=lambda s: mean_of(res[s], 'p_out'))
    return s, res


if __name__ == '__main__':
    print(
        'DEV images:',
        ', '.join(nl.DEV),
        '| N = %d | detector: r_DC %d, nbhd %d, w_bg %d, tau %.1f, K_max %d'
        % (nl.N, nl.R_DC, nl.NBHD, nl.W_BG, nl.TAU, nl.K_MAX),
    )

    # ------------------------------------------------------------------ A. DFT check
    print('\n== A. numpy.fft vs direct DFT ==')
    rng = np.random.default_rng(0)
    for name, im in [
        ('random 16x16 (seed 0)', rng.random((16, 16))),
        ('cell crop 32x32', DEV['cell'][112:144, 112:144]),
        ('random 12x20 (non-square)', rng.random((12, 20))),
    ]:
        a, b = nl.dft2_direct(im), np.fft.fft2(im)
        print(
            '%-26s max|diff| %.2e  relative %.2e'
            % (name, np.abs(a - b).max(), np.abs(a - b).max() / np.abs(b).max())
        )
    n = 16
    t = nl.tones([(3, 2, 0.5)], n)
    G = nl.dft2_direct(t)
    big = np.argwhere(np.abs(G) > 1e-9)
    print('tone (u,v,A)=(3,2,0.5) on 16x16: non-zero bins (v,u) =', [tuple(p) for p in big])
    print(
        '  G at (v,u)=(2,3): %s   G at (-2,-3): %s   expected -+ j A MN/2 = -+ j %.1f'
        % (np.round(G[2, 3], 6), np.round(G[-2, -3], 6), 0.5 * n * n / 2)
    )

    # ------------------------------------------------------------------ B. threshold
    print('\n== B. threshold for K: prominence = log(1+|G|) - median_31(log(1+|G|)) ==')
    for nm, f in DEV.items():
        P = nl.prominence(nl.spectrum(f))
        P[P != nl.maximum_filter(P, 3)] = 0
        print(
            'clean %-6s largest prominences: %s'
            % (nm, ' '.join('%.2f' % z for z in np.sort(P.ravel())[::-1][:6:2]))
        )
    probe = {
        'on (30,20)': [(30, 20)],
        'off (30.5,20.5)': [(30.5, 20.5)],
        'two (40,0)+(10.5,25.5)': [(40, 0), (10.5, 25.5)],
        'low (8.5,6.5)': [(8.5, 6.5)],
        'high (90.5,60.5)': [(90.5, 60.5)],
    }
    c = nl.N // 2
    for A in (0.05, 0.10):
        for pn, uv in probe.items():
            vals = []
            for nm, f in DEV.items():
                P = nl.prominence(nl.spectrum(nl.corrupt(f, [(u, v, A) for u, v in uv])))
                vals.append(
                    ','.join(
                        '%.1f'
                        % P[int(c + v) - 1 : int(c + v) + 3, int(c + u) - 1 : int(c + u) + 3].max()
                        for u, v in uv
                    )
                )
            print('A=%.2f %-24s tone prominence cell/brick/coffee: %s' % (A, pn, ' / '.join(vals)))

    # -------------------- C. baseline + two approaches
    print('\n== C. Baselines and the two approaches, D0 = 5, threshold-based K, no padding ==')
    for sn, tl in SCEN.items():
        s, lp = best_lowpass(tl)
        print(
            '-- %s | corrupted PSNR %s (mean %.2f)'
            % (sn, per_img(lp[s], 'p_in'), mean_of(lp[s], 'p_in'))
        )
        print(
            '   low-pass sigma sweep, mean PSNR: %s -> best sigma %d'
            % (' '.join('%d:%.2f' % (k, mean_of(v, 'p_out')) for k, v in lp.items()), s)
        )
        rows = {'low-pass (best)': lp[s]}
        for m in ('ideal', 'gauss', 'ideal_true', 'gauss_true'):
            rows[m] = [nl.evaluate(f, tl, m, D0=5) for f in DEV.values()]
        for m, rs in rows.items():
            print(
                '   %-16s PSNR %.2f  %s  crit %s | per-image PSNR %s | SSIM %s | det %s'
                % (
                    m,
                    mean_of(rs, 'p_out'),
                    row(rs),
                    criteria(rs),
                    per_img(rs, 'p_out'),
                    per_img(rs, 'ssim', '%.3f'),
                    per_img(rs, 'det', '%d'),
                )
            )

    # ------------------------------------------------------------------ D. D0 = 3, 5, 8
    print('\n== D. One parameter: D0 in {3,5,8} (threshold K, no padding) ==')
    for sn in ('1 tone off-bin', '2 tones'):
        for k in ('ideal', 'gauss'):
            for D0 in D0_SET:
                rs = [nl.evaluate(f, SCEN[sn], k, D0=D0) for f in DEV.values()]
                print(
                    '%-15s %-5s D0=%d  PSNR %.2f  %s  crit %s | '
                    'per-image gain %s | SSIM %s | detail %s | RIE %s'
                    % (
                        sn,
                        k,
                        D0,
                        mean_of(rs, 'p_out'),
                        row(rs),
                        criteria(rs),
                        per_img(rs, 'gain'),
                        per_img(rs, 'ssim', '%.3f'),
                        per_img(rs, 'dpsnr', '%.1f'),
                        per_img(rs, 'rie', '%.3f'),
                    )
                )

    # ------------------------------------------------------------------ E. amplitude
    print('\n== E. Amplitude (Gaussian, threshold K) ==')
    for A in (0.05, 0.10, 0.20):
        for D0 in (3, 5):
            for nm, tl in (
                ('off-bin', [(30.5, 20.5, A)]),
                ('2 tones', [(40, 0, A), (10.5, 25.5, A)]),
            ):
                rs = [nl.evaluate(f, tl, 'gauss', D0=D0) for f in DEV.values()]
                print(
                    'A=%.2f D0=%d %-8s in %.1f gain %.2f  SSIM %.3f '
                    ' detected %d/%d  peaks %s | per-image gain %s'
                    % (
                        A,
                        D0,
                        nm,
                        mean_of(rs, 'p_in'),
                        mean_of(rs, 'gain'),
                        mean_of(rs, 'ssim'),
                        sum(r['det'] for r in rs),
                        len(tl) * 3,
                        per_img(rs, 'n_peaks', '%d'),
                        per_img(rs, 'gain'),
                    )
                )

    # ------------------------------------------------------------------ F. frequency
    print(
        '\n== F. Frequency radius x orientation (1 off-bin '
        'tone, A = 0.20, Gaussian, D0 = 5, threshold K) =='
    )
    for r in (12, 36, 90):
        for ang in (0, 45, 90):
            u = round(r * np.cos(np.radians(ang)))
            v = round(r * np.sin(np.radians(ang)))
            u, v = (u + 0.5 if u else 0), (v + 0.5 if v else 0)
            rs = [nl.evaluate(f, [(u, v, 0.2)], 'gauss', D0=5) for f in DEV.values()]
            print(
                'r=%2d %2d deg (u,v)=(%5.1f,%5.1f) gain %.2f  SSIM %.3f  RIE '
                '%.3f  detail %.1f  det %d/3 | per-image gain %s | detail %s'
                % (
                    r,
                    ang,
                    u,
                    v,
                    mean_of(rs, 'gain'),
                    mean_of(rs, 'ssim'),
                    mean_of(rs, 'rie'),
                    mean_of(rs, 'dpsnr'),
                    sum(z['det'] for z in rs),
                    per_img(rs, 'gain'),
                    per_img(rs, 'dpsnr', '%.1f'),
                )
            )

    # ------------------------------------------------------------------ G. padding
    print(
        '\n== G. Padding against border leakage (Gaussian, '
        'threshold K, detection on the unpadded spectrum) =='
    )
    for sn, tl in SCEN.items():
        for D0 in (3, 5):
            for mode in ('none', 'mirror', 'zero'):
                rs = [nl.evaluate(f, tl, 'gauss', D0=D0, mode=mode) for f in DEV.values()]
                print(
                    '%-15s D0=%d %-6s PSNR %.2f  %s | per-image gain %s'
                    % (sn, D0, mode, mean_of(rs, 'p_out'), row(rs), per_img(rs, 'gain'))
                )

    # ------------------------------------------------------------------ H. error location
    print('\n== H. Where the error is: 16-px border band vs interior (2 tones, threshold K) ==')
    BAND = 16
    band = np.zeros((nl.N, nl.N), bool)
    band[:BAND] = band[-BAND:] = True
    band[:, :BAND] = band[:, -BAND:] = True
    print('band = %.0f%% of the area' % (100 * band.mean()))
    for k, D0, mode in (
        ('ideal', 5, 'none'),
        ('gauss', 5, 'none'),
        ('gauss', 5, 'mirror'),
        ('gauss_true', 5, 'none'),
    ):
        sh, rb, ri, rd, rr = [], [], [], [], []
        for f in DEV.values():
            r = nl.evaluate(f, S_TWO, k, D0=D0, mode=mode)
            e2 = (r['fh'] - f) ** 2
            sh.append(e2[band].sum() / e2.sum())
            rb.append(np.sqrt(e2[band].mean()))
            ri.append(np.sqrt(e2[~band].mean()))
            rd.append(np.sqrt(np.mean(r['detail_err'] ** 2)))
            rr.append(np.sqrt(np.mean(r['resid'] ** 2)))
        print(
            '%-10s D0=%d %-6s band share %.0f%% | RMS band %.3f '
            'interior %.3f | RMS detail-loss %.4f residual-interf %.4f | ratio %.2f'
            % (
                k,
                D0,
                mode,
                100 * np.mean(sh),
                np.mean(rb),
                np.mean(ri),
                np.mean(rd),
                np.mean(rr),
                np.mean(rr) / np.mean(rd),
            )
        )

    # ------------------------------------------------------------------ I. detection rate
    print(
        '\n== I. Detection with threshold-based K: 9 single off-bin '
        'tones (section F grid) + 2-tone case, all DEV images =='
    )
    grid = []
    for r in (12, 36, 90):
        for ang in (0, 45, 90):
            u, v = round(r * np.cos(np.radians(ang))), round(r * np.sin(np.radians(ang)))
            grid.append([(u + 0.5 if u else 0, v + 0.5 if v else 0)])
    grid.append([(40, 0), (10.5, 25.5)])
    print(
        'clean DEV images, peaks found: %s'
        % ' '.join('%s %d' % (n, len(nl.detect(nl.spectrum(f)))) for n, f in DEV.items())
    )
    for A in (0.05, 0.10, 0.20):
        hit = inj = extra = ridge = 0
        missed = []
        for uv in grid:
            tl = [(u, v, A) for u, v in uv]
            for nm, f in DEV.items():
                pk = nl.detect(nl.spectrum(nl.corrupt(f, tl)))
                h = nl.detection_count(pk, tl)
                hit += h
                inj += len(tl)
                if h < len(tl):
                    missed.append('%s %s' % (nm, uv))
                for p in pk:
                    if nl.detection_count([p], tl) == 0:  # peak matches no injected tone
                        extra += 1
                        # same row or column (within 1 bin) as a tone or its mirror:
                        # the peak lies on that tone's leakage ridge
                        ridge += any(
                            abs(p[0] - q[0]) <= 1 or abs(p[1] - q[1]) <= 1
                            for tr, tc in nl.true_centres(tl)
                            for q in ((tr, tc), (nl.N - tr, nl.N - tc))
                        )
        print(
            'A=%.2f detected %d/%d = %.0f%% | extra peaks %d, '
            'of which on a tone leakage ridge %d | missed: %s'
            % (A, hit, inj, 100 * hit / inj, extra, ridge, '; '.join(missed) or '-')
        )

    # ------------------------------------------------------------------ J. derived values
    print('\n== J. Differences quoted in the report (computed here, not by hand) ==')
    for sn, D0 in (('1 tone on-bin', 5), ('2 tones', 5)):
        ri = [nl.evaluate(f, SCEN[sn], 'ideal', D0=D0) for f in DEV.values()]
        rg = [nl.evaluate(f, SCEN[sn], 'gauss', D0=D0) for f in DEV.values()]
        print(
            '%-14s D0=%d Gaussian - ideal PSNR per image: %s'
            % (sn, D0, ' '.join('%+.2f' % (b['p_out'] - a['p_out']) for a, b in zip(ri, rg)))
        )
    for sn in ('1 tone off-bin', '2 tones'):
        rg = [nl.evaluate(f, SCEN[sn], 'gauss', D0=5) for f in DEV.values()]
        rt = [nl.evaluate(f, SCEN[sn], 'gauss_true', D0=5) for f in DEV.values()]
        print(
            '%-14s true-frequency minus detected mean gain: %+.3f dB'
            % (sn, mean_of(rt, 'gain') - mean_of(rg, 'gain'))
        )
    r5 = [nl.evaluate(f, S_TWO, 'gauss', D0=5) for f in DEV.values()]
    r8 = [nl.evaluate(f, S_TWO, 'gauss', D0=8) for f in DEV.values()]
    print(
        '2 tones Gaussian D0=8 vs 5: gain %+.3f dB, detail-PSNR %+.3f dB'
        % (mean_of(r8, 'gain') - mean_of(r5, 'gain'), mean_of(r8, 'dpsnr') - mean_of(r5, 'dpsnr'))
    )
    print('Week 1 detector (raw log|G|, oracle K) vs Week 2 detector (prominence, threshold K):')
    for sn, D0, k in (
        ('1 tone off-bin', 3, 'ideal'),
        ('1 tone off-bin', 3, 'gauss'),
        ('2 tones', 3, 'ideal'),
        ('2 tones', 3, 'gauss'),
        ('2 tones', 5, 'gauss'),
    ):
        w1, w2 = [], []
        for f in DEV.values():
            g = nl.corrupt(f, SCEN[sn])
            S = nl.spectrum(g)
            for pk, out in ((detect_week1(S, len(SCEN[sn])), w1), (nl.detect(S), w2)):
                H = nl.notch_mask(pk, D0, k)
                fh = nl.apply_filter(g, H)
                out.append((nl.psnr(f, fh), nl.detail_psnr(f, H)))
        a, b = np.mean(w1, 0), np.mean(w2, 0)
        print(
            '  %-14s D0=%d %-5s PSNR %.3f -> %.3f (%+.3f) | detail-PSNR %.3f -> %.3f (%+.3f)'
            % (sn, D0, k, a[0], b[0], b[0] - a[0], a[1], b[1], b[1] - a[1])
        )
