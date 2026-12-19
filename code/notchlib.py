"""notchlib -- Week 2 prototype for Project 12 (periodic interference removal).

EHB472E Digital Image Processing, ITU, Fall 2026.
Team: Kerem Kirici (040220221), Seyit Savas (040220262).

Pipeline (proposal Sec. 4):
    clean f --> g = f + sum_k A_k sin(...)          (tones, corrupt)
            --> G = fftshift(FFT(g))                  (spectrum)
            --> peaks of log(1+|G|), threshold-based K (detect)
            --> notch mask H (ideal or Gaussian)      (notch_mask)
            --> f_hat = Re F^-1[H G], clip to [0,1]   (apply_filter)
            --> metrics against f                     (evaluate)

Written by us (from scratch, NumPy only): tone generator, direct DFT used to check
numpy.fft, peak detector, notch / low-pass masks, padding, MSE, PSNR, RIE, detail-PSNR,
error decomposition, detection rate.
External: numpy.fft (FFT), scipy.ndimage (median and maximum filters inside the detector),
scikit-image (image loading, grayscale conversion, resizing, SSIM).

Conventions: images are N x N float arrays in [0, 1]; x = column index, y = row index.
A tone (u, v, A) has u cycles per image along x and v along y, so in the CENTRED spectrum
it sits at (row, col) = (c + v, c + u) and its mirror at (c - v, c - u), with c = N // 2.
u, v need not be integers ("off-bin" tones).
"""
import numpy as np
import skimage.data as skd
from skimage import img_as_float, color, transform
from skimage.metrics import structural_similarity
from scipy.ndimage import median_filter, maximum_filter

N = 256
DEV = ['cell', 'brick', 'coffee']                      # design and tuning only
TEST = ['grass', 'gravel', 'coins', 'rocket', 'chelsea', 'hubble_deep_field', 'retina',
        'immunohistochemistry']                        # held out: NOT evaluated before Week 3

# Detector settings, all chosen on the dev set (see experiments.py, section B).
R_DC = 6        # radius (bins) around DC that is never searched
NBHD = 4        # half-width (bins) of the square suppressed around each accepted peak
W_BG = 31       # window (bins) of the median filter that estimates the spectral background
TAU = 3.0       # prominence threshold on log(1+|G|) - background (natural-log units)
K_MAX = 8       # safety cap on the number of notch pairs


# ----------------------------------------------------------------------------- data
def load(name, n=N):
    """Grayscale, centre crop to a square, anti-aliased resize to n x n, float in [0, 1]."""
    im = img_as_float(getattr(skd, name)())
    if im.ndim == 3:
        im = color.rgb2gray(im[..., :3])
    h, w = im.shape
    s = min(h, w)
    im = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return transform.resize(im, (n, n), anti_aliasing=True)


# ----------------------------------------------------------------------------- Eq. (1)
def tones(tone_list, n=N):
    """Interference image  sum_k A_k sin(2 pi (u_k x + v_k y) / n + phi_k)   (proposal Eq. 1).
    tone_list = [(u, v, A), ...] or [(u, v, A, phi), ...]; phi defaults to 0."""
    y, x = np.mgrid[:n, :n]
    out = np.zeros((n, n))
    for t in tone_list:
        u, v, A = t[:3]
        phi = t[3] if len(t) > 3 else 0.0
        out += A * np.sin(2 * np.pi * (u * x + v * y) / n + phi)
    return out


def corrupt(f, tone_list):
    """g = f + interference. Not clipped: the sensor model is additive."""
    return f + tones(tone_list, f.shape[0])


# ----------------------------------------------------------------------------- Eq. (2)
def dft2_direct(img):
    """2D DFT computed directly from its definition
        G(u, v) = sum_x sum_y g(x, y) exp(-j 2 pi (u x / M + v y / N)).
    The double sum separates into two matrix products, G = W_M g W_N, with
    W_M[u, x] = exp(-j 2 pi u x / M). O(M N (M + N)) operations, only for small checks."""
    M, Nn = img.shape
    WM = np.exp(-2j * np.pi * np.outer(np.arange(M), np.arange(M)) / M)
    WN = np.exp(-2j * np.pi * np.outer(np.arange(Nn), np.arange(Nn)) / Nn)
    return WM @ img @ WN


def spectrum(g):
    """Centred spectrum G = fftshift(FFT(g)); DC moves to (c, c)."""
    return np.fft.fftshift(np.fft.fft2(g))


# ----------------------------------------------------------------------------- detector
def prominence(S, r_dc=R_DC, w_bg=W_BG):
    """P = log(1+|G|) - median_{w x w}(log(1+|G|)), zero inside radius r_dc of DC.
    A tone is a narrow spike, the image spectrum is a smooth background that falls with
    frequency; subtracting the local median makes one threshold work at all radii."""
    n = S.shape[0]
    c = n // 2
    y, x = np.mgrid[:n, :n]
    L = np.log1p(np.abs(S))
    P = L - median_filter(L, size=w_bg, mode='wrap')
    P[np.hypot(y - c, x - c) <= r_dc] = 0
    return P


def detect(S, K=None, tau=TAU, r_dc=R_DC, nbhd=NBHD, w_bg=W_BG, k_max=K_MAX):
    """Return notch centres [(row, col), ...] in the centred spectrum S (one per mirror pair).

    K=None  -> threshold-based K (Week 2): accept peaks while prominence > tau.
    K=int   -> oracle K (Week 1 behaviour): take exactly the K largest peaks.
    Greedy non-maximum suppression: take the largest remaining value, then zero a
    (2 nbhd + 1)^2 square around it AND around its mirror (Hermitian symmetry of a real image)."""
    n = S.shape[0]
    c = n // 2
    P = prominence(S, r_dc, w_bg)
    P[P != maximum_filter(P, size=3)] = 0                # keep local maxima only
    peaks = []
    while len(peaks) < (K if K is not None else k_max):
        p = np.unravel_index(np.argmax(P), P.shape)
        if K is None and P[p] <= tau:
            break
        peaks.append((int(p[0]), int(p[1])))
        for q in (p, (2 * c - p[0], 2 * c - p[1])):
            P[max(q[0] - nbhd, 0):q[0] + nbhd + 1, max(q[1] - nbhd, 0):q[1] + nbhd + 1] = 0
    return peaks


def true_centres(tone_list, n=N):
    """Exact (possibly fractional) centred positions of the injected tones: upper bound."""
    c = n // 2
    return [(c + t[1], c + t[0]) for t in tone_list]


def detection_count(peaks, tone_list, n=N, tol=1.0):
    """Number of injected tones with a detected peak within tol bins (either mirror)."""
    c = n // 2
    hits = 0
    for pr, pc in true_centres(tone_list, n):
        cands = [(pr, pc), (2 * c - pr, 2 * c - pc)]
        if any(abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol for p in peaks for q in cands):
            hits += 1
    return hits


# ----------------------------------------------------------------------------- Eqs. (3)-(4)
def notch_mask(centres, D0, kind, n=N, scale=1.0):
    """Notch-reject transfer function in the centred n x n spectrum.

    For every centre p_k and its mirror p_-k = 2c - p_k:
        D_{+-k}(u, v) = distance from (u, v) to p_{+-k}
        ideal:    h(D) = 0 if D <= D0 else 1                           (proposal Eq. 3)
        Gaussian: h(D) = 1 - exp(-D^2 / (2 D0^2))                       (proposal Eq. 4)
        H = prod_k h(D_k) h(D_-k)
    'scale' maps centres and D0 from the N-grid onto a padded grid (scale = n / N), so the
    notch covers the same band in cycles/pixel with and without padding."""
    c = n // 2
    y, x = np.mgrid[:n, :n]
    H = np.ones((n, n))
    d0 = D0 * scale
    for pr, pc in centres:
        r = c + (pr - N // 2) * scale                   # same frequency on the padded grid
        q = c + (pc - N // 2) * scale
        for qr, qc in ((r, q), (2 * c - r, 2 * c - q)):
            D = np.hypot(y - qr, x - qc)
            H *= (D > d0).astype(float) if kind == 'ideal' else 1 - np.exp(-D ** 2 / (2 * d0 ** 2))
    return H


def lowpass_mask(sigma, n=N, scale=1.0):
    """Baseline: global Gaussian low-pass H = exp(-D^2 / (2 sigma^2)), D = distance to DC."""
    c = n // 2
    y, x = np.mgrid[:n, :n]
    s = sigma * scale
    return np.exp(-np.hypot(y - c, x - c) ** 2 / (2 * s ** 2))


# ----------------------------------------------------------------------------- Eq. (5)
def pad(img, mode):
    """'none' -> img; 'mirror' -> symmetric extension to 2N x 2N (continuous at the seams);
    'zero' -> mean-removed image in the top-left of a 2N x 2N zero array."""
    if mode == 'none':
        return img
    n = img.shape[0]
    if mode == 'mirror':
        return np.pad(img, ((0, n), (0, n)), mode='symmetric')
    if mode == 'zero':
        return np.pad(img - img.mean(), ((0, n), (0, n)))
    raise ValueError(mode)


def apply_filter(img, H, mode='none'):
    """Linear operator  P(img) = crop( Re F^-1[ H * fftshift(FFT(pad(img))) ] ),  NOT clipped.
    Because P is linear, P(g) = P(f) + P(g - f): output = filtered image + residual interference."""
    n = img.shape[0]
    out = np.real(np.fft.ifft2(np.fft.ifftshift(H * spectrum(pad(img, mode)))))
    if mode == 'none':
        return out
    out = out[:n, :n]
    return out + img.mean() if mode == 'zero' else out


# ----------------------------------------------------------------------------- metrics
def mse(a, b):
    return float(np.mean((a - b) ** 2))


def psnr(ref, img):
    """PSNR = 10 log10(1 / MSE) for data range 1; img is clipped to [0, 1] first."""
    return 10 * np.log10(1.0 / mse(ref, np.clip(img, 0, 1)))


def ssim(ref, img):
    return float(structural_similarity(ref, np.clip(img, 0, 1), data_range=1.0))


def rie(f, g, H, mode='none'):
    """Residual interference energy ||P(g - f)||^2 / ||g - f||^2 (before clipping).
    Without padding this equals sum |H|^2 |G-F|^2 / sum |G-F|^2 over ALL bins (Parseval),
    the definition in the proposal; with padding it is the same quantity measured in space."""
    i = g - f
    return float(np.sum(apply_filter(i, H, mode) ** 2) / np.sum(i ** 2))


def detail_psnr(f, H, mode='none'):
    """Detail loss: PSNR(f, P(f)) -- the same filter applied to the CLEAN image."""
    return psnr(f, apply_filter(f, H, mode))


# ----------------------------------------------------------------------------- one run
def evaluate(f, tone_list, method, D0=5, mode='none', K=None, sigma=None):
    """Corrupt f, filter, score. method in {'none', 'lowpass', 'ideal', 'gauss',
    'ideal_true', 'gauss_true'} ('*_true' = notches at the TRUE tone frequencies)."""
    n = f.shape[0]
    g = corrupt(f, tone_list)
    S = spectrum(g)
    M = 2 * n if mode != 'none' else n
    scale = M / n
    peaks = detect(S, K=K) if method in ('ideal', 'gauss') else []
    if method == 'none':
        H = np.ones((M, M))
    elif method == 'lowpass':
        H = lowpass_mask(sigma, M, scale)
    elif method in ('ideal', 'gauss'):
        H = notch_mask(peaks, D0, method, M, scale)
    else:
        H = notch_mask(true_centres(tone_list, n), D0, method.split('_')[0], M, scale)
    raw = apply_filter(g, H, mode)
    fh = np.clip(raw, 0, 1)
    return dict(g=g, S=S, H=H, peaks=peaks, raw=raw, fh=fh,
                detail_err=apply_filter(f, H, mode) - f,      # F^-1[(H-1)F]
                resid=apply_filter(g - f, H, mode),           # F^-1[H(G-F)]
                p_in=psnr(f, g), p_out=psnr(f, fh), gain=psnr(f, fh) - psnr(f, g),
                ssim=ssim(f, fh), rie=rie(f, g, H, mode), dpsnr=detail_psnr(f, H, mode),
                det=detection_count(peaks, tone_list, n), n_peaks=len(peaks))
