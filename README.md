# EHB472E Project 12 — Periodic interference removal (Week 2 prototype)

Istanbul Technical University, EHB472E Digital Image Processing, Fall 2026.
Team: Kerem Kırıcı (040220221), Seyit Savaş (040220262).

Synthetic sinusoidal interference is added to clean `skimage.data` images, the tones are found as
peaks of the log-magnitude spectrum (threshold-based number of notches K), and an ideal or a
Gaussian notch-reject filter removes them. Only the three DEVELOPMENT images (cell, brick, coffee)
are evaluated in Week 2. The eight held-out test images are not touched before Week 3.

## Files
| File | What it does |
|---|---|
| `code/notchlib.py` | The pipeline: image loading, tone generator, direct DFT, peak detector, notch / low-pass masks, padding, metrics, `evaluate()` |
| `code/experiments.py` | Prints every number in the Week 2 report (sections A–I) |
| `code/figures.py` | Draws every report figure into `fig/` and saves all key stages into `stages/` |

## Reproduce (about 3 minutes on a laptop)
```bash
python3 -m pip install -r requirements.txt
cd code
python3 experiments.py | tee ../results/results.txt   # all tables (sections A-I)
python3 figures.py     | tee ../results/figures_log.txt # fig/*.pdf, stages/*.png
```
Run the scripts from the `code` folder; all paths are relative to it. The images ship with scikit-image,
so no download is needed. Nothing is random except the DFT check (seed 0).

Tested with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, scikit-image 0.26.0, Matplotlib 3.11.2.

## Fixed settings
N = 256, DC exclusion radius 6, suppression neighbourhood 4, background median window 31,
prominence threshold τ = 3.0, at most 8 notch pairs, notch radius D0 = 5 (preferred; 3 and 8 also tested).

## Credits
Images: scikit-image `skimage.data` (CC0 / public domain; coins and immunohistochemistry: "no known
copyright restrictions"). External code: NumPy (FFT), SciPy (`median_filter`, `maximum_filter`),
scikit-image (loading, grayscale, resize, SSIM), Matplotlib (figures).
AI assistance: Claude (Anthropic) helped plan, write and check the code and the report; the team reviewed
and ran everything.
