# P / local-sum / prediction-mode sweep

Sweeps P = 1..10 × 4 local sums × full/reduced prediction (80 configurations per image) on HYPSO-1 L1a
images. Every other parameter stays at the Vorhaug (2024) flight configuration, Table 3.1. The baseline
(P=3, narrow column, reduced) is one of the 80 configurations.

## Files

- `p_sweep.py`: P / local-sum / mode sweep, plus the shared code (image readers, header, engines, verification).
- `vmax_sweep.py`: ν_max sweep (weight adaptation) at several A* values. It needs `p_sweep.py` and `fast_engine.py` in this folder.
- `fig413_sweep.py`: Green Book Figure 4-13 study, a (φ', ψ') grid at several added-noise levels shown as expansion heatmaps.
- `adapt_sweep.py`: initial-adaptation studies: `--study vmin` (Figure 4-10), `--study tinc` (Figure 4-11), `--study fig48` (Figure 4-8).
- `quant_sweep.py`: quantization study, Stage A (uniform absolute/relative limits, equal-rate comparison).
- `make_regions.py`: sea/land/cloud/shoreline masks and C1/C2 windows from the dataset labels, for `quant_sweep.py`.
- `fast_engine.py`: the model's predictor and hybrid encoder as one compiled (Numba) loop.
  `--verify` checks it bit for bit against the unmodified model in `ccsds123_i2_hlm/`.

## Setup (from the repository root)

```
pip install -r requirements.txt
pip install matplotlib netCDF4 numba psutil
```

## Run (from the repository root)

```
python tools/p_sweep/p_sweep.py --model-dir . --images data --verify --dry-run
python tools/p_sweep/p_sweep.py --model-dir . --images data --verify --out results/p_sweep
```

- `--images data` reads every `.nc` file in `data/`. It uses `products/dn` (raw uint16 counts, lines × samples × bands).
- `--center-crop 256x256` or `--crop Y0:Y1,X0:X1` runs on a crop instead of the full image.
- `--lossless` switches both the sweep and the baseline to lossless.
- `--plot-only --out results/p_sweep` redraws the plots from existing results.
- An interrupted run continues where it stopped when the same command is run again.

## Outputs (in `--out`)

- `results.csv`: one row per run.
- `rate_vs_P_*.png/.pdf`: bits/sample against P per image and the mean, with the baseline marked.
- `delta_vs_baseline_*.png/.pdf`: mean % change against the baseline.
- `summary_*.md`: best configuration per image, and the best single configuration across all images.

## ν_max sweep

```
python tools/p_sweep/vmax_sweep.py --model-dir . --images data --verify --out results/vmax_sweep
```

Defaults:
- ν_max = -1..9 at A* = 0 (lossless), 2, 4 and 8, with no relative limit.
- ν_min = -1, t_inc = 2^11.
- P=3, wide neighbor, full; everything else as in Vorhaug 2024.

Options: `--vmax`, `--abs-error`, `--rel-error R`, `--vmin`, `--tinc`, `--omega`, `--P`, `--local-sum`, `--mode`, and the crop options.

Plots: rate change against ν_max relative to ν_max = 4 (`vmax_delta_*`), bits/sample (`vmax_rate_*`) and PSNR (`vmax_psnr_*`).

## Figure 4-13 study

```
python tools/p_sweep/fig413_sweep.py --model-dir . --images data --center-crop 512x300 --bands 0:64 --dry-run
python tools/p_sweep/fig413_sweep.py --model-dir . --images data --center-crop 512x300 --bands 0:64 --verify --out results/fig413
```

Book settings (CCSDS 120.2-G-2, Figure 4-13):
- σ = 0, 25, 50, 100, 200, 400 of added Gaussian noise
- A* = 40, P = 2, Θ = 4, Ω = 19
- φ = ψ = 0 in the first band

Settings the figure does not state, chosen here:
- ν_min = -1, ν_max = 3: the book's values for the companion Figure 4-14 experiment
- t_inc = 2^6: the Annex C default
- wide neighbor, full: the best predictor for HYPSO in the P sweep

The full φ × ψ grid is 256 runs per image, noise level and A*. Use a crop and/or a coarser grid (`--phi 0 2 4 ... --psi 0 2 4 ...`); `--dry-run` prints the run count.

## ν_min and t_inc studies (Green Book Figures 4-8, 4-10, 4-11)

```
python tools/p_sweep/adapt_sweep.py --study vmin  --model-dir . --images data --verify --out results/adapt_vmin
python tools/p_sweep/adapt_sweep.py --study tinc  --model-dir . --images data --verify --out results/adapt_tinc
python tools/p_sweep/adapt_sweep.py --study fig48 --model-dir . --images data --verify --out results/adapt_fig48
```

Book defaults:
- φ curves 0..5, with ν_max = 7 − 2^(3−Θ)φ
- Θ = 3, ψ = 2^Θ − 1
- A* = 0, 3, 20
- t_inc = 2^6 in the ν_min study; ν_min = −1 in the t_inc study

HYPSO predictor defaults: P = 3, wide neighbor, full.

Options:
- `--vmax N` holds ν_max fixed instead of using the rule.
- `--tinc 2048` runs the ν_min study with your HYPSO t_inc.
- `--center-crop 64x64` shows the "few samples per band" regime.

## Weight exponent offsets ζ (extends Green Book sec. 4.2.3, Table 4-1)

`zeta_sweep.py` tests per-band weight exponent offsets on HYPSO. It needs the
`p_sweep.py` that comes with it (its `make_header` now writes the offset table
into the header); `fast_engine.py` is unchanged.

```
python tools/p_sweep/zeta_sweep.py --model-dir . --images data --dry-run
python tools/p_sweep/zeta_sweep.py --model-dir . --images data --stages diag --out results/zeta
python tools/p_sweep/zeta_sweep.py --model-dir . --images data --verify --out results/zeta
python tools/p_sweep/zeta_sweep.py --plot-only --out results/zeta
```

Stages (default all, each resumes from `results.csv`):
- `diag`: per-band RMS of the central local difference, no compression. A spread
  across bands under about ×2 means offsets have little to correct.
- `rule`: ζ_z = round(α·log2(a_z / geometric mean)), α = 0, 0.5, 1, 1.5.
- `search`: one ζ per band, coordinate descent over bands, 2 passes, on a centred
  256×256 crop, then validated on the whole image. `--split` searches the
  directional and spectral offsets separately.
- `transfer`: leave-one-out tables built from the other images only.

Default profile: P = 3, wide neighbor, full, Θ = 3, φ = 4, ψ = 7, ν = −1..3,
t_inc = 2^6, A* = 0, 3, 20. One output folder holds one profile.

Cost: the rule stage is 72 full-image encodes. The search is about 8 × 120 = 960
crop encodes per pass for each image and A*; reduce with `--search-images`,
`--search-abs-error` or `--search-values -2 -1 0 1 2`.

## Segmentation and custom weight initialisation (extends Green Book sec. 4.2.6)

`segment_sweep.py` cuts each image into independent segments of H lines (each a
complete compressed image with its own header) and measures what that costs and
how much custom initial weights win back. It needs the `fast_engine.py` (version 3,
custom weights + final-weight export) and `p_sweep.py` that come with it, and Numba.

```
python tools/p_sweep/segment_sweep.py --model-dir . --images data --dry-run
python tools/p_sweep/segment_sweep.py --model-dir . --images data --verify --out results/segment
python tools/p_sweep/segment_sweep.py --model-dir . --images data --stages train transfer --out results/segment
python tools/p_sweep/segment_sweep.py --model-dir . --images data --from lisbon --out results/segment
python tools/p_sweep/segment_sweep.py --plot-only --out results/segment
```

Initialisation methods (`--methods`, default `default prev mission oracle`):
- `default`: standard default weights in every segment.
- `prev`: each segment starts from the previous segment's final weights (table in its header).
- `mission`: fixed table = mean final weights of the other images (not in the header).
- `mission+prev`: first segment mission, then prev.
- `oracle`: the image's own whole-image weights; the ceiling, not usable in practice.
- `--from NAME`: every segment starts from image NAME's whole-image weights.

Stages: `train` (whole images and their halves, default weights, saves final
weights), `segment` (heights `--heights 4 8 ... 256` plus the whole image),
`transfer` (every image started from every other image's weights, whole images;
`--transfer-heights` adds segment heights).

Custom-started segments use ν_min from `--custom-vmin` (default −1 and ν_max) and
Q from `--q` (default ⌊Ω/2⌋; several values give the Q sweep, `seg_q.png`).
`--table-in-header` also counts the mission/oracle/from tables in every header.
Default HYPSO profile and A* = 0, 3, 20 as in `zeta_sweep.py`.

Six full HYPSO images: about 1,150 runs, roughly 4 CPU hours.

## Quantization study, Stage A: uniform limits (plan revision 2, Green Book Figs. 4-24 to 4-29)

`quant_sweep.py` runs Stage A of the quantization study plan on full native cubes:
the eight-run pilot with its checks, the 16-profile grid on the development
captures, and the equal-rate comparison. It needs `fast_engine.py` version 4 (adds
the decoded cube and error-limit statistics), the `p_sweep.py` that came with the
zeta/segmentation scripts, and Numba.

```
python tools/p_sweep/quant_sweep.py --model-dir . --images data --dry-run
python tools/p_sweep/quant_sweep.py --model-dir . --images data --stages quicklook --out results/quant
python tools/p_sweep/quant_sweep.py --model-dir . --images data --verify --stages pilot --out results/quant
python tools/p_sweep/quant_sweep.py --model-dir . --images data --windows windows.json --out results/quant
python tools/p_sweep/quant_sweep.py --plot-only --out results/quant
```

- `pilot`: LL, A3, R32, A3_R32 on Lisbon and Bangladesh. Checks the header mode, that
  LL and A3 give exactly the bits of the earlier full-image runs, that no sample breaks
  |e| <= m, and what the relative limit does (share with m = 0, which limit binds; and,
  from the lossless run's predicted values, m for every R* before the grid runs). Stops
  if a check fails (`--ignore-pilot-checks` to go on anyway).
- `grid`: LL; A* = 1 3 7 15; R* = 16 32 64 128 256; A* = 3 7 15 x R* = 32 128 on
  Lisbon, Bangladesh, Santarém (`--captures`, `--abs`, `--rel`, `--both-abs`, `--both-rel`).
- `match`: for each capture and anchor (A3, A7) the relative-only R* and the A*=15 + R*
  with the same rate (+-2 %), by bisection over R*.
- `quicklook` (optional): RGB quicklooks with C0 and a coordinate grid, to choose C1.

### Analysis regions from the dataset labels (`make_regions.py`)

The 2022 captures come with sea/land/cloud labels (HYPSO-1 Sea-Land-Cloud Labeled
Dataset, doi:10.18710/ZR0MVS; uint8, 956 x 684, 0 sea, 1 land, 2 cloud). `make_regions.py`
turns them into the `--masks` and `--windows` inputs, with a fixed rule on the labels
only, so no window is picked by looking at compression results:

- masks `<capture>__{sea,land,cloud,shoreline}.npy` (shoreline = sea or land pixels
  within 3 px of the other class; empty classes skipped);
- C1 = most shoreline pixels with >= 20 % sea, >= 20 % land, <= 5 % cloud;
  C2 = open water, highest sea share (>= 90 %, <= 5 % cloud); both start at line >= 32
  and avoid C0 (and C1) where possible.

With `--images` it first checks the labels' orientation against the cubes as
`quant_sweep.py` reads them: the correlation of "not sea" with log(NIR 770-800 nm /
green 540-570 nm), for the labels as stored and each flip, per capture and on average.
It stops if the labels as stored are not the clear best (`--orientation auto` applies
the clear best; or name one, e.g. `fliplr`).

```
python tools/p_sweep/make_regions.py --labels HYPSO_scene_labels_and_PNGs.zip --images data --out results/regions
python tools/p_sweep/quant_sweep.py --model-dir . --images data --windows results/regions/windows.json --masks results/regions/masks --out results/quant
```

Outputs: `windows.json`, `masks/`, `regions_summary.csv` (class shares of the image and
of each window), `regions_info.json` (rule and orientation scores), `regions_overlay.png`
(the cube's quicklook with sea, shoreline and windows). Masks and windows are in the
full-image frame: do not combine them with `--crop` or `--center-crop`.

Metrics against the original DN, whole image, per band and per region (C0 centre
256 x 256, C1 from `--windows`, masks from `--masks`): bias, RMSE, max |e|, p95/p99 |e|,
RRMSE, spectral angle (median, p95), m statistics; 400-800 nm scored separately when the
file has wavelengths. Decoded cubes and compressed files are kept for the pilot runs
(`--save-recon`). Three development captures: 48 grid runs plus about 100 matching
encodes, each about 10-15 s on one worker.

## Quantization study, Stage B: error limits by wavelength (plan revision 2; Green Book 3.2.4.1, 6.4, 4.2.7.1)

`band_sweep.py` gives each band its own absolute limit A_z (and optionally relative limit
r_z) with the standard's band-dependent error limits (CCSDS 123.0-B-2 4.8.2.1), and judges
each table against uniform limits at the same rate. Same predictor, cubes, windows and
masks as Stage A; decoded value s'. Needs `fast_engine.py` version 5 (bits per band) and
the `p_sweep.py` / `quant_sweep.py` that came with it (band tables in the header).

```
python tools/p_sweep/band_sweep.py --model-dir . --images data --masks results/regions/masks --tinc 2048 --weak-edge 3 --stages diagnose --out results/quant_b --workers 12
python tools/p_sweep/band_sweep.py --model-dir . --images data --windows results/regions/windows.json --masks results/regions/masks --tinc 2048 --weak-edge 3 --verify --stage-a results/quant --out results/quant_b --workers 12
python tools/p_sweep/band_sweep.py --plot-only --out results/quant_b --stage-a results/quant
```

- `diagnose`: per capture and band: signal percentiles, saturated share (plateau at the
  cube's maximum, or `--sat-dn`), a noise proxy (robust spread of neighbour differences in
  the 'sea' mask, the smaller of across- and along-track) and SNR proxies over the sea and
  over the whole image. `band_stats.csv`, `band_diagnostics.png`. A proxy, not a noise
  calibration.
- Band map (`band_map.csv`, frozen: a change needs `--refresh` or a new `--out`):
  protected = the band nearest each `--protect-nm` (default 490 560) and
  `--protect-neighbors` (1) on each side; weak only with evidence: `--weak-edge N` (N
  shortest and N longest bands; 3 = the channels Justo et al. 2023 leave out as noisy),
  `--weak-nm LO:HI` with `--weak-evidence`, `--weak-rule snr:F` (whole-image SNR proxy);
  ordinary = the rest.
- Profiles: references LL A1 A3 A7 A15; W tables `--tables W1=1/3/7 W2=3/7/15`
  (protected/ordinary/weak) crossed with `--table-rel 0 32 128`; noise-proxy tables
  `--noise-budgets 3 7` (A_z proportional to the noise proxy, scaled so the log2 rule
  predicts the rate of uniform A3 / A7); optional `--rz 16/32/64` (r_z by class, alone and
  with A7).
- Measured on top of Stage A: bits per band (`bandbits/`), RMSE / RRMSE / max error per
  class (image and sea), and the change of the 490/560 nm band ratio over the sea
  (`--ratio-nm`). `band_summary.md` compares every table with the uniform-absolute curve
  interpolated at the table's rate; `--stage-a` overlays the Stage A relative-only curve
  (same predictor only).

Three development captures, default profiles: 39 encodes (45 with `--rz`), each about
10-15 s on one worker.

## Quantization study, Stages C and D: frozen profiles on held-out captures (`transfer_sweep.py`)

`freeze` writes `frozen_profiles.json`: LL, A3 and your chosen relative-only, combined uniform
and wavelength profile, with every table stored by wavelength, the band map, the predictor
settings and the development results. `run` encodes the held-out captures with exactly those
profiles (tables mapped to each capture's wavelengths, `mapping.csv`), adds 'valid' and
'saturated' masks from a saturation plateau, and saves per-block statistics; `report` compares
each profile with A3 on the held-out captures (95 % block bootstrap, 64 × 64 blocks) next to the
development captures, ranks per region, and the pass checks.

```
python tools/p_sweep/transfer_sweep.py --stages freeze --stage-a results/quant --stage-b results/quant_b --relative R32 --combined A3_R128 --wavelength W1 --frozen results/frozen_profiles.json
python tools/p_sweep/transfer_sweep.py --model-dir . --images data --frozen results/frozen_profiles.json --captures doha finnmark --masks results/regions/masks --windows results/regions/windows.json --verify --out results/transfer_c --workers 12
python tools/p_sweep/transfer_sweep.py --model-dir . --images data --frozen results/frozen_profiles.json --captures adelaide --crop 0:500,: --verify --out results/transfer_d --workers 12
```

## Study 16: entropy coders (`coder_sweep.py`, `coders.py`; Green Book 4.3)

One predictor run per capture and quantizer profile (fast engine v6 returns the mapped
quantizer indices), then every coder setting costed exactly from them by `coders.py`:
hybrid (γ*, U_max, γ0, order), sample-adaptive (γ*, U_max, γ0, K) and block-adaptive
(J × BIL/BSQ/BIP). `--verify` compares `coders.py` with the model's own three encoders.
Settings are chosen on the development captures and checked on Doha and Finnmark.

```
python tools/p_sweep/coder_sweep.py --model-dir . --images data --verify --frozen results/frozen_profiles.json --out results/coders --workers 12
```

## Study 17: candidates against the flight configuration (`final_compare.py`)

The Vorhaug (2024) flight profile and the candidate profiles on the same full cubes, quantizer
profiles and rate accounting; saving per capture against the baseline.

```
python tools/p_sweep/final_compare.py --model-dir . --images data --predictors vorhaug h1qbase final=h1qbase:gamma_star=6 --frozen results/frozen_profiles.json --verify --out results/final --workers 12
```

## Class check: best predictor setting for water, land and cloud (`class_sweep.py`)

Cuts one class-pure window per class (sea, land, cloud) from each capture's label masks
(highest class share, same size for all classes of a capture, at least 95 % pure), compresses
each window as its own image and sweeps one predictor setting around a base profile. The
summary gives the best value per class, what per-class settings would save against one common
value per capture, and how that compares with tuning per capture.

```
python tools/p_sweep/class_sweep.py --model-dir . --images data --masks results/regions/masks --param P --values 0-15 --verify --out results/class_P --workers 12
python tools/p_sweep/class_sweep.py --model-dir . --images data --masks results/regions/masks --param structure --verify --out results/class_structure --workers 12
```
Other settings: `--param vmax --values 0-9`, `--param tinc --values 16,64,256,1024,2048`,
`--param phi --values 0-7`, `--param vmin --values=-6-2`; `--base vorhaug` or `nbr=vorhaug:...`.
The label class "cloud" is cloud or overexposed (sun glint counts). Only Lisbon and Finnmark
have cloud windows at 95 %; Adelaide has no usable labels.

## Tile check: one profile vs class tiles (`tile_compare.py`)

Splits each capture into square tiles (256, 128, 64 pixels; edge tiles keep their size), labels
every tile with its majority class from the masks and compresses each tile as its own image.
Compares the whole image with one profile (`--base`, default h1qbase) against tiles with that
profile (cost of splitting), tiles with the profile of their class (the class idea) and tiles
with whichever profile is smallest (upper bound). Class profiles are picked automatically from
`class_sweep.py` folders (`--from`): per setting and class, the value with the lowest mean rate
above best. Headers and padding of every tile are counted.

```
python tools/p_sweep/tile_compare.py --model-dir . --images data --masks results/regions/masks --from results/class_P results/class_P256 results/class_structure results/class_structure256 results/class_vmax results/class_vmax256 results/class_vmin results/class_vmin256 results/class_tinc results/class_tinc256 results/class_phi results/class_phi256 results/class_psi results/class_psi256 --verify --out results/tiles --workers 12
```
Outputs `tile_summary.md` (class profiles, rate per variant, splitting cost / class gain / net,
quality check, tile counts) and `tile_B.png`. About 9,000 encodes for five captures.

## Decode check (`ccsds_decode.py`)

Decodes compressed files without the original image: the header is read by the model's own
reader (and written back to check it), the hybrid coder is decoded backwards by new code
(the tail gives the final accumulators and flush words; each rescaling bit lets the
accumulators run back, and they must arrive at their start values), and the fast engine's
predictor runs on the decoded values. Shows that the stream alone gives the reported s′. Not
independent of the predictor arithmetic: an external decoder remains the stronger check.

```
python tools/p_sweep/transfer_sweep.py ... --save-recon --out results/transfer_c --workers 12
python tools/p_sweep/ccsds_decode.py --model-dir . --results results/transfer_c
```
About 20 s per full cube. Writes `decode_check.json` in that folder; the summaries pick it up.
