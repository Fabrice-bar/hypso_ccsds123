# HYPSO scene study

The script searches for one CCSDS 123 profile per available class and one common profile. It tests whether switching between them saves bits on new regions or new acquisitions. Every pixel, including cloud, contributes to the full-image comparison.

## Quick start

Run the commands below from the root of [hypso_ccsds123](https://github.com/Fabrice-bar/hypso_ccsds123) on the updated `main` branch. If you already have the repository on `main`, run `git pull --ff-only` to get the study scripts. Use the existing v3 Python environment, Python 3.10 or newer and fast_engine v6 or later. The add-on leaves the repository's original programs and the input data unchanged. If the add-on is elsewhere, run its entry point by path and specify `--model-dir` with the repository root.

Install any missing packages in the virtual environment. If the v3 environment already has all five dependencies, skip installation.

```sh
python -m pip install -r requirements_scene.txt
python hypso_scene_anneal.py --self-test
```

Put each original `*-l1a.nc` cube and its corresponding `*-slc-labels.bin` mask under `data`. Folders are searched recursively. If you have the five NetCDF files, the first command below downloads just their missing binary masks. Omit it if the masks are present. Add `--include-cubes` to fetch or verify both file types. The downloader checks each requested file against the DataverseNO catalog and refuses to overwrite a conflicting file.

```sh
python fetch_scene_data.py --out data --five
python hypso_scene_anneal.py --images data --five --inspect --out results/scene_inspect
python -u hypso_scene_anneal.py --images data --five --mode within --abs-error 10 --workers 8 --verify --rescore-all --out results/scene_within
```

Open the inspection previews first to check label orientation. The five captures are Bangladesh (26 Oct), Doha (12 Sep), Finnmark (6 Jul), Lisbon (22 Sep) and Santarem (24 Sep), all from 2022. The selector checks the exact timestamps in `fetch_scene_data.py`. Use a new output directory for each experiment.

## Test transfer to a different image

This is the more relevant test if profiles need to be chosen before a future acquisition. The flag `--rescore-all` ranks the short list on all training tiles. It is recommended after the pilot showed sensitivity to small training samples.

```sh
python -u hypso_scene_anneal.py --images data --five --mode loo --abs-error 10 --workers 8 --verify --rescore-all --out results/scene_loo
```

| Mode | Training | Evaluation |
| --- | --- | --- |
| `within` | Separate searches per acquisition | Spatially separated area in that same image |
| `pooled` | One shared set from the training areas in all images | Held-out area in each image |
| `loo` | All other acquisitions, repeated for each test image | All complete tiles in the excluded acquisition |

### Use a previous full-image SA winner

Point `--whole-sa` at the original full-image Hybrid run's `best_sa.json`. For example, from the repository root with the five data pairs and a saved A=3 run, use

```sh
python -u hypso_scene_anneal.py --images data --five --mode loo --abs-error 3 --budget 750 --seeds 11 22 33 44 --workers 12 --train-per-class 6 --rescore-all --verify --whole-sa results/sa_full_A3_5000/best_sa.json --out results/scene_A3_loo_60k
```

The script checks the error bound, preserves the archived X (including theta) and encodes each complete cube with the archived profile and Hybrid encoder before starting the search. It records per-image bit counts and the profile in `whole_reference.json`. To reproduce a run on the same images, add `--expect-whole-bps` followed by the **unrounded** `mean_bps` from the original record. The script stops before training if the arithmetic mean differs by more than 1e-10 bits/sample. Inspection alone skips encoding. Omit `--no-full` when supplying a reference.

The example schedules 5 folds × 4 targets × 4 seeds × 750 slots = 60,000 proposals including calibration and initial profiles. This is a fixed search budget. Runtime depends on the hardware and cache hits. The archived winner is used only for comparison. If it was selected on all five images, it has seen the test image in each fold. Use the separate fold comparison to assess transfer to unseen images.

| Column in `full.csv` | What it measures with `--whole-sa` |
| --- | --- |
| `whole_bps` | One stream using the archived SA winner |
| `fold_whole_bps` | One stream using the common profile selected on the four training images' tiles |
| `tiled_bps` | Independent tiles using that same common profile |
| `adaptive_bps` | Independent tiles using class profiles with the common profile as fallback |
| `saving_vs_whole_pct` | Adaptive savings against the archived winner |
| `saving_vs_fold_whole_pct` | Adaptive savings against the fold's single stream |
| `saving_vs_tiled_pct` | Savings from switching profiles with the tiling held fixed |

For the pooled results, see `scores.full` in `COMPLETE.json`. The corresponding savings fields are `vs_whole_pct`, `vs_fold_whole_pct` and `vs_tiled_pct`.

## Add images

Omit `--five` to include every matching acquisition. One folder or several can follow `--images`. Supply `--masks labels` to search a separate mask folder. Missing or duplicate matches trigger an error unless `--skip-unlabeled` explicitly skips missing masks in directory mode. The following optional example adds Fagradalsfjall and Christchurch to the original set.

```sh
python fetch_scene_data.py --list
python fetch_scene_data.py --out data --scenes 5 127 --include-cubes
python hypso_scene_anneal.py --images data --skip-unlabeled --mode loo --inspect --out results/scene_expanded_check
python -u hypso_scene_anneal.py --images data --skip-unlabeled --mode loo --workers 8 --rescore-all --out results/scene_expanded
```

For an exact selection or new naming convention, supply `--pairs my_scenes.csv` instead of directory selectors. Paths are relative to that CSV. A minimal example is

```csv
scene,cube,mask
lisbon,data/lisbon_2022-09-22T10-55-19Z-l1a.nc,data/lisbon_2022-09-22T10-55-19Z-slc-labels.bin
other,data/other.npy,labels/other.npy
```

NetCDF input uses the unscaled unsigned `products/dn` variable and its named dimensions. An alternative is a uint16 NumPy cube in (lines, samples, bands) order. Provide a registered class mask per image. The code uses these labels directly and does not train a classifier. A mask is a uint8 binary raster, one byte per pixel in native line order, or a two-dimensional integer NumPy array. Codes are 0 for water, 1 for land, 2 for cloud or overexposure and 255 for unknown. Use `--mask-codes 1 2 3` for a different mapping and `--mask-layout xy` only for masks stored transposed. Verify the preview for every new source.

## What the search measures

1. Split each cube into independent spatial tiles with every spectral band. A full tile defaults to 64 × 64. At least 95% of pixels must agree on a class. A pixel is flagged if any band is at least 35,013 DN, a pilot threshold for these binned HYPSO data. If more than 1% of a tile is flagged, it joins the mixed group. Use `--saturation-dn 65536` to disable this heuristic. Unknown pixels count against purity. Edge tiles and unavailable classes use the common profile. Singleton edge strips are merged with the previous tile. No sample is discarded in full-image accounting.
2. The spatial modes select a straight cut using label support and proximity to a 40% test share. A one-tile guard separates training and testing. No compression rate enters the cut. By default, search uses at most two spatially spread training tiles per class per image, including mixed tiles for the common profile. Within an image, common-profile class weights equal their training-area fractions. Contributing images receive equal total weight for each target. The holdout is never used to choose a profile.
3. Simulated annealing minimizes bits per sample. The v3 variables are P, prediction mode, local sum, nu_min, nu_max, t_inc, omega, phi and psi. Theta stays at 4. Psi is zero for `--abs-error 0`. The driver imports v3 proposals, validity checks, and equivalence keys. Each chain starts at the v3 reference, calibrates a temperature from proposal costs and cools geometrically to 1% of its initial temperature. No separate random search, reheats, early stopping or post-search sweeps run here. The best score found is a candidate, with no guarantee of a global optimum.
4. Every proposed predictor produces one set of mapped indices. Compare the Hybrid, Sample-Adaptive and Block-Adaptive entropy coders on those same indices, and minimize over the three rates. Each selected profile has one fixed encoder. The Hybrid payload comes from the fast engine. The other two use exact code-length counters. All include their own model header and 64-bit alignment. The code checks the maximum encoder-side reconstruction error. It records neither SAM nor RMSE. It measures compression size only, with no decoding, throughput or FPGA resource test.
5. The reference plus each chain's best candidate form a common shortlist. Every target, including the global one, can choose any finalist. By default, the search sample determines the winner. With `--rescore-all` the whole training area determines the winner. This extra step can change every profile without sampling more X values.
6. Compare frozen profiles on the same unseen tiles. The full-image test compares one global stream, independent tiles with that same global profile, and tiles routed by class. By default the single stream uses the global winner from tile training. The optional `--whole-sa` comparison adds a second single stream using an archived winner. Within and pooled full-image rates include training and guard areas. Leave-one-out excludes the entire evaluated acquisition from the fold's training.

The fixed settings are unsigned 16-bit DN, BIL, R = 64, eight-byte output words, default weights, no offsets and constant absolute error. The coder settings include U_max = 18, gamma_star = 6, gamma_0 = 1, Hybrid initial accumulator 8, sample K = 0, and block J = 32 with unrestricted options and a 4,096 reference interval. These internal coder parameters are held fixed. See `manifest.json` for exact settings, input hashes and source hashes.

### Rate accounting

Positive savings mean fewer bits. Pooled savings are 100 × (reference bits − candidate bits) / reference bits after summing over images. Plots labeled as image means give each contributing image equal weight. Results can differ if images have different test sizes or rates. The class plots omit missing combinations.

Validation compares independent stream lengths without external framing. Full-image totals for both tiled methods add 32 framing bits per tile. The adaptive method assumes no separate mask transmission because the decoder receives each stream's header in a fixed spatial order. Adjust `--frame-bits` and `--route-bits` for another framing protocol. Generating the class labels onboard and other packet overhead are outside the study.

### Scaling and restarting

The default `--budget 48 --seeds 11 22` means 96 proposal slots per target per fold, including the reference and up to eight calibration proposals per seed. Slots are distinct from physical predictor calls. The original five have 16 within-image targets or 20 leave-one-out targets. Use `--inspect` to print the total before a run. Try increasing `--train-per-class` and the number of independent acquisitions before running a large search. For a longer study, `--budget 1000 --seeds 11 22 33 44 55` uses 5,000 slots **per target per fold**. Set `--workers` according to available CPU and memory.

- `--tile 128` changes the tile size. Check `coverage.csv` because the cloud class may disappear.
- `--purity 0.90` changes the purity threshold. `--gap` controls spatial separation. `--split-seed` changes deterministic tile sampling.
- `--test-per-class N` caps the test tiles per group and image. Zero uses all. `--no-full` skips the separate end-to-end comparison. `--no-plots` skips all plotting.
- `--scratch-dir PATH` selects an existing temporary location. The five uint16 snapshots need about 0.79 GB in total. They are normally removed on exit. Workers share read-only snapshots. Successful runs remove their SQLite checkpoints unless `--keep-checkpoints` is set.
- After an interruption, repeat the command with `--resume`. The program checks the manifest and replays the chains using saved costs. A completed output folder cannot be reused for a fresh study.
- To re-rank an existing compatible search, repeat the original settings with `--reuse-search results/original --rescore-all` and a fresh `--out`. This reuses proposals and remeasures the finalists. Only reuse trusted logs.
- `python hypso_scene_anneal.py --report-only --out results/scene_loo` regenerates summary plots from saved tables. The label previews require input images and are made during inspection or a run.

## Reading the results

| File | Read it for |
| --- | --- |
| `profiles.csv` and `profiles.json` | The exact winning X and encoder by target, training support and all encoder rates |
| `coverage.csv`, `tiles.csv` and `previews/` | Class support, mask registration, purity and spatial separation |
| `search.csv`, `finalists.csv` and `convergence.png` | Annealing trajectories, stepwise best scores and finalist ranking |
| `class_gains.png` and `heldout.csv` | Each scene's matched class gains and all profile/class combinations |
| `cross_validation.png` and `encoder_comparison.png` | Transfer between classes and coder comparisons for the same predictor |
| `validation.csv`, `validation_tiles.csv` and `encoders.csv` | Paired holdout rates and a fixed-encoder comparison |
| `full.csv`, `full_image.png` and `tile_rates.csv` | Whole vs tiled cost, including edge strips and overhead |
| `compression_gain_map.png` | Where adaptive tiles help or hurt relative to tiled global |
| `COMPLETE.json` | Pooled and per-scene means, maximum error and work counters |

## Checks and data attribution

Run these in the repository root. The first uses synthetic inputs. The second exercises the command line with artificial cubes, partial edge tiles, cached resume, finalist rescoring, plots, fold separation and the archived reference rate check. The self-test above compares the three coder lengths to the reference model.

```sh
python -m unittest discover -s tests -p test_components.py
python tests/check_scene_cli.py
```

The example dataset is Jon Alvarez Justo (2026), [HYPSO-1 Sea-Land-Cloud Labeled Dataset, v1](https://doi.org/10.18710/ZR0MVS), DataverseNO, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Follow those terms when using the data and sharing derived image previews. The add-on archive contains no source scenes or model files.
