# Usage and output

MassCubeX uses native `float64` algorithms for MS1 denoising, profile centroiding,
auto-tuning, tracing, MS2 association/gap filling, and dual-step DAG ion grouping.
See [METHODS](METHODS.md) and [algorithm evolution](UPSTREAM_COMPARISON.md).

## Built-in MS-Numpress decoding

All standard mzML/mzXML encodings (float32/float64, zlib, and MS-Numpress
`linear`, `pic`, and `slof`, including valid 1-peak 12-byte linear payloads) are
decoded natively with compiled Numba/NumPy kernels. No external C++ `pynumpress`
extension is required.

## Extract features

```bash
masscubex extract sample.mzML -o features
masscubex extract /data/study -o features --workers 4 --resume
masscubex extract --manifest files.txt -o features --workers 4 --resume
masscubex extract sample.mzML -o features --format tsv
masscubex defaults > params.json
masscubex extract sample.mzML -o features --config params.json
masscubex extract --help
```

Parquet with Zstd compression is the default; TSV is optional. Input extensions
are case-insensitive and include `.gz`. XML root tags are sniffed automatically
for misnamed `.mzML`/`.mzXML` files during extraction (directory discovery stays
extension-based without opening files). Each successful input receives a table
and a JSON completion sidecar.

For large batches, run `masscubex warmup` once first to compile/cache the Numba
kernels. With multiple process workers, pools recycle after `8 * workers`
extraction attempts (`--worker-recycle-files N`, or `0` to disable).

## Scientific defaults

| Setting | v0.19.0 Default |
| --- | --- |
| Execution engine | Optional compiled C++17 native engine (`masscubex._native`, bit-for-bit identical) with automatic pure-Python/Numba fallback (`MASSCUBEX_PURE_PYTHON=1`) |
| Scan precision | Full `float64` m/z and intensities |
| MS1 noise | `--noise-estimator robust`, `--noise-sigma 3.5` in fixed 100 Da bins + 2D EIC persistent background bleed filter + apex-SNR hysteresis (`2.5×`, or `1.8×` when `gsim >= 0.80`) |
| Unlabelled MS1 mode | `--infer-ms1-representation` on (infers profile vs centroid file-wide) |
| Trace tolerance | Auto-tuned by polarity and m/z region (`max(Da, m/z × ppm × 1e−6)`); untuned fallback ±0.01 Da |
| Trace gaps | `max_gap_scans=3` plus auto-tuned physical `max_gap_seconds` |
| Minimum observations | `min_scans=5` plus 3-of-4 scan continuity core |
| Near-mass merging | Diameter-bounded `float64` merging within 0.002 Da |
| Splitting | `smoothing_sigma=0.6` (or `--smoothing-seconds`), 3% prominence, `peak_distance=3` (or `--peak-distance-seconds`), 0.80 valley depth guard, non-overlapping half-open interior valley splits, sawtooth/flat-bleed discard (`peak_shape_guard=True`) |
| Quantification | Intensity-weighted central `m/z` (`>= 50%` apex), full `float64` `peak_height` and trapezoidal `peak_area` |
| MS2 preprocessing | Instrument-agnostic `ms2_min_intensity=0.0` (no 300-line Orbitrap heuristic); profile MS2 centroided in `float64` |
| MS2 association | MAP scoring (`instantaneous MS1 intensity × Gaussian mass likelihood`), auto-tuned precursor tolerance/RT allowance, `best_ms2=fragment_intensity` with nearest-apex fallback |
| MS2 seeding | On (`--ms2-seeded-features`), ignores empty MS2 spectra (`peak_count == 0`), deduplicates refined peak and non-peak seeds |
| Ion grouping | On (`--group-ions`): Stage-1 dual-step (`+1/z`, `+2/z`) DAG isotope envelopes + Stage-2 batched float64 CSR adducts, `neutral_loss`, and MS2-supported ISF (`n >= 3` shared positive scans) |
| Confirmed DIA | MS1-only extraction (`--dia-policy process`); `--dia-policy skip` or `error` available |
| Ion-mobility MS1 | Drift-time/1/K₀ frames and IM binary arrays collapsed per polarity (`--ion-mobility-policy collapse`); FAIMS CVs rejected |

Alternative MS1 noise estimators remain selectable:

```bash
masscubex extract sample.mzML -o features --noise-estimator consistency
masscubex extract sample.mzML -o features --noise-estimator low_tail --noise-sigma 3.0
masscubex extract sample.mzML -o features --noise none --min-intensity 1000
```

Disable individual extensions when needed:

```bash
masscubex extract sample.mzML -o features --no-auto-tune
masscubex extract sample.mzML -o features --profile-mode reject
masscubex extract sample.mzML -o features --no-ms2-seeded-features
masscubex extract sample.mzML -o features --no-group-ions
```

## Ion forms

```bash
masscubex adducts
masscubex adducts --json
masscubex extract sample.mzML -o features --adducts 1-15,22,23
```

Defaults include IDs 1–15 plus water neutral losses 22–23. See
[ION_GROUPING.md](ION_GROUPING.md).

## Output columns (Schema v14)

Schema v14 exports **26 default lightweight scalar/list columns** (never storing
full MS2 peak arrays in Parquet). All rounding happens only at serialization:
`mz` and `best_ms2_precursor_mz` to 5 decimals; `rt_*` and `fwhm_seconds` to 2;
`best_ms2_isolation_width` to 3; `peak_height`, `peak_area`, `noise_score`,
`apex_noise_threshold`, `best_ms2_fragment_intensity`, `gaussian_similarity`,
`correlation`, and `fragment_relative_intensity` to 4 decimals (preserving
sub-unit normalized intensities).

Optional switches:

```bash
masscubex extract sample.mzML -o features --include-peak-area
masscubex extract sample.mzML -o features --quant-method peak_area
masscubex extract sample.mzML -o features --include-ion-relations
masscubex extract sample.mzML -o features --include-apex-noise-threshold --include-gaussian-similarity
```

| Column | Meaning |
| --- | --- |
| `feature_id` | 1-based sequential identifier within this file |
| `mz` | Intensity-weighted central `m/z` (`>= 50%` apex) for detected features; precursor `m/z` for seeded features |
| `rt_apex_seconds` | Retention time (seconds) of the peak apex |
| `rt_start_seconds`, `rt_end_seconds` | Integration boundaries (seconds) |
| `peak_height` | Default primary measurement (`float64`, 4 decimals); raw-MS1 height or imputed placeholder for seeds |
| `peak_area` (optional) | Trapezoidal area (`intensity * seconds`, 4 decimals) |
| `scan_count` | Number of observed positive MS1 scans in the feature |
| `apex_noise_threshold` (optional) | Local MS1 noise threshold at apex (or regional reference for imputed seeds) |
| `polarity` | `positive`, `negative`, or `unknown` |
| `fwhm_seconds` | Full width at half maximum in seconds |
| `noise_score` | Total-variation trace noise score (0 for unimodal peaks) |
| `apex_scan_index` | 0-based source spectrum index of the apex MS1 scan |
| `ms2_scan_numbers` | List of associated native MS2 scan numbers (`null` if non-numeric) |
| `best_ms2_scan_number` | Native scan number of the selected best MS2 spectrum |
| `best_ms2_spectrum_index` | 0-based source spectrum index of the best MS2 spectrum |
| `best_ms2_precursor_mz` | Precursor `m/z` of the best MS2 spectrum |
| `best_ms2_isolation_width` | Full isolation window width (Da) of the best MS2 spectrum |
| `best_ms2_peak_count` | Retained fragment peak count of the best MS2 spectrum |
| `best_ms2_fragment_intensity` | Summed retained fragment intensity of the best MS2 spectrum |
| `adduct` | Assigned ion form (`[M+H]+`, `[M-H]-`, `[M+2H]2+`, adducts, neutral losses) |
| `charge` | Assigned integer charge state |
| `group_id` | Ion-group ID within this file |
| `isotope_state` | `M+0`, `M+1`, `M+2`, ... from DAG isotope envelope discovery |
| `is_in_source_fragment` | Whether assigned as an MS2-supported in-source fragment |
| `ion_relations` (optional) | Detailed isotope/adduct/`neutral_loss`/`in_source_fragment` links |
| `feature_origin` | `ms1_detected` or `ms2_seeded` |
| `ms1_quant_status` | `detected`, `gap_filled`, `imputed_noise`, `no_ms1_signal`, `no_ms1_scans`, `ambiguous_polarity`, `no_local_ms1_signal`, `no_local_peak`, or `sampling_limit` |
| `gapfill_status` | Gap-fill refinement outcome (`peak_bounds`, `single_observation`, `fixed_window`, `no_ms1_signal`, etc.; `null` for `ms1_detected`) |
| `gaussian_similarity` (optional) | Symmetric apex/FWHM Gaussian Pearson score in `[0, 1]` |

## Python API

```python
from masscubex import Config, process_file, iter_feature_rows

result = process_file("sample.mzML", "sample.parquet", config=Config())
for row in iter_feature_rows(result.output):
    print(row["feature_id"], row["mz"], row["best_ms2_spectrum_index"])
```

## Failures, non-chromatographic inputs and resuming

Corrupt files, `chromatogram_only` MRM exports, `non_ms_only` optical exports,
and `non_chromatographic` (MALDI / direct-infusion) files are rejected explicitly
without halting other files in a batch. Outputs are published atomically under an
exclusive lock; `--resume` validates input identity, configuration,
implementation/dependency hashes, and SHA-256 checksums.
