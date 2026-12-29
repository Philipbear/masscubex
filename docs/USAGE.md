# Usage and output

MassCubeX (`v0.20.0`) provides a two-stage native `float64` LC-MS workflow:

- **Stage 1 (`masscubex extract`)**: Independent single-file extraction from
  `mzML`/`mzXML` to compact Zstd Parquet (or TSV) + JSON sidecars.
- **Stage 2 (`masscubex study` and modular subcommands)**: On-demand cohort
  partitioning, RT correction, alignment, streaming EIC gap filling, cross-sample
  ion networking, normalization, exact-match MS/MS identity annotation,
  statistics, and MASST USI-to-quantification reverse lookup.

See [METHODS](METHODS.md) and [algorithm evolution](UPSTREAM_COMPARISON.md).

## Built-in MS-Numpress decoding

All standard mzML/mzXML encodings (float32/float64, zlib, and MS-Numpress
`linear`, `pic`, and `slof`, including valid 1-peak 12-byte linear payloads) are
decoded natively in both the C++17 and pure-Python/Numba engines. No external
`pynumpress` package is required.

## Stage 1: Extract features (`extract`)

```bash
masscubex extract sample.mzML -o features
masscubex extract /path/to/study -o features --workers 4 --resume
masscubex extract --manifest files.txt -o features --workers 4 --resume
masscubex extract sample.mzML -o features --format tsv
masscubex defaults > params.json
masscubex extract sample.mzML -o features --config params.json
masscubex extract --help
```

Parquet with Zstd compression is the default; TSV is optional. Input extensions
are case-insensitive and include `.gz`. XML root tags are sniffed automatically
for misnamed `.mzML`/`.mzXML` files during extraction. Each successful input
receives a table and a JSON completion sidecar.

For large pure-Python batches, run `masscubex warmup` once first to compile
Numba kernels. With multiple process workers, pools recycle after `8 * workers`
extraction attempts (`--worker-recycle-files N`, or `0` to disable).

## Stage 1 scientific defaults (`v0.20.0`)

| Setting | v0.20.0 Default |
| --- | --- |
| Execution engine | Compiled C++17 native engine (`masscubex._native`, bit-for-bit identical) with automatic pure-Python/Numba fallback (`MASSCUBEX_PURE_PYTHON=1`) |
| Scan precision | Full `float64` m/z and intensities |
| MS1 noise | `--noise-estimator robust`, `--noise-sigma 3.5` in fixed 100 Da bins + 2D EIC persistent background bleed filter + apex-SNR hysteresis (`2.5×`, or `1.8×` when `gsim >= 0.80`) |
| Unlabelled MS1 mode | `--infer-ms1-representation` on (infers profile vs centroid file-wide) |
| Trace tolerance | Auto-tuned by polarity and m/z region (`max(Da, m/z × ppm × 1e−6)`); untuned fallback ±0.01 Da |
| Trace gaps | `max_gap_scans=3` plus auto-tuned physical `max_gap_seconds` |
| Minimum observations | `min_scans=5` plus 3-of-4 scan continuity core |
| Near-mass merging | Diameter-bounded `float64` merging within 0.002 Da |
| Splitting | `smoothing_sigma=0.6` (or `--smoothing-seconds`), 3% prominence, `peak_distance=3` (or `--peak-distance-seconds`), 0.80 valley depth guard, non-overlapping half-open interior valley splits, sawtooth/flat-bleed discard (`peak_shape_guard=True`) |
| Quantification | Intensity-weighted central `m/z` (`>= 50%` apex), full `float64` `peak_height` and trapezoidal `peak_area` (both included by default) |
| MS2 preprocessing | Instrument-agnostic `ms2_min_intensity=0.0`; profile MS2 centroided in `float64` |
| MS2 association & best MS2 | MAP scoring (`instantaneous MS1 intensity × Gaussian mass likelihood`), `--best-ms2 purity_weighted` balancing bracketing-MS1 precursor ion fraction (PIF) and clean fragment intensity |
| Qualitative MS2 retention | 100% of non-empty DDA MS2 retained: poor MS1 peaks tagged `poor_ms1_peak`, persistent column-bleed triggers folded into one `persistent_bleed` feature per `(polarity, m/z)` |
| Ion grouping | On (`--group-ions`): Stage-1 dual-step (`+1/z`, `+2/z`) DAG isotope envelopes + batched float64 CSR adducts, `neutral_loss`, and MS2-supported ISF (`n >= 3` shared positive scans) |
| Confirmed DIA | MS1-only extraction (`--dia-policy process`); `--dia-policy skip` or `error` available |
| Ion-mobility MS1 | Drift-time / 1/K₀ frames and IM binary arrays collapsed per polarity (`--ion-mobility-policy collapse`); FAIMS CVs rejected |

Alternative estimators and toggles:

```bash
masscubex extract sample.mzML -o features --noise-estimator consistency
masscubex extract sample.mzML -o features --best-ms2 fragment_intensity
masscubex extract sample.mzML -o features --no-auto-tune --no-ms2-seeded-features --no-group-ions
masscubex adducts
masscubex extract sample.mzML -o features --adducts 1-15,22,23
```

## Stage 1 output columns (Schema v16)

Schema v16 exports **30 default lightweight columns** (never storing full MS2
peak arrays in Parquet). All rounding happens only at serialization: `mz` and
`best_ms2_precursor_mz` to 5 decimals; `rt_*` and `fwhm_seconds` to 2;
`best_ms2_isolation_width` to 3; intensities, areas, noise/shape/purity scores
to 4 decimals.

Optional toggles: `--no-include-peak-area`, `--no-include-gaussian-similarity`,
`--quant-method peak_area`, `--include-ion-relations`,
`--include-apex-noise-threshold`.

| Column | Meaning |
| --- | --- |
| `feature_id` | 1-based sequential identifier within this file |
| `mz` | Intensity-weighted central `m/z` (`>= 50%` apex) for detected features; precursor `m/z` for seeded features |
| `rt_apex_seconds` | Retention time (seconds) of the peak apex |
| `rt_start_seconds`, `rt_end_seconds` | Integration boundaries (seconds) |
| `peak_height` | Primary height measurement (`float64`, 4 decimals) |
| `peak_area` | Trapezoidal area (`intensity * seconds`, 4 decimals; included by default) |
| `scan_count` | Number of observed positive MS1 scans in the feature |
| `polarity` | `positive`, `negative`, or `unknown` |
| `fwhm_seconds` | Full width at half maximum in seconds |
| `noise_score` | Total-variation trace noise score (0 for unimodal peaks) |
| `apex_scan_index` | 0-based source spectrum index of the apex MS1 scan |
| `ms2_scan_numbers` | List of associated native MS2 scan numbers (`null` if non-numeric) |
| `ms2_spectrum_indices` | List of 0-based source spectrum indices (`list<int32>`) parallel to `ms2_scan_numbers` |
| `best_ms2_scan_number` | Native scan number of the selected best MS2 spectrum |
| `best_ms2_spectrum_index` | 0-based source spectrum index of the best MS2 spectrum |
| `best_ms2_precursor_mz` | Precursor `m/z` of the best MS2 spectrum |
| `best_ms2_isolation_width` | Full isolation window width (Da) of the best MS2 spectrum |
| `best_ms2_peak_count` | Retained fragment peak count of the best MS2 spectrum |
| `best_ms2_fragment_intensity` | Summed retained fragment intensity of the best MS2 spectrum |
| `best_ms2_precursor_purity` | Bracketing-MS1 Precursor Ion Fraction (PIF) in `[0, 1]` |
| `adduct`, `charge`, `group_id` | Assigned ion form, unsigned positive integer charge, and ion-group ID |
| `isotope_state`, `is_in_source_fragment` | DAG isotope state (`M+0`, `M+1`, ...) and MS2-supported ISF flag |
| `feature_origin` | `ms1_detected` or `ms2_seeded` |
| `ms1_quant_status` | `detected`, `gap_filled`, `poor_ms1_peak`, `persistent_bleed`, `imputed_noise`, `no_ms1_signal`, `no_ms1_scans`, `ambiguous_polarity`, `no_local_ms1_signal`, `no_local_peak`, or `sampling_limit` |
| `gapfill_status` | Gap-fill refinement outcome (`null` for `ms1_detected`) |
| `gaussian_similarity` | Symmetric apex/FWHM Gaussian Pearson score in `[0, 1]` (included by default) |

## Stage 2: Study-scale analysis

### End-to-end orchestration

```bash
# Run Stage 2 directly on Stage 1 feature tables (supports archive bundles via --raw-root)
masscubex study features/ -o study_out \
  --sample-table samples.csv \
  --msms-library library.msp \
  --raw-root /path/to/raw_archive \
  --workers 4

# Convenience wrapper running Stage 1 extract + Stage 2 study together
masscubex workflow /path/to/raw_study -o study_out --workers 4
```

### Individual Stage 2 subcommands

```bash
# 1. Inspect / partition heterogeneous folders (polarity splitting or auto C18/HILIC/instrument clustering)
masscubex cohorts features/ --cohort-mode auto

# 2. RT correction + 1-to-1 MS2-disambiguated alignment (defaults: --min-samples 1 --keep-ms2-singletons)
masscubex align features/ -o study_out --cohort-mode polarity --rt-correction cv_gated

# 3. Streaming profile-aware locally-validated EIC gap filling
masscubex gapfill study_out --workers 4 --raw-root /path/to/raw_archive

# 4. Cross-sample neutral-mass clique ion networking + blank fold-change
masscubex group study_out --quant-field peak_height

# 5. Verified QC-RLSC drift/batch correction -> float64 virtual-median PQN (or tic/median/istd/none)
masscubex normalize study_out --method pqn --sample-table samples.csv

# 6. Polarity-strict exact-match MS/MS identity search (entropy 0.75 OR cosine 0.70, min 3 peaks) + optional m/z-RT
masscubex annotate study_out --msms-library library.msp --entropy-cutoff 0.75 --cosine-cutoff 0.70 --match-logic any

# 7. Pure NumPy/SciPy SVD PCA & differential statistics (Welch t / Mann-Whitney / ANOVA / Kruskal-Wallis + BH-FDR)
masscubex stats study_out --sample-table samples.csv --control-group Ctrl

# 8. Reverse-lookup MASST / GNPS MS2 USIs -> aligned features & full cohort quantification
masscubex lookup-usi study_out --usi-file masst_hits.tsv -o masst_quant --format parquet --include-missing
```

### Study output layout

Single-cohort studies write directly under `study_out/`; multi-cohort studies
write `study_out/cohorts.json` and one subdirectory per cohort under
`study_out/cohorts/<cohort_id>/`:

| File | Contents |
| --- | --- |
| `samples.parquet` | Per-sample metadata, RT warp diagnostics, normalization factors, PCA scores (`pc1`–`pc5`) |
| `aligned_features.parquet` | Consensus `m/z`, RT, detection/gapfill counts, `quant_reliable`, `best_ms2_*`, ion network labels, `blank_fold_change`, QC-RSD, MS/MS identity annotation, and statistical p/q/log2FC |
| `aligned_observations.parquet` | Sparse long-format per-sample observations (`peak_height`, `peak_area`, `norm_intensity`, `status`, `ms1_quant_status`, `gapfill_snr`) |
| `ms2_index.parquet` | Ultra-compact (~2–5 B/MS2) Parquet v2 `DELTA_BINARY_PACKED` reverse index mapping every MS2 scan (`sample_index`, `spectrum_index`, `scan_number`, `aligned_feature_id`, plus `native_id` only when needed) for instant USI lookup; omitted on MS1-only cohorts |
| `workflow_metadata.json` | Schema version, tolerances, RT warp models, ion-network/normalization/annotation/stats diagnostics |

### Sample metadata table (`--sample-table`)

Optional CSV/TSV with columns `sample_id` (or `file`), `sample_type` (`sample`,
`qc`, `blank`, `standard`), `group`, `batch`, `injection_order`, `cohort`, and
optional `confidence` (rows below `--min-metadata-confidence 0.8` have inferred
labels ignored safely; filenames are never guessed by regex).

## Python API

```python
from masscubex import (
    Config,
    StudyConfig,
    process_file,
    iter_feature_rows,
    run_study,
    load_feature_matrix,
    lookup_usis,
)

# Stage 1
res1 = process_file("sample.mzML", "sample.parquet", config=Config())
rows = list(iter_feature_rows(res1.output))

# Stage 2
run_study(["features/"], "study_out", sample_table="samples.csv", msms_library="lib.msp", config=StudyConfig(workers=4))
afids, sample_ids, matrix, status_codes = load_feature_matrix("study_out")

# MASST USI -> Quantification
usi_res = lookup_usis("study_out", ["mzspec:MSV000094756:sample.mzML:scan:1234"], include_missing_samples=True)
print(usi_res.summary)
```

## Failures, non-chromatographic inputs and resuming

Corrupt files, `chromatogram_only` MRM exports, `non_ms_only` optical exports,
and `non_chromatographic` (MALDI / direct-infusion) files are isolated explicitly
without halting other files in a batch. Outputs are published atomically under an
exclusive lock; `--resume` validates input identity, configuration,
implementation/dependency hashes, and SHA-256 checksums.
