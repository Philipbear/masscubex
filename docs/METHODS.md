# MassCubeX methods

MassCubeX (`v0.20.0`) is a native `float64` two-stage LC-MS platform covering
both streaming single-file feature extraction (Stage 1) and study-scale
alignment, gap filling, ion networking, normalization, exact-match MS/MS
annotation, statistics, and USI-to-quantification lookup (Stage 2). Originally
inspired by [MassCube](https://github.com/huaxuyu/masscube) 1.2.22, it replaces
upstream numerical shortcuts (float32 truncation, integer intensity truncation,
valley double-counting, `n<3 -> r=1.0`, `+1.0 Da` M+1, hardcoded 300-line MS2
cutoff) with scale-invariant `float64` algorithms accelerated by an optional
bit-for-bit identical C++17 native engine. See
[algorithm evolution](UPSTREAM_COMPARISON.md).

---

## Stage 1: Single-file feature extraction

### Input and scan preprocessing

Before scientific processing, [acquisition screening](ACQUISITION.md) identifies
confirmed DIA (including >256-window DIA, AIF/MSᴱ with observed-range fallback,
and variable-upper-limit IMS-AIF) as well as `chromatogram_only`, `non_ms_only`,
and `non_chromatographic` (MALDI / direct-infusion / constant-RT) exports.
Confirmed DIA files use MS1-only extraction by default (`--dia-policy process`).

Streaming readers decode mzML/mzXML, gzip, float32/float64 binary arrays, zlib
(with decompression-bomb allocation caps), and built-in MS-Numpress (`linear`,
`pic`, `slof`). Real-world converter quirks handled safely across both C++17 and
pure-Python engines include: non-UTF-8 (ISO-8859-1) XML metadata, excess
trailing base64 `=` padding, negative optional MS2 sentinels (`-1.0`), empty
Agilent Q-TOF `(m/z=0.0, intensity=0.0)` scan placeholders, mid-run Shimadzu
LCMS-IT-TOF empty `rt=0.0` MS1 placeholders, empty mzXML `msLevel=""` optical
channels, and missing MS1 representation metadata (`--infer-ms1-representation`).

Drift-time (`MS:1002476`), inverse reduced mobility (`MS:1002815`), and combined
ion-mobility binary-array MS1 inputs are collapsed per `(polarity, RT)` frame
before MS1 noise estimation (`--ion-mobility-policy collapse`). Collapsed IM MS1
files mislabelled `centroid` exhibiting regular-grid 5-point profile shoulders
are reclassified file-wide as profile for `centroid_profile()`. FAIMS CVs
(`MS:1001581`) remain rejected.

### Adaptive MS1 noise and 2D bleed filtering

The default estimator (`--noise-estimator robust`, `--noise-sigma 3.5`) operates
in fixed half-open 100 Da bins (`[0,100), [100,200), ...`) and is scale-invariant:

- **Dense shot-noise carpets** (identified at scan level when high bin density
  pairs with tight upper log-MAD, avoiding false triggers on wide-dynamic-range
  Orbitrap biological spectra; or at bin level via extreme density / floor ties /
  flat electronic floor) estimate background via upper-semi-MAD in log-intensity
  on the lower background fraction (`exp(median + sigma * sig)`), with iterative
  3-sigma linear clipping fallback.
- **Sparse vendor-thresholded spectra** (e.g., Orbitrap FTMS) use gentle low-tail
  moments (`mu + sigma * sd` on the lowest `max(5, ceil(0.10*N))` positive
  intensities).
- **2D EIC persistent background bleed filter** (`eic_bleed_flags`): features
  that fail to rise `>= 3×` above local flanking or global same-`m/z` EIC
  background are recorded in `discarded_spans` so real chromatographic peaks
  riding on bleed are preserved while background ribbons are separated cleanly.

### Trace building, splitting and quantification

The compiled array-pool `TraceTracker` tracks polarity streams independently in
`float64`: nearest-match incremental intensity-weighted `m/z` within regional
`max(Da, m/z × ppm × 1e−6)`, `max_gap_scans=3` + auto-tuned physical
`max_gap_seconds`, `min_scans=5` + 3-of-4 continuity core, zero-padded Gaussian
smoothing (`--smoothing-sigma 0.6`), 3% prominence, 0.80 valley depth guard,
non-overlapping half-open interior valley splits, and `--peak-shape-guard`
(apex-SNR hysteresis `2.5×`, relaxed to `1.8×` when `gsim >= 0.80`). Feature
`mz` is the intensity-weighted central `m/z` over `>= 50%` apex scans; both
`peak_height` and trapezoidal `peak_area` retain full `float64` precision.

### Purity-weighted best MS2 and qualitative MS2 retention

MS2 preprocessing uses `ms2_min_intensity=0.0`, centroids profile MS2 in
`float64`, and merges centroids within 0.002 Da. Candidate MS1 features are
ranked by MAP score (`instantaneous interpolated MS1 intensity × Gaussian mass
likelihood`). For each MS2 scan, MassCubeX computes the bracketing-MS1
**Precursor Ion Fraction (`precursor_purity` / PIF)** by linearly interpolating
target vs co-isolated contaminant MS1 intensity across the preceding and
following same-polarity MS1 scans within the declared isolation window. The
default `--best-ms2 purity_weighted` selector balances precursor purity against
cleaned fragment sensitivity to minimize chimeric representative spectra while
retaining strong fragmentation signal.

To prevent losing qualitative compound identifications due to noisy or weak MS1
chromatography, **qualitative MS2 retention is decoupled from MS1 quantitative
filtering**:

- Every non-empty single-precursor DDA MS2 scan is retained (empty 0-peak MS2
  spectra never fabricate rows).
- MS2 triggers with poor/noisy MS1 peak shapes are kept and explicitly tagged
  `ms1_quant_status="poor_ms1_peak"` rather than discarded.
- Repeated MS2 triggers hitting persistent column/solvent bleed at the same
  `(polarity, m/z)` are folded into a single `ms1_quant_status="persistent_bleed"`
  feature rather than dropped or duplicated across dozens of rows.
- Every Stage 1 table writes both `ms2_scan_numbers` and `ms2_spectrum_indices`
  (plus sidecar `ms2_identifier_fallbacks` whenever `scan_number` is missing or
  duplicated, e.g., SCIEX / Waters `.mzML`), ensuring 100% USI traceability.

### Stage 1 ion grouping

Dual-step (`+1/z`, `+2/z`) DAG isotope envelope discovery across `z = 3, 2, 1`
with nuclear mass-defect bounds (rejecting `+H2`), followed by batched float64
CSR adduct, `neutral_loss`, and MS2-supported ISF grouping (`n >= 3` shared
positive scans, charge conservation). See [ION_GROUPING.md](ION_GROUPING.md).

---

## Stage 2: Study-scale analysis

### Pre-alignment cohort partitioning (`cohorting.py`)

- `cohort_mode="polarity"` (default): partitions strictly by explicit
  `sample_table.cohort` and polarity, automatically splitting polarity-switching
  files into independent positive and negative slices without ever guessing from
  filenames.
- `cohort_mode="auto"`: adds instrument/resolution-tier checks, RT span checks,
  RT-stratified asymmetric feature overlap (handling sparse solvent blanks
  without ejection), and majority-compatible clustering (preventing bridge-file
  collapse) to separate mixed columns/methods/batches (e.g., C18 vs HILIC on the
  same instrument, or polarity-unlabelled PASEF runs) purely from measured data.

### CV-gated RT correction and 1-to-1 alignment (`rt_correction.py`, `alignment.py`)

- **Consensus RT warping**: Selects high-prevalence consensus anchors (no QC
  labels required) and fits slope-bounded robust Huber-LOWESS
  (`0.5 <= f'(t) <= 2.0`), gated by internal held-out anchor cross-validation so
  runs without meaningful drift stay `identity`.
- **$O(N\log N)$ polarity-strict alignment**: Auto-aggregates `m/z` and RT
  tolerances from Stage 1 sidecars, performs charge-guarded m/z-weighted 1-to-1
  matching with fixed-center global reassignment and disjoint-cluster merging,
  and invokes on-demand MS2 cosine disambiguation whenever multiple or borderline
  isomer candidates collide (vetoing confirmed MS2 isomer conflicts during both
  reassignment and merge).
- **Prevalence & qualitative retention**: Default `min_samples=1` and
  `keep_ms2_singletons=True` preserve 100% of MS2 features. Features whose
  observations are all unquantified (`poor_ms1_peak`, `persistent_bleed`,
  `no_ms1_signal`, etc.) are tagged `quant_reliable=False` until rescued by
  gap filling in other cohort samples.

### Streaming EIC gap filling (`study_gapfill.py`, `module.cpp`)

Targets missing observations using inverse RT warp mapping and single-pass C++17
streaming XML EIC integration (profile-aware, locally peak-validated), recording
`peak_height`, `peak_area`, `gapfill_snr`, and explicit `status="gap_filled"`.
Recomputes `quant_reliable` idempotently.

### Cross-sample ion networking (`ion_network.py`)

Post-gapfill two-tier neutral-mass clique voting over verified positive/negative
adduct catalogs (solving highest-peak `[M+H]+`/`[M-H]-` misassignment), variance-
guarded cross-sample correlation & `log2` ratio-MAD refinement (compatible with
low-variance homogeneous cohorts), `+1/z` & `+2/z` isotope refinement, strictly
MS2-supported in-source fragment assignment, unsigned positive integer `charge`,
and blank fold-change diagnostics (`blank_fold_change`).

### Normalization (`normalization.py`)

1. Optional verified **QC-RLSC** drift/batch correction (applied first, only when
   verified QC labels and `injection_order` exist), guarded by **leave-one-out
   cross-validation (LOO-CV) QC-RSD** to prevent LOWESS overfitting.
2. **Sample normalization**: `float64` virtual-median PQN (default), TIC, median,
   ISTD, or `none`, strictly excluding `quant_reliable=False` / unquantified
   observations (never guessing blanks/QCs from filenames).

### Exact-match MS/MS identity annotation (`annotation.py`, `ms2_io.py`, `study_ops.cpp`)

- Native C++17 `mmap` parallel parser for `.msp`/`.mgf` plus JSON (including
  GNPS `peaks_json`) and Parquet libraries; `.pkl`/`.pickle` is explicitly
  rejected.
- Polarity-strict $O(\log L)$ precursor lookup + exact 1-to-1 fragment matching
  computing BOTH **Li et al. (2021) weighted spectral entropy similarity**
  (default cutoff `0.75`) and **GNPS sqrt-weighted cosine similarity** (default
  cutoff `0.70`), combined via `match_logic="any"` (OR, default) or `"all"` (AND)
  with `min_matched_peaks=3`. Optional secondary `m/z`-RT matching is supported.
  No `msi_level` column and no `.msp` exports are emitted.

### Statistics (`stats.py`, `study_ops.cpp`)

Pure NumPy/SciPy (zero `scikit-learn`) SVD PCA and verified-group parametric
(Welch t / one-way ANOVA) + non-parametric (exact/asymptotic Mann-Whitney U /
Kruskal-Wallis) tests with Benjamini-Hochberg FDR `q`-values. Controlled
half-minimum imputation and $\log_2$ transformation operate on a working copy
without mutating stored matrices, and `quant_reliable=False` features are
strictly excluded from PCA and FDR testing.

### Compact USI-to-quantification reverse index (`usi.py`)

Every cohort with MS2 writes `ms2_index.parquet` sorted by
`(sample_index, spectrum_index, scan_number)` using Parquet v2
`DELTA_BINARY_PACKED` + Zstd level 6 (~2–5 bytes/MS2 scan; omits `native_id`
when scan numbers are unique and omits the file entirely on MS1-only cohorts).
`lookup_usis()` / `masscubex lookup-usi` parses standard HUPO-PSI / MASST USIs
(`:scan:`, `:index:`, `:nativeId:`) with strict zero-guessing disambiguation
across single or multiple studies and joins full per-sample cohort
quantification.
