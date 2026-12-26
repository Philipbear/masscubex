# MassCubeX methods

MassCubeX is a native `float64` streaming LC-MS feature extractor originally
inspired by [MassCube](https://github.com/huaxuyu/masscube) 1.2.22. As of
v0.18.0, MassCubeX drops bit-for-bit compatibility with upstream numerical bugs
(float32 truncation, integer intensity truncation, valley double-counting,
`n<3 -> r=1.0`, `+1.0 Da` M+1, hardcoded 300-line Orbitrap MS2 cutoff, etc.)
in favor of scientifically sound, scale-invariant algorithms. See
[algorithm evolution](UPSTREAM_COMPARISON.md).

## Input and scan preprocessing

Before scientific processing, [acquisition screening](ACQUISITION.md) identifies
confirmed DIA (including >256-window DIA, AIF/MSᴱ with observed-range fallback,
and variable-upper-limit IMS-AIF) as well as `chromatogram_only`, `non_ms_only`,
and `non_chromatographic` (MALDI / direct-infusion / constant-RT) exports.
Confirmed DIA files use MS1-only extraction by default (`--dia-policy process`):
MS1 isotope/adduct grouping is retained, while DDA-style MS/MS association,
MS2 seeding and fragment-based grouping are disabled.

The streaming readers support mzML/mzXML, gzip, float32/float64 binary arrays,
zlib, and built-in Numba/NumPy MS-Numpress (`linear`, including 1-peak 12-byte
payloads, `pic`, and `slof`) decoders without external C++ extensions. XML root
tags are sniffed for misnamed `.mzXML`/`.mzML` files; excess trailing base64
`=` padding, negative optional MS2 sentinels (`-1.0`), empty mzXML `msLevel=""`
optical channels, and `<fileContent>` representation defaults are handled safely.
When MS1 representation metadata is missing, `--infer-ms1-representation`
(default on) infers profile vs centroid representation at the file level.

Drift-time (`MS:1002476`), inverse reduced mobility (`MS:1002815`) and combined
ion-mobility binary-array (`MS:1002893` / `MS:1003006` etc.) MS1 inputs are
collapsed per `(polarity, RT)` frame (including drift-time-adjusted frame RTs)
before MS1 noise estimation (`--ion-mobility-policy collapse`, default).
Collapsed IM MS1 files mislabelled `centroid` that exhibit regular-grid 5-point
profile shoulders across frames (such as Bruker timsTOF raw TOF-bin exports) are
reclassified file-wide as profile for `centroid_profile()`. FAIMS compensation
voltages (`MS:1001581`) remain rejected.

All scientific scan processing runs in full `float64` precision. Profile MS1
spectra are centroided in `float64` first (using `profile_baseline_bins` to
protect against single-bin spikes on continuous baselines) before adaptive noise
filtering and diameter-bounded `float64` adjacent-centroid merging
(`--centroid-mz-da`, default 0.002 Da).

## Adaptive MS1 noise

The default estimator (`--noise-estimator robust`, `--noise-sigma 3.5`) operates
in fixed half-open 100 Da bins (`[0,100), [100,200), ...`) and is scale-invariant:

- **Dense or tight-spread shot-noise carpets** (identified at scan level by high
  point density `>= 350 pts/100 Da` or median bin `>= 300 pts/100 Da`, or medium
  density `>= 80 pts/100 Da` with tight full-bin upper log-MAD `<= 0.60`; or at
  bin level by extreme density `>= 1500/100 Da`, `>= 600/100 Da` paired with
  `full_sig <= 0.85` or `>= 10%` floor ties, `>= 25%` floor ties, or flat
  electronic floor `umad <= 0.25`) estimate background via upper-semi-MAD in
  log-intensity on the lower background fraction (`exp(median + sigma * sig)`),
  with iterative 3-sigma linear clipping fallback when floor ties collapse log-MAD.
- **Sparse vendor-thresholded spectra** (e.g. Orbitrap FTMS with wide biological
  dynamic range) use gentle low-tail moments (`mu + sigma * sd` on the lowest
  `max(5, ceil(0.10*N))` positive intensities), avoiding scan-to-scan threshold
  cliffs during dense biological elution while honoring `--noise-sigma`.
- **2D EIC persistent background bleed filter** (`eic_bleed_flags`): after MS1
  trace extraction (when using `adaptive` + `robust` + `peak_shape_guard`), any
  feature that fails to rise `>= 3×` above its local flanking or global same-`m/z`
  EIC background is discarded and recorded in `discarded_spans` so MS2 seeding
  cannot resurrect column bleed. Real peaks riding on top of bleed and closely
  eluting real isomers are preserved, and the filter operates identically with or
  without `--no-group-ions`.

Legacy `--noise-estimator low_tail`, `clipped`, and `consistency` (see
[NOISE_ESTIMATOR_DESIGN.md](NOISE_ESTIMATOR_DESIGN.md)) remain selectable, along
with `--noise none --min-intensity VALUE`.

## Trace building, splitting and quantification

The compiled array-pool `TraceTracker` tracks polarity streams independently in
`float64`:

1. Match incoming centroids to each active trace's overflow-safe incremental
   intensity-weighted running `m/z` within the regional MS1 radius
   `max(Da, m/z × ppm × 1e−6)` (strict nearest match; exact midpoint ties resolve
   deterministically).
2. Close traces after `max_gap_scans` consecutive misses (default **3**) or when
   elapsed time since the last observation exceeds `max_gap_seconds` (auto-tuned
   when 0 and `--auto-tune` is on).
3. Require at least `min_scans` observed positive scans (default **5**) and a
   3-of-4 scan continuity core (when `min_scans >= 3`) to reject scattered noise.

Traces are segmented with zero-padded Gaussian smoothing (`--smoothing-sigma 0.6`
or physical `--smoothing-seconds`), 3% prominence, `--peak-distance 3` (or
`--peak-distance-seconds`), a 0.80 valley depth guard, and **non-overlapping
half-open interior valley splits** (eliminating valley double-counting). With
`--peak-shape-guard` (default on), smooth multi-isomer EICs (`jitter < 1.0`,
`median/apex < 0.25`) still segment cleanly, noisy sawtooth/flat ribbons
(`noise_score > 3.0` with `gaussian_similarity < 0.50`, or `noise_score > 6.0`)
are discarded, apex-SNR hysteresis requires `peak_height >= 2.5 × threshold`
(relaxed to `>= 1.8 × threshold` for clean Gaussian peaks `gsim >= 0.80`), and
low/moderate-SNR (`snr < 10.0`) flat boxcars or broken edge stubs (`gsim < 0.35`)
are rejected while detector-saturated high-SNR peaks and noiseless fixtures
(`threshold == 0`) are preserved.

Feature `mz` is the intensity-weighted central `m/z` over scans `>= 50%` of apex
height. `peak_height` and trapezoidal `peak_area` (`intensity * seconds`) retain
full `float64` precision (no `int()` truncation), alongside `fwhm_seconds`,
`noise_score`, `scan_count`, and `apex_scan_index`.

## MS/MS handling and gap filling

MS2 preprocessing uses no vendor-header intensity heuristic
(`--ms2-min-intensity 0.0` + optional `--ms2-relative-intensity`), centroids
profile MS2 spectra in `float64`, and merges adjacent centroids within 0.002 Da.
Overlapping candidate features are ranked by MAP score
(`instantaneous interpolated MS1 intensity × Gaussian mass-error likelihood`).
`--best-ms2` selects by `fragment_intensity` (default), `precursor_intensity`,
or `apex`, with proper nearest-apex fallback when scores are missing. Multi-precursor
MS2 scans are cleanly recorded under `ms2_skipped_multiprecursor`.

Unmatched non-empty single-precursor MS2 scans create `ms2_seeded` rows
quantified from raw MS1 (`--no-ms2-seeded-features` disables). Empty MS2 spectra
(`peak_count == 0`) do not fabricate seeded features, explicitly discarded MS1
bleed/sawtooth spans are never resurrected (`discarded_ms1_noise`), `fixed_window`
seeds populate `gaussian_similarity`, `fwhm_seconds`, and `noise_score`, and
sawtooth or dense-carpet 1–2 scan shot-noise spikes lacking a 3-scan continuity
core (`core3_level`) are pruned (`noisy_ms1_gapfill`, `noise_floor_ms2_seed`)
while preserving genuine weak and multi-scan small-molecule seeds. When MS1
auto-tuning succeeds with fewer than 20 MS2 representatives, MS2 tolerances
scale from the tuned MS1 envelope (`ms1_fallback`) instead of retaining ±0.1 Da.
See [AUTO_TUNING.md](AUTO_TUNING.md).

## Ion grouping

Grouping runs in two stages (see [ION_GROUPING.md](ION_GROUPING.md)):

1. **Dual-step (`+1/z`, `+2/z`) DAG isotope envelope discovery** across
   `z = 3, 2, 1` with step-by-step topological DP, nuclear mass-defect bounds
   (rejecting `+H2` `+2.01565 Da` even on wide Q-TOF tolerances), fractional
   `+1/z` requirement for `z > 1`, `n >= 3` shared positive EIC scans (with
   raw-trace fallback for below-noise `ms2_seeded` features), and strictly
   leaf-only absorption of co-eluting weak (`scan_count < 3`) `ms2_seeded`
   isotope candidates under MS1-supported parents.
2. **Batched float64 CSR adduct, `neutral_loss`, and ISF grouping** (active on
   both NumPy 1.x and 2.x), enforcing `n >= 3` shared positive scans (`n < 3`
   returns `NaN`, never `1.0`), strict `frag_mz < anchor.mz - max(0.5, r_ms1)`
   and charge conservation (`charge(frag) <= charge(parent)`) for ISF, clean
   flag resets on reassignment, and isotope envelope propagation.

## Repository execution and verification

Each file transaction owns validation, calibration, extraction, grouping, atomic
Parquet/TSV publication (Schema v14, 26 default scalar columns; no MS2 peak
arrays in Parquet), and a JSON completion sidecar. `--resume` verifies input
identity, configuration, implementation/dependency fingerprints, and SHA-256
output checksums.
