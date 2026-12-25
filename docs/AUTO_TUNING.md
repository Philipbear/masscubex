# Automatic calibration and MS2 gap filling

MassCubeX uses region-stratified pilot sampling, Gaussian-qualified representatives,
three fixed m/z regions (0–200 / 200–500 / 500+), and mean + 3 sample SD mass-error margins.
Output defaults to Parquet; the calculations apply equally to TSV.

Automatic calibration, profile MS1 centroiding and MS2 seeding/gap filling are
**on by default**. Disable them individually with `--no-auto-tune`,
`--profile-mode reject` and `--no-ms2-seeded-features`. Ion grouping remains on.
Calibration is a native MassCubeX implementation (`POLICY_VERSION = 6`). It
estimates repeatability, chromatographic timing, trace gap bounds, and ion
grouping tolerances from the file; it does not calibrate absolute mass accuracy
against known compounds. The default MS1 noise estimator (`robust`,
`noise_sigma=3.5`) is never altered by auto-tuning.

## Broad search, then qualified representatives

An additional streaming pass precedes feature detection. The pilot mass radius is
`max(0.025 Da, m/z × 50 ppm)` on each side, configurable with
`--tuning-search-da` and `--tuning-search-ppm`. Positive, negative and unknown
MS1 streams have independent trackers. A scan of the other polarity never
increments a trace's missed-scan count.

The pilot operates on reader-normalized `float64` MS1 without adaptive noise
filtering. Profile MS1 is centroided using `profile_baseline_bins` continuous-baseline
protection, the configured minimum profile support (3 samples) and spacing-gap
factor (4). Collapsed ion-mobility centroid scans merge sub-mDa drift jitter
before the competing-peaks screen. Explicit `--profile-mode reject` rejects
profile inputs instead. For each scan, track at most the strongest **128 centroids
in each m/z region** (`--tuning-peak-limit`), with deterministic mass-order ties.
The three default regions allow at most 384 centroids per scan. A sparse region
contributes all its centroids; its unused capacity is not transferred to another
region. Boundary masses enter the higher region. Sampling is performed after
profile centroiding, independently for each polarity. A candidate is marked as competing
if another centroid in its broad mass interval has at least 20% of its intensity;
this check uses the complete centroided scan, including unselected centroids
and neighbors across region boundaries.

Pilot traces need at least 5 observed MS1 scans (inserted missing-scan zeros do
not count) and allow one missing same-polarity
scan. They use upstream nearest-last-mass matching; an explicit nonzero trace time-gap limit also applies. Trackers flush after 512
same-polarity scans or 120 seconds; a peak cut at a block boundary cannot be
accepted without both flanks. Limits are configurable. This bounds pilot trace
memory; it deliberately allows fallback when peaks are too broad or sparsely
sampled to characterize safely.

Each candidate is screened as follows:

1. Require finite values and a positive maximum. Smooth intensity with a
   Gaussian σ of 0.6 observations for this pilot quality check only.
2. Set the baseline to the raw intensity 10th percentile. Require positive
   excess at the smoothed apex. There is no separate relative-contrast cutoff
   or single-maximum veto; Gaussian similarity handles overall shape.
3. Reject plateaus where the raw maximum repeats at least `max(3, n // 3)` times.
   Require a positive, observed point below half excess height on each side of
   the apex. Missing-scan zeros cannot manufacture a measured flank.
4. Interpolate half-height and 10%-height crossings on both sides. If smoothing
   raises a short trace's endpoints above the 10% level, use the raw-intensity
   crossings for that outer width. Reject incomplete crossings. The separate
   total-variation veto has been removed.
5. Require at least **3 central mass observations**, above baseline plus half
   the amplitude and inside the main apex's half-height interval. Keep the
   competing-mass rejection for these observations. Secondary maxima outside
   this interval cannot supply central mass measurements or inflate their count.
6. Use the median central mass; its error is Q95 of absolute deviations from
   that median. Reject error above 40% of the pilot mass radius.

7. Require symmetric Gaussian similarity **≥0.80**, configurable with
   `--tuning-min-gaussian-similarity`. Use the original intensities after
   subtracting the baseline above and clipping negative excess to zero; do not
   use the smoothed curve. The Gaussian is centered on the raw excess apex;
   its sigma is the bracketed half-height width divided by 2.355. Similarity is
   the Pearson correlation, clamped to [0,1], over the complete pilot trace.
   This is the same symmetric template construction as feature-table Gaussian
   similarity, but the table score uses uncorrected intensities. Calibration is
   deliberately more selective than detection: a low score excludes an anchor,
   not the corresponding detected feature. Shape cannot establish ion purity;
   the competing-mass and central-mass-stability checks still apply.

Keep separate bounded pools of the strongest `10 × tuning_max_peaks` qualified
candidates **per region and polarity**: 1,000 per region, at most 3,000 per
polarity by default. Classify each complete candidate by its representative m/z;
one region cannot displace another's candidates. At the end of the pass, select up to
100 representatives globally for timing and the file-wide fallback, and up to
100 independently in each m/z region. Each selection uses m/z and RT quartiles
(up to 16 cells), taking the strongest in each cell in rounds. Sparse regions
still require the same shape and evidence checks. `--tuning-max-peaks` controls
each selection, not an overall cap of 100 across all regions.

Before selecting the final representatives, screen the full retained candidate
pool independently for each region and globally. FWHM retains the log-MAD
screen: deviations from the median log width must be within
`max(4.5 × 1.4826 × MAD, log(4))`. For per-peak mass error in ppm, use a one-sided
upper screen:

```text
upper error = median(error_ppm) + max(4.5 × 1.4826 × MAD(error_ppm), 1 ppm)
```

Precise anchors are never removed for being below this distribution. The additive
1 ppm margin prevents zero/quantized masses from excluding every nonzero error.
This screen precedes the intensity/stratification quota, so rejected high-intensity
outliers do not occupy the final 100 slots. Regional screening remains independent
of global screening. After screening, apply the m/z/RT-stratified selection above.
Require **at least 20 surviving peaks** for each local MS1 fit; this evidence
minimum is unchanged. `representatives_before_outlier_screen` now counts the
whole retained candidate pool before screening and the final selection cap.

## Fixed mass regions and optional equal-width regions

The default regions are **[0,200), [200,500), [500,∞)**. Exact boundary masses
200 and 500 belong to the higher region. These bounds are shared across files
and polarities; each polarity learns its own tolerances. A target mass selects
the region, but its matching interval may cross a region boundary.

Use `--tuning-mz-breaks 200 400 600` for four regions or supply other strictly
increasing positive boundaries. The last region is unbounded, represented as
`"upper": null` in JSON; infinity is used only inside numerical lookup arrays.
JSON `tuning_mz_breaks` defaults to `[200, 500]`; Python uses the immutable tuple
`(200.0, 500.0)`. An empty JSON list or Python tuple creates one unbounded region.
`tuning_mz_regions` defaults to `null` in JSON (`None` in Python), and an explicit
integer selects the older equal-width layout instead. A CLI boundary list
overrides a region count loaded from JSON; the two CLI options are mutually
exclusive.

`--tuning-mz-regions 5` preserves the five equal-width acquired-range layout.
For that mode, the acquired span is determined as follows. Range provenance is
also recorded with fixed boundaries, but does not move those boundaries.
Equal-width sampling requires a range-discovery pass before the pilot so that
later scans cannot move earlier sampling boundaries. It uses the existing
bounded scan replay when available, otherwise rereads the file. The fixed-boundary
default needs no range-discovery pass. With no usable equal-width span, the
pilot uses one sampling pool and mass fitting retains the global fallback.

For each polarity, collect the union of MS1 acquisition windows from mzML
`scanWindow` lower/upper limits (MS:1000501 / MS:1000500), or mzXML
`startMz` / `endMz`. These are acquisition limits; mzXML `lowMz` / `highMz`
are observed extrema. See the [PSI controlled vocabulary](https://github.com/HUPO-PSI/psi-ms-CV)
and [mzXML schema documentation](https://tools.proteomecenter.org/formats/mzXML/mzXML_xmlspy_docs.html).

Use the union of all observed reader-normalized MS1 array extents when explicit
windows are absent, before selecting strong centroids, centroiding profile
arrays or applying the adaptive filter. Do not infer range from representative
masses. Invalid optional window metadata is counted and ignored; if observed
signals extend outside valid metadata, extend the union to include them and
label that source in provenance. Empty scans can still supply valid metadata.
Different scan windows are combined within each polarity; this is not a
separate model for each acquisition regime or RT interval.

Split this span into the requested number of equal-width regions. Regions are
[lower, upper), except the final finite upper bound is included. Outside this
finite range, use the file-wide fallback. With no usable range, this optional
mode retains a global model. `--tuning-mz-regions 1` uses one finite region.
The fixed-boundary default does not require acquisition-range metadata.

## Separate MS1 and MS/MS mass estimates

Each representative contributes one value: its **95th percentile absolute
mass deviation from its own median**, measured using the raw observations in
its central half-height portion. For the collection of these per-peak errors:

```text
candidate Da  = mean(error_Da)  + k × sample_SD(error_Da)
candidate ppm = mean(error_ppm) + k × sample_SD(error_ppm)
MS1 Da        = max(0.0005 Da, candidate Da)
MS1 ppm       = max(5 ppm, candidate ppm)
```

The default **k = 3** is configurable with `--tuning-mass-sigma`; `5` is a wider
alternative. SD uses `ddof=1`, after the robust screen above. These are nonnegative
per-peak Q95 errors, not pooled signed scan residuals. This rule is a safety
margin, **not a 99.7% coverage guarantee or an estimate of absolute mass accuracy**.
Equal peak weights prevent a strong or densely sampled peak from dominating.
Both components are capped at the corresponding broad pilot-search component.
The final half-window is `max(Da, m/z × ppm × 1e−6)`.

MS/MS precursor tolerance has independent evidence requirements: single
selected-ion precursor, known matching polarity, RT inside an accepted peak's
FWHM, and exactly one candidate within the broad mass search. Match against the
union of global and regional representatives, including across region edges;
selecting a region cannot hide a competitor. Isolation-target-only masses do
not calibrate precursor accuracy. For each distinct representative, take Q95
of its absolute precursor-to-MS1-median mass differences. Screen those per-peak
ppm errors with the same one-sided median/MAD rule, independently per region.
Require **20 distinct peaks with MS2 evidence**, not 20 spectra from one peak.
Then compute mean + k sample SD in Da and ppm, with each component at least the
corresponding local MS1 estimate, and cap at the pilot components.

A region with insufficient evidence does **not** lower its shape threshold or
minimum count. When file-wide calibration is supported, its fallback uses
**0.0005 Da and a ppm envelope** across the file-wide and supported regional
fits. For MS1 and its gap filling, multiply the largest unfloored
`mean + 3 SD` ppm estimate by √2 before applying the 5 ppm floor and pilot cap.
This fallback-only transfer margin allows for variation in both a newly arriving
centroid and the last observed trace mass; it is a conservative heuristic, not a
coverage guarantee. Supported local fits retain the unmultiplied mean + 3 SD rule.
MS2 precursor fallback uses the fitted ppm envelope without this tracing margin. The final radius remains the maximum of the Da and
ppm terms, not their sum. Absolute Da estimates from other mass regions are
never copied into this fallback: an error measured around m/z 1000 should not
be applied unchanged at m/z 150. Supported regions keep their independently
estimated Da/ppm pairs. The ppm envelope remains conservative and can exceed
any one regional estimate because the file-wide distribution can be broader.

MS1 and precursor fallbacks have independent evidence requirements. An
unsupported MS2 region retains at least its local MS1 components unless explicitly
overridden. When file-wide MS1 calibration succeeds (`status="tuned"`) but MS2
has fewer than 20 selected-ion representatives (for example mzXML files without
`selectedIonMz`, blanks, or low-MS2 standards), `ms2_status` is set to
`"ms1_fallback"` and MS2 tolerances fall back to a bounded 2× multiple of the
tuned MS1 tolerance (`min(tuning_search_da, max(0.01 Da, 2 × ms1_da))` and
`min(tuning_search_ppm, max(10 ppm, 2 × ms1_ppm))`, applied independently from
each MS1-tuned region's local tolerances and never narrower than local MS1)
rather than retaining the wide ±0.1 Da uncalibrated default. With fewer
than 20 global MS1 anchors, unknown polarity or no usable cadence, retain the
configured fallbacks instead of fitting regions: default uncalibrated MS1 is
±0.01 Da (0 ppm) and default uncalibrated MS2 is ±0.1 Da (0 ppm). Explicit user
overrides remain protected. The wide pilot search does not become the extraction
fallback.

The lookup applies to MS1 trace tracking, MS2 association, preceding-MS1
precursor-intensity lookup, seeded-feature reuse, raw gap filling, and ion
grouping. A trace looks up its running intensity-weighted `m/z`; MS2 and
gap-fill queries look up precursor `m/z`. Gap filling inherits the local MS1
pair, with its physical radius always capped at the local MS1 radius; narrower
overrides are honored. Ion grouping inherits calibrated `group_mz_tolerance_ppm`,
`group_mz_tolerance_da` (`>= 0.002 Da`), `group_eic_mz_tolerance_da`, and
`group_rt_tolerance`. Verbose per-peak representative lists are omitted from the
JSON sidecar by default (`--include-tuning-representatives` opts in).

Global scalar settings in each effective config are the **fallback settings**;
`mass_regions` contains the actual per-region settings. The sidecar records
layout, boundaries, range source, invalid-metadata counts, shape rejections, selected representative
indices and scores, local counts, means, sample SDs, estimated/effective settings
and fallback status. `pilot_sampling_regions` also records selected-centroid,
qualified-candidate and retained-candidate counts per region. Explicit scalar overrides apply in every automatically
learned region. A nonempty `mass_regions` supplied explicitly through JSON/Python
is preserved and takes precedence over scalars inside its bounds;
use an empty list for automatic regional estimation. Disabling auto-tuning
keeps configured settings, including any explicitly supplied regions.

## Time settings in seconds

Collect actual same-polarity MS1 intervals in a deterministic reservoir of at
most 4,096 values, using separate fixed seeds per polarity. Screen intervals
with the log-MAD rule above. Let `d` be their median, `c` their 95th percentile,
`f10`/`f50` the accepted FWHM 10th percentile/median, and `w90` the accepted
10%-height width 90th percentile.

| Effective setting | Estimate |
| --- | --- |
| Physical trace elapsed-time gap limit (`max_gap_seconds`) | `min(max(10.0, 2 × c), max(3 × c, 0.5 × f50))` |
| Maximum interval integrated during gap fill | `1.25 × c × (max_gap_scans + 1)` |
| Maximum age of a preceding MS1 used for precursor intensity | `2 × c` |
| MS2-to-feature boundary extension | `max(c, 0.15 × f50)` |
| Seed search half-window | `min(tuning_block_seconds, max(3 × c, w90))` |
| Fixed-window seed-reuse tolerance | `max(d, 0.5 × f10)` |
| Ion-grouping RT tolerance (`group_rt_tolerance`) | `min(10.0, max(1.5 × c, 0.25 × f50, 1.5))` |

Feature splitting defaults to `smoothing_sigma=0.6`, `peak_distance=3`, 3%
prominence, interior half-open valley splits, and two passes, with optional
physical `--smoothing-seconds` and `--peak-distance-seconds` overrides. The
default same-polarity trace-gap count is **3** (`max_gap_scans=3`), paired with
the auto-tuned physical `max_gap_seconds` bound above (and explicit
`--max-gap-seconds` locks it).

When there are fewer than 20 representatives, mass and learned time settings
retain configured fallbacks. Unknown polarity never supplies learned mass/width
settings. All quantification uses original samples and actual acquisition times.

## Refined raw-MS1 gap filling

For a polarity with supported calibration, each unmatched usable MS2 initially
creates its own query. Search the learned time half-window using one EIC
anchored at the exact precursor m/z. Its radius is the smaller of the configured
gap-fill radius and the normal MS1 trace radius, each calculated as
`max(Da, m/z × ppm × 1e−6)`. There is no broad pilot-mass search, recentering,
or padding outside that interval. Keep only the raw slices needed by active queries; for profile data,
centroid again with zero baseline/threshold. Thus a below-noise ion can still
be measured. Do not apply the detection floor or minimum detected-scan count.

Take the maximum centroid intensity inside the anchored interval in each scan
(zero when absent). This is a forced-window measurement, not deconvolution of
unresolved or coisolated ions.

Require positive evidence within `max(ms2_rt_tolerance, 2 × local median MS1
interval)` of the original seed time. No local ion gives
internal `gapfill_status=no_local_ms1_signal`; no ion anywhere gives `no_ms1_signal`.
Overlapping candidate windows must not count the same raw centroid twice;
the former broad-search / 3× candidate-ranking rule is not used.

For the selected narrow EIC, interpolate onto a uniform time grid based on the
median MS1 interval, capped at four times the number of original observations.
Smooth with Gaussian sigma 0.6 grid points and find maxima at the configured
3% prominence and three-point separation, then valleys between them.
Select the basin containing the seed time; ties use apex distance then height.
Within it, trim toward the apex until the smoothed signal reaches the basin's
10th-percentile baseline plus 5% of its amplitude. Map these bounds outward to
original MS1 times. Flat traces retain the basin. If the seed time is outside
the resulting bounds plus `ms2_rt_tolerance`, report `no_local_peak` with blank
quantification. These are forced measurements, not noise-qualified detections.

Integrate original, unfiltered EIC values within those bounds, excluding
intervals above `gapfill_max_gap_seconds`. Do not subtract baseline, extrapolate
to window edges, or interpolate missing intensity for quantification. Store the
unchanged precursor mass and integration bounds in the table. Original seed time
and actual mass radius remain internal diagnostics, not redundant table columns.
Repeated refined peak-bounds queries merge when they recover the same known
polarity, mass within the narrow radius, apex time within `max(1e-6, ms2_rt_tolerance)`,
and each seed time lies within the other query's bounds plus `ms2_rt_tolerance`.
Repeated refined non-peak queries (`no_ms1_signal`, `no_local_ms1_signal`,
`no_local_peak`, `single_observation`, `sampling_limit`) likewise deduplicate
within `ms2` mass tolerance and `ms2_seed_rt_tolerance` so repeated PASEF MS2
triggers do not emit duplicate rows. The first retained measurement wins.
`gapfill_status` is exported directly in the Schema v14 feature table.

If a query exceeds 64 centroids in any slice, 100,000 retained mass values or
10,000 MS1 observations, stop collecting it, keep its MS2 references, and label
`sampling_limit` with blank quantification. No truncated-sample estimate is
published. A query is refined as soon as its time window finishes, and its raw
slices are released immediately. Only the narrow intensity/time trace needed
by enabled ion grouping survives. `ms2_gapfill_peak_retained_values` reports the
maximum simultaneously retained centroid pairs. These limits bound each query,
not the number of concurrent seeds.

With auto-tuning off or insufficient representatives, use the fixed-window
fallback: ±5 seconds, raw EIC radius `min(max(0.002 Da, m/z × 10 ppm), MS1 radius)`,
and no local mass or boundary refinement. Profile fallback takes the maximum raw profile sample.
Seed reuse has its own ±5-second anchor tolerance, independent of the search
window; changing one does not silently change the other. All these fallback
values are configurable. Older 0.4.0 used the broader MS2 mass tolerance for
this measurement. If no ion is found, use the median positive regional noise
threshold from up to the three closest compatible MS1 scans in the query
window. Default imputed height is 0.1× that reference; area remains missing,
scan count is zero, and `ms1_quant_status=imputed_noise` labels it explicitly.
The reference is in `apex_noise_threshold`, although there is no measured apex.
`gapfill_status` retains the original absence reason and is exported directly in
Schema v14 tables. `--gapfill-noise-fraction 0`
disables imputation. Missing scans, ambiguous polarity, unsupported noise,
peak-bound mismatch and collection limits remain unquantified. See the output
status reference; imputed height is not an observed signal or evidence for grouping.

To prevent pathological high-MS2 blanks and dda-PASEF runs from exploding via
noise-triggered `ms2_seeded` rows while preserving genuine weak and 1-peak
small-molecule MS2 seeds, three explicit quality guards record rejected MS2
scans in `unassigned_ms2` (preserving exact MS2 accounting):

- Unmatched MS2 precursors landing on an MS1 background-bleed or sawtooth span
  explicitly rejected by `peak_shape_guard` are skipped (`discarded_ms1_noise`)
  rather than resurrected as repeated seeded rows.
- Gap-filled raw EICs with `scan_count >= 5` that trigger the sawtooth/bleed
  `peak_shape_guard` (sparing smooth multi-isomer EICs) with low Gaussian
  similarity (`< 0.50`, or `< 0.70` on dense carpets where a 1-scan noise spike
  inflates delta-fit similarity) are pruned (`noisy_ms1_gapfill`).
- On dense shot-noise carpets (`noise_mode="adaptive"`, `noise_estimator="robust"`,
  majority dense centroid scans), phantom triggers with zero observed raw MS1
  signal (`no_ms1_signal`, `no_local_ms1_signal`, `no_local_peak`,
  `imputed_noise`, preserving `sampling_limit`) and sub-noise or jagged non-peak
  shot-noise hits lacking local signal, a 3-of-4 continuity core, or smooth
  chromatographic bell shape are pruned (`noise_floor_ms2_seed`). Sparse
  vendor-thresholded spectra (e.g., Orbitrap FTMS) retain `imputed_noise` and
  weak/1-peak small-molecule seeds unchanged.

## Polarity and reproducibility

- Extraction, pilot fitting, timing, gap filling and ion relations are separated
  by recorded polarity. Negative-mode intervals are measured between negative
  MS1 scans, including time spent on positive acquisition.
- An unknown-polarity MS2 can inherit polarity from an explicit reference to
  the latest retained MS1 of a known polarity; record that inference in JSON.
  It is never inferred from ion intensity or which feature happens to match.
- In mixed-polarity files, unresolved unknown MS2 gets its own seeded row with
  blank MS1 quantification. If all MS1 polarity metadata is absent but MS2
  explicitly contains both polarities, neither may borrow the pooled MS1.
  A single known polarity can still use entirely unknown-polarity MS1 exports.
- Preceding-MS1 precursor-intensity fallbacks are also rechecked after all
  polarities are known; ambiguous sources cannot drive best-MS2 ranking.
- Conflicting positive and negative flags on an mzML spectrum are a file error.
  Missing/incorrect vendor metadata cannot be reconstructed with certainty.

`parameter_tuning` in every JSON sidecar records the policy version, elapsed
time, search settings, rejected-candidate counts, chosen representatives,
per-polarity support/status, estimated/applied parameters and full effective
configs. Original requested settings are retained separately. Resume fingerprints
include this implementation and invalidate earlier outputs after changes.

Use `--no-auto-tune` for fixed settings. Explicit CLI overrides are protected,
even when equal to a built-in default. Non-default JSON/Python values are also
protected. To lock a default-valued JSON/Python setting while keeping the rest
automatic, include its name in `tuning_locked`. Exported default JSON values
remain fallback values unless changed or listed as locked. For example:

```bash
masscubex extract study -o results --workers 8
masscubex extract study -o results --mz-ppm 10 --ms2-mz-ppm 20
masscubex extract study -o fixed --no-auto-tune
masscubex extract study -o ungrouped --no-group-ions
```

## Limits of the evidence

Strong isolated peaks are useful calibration anchors, but weak-ion mass jitter,
saturation, unusual chromatography, heterogeneous acquisition regimes and export
rounding may differ. The Gaussian cutoff, error margins and floors above are heuristics,
not universal instrument specifications. Calibration does not prove DDA, resolve
DIA mixtures or certify ion identity. Narrow windows can miss signal; broad
windows can mix ions. Inspect the saved evidence and use overrides when needed.

Known-truth tests cover alternating polarities with different cadence, mass
jitter and peak width, both centroid/profile mzML/mzXML, missing polarity,
parent-reference inference, below-noise seeds, nearby interferents and separate
chromatographic peaks. Synthetic polarity-switching fixtures establish those
known-truth cases; they do not establish behavior for every instrument export.
