# MassCubeX v0.19.0 Algorithms and Evolution from Upstream MassCube

MassCubeX started from [huaxuyu/masscube](https://github.com/huaxuyu/masscube)
1.2.22 (`356748ede691862b9a87f67812db5e728a703b9d`). Starting in v0.18.0 and
refined in **v0.19.0**, MassCubeX intentionally drops bit-for-bit compatibility
with upstream numerical artifacts (float32 truncation, integer intensity
truncation, valley double-counting, `n<3 -> r=1.0`, `+1.0 Da` M+1, hardcoded
300-line Orbitrap MS2 cutoff, etc.) in favor of scientifically sound,
scale-invariant `float64` algorithms accelerated by an optional bit-for-bit
identical C++17 native engine (`masscubex._native`).

## Current defaults (v0.19.0)

| Step | v0.19.0 default |
| --- | --- |
| Execution engine | Optional compiled C++17 accelerator (`masscubex._native`: fused single-pass `read_and_inspect`, `mmap` XML scanner, strict RFC 1952 `inflateInit2` gzip, parallel base64/zlib/MS-Numpress decode, inline parallel profile centroiding, block-pooled `TracePool` with 1-Da L1 bucket lookup and LSD radix sort, indexed EIC bleed filter, MAP MS2/gapfill, and DAG grouping) with automatic bit-for-bit identical pure-Python/Numba fallback (`MASSCUBEX_PURE_PYTHON=1`) |
| Scan representation | Full `float64` m/z and intensities throughout preprocessing, centroiding, tracing, and grouping |
| MS-Numpress decoding | Built-in C++17 and Numba/NumPy `linear` (including valid 1-peak 12-byte payloads), `pic`, and `slof` decoders |
| Acquisition & reader | Sniffs XML root tag for misnamed files; tolerates excess base64 padding, negative optional MS2 sentinels, and empty optical `msLevel`; rejects `chromatogram_only`, `non_ms_only`, and `non_chromatographic` (MALDI / direct-infusion) exports; recognizes DIA/AIF/MS^E (including >256 windows and observed-range fallback) and collapses drift-time / 1/K0 IM frames per polarity |
| Unlabelled MS1 mode | `--infer-ms1-representation` (default on) infers profile vs centroid representation across scans when mode metadata is missing |
| MS1 noise filtering & 2D bleed suppression | `--noise-estimator robust` (`--noise-sigma 3.5`) in fixed 100 Da bins: detects dense or tight-spread shot-noise carpets (`m >= 1500/100 Da`, or `m >= 600` with `full_sig <= 0.85` / `tie_frac >= 0.10`, avoiding Orbitrap dense-elution cliffs) using log-space upper-semi-MAD with iterative linear fallback, while keeping wide-dynamic-range vendor-thresholded spectra in gentle low-tail mode; followed by a 2D EIC persistent background bleed filter (`eic_bleed_flags`, rejecting features that do not rise `>= 3×` above local/global same-`m/z` background while preserving real peaks riding on bleed and closely-eluting isomers, active even with `--no-group-ions`) |
| Profile MS1 | Centroids in `float64` first (with continuous-baseline spike protection; inline parallel centroiding avoids disk spill on MS1-only/DIA profile files), merges adjacent centroids with diameter-bounded clustering, then applies unified robust noise filtering |
| Trace matching | Running `float64` intensity-weighted mean `m/z`, exact midpoint tie resolution, regional auto-tuned radii; `max_gap_scans=3` and auto-tuned physical `max_gap_seconds` |
| Peak filtering & splitting | `min_scans=5`, 3-of-4 scan continuity core, non-overlapping half-open valley splits (no double-counting) with 0.80 valley depth guard; apex-SNR hysteresis (`height >= 2.5 × threshold`, relaxed to `>= 1.8 × threshold` for clean bell peaks `gsim >= 0.80`) plus flat/edge guard for `snr < 10.0` (preserving saturated peaks and noiseless fixtures); smooth multi-isomer EICs (`jitter < 1.0`, `median/apex < 0.25`) segment cleanly while noisy sawtooth/flat ribbons (`gsim < 0.50` or `noise_score > 6.0`) are discarded |
| Feature mass & quantification | Intensity-weighted central `m/z` (`>= 50%` apex height), un-truncated `float64` peak height and trapezoidal area (`intensity * seconds`), plus `fwhm_seconds`, `noise_score`, `scan_count`, and `apex_scan_index` |
| MS2 preprocessing & association | No hardcoded `"orbitrap"` 10,000 floor (`ms2_min_intensity=0.0` + relative filter); profile MS2 spectra are centroided; MAP scoring (`instantaneous MS1 intensity * Gaussian mass likelihood`); `apex_fallback` picks closest scan to RT apex; `precursor_count > 1` properly excluded as `multiple_precursors`; when MS1 tunes with <20 MS2 anchors, MS2 tolerance scales from tuned MS1 (`ms1_fallback`) instead of ±0.1 Da; `ms2_seeded` skips discarded MS1 noise/bleed spans (`discarded_ms1_noise`), prunes 1–2 scan dense-carpet shot-noise spikes via 3-scan `core3_level` (`noisy_ms1_gapfill`, `noise_floor_ms2_seed`), and populates shape/FWHM/noise metrics on `fixed_window` seeds |
| Ion grouping | Stage-1 dual-step (`+1/z`, `+2/z`) DAG isotope envelope discovery (handles `Br`/`Cl`/`S` missing `M+1` and `M+2`/`M+4 > M+0`, rejects `+H2` `+2.01565 Da`, resolves `z=1,2,3` with nuclear defect bands and fractional `+1/z` requirement, unique best node per step, raw-trace correlation fallback for below-noise `ms2_seeded`, and strictly leaf-only absorption of co-eluting weak `scan_count < 3` `ms2_seeded` isotope candidates), followed by NumPy 1.x & 2.x float64 CSR adduct, `neutral_loss`, and strict `frag_mz < anchor.mz` ISF grouping requiring `n >= 3` shared positive scans |
| Output table | Schema v14 Parquet (Zstd) or TSV with 26 lightweight scalar columns (4-decimal intensities/areas/relative intensities); full MS2 peak arrays are never stored in Parquet |
