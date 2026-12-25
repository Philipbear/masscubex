# MassCubeX v0.18.0 Algorithms and Evolution from Upstream MassCube

MassCubeX started from [huaxuyu/masscube](https://github.com/huaxuyu/masscube)
1.2.22 (`356748ede691862b9a87f67812db5e728a703b9d`). As of **v0.18.0**,
MassCubeX intentionally drops bit-for-bit compatibility with upstream numerical
artifacts (float32 truncation, integer intensity truncation, valley double-counting,
`n<3 -> r=1.0`, `+1.0 Da` M+1, hardcoded 300-line Orbitrap MS2 cutoff, etc.) in
favor of scientifically sound, scale-invariant `float64` algorithms validated
across diverse Orbitrap, Q-TOF, timsTOF/IM, and profile LC-MS datasets.

## Current defaults (v0.18.0)

| Step | v0.18.0 default |
| --- | --- |
| Scan representation | Full `float64` m/z and intensities throughout preprocessing, centroiding, tracing, and grouping |
| MS-Numpress decoding | Built-in Numba/NumPy `linear` (including valid 1-peak 12-byte payloads), `pic`, and `slof` decoders |
| Acquisition & reader | Sniffs XML root tag for misnamed files; tolerates excess base64 padding, negative optional MS2 sentinels, and empty optical `msLevel`; rejects `chromatogram_only`, `non_ms_only`, and `non_chromatographic` (MALDI / direct-infusion) exports; recognizes DIA/AIF/MS^E (including >256 windows and observed-range fallback) and collapses drift-time / 1/K0 IM frames per polarity |
| Unlabelled MS1 mode | `--infer-ms1-representation` (default on) infers profile vs centroid representation across scans when mode metadata is missing |
| MS1 noise filtering | `--noise-estimator robust` (`--noise-sigma 3.5`) in fixed 100 Da bins: detects dense or tight-spread shot-noise carpets (Q-TOF, profile centroids, floor-tied blanks, flat FT backgrounds) using log-space upper-semi-MAD with iterative linear fallback, while keeping wide-dynamic-range vendor-thresholded spectra (Orbitrap FTMS) in gentle low-tail mode without scan-to-scan cliffs |
| Profile MS1 | Centroids in `float64` first (with continuous-baseline spike protection), merges adjacent centroids with diameter-bounded clustering, then applies unified robust noise filtering |
| Trace matching | Running `float64` intensity-weighted mean `m/z`, exact midpoint tie resolution, regional auto-tuned radii; `max_gap_scans=3` and auto-tuned physical `max_gap_seconds` |
| Peak filtering & splitting | `min_scans=5`, 3-of-4 scan continuity core, non-overlapping half-open valley splits (no double-counting) with 0.80 valley depth guard; smooth multi-isomer EICs (`jitter < 1.0`, `median/apex < 0.25`) segment cleanly while noisy flat/sawtooth ribbons (`gsim < 0.50`) are discarded |
| Feature mass & quantification | Intensity-weighted central `m/z` (`>= 50%` apex height), un-truncated `float64` peak height and trapezoidal area (`intensity * seconds`), plus `fwhm_seconds`, `noise_score`, `scan_count`, and `apex_scan_index` |
| MS2 preprocessing & association | No hardcoded `"orbitrap"` 10,000 floor (`ms2_min_intensity=0.0` + relative filter); profile MS2 spectra are centroided; MAP scoring (`instantaneous MS1 intensity * Gaussian mass likelihood`); `apex_fallback` picks closest scan to RT apex; `precursor_count > 1` properly excluded as `multiple_precursors`; when MS1 tunes with <20 MS2 anchors, MS2 tolerance scales from tuned MS1 (`ms1_fallback`) instead of ±0.1 Da; `ms2_seeded` skips discarded MS1 bleed spans (`discarded_ms1_noise`) and prunes sawtooth / dense-carpet shot-noise EICs (`noisy_ms1_gapfill`, `noise_floor_ms2_seed`) |
| Ion grouping | Stage-1 dual-step (`+1/z`, `+2/z`) DAG isotope envelope discovery (handles `Br`/`Cl`/`S` missing `M+1` and `M+2`/`M+4 > M+0`, rejects `+H2` `+2.01565 Da`, resolves `z=1,2,3` with nuclear defect bands and fractional `+1/z` requirement, unique best node per step, raw-trace correlation fallback for below-noise `ms2_seeded`, and strictly leaf-only absorption of co-eluting weak `scan_count < 3` `ms2_seeded` isotope candidates), followed by NumPy 1.x & 2.x float64 CSR adduct, `neutral_loss`, and strict `frag_mz < anchor.mz` ISF grouping requiring `n >= 3` shared positive scans |
| Output table | Schema v14 Parquet (Zstd) or TSV with 26 lightweight scalar columns (4-decimal intensities/areas/relative intensities); full MS2 peak arrays are never stored in Parquet |
