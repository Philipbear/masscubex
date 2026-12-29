# MassCubeX

Fast, native `float64` two-stage LC-MS metabolomics platform from raw `mzML`/`mzXML`
to compact Zstd Parquet feature tables, study-scale alignment, gap filling, ion
networking, normalization, exact-match MS/MS annotation, statistics, and MASST
USI-to-quantification lookup — originally inspired by
[MassCube](https://github.com/huaxuyu/masscube).

- **Stage 1 (`masscubex extract`)**: Independent, resumable, streaming single-file
  MS1/MS2 feature extraction designed for repository-scale archives (centroid &
  profile MS1/MS2, ion mobility / timsTOF PASEF collapsing, polarity switching,
  scale-invariant robust noise & 2D column-bleed filtering, automatic mass/RT
  calibration, PIF-weighted `best_ms2`, 100% non-empty MS2 retention decoupled
  from MS1 peak quality, and dual-step DAG isotope/adduct/ISF grouping).
- **Stage 2 (`masscubex study` & modular subcommands)**: On-demand post-extraction
  study analysis directly on Stage 1 feature tables — heterogeneous cohort
  partitioning (`cohorts`), CV-gated RT correction & 1-to-1 MS2-disambiguated
  alignment (`align`), streaming C++17 EIC gap filling (`gapfill`), cross-sample
  neutral-mass clique ion networking (`group`), LOO-CV guarded QC-RLSC & float64
  virtual-median PQN normalization (`normalize`), polarity-strict exact-match
  MS/MS identity search (`annotate`, entropy + cosine, zero `pickle`), pure
  NumPy/SciPy SVD PCA & differential statistics (`stats`, zero `scikit-learn`),
  and instant MASST USI reverse lookup (`lookup-usi`).

## Install

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Philipbear/masscubex.git
cd masscubex
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Linux and macOS, `pip install` automatically compiles the optional native
C++17 accelerator extension (`masscubex._native`) when a C++17 compiler and
`zlib` headers are available, delivering 10–30× single-file speedup and C++17
acceleration across Stage 2 kernels (alignment, streaming gapfill, ion network,
QC-RLSC, mmap `.msp`/`.mgf` library loading, parallel MS/MS search, and
non-parametric statistics) with bit-for-bit parity against the pure-Python/Numba
fallback (`MASSCUBEX_PURE_PYTHON=1`). Built-in MS-Numpress (`linear`, `pic`,
`slof`) decoders work out of the box in both engines; see
[docs/USAGE.md](docs/USAGE.md#built-in-ms-numpress-decoding).

## Quick start

### Stage 1: Single-file feature extraction (`extract`)

Extract one file, a directory tree, or a manifest containing one input path per line:

```bash
masscubex extract sample.mzML -o features
masscubex extract /path/to/raw_study -o features --workers 4 --resume
masscubex extract --manifest files.txt -o features --workers 4 --resume
```

Parquet with Zstd compression is the **default** (`--format tsv` is optional).
`.mzML`, `.mzXML`, and their `.gz` forms are accepted.

### Stage 2: Study-scale analysis on Stage 1 tables (`study` / modular commands)

Run the full Stage 2 pipeline directly on extracted Stage 1 Parquet tables:

```bash
masscubex study features/ -o study_out \
  --sample-table samples.csv \
  --msms-library reference_pos.msp \
  --workers 4
```

Or run a combined Stage 1 + Stage 2 workflow in one command:

```bash
masscubex workflow /path/to/raw_study -o study_out --workers 4
```

Every Stage 2 stage is also an independent subcommand (`cohorts`, `align`,
`gapfill`, `group`, `normalize`, `annotate`, `stats`, `lookup-usi`):

```bash
masscubex cohorts features/ --cohort-mode auto
masscubex align features/ -o study_out --cohort-mode polarity
masscubex gapfill study_out --workers 4
masscubex group study_out
masscubex normalize study_out --sample-table samples.csv
masscubex annotate study_out --msms-library library.msp --entropy-cutoff 0.75 --cosine-cutoff 0.70
masscubex stats study_out --sample-table samples.csv
```

### MASST USI → aligned feature & quantification lookup (`lookup-usi`)

Every aligned cohort with MS/MS writes an ultra-compact `ms2_index.parquet`
(~2–5 bytes per MS2 scan, Parquet v2 `DELTA_BINARY_PACKED` + Zstd-6; omitted on
MS1-only cohorts) mapping **every** associated MS2 scan (`:scan:`, `:index:`,
and fallback `:nativeId:` for SCIEX/Waters) back to its `aligned_feature_id`.
Feed MASST match tables (`.tsv`/`.csv` with a `USI` column) or plain-text USI
lists directly into `lookup-usi` across one or multiple aligned studies:

```bash
masscubex lookup-usi study_dir_1 study_dir_2 \
  --usi-file masst_matches.tsv \
  -o masst_quant_out \
  --format parquet --include-missing
```

```python
from masscubex import lookup_usis

res = lookup_usis(
    ["study_dir_1", "study_dir_2"],
    ["mzspec:MSV000094756:sample.mzML:scan:1234"],
    include_quant=True,
    include_missing_samples=True,
)
# res.matches: feature summary, quant_reliable, adduct, annotation, stats
# res.quantification: full per-sample peak_height, peak_area, norm_intensity, group
```

## Outputs & schema highlights

- **Stage 1 (Schema v16, 30 default lightweight columns)**: Zstd Parquet +
  JSON sidecar (`peak_height`, `peak_area`, `gaussian_similarity`, RT/FWHM,
  `ms2_scan_numbers`, `ms2_spectrum_indices`, PIF-weighted `best_ms2_*` metadata
  including `best_ms2_precursor_purity`, `feature_origin`, `ms1_quant_status`,
  adduct/charge/isotope/ISF labels). Full MS2 peak arrays are never stored in
  the feature table.
- **Qualitative MS2 retention decoupled from MS1 peak quality**: All non-empty
  DDA MS2 scans are preserved — weak/poor MS1 peaks are flagged
  `ms1_quant_status="poor_ms1_peak"` and persistent column-bleed triggers are
  folded into a single `persistent_bleed` feature per `(polarity, m/z)`. Stage 2
  annotates 100% of MS2 features while isolating `quant_reliable=False` features
  from normalization factors, PCA, and differential statistics.
- **Stage 2 outputs (compact Zstd Parquet + JSON only)**: `samples.parquet`,
  `aligned_features.parquet`, sparse `aligned_observations.parquet`,
  `ms2_index.parquet` (when MS2 present), `workflow_metadata.json`, and
  `cohorts.json` (for multi-cohort directories). No `.msp` exports, no
  `msi_level` column, no `pickle.load`, no `scikit-learn` dependency.

## Noise, DIA, and error resilience

- **Scale-invariant MS1 noise**: `--noise-estimator robust` (`--noise-sigma 3.5`,
  `--peak-shape-guard`) adapts between sparse FTMS spectra and dense Q-TOF /
  profile shot-noise carpets in fixed 100 Da bins, paired with a 2D EIC
  persistent background bleed filter and apex-SNR hysteresis.
- **Vendor converter resilience**: Handles MS-Numpress, profile/centroid auto-inference,
  ion mobility / timsTOF PASEF frame collapsing, non-UTF-8 XML metadata,
  Agilent empty-scan `(0.0, 0.0)` placeholders, Shimadzu IT-TOF mid-run empty
  `rt=0.0` scans, and truncated/corrupt files (isolated per file in batch reports
  without halting the study).
- **Confirmed DIA**: Produces MS1-only feature tables by default
  (`--dia-policy process`; `--dia-policy skip` or `error` available).

## Performance & memory

Measured with the compiled C++17 native engine (`v0.20.0`, GCC / Linux, Python 3.12):

- **Stage 1 single-file extraction**: **40–57× faster** than upstream MassCube
  1.2.22 (`0.14–1.48 s/file` across Thermo Orbitrap, Agilent Q-TOF, SCIEX
  TripleTOF, Waters Q-TOF, Shimadzu, and Bruker Q-TOF/timsTOF) and **10–31×
  faster** than pure-Python/Numba MassCubeX with `0.0e+00` bit-for-bit parity.
- **Bounded streaming RSS on multi-GB files**: 351 MB timsTOF PASEF (**3.66 s**,
  **425 MB** peak RSS), 778 MB profile mzML (**9.54 s**, **380 MB** peak RSS),
  1.25 GB profile mzML (**1.85 s**, **315 MB** peak RSS), 13.1 GB / 1.42B-point
  profile mzML (**447 MB** peak RSS, 0 MB temp spill).
- **Stage 2 study pipeline**: Full 20–24 file studies (`extract → align →
  gapfill → group → normalize`) complete in **13–32 s** with exact `0.0`
  C++17 vs pure-Python parity verified across 87,527 aligned features / 305,989
  observations; 6.3 GB / 1.94M-spectrum HRAM `.msp` loads in **~25–37 s** and
  searches ~20k MS2 features in **< 2 s**; `ms2_index.parquet` averages **2.1–4.6
  bytes per MS2 scan** (0.5% of observations on Orbitrap) and resolves 1,750
  cross-study MASST USIs + full cohort quantification in **460 ms**.

Environment variables: `MASSCUBEX_DECODE_THREADS=N` (Stage 1 threads),
`MASSCUBEX_STUDY_THREADS=N` (Stage 2 C++ threads), `MASSCUBEX_TMPDIR` (spill
directory), `MASSCUBEX_PURE_PYTHON=1` (pure-Python/Numba reference path).

## Documentation & license

[CLI & Usage](docs/USAGE.md) · [Methods](docs/METHODS.md) ·
[Calibration](docs/AUTO_TUNING.md) · [Ion grouping](docs/ION_GROUPING.md) ·
[DIA detection](docs/ACQUISITION.md) · [Algorithm changes](docs/UPSTREAM_COMPARISON.md) ·
[Development](docs/DEVELOPMENT.md)

Apache License 2.0, with retained BSD notices for NumPy/SciPy compatibility
code. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [third-party licenses](licenses).
