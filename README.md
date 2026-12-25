# MassCubeX

Fast, float64 single-file LC-MS feature extraction from mzML or mzXML to Parquet/TSV,
originally inspired by [MassCube](https://github.com/huaxuyu/masscube).
MassCubeX supports centroid and profile MS1/MS2 data, ion mobility (drift-time / 1/K0)
frame collapsing, polarity switching, scale-invariant robust MS1 noise filtering,
automatic mass/RT calibration, MAP MS/MS association, dual-step DAG isotope/adduct/ISF
grouping, and resumable repository-scale execution.
Dataset alignment is a separate downstream task.

## Install

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Philipbear/masscubex.git
cd masscubex
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
masscubex warmup
```

On Windows, activate with `.venv\Scripts\activate`. Built-in Numba/NumPy MS-Numpress
(`linear`, `pic`, `slof`) decoders work out of the box without external C++ extensions;
see the [installation guide](docs/USAGE.md#optional-numpress-decoder).

## Command-line usage

Extract one file, a directory tree, or a manifest containing one input path per line:

```bash
masscubex extract sample.mzML -o features
masscubex extract /data/study -o features --workers 4 --resume
masscubex extract --manifest files.txt -o features --workers 4 --resume
```

Directories are searched recursively. Manifest paths are relative to the manifest
file. `.mzML`, `.mzXML`, and their gzip forms are accepted. Each worker processes
an independent file; reduce `--workers` for large files or limited RAM.
`--resume` verifies completed outputs and reprocesses stale or incomplete results.

Parquet with Zstd compression is the **default**. To request TSV:

```bash
masscubex extract sample.mzXML -o features --format tsv
```

### Choose output columns

The default table (schema v14) has 26 lightweight scalar columns, including
**peak height**, RT boundaries, `scan_count`, `fwhm_seconds`, `noise_score`,
`apex_scan_index`, all associated MS/MS scan numbers, lightweight best-MS/MS
metadata (`best_ms2_scan_number`, `best_ms2_spectrum_index`,
`best_ms2_precursor_mz`, `best_ms2_isolation_width`, `best_ms2_peak_count`,
`best_ms2_fragment_intensity`), feature origin, `gapfill_status`, and compact
adduct/charge/isotope/in-source-fragment labels. Full MS/MS peak arrays are
never stored in the feature table.

| Option | Effect |
| --- | --- |
| `--include-peak-area` | Add peak area alongside height |
| `--quant-method peak_area` | Export area instead of height |
| `--include-ion-relations` | Add detailed ion-group relationships |
| `--include-apex-noise-threshold` | Add the local apex noise threshold |
| `--include-gaussian-similarity` | Add the Gaussian peak-shape score |

```bash
masscubex extract sample.mzML -o features --include-peak-area --include-ion-relations
```

RT and FWHM are in seconds (two decimals); m/z has five decimals, isolation
width has three, and intensities, areas, noise scores, correlation and shape
scores have four decimals (preserving normalized sub-unit intensities). Tables
have source-path hashes in their filenames to avoid collisions, plus a JSON
sidecar containing parameters, calibration, acquisition information and
exceptional MS/MS identifier lookups.

### Noise, grouping and saved parameters

The default MS1 noise estimator (`--noise-estimator robust`, `--noise-sigma 3.5`)
is scale-invariant and adapts automatically between sparse vendor-thresholded
spectra (e.g., Orbitrap FTMS) and dense shot-noise spectra (e.g., Q-TOF,
profile, or floor-tied blanks) in fixed 100 Da bins. Legacy `--noise-estimator
low_tail`, `clipped`, and `consistency` estimators remain available:

```bash
masscubex extract sample.mzML -o features --noise-estimator consistency
masscubex adducts
masscubex extract sample.mzML -o features --adducts 1-15,22,23
masscubex defaults > params.json
masscubex extract /data/study -o features --config params.json --workers 4 --resume
masscubex extract --help
```

Explicit flags override JSON settings. Auto-tuning, profile centroiding,
MS/MS-seeded gap filling and ion grouping are enabled by default.

## Failed files and DIA

Corrupt or missing files are recorded and processing continues. Confidently
recognized DIA acquisitions, including AIF/MSᴱ, SWATH and mixed DDA/DIA files,
produce **MS1 feature tables** by default. DDA-style MS/MS association,
MS2-seeded features and MS2-based in-source-fragment grouping are disabled for
those files; MS1 isotope/adduct grouping remains enabled. No DIA deconvolution
is performed. Files without MS1 scans receive a specific file error.
Use `--dia-policy skip` or `error` for an explicit exclusion policy.
Unknown acquisition modes retain the ordinary configured processing, with
their uncertainty recorded. JSON sidecars retain both requested `config` and
per-file `effective_config`, plus the applied `acquisition_policy`.

Each run writes `features/reports/<run-id>/` containing `summary.json`,
`errors.tsv`, `skipped.tsv`, and `files.jsonl`. A batch with file errors finishes
with a nonzero exit code; global setup or storage failures can abort a run.
After repairing inputs, retry the error list:

```bash
masscubex extract --retry-errors features/reports/RUN_ID/errors.tsv -o features --resume
```

## Speed

On five centroid mzXML files on an Apple M2 Max, matched extraction was
**16.6× faster with adaptive MS1 noise** and **5.0× with fixed intensity floors**
than MassCube 1.2.22. Calibration, profile centroiding and MS/MS seeding were
disabled for these comparisons; speed depends on input and settings.

## Methods and license

As of v0.18.0, MassCubeX uses native `float64` preprocessing, scale-invariant
robust MS1 noise estimation, weighted-`m/z` tracing with physical gap limits,
non-overlapping valley segmentation with smooth multi-isomer preservation,
MAP MS/MS association, and dual-step (`+1/z`, `+2/z`) DAG isotope/adduct/ISF
grouping. See [algorithm changes](docs/UPSTREAM_COMPARISON.md).

[CLI reference](docs/USAGE.md) · [Methods](docs/METHODS.md) ·
[Calibration](docs/AUTO_TUNING.md) · [Ion grouping](docs/ION_GROUPING.md) ·
[DIA detection](docs/ACQUISITION.md) · [Development](docs/DEVELOPMENT.md)

Apache License 2.0, with retained BSD notices for NumPy/SciPy compatibility
code. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [third-party licenses](licenses).
