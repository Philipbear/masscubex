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
```

On Linux and macOS, `pip install` automatically compiles the optional native
C++17 accelerator extension (`masscubex._native`) when a C++17 compiler and
`zlib` headers are available, delivering 10–17× speedup over the pure-Python/Numba
engine with bit-for-bit identical output. If no C++ toolchain is available (or on
Windows, or when `MASSCUBEX_PURE_PYTHON=1` is set), MassCubeX transparently falls
back to its built-in pure-Python/Numba engine (`masscubex warmup` pre-compiles
Numba kernels for the fallback path). Built-in MS-Numpress (`linear`, `pic`,
`slof`) decoders work out of the box in both engines; see the
[installation guide](docs/USAGE.md#built-in-ms-numpress-decoding).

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

The default MS1 noise pipeline (`--noise-estimator robust`, `--noise-sigma 3.5`,
`--peak-shape-guard`) is scale-invariant and adapts automatically between sparse
vendor-thresholded spectra (e.g., Orbitrap FTMS) and dense shot-noise spectra
(e.g., Q-TOF, profile, or floor-tied blanks) in fixed 100 Da bins, paired with a
2D EIC persistent background bleed filter, apex-SNR hysteresis, and dense-carpet
MS2-seed pruning so normal solvent blanks stay compact (`< 3,000` features across
Orbitrap, Q-TOF, timsTOF/IMS, and profile blanks) without sacrificing true
biological peaks or halogen isotope envelopes. Legacy `--noise-estimator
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

With the compiled C++17 native engine (`v0.19.0`, single-pass fused XML
inspection + parallel decode + inline profile centroiding + block-pooled trace
tracking), measured end-to-end on real public LC-MS datasets (Ubuntu Linux
server, GCC 14.3, Python 3.12):

- **Single file vs upstream MassCube 1.2.22** (matched settings, even with
  upstream accelerated by MassCubeX's `lxml` reader and Numba noise):
  **40.4×–48.6× faster** on 1 thread and **48.2×–56.8× faster** on 8 threads
  (`0.43–0.69 s/file` vs `23.5–34.8 s/file` on Orbitrap DDA files; full default
  pipeline with auto-tuning, 2D bleed filtering, MS2 seeding, and DAG grouping
  runs in `0.59–0.79 s/file`).
- **Single file vs pure-Python/Numba MassCubeX**: **10.4×–16.5× faster** with
  zero-diff row-for-row parity (verified across Orbitrap, Q-TOF, timsTOF/IM, and
  profile mzML/mzXML files).
- **Multi-worker batch** (`--workers 32` across 64 Orbitrap `.mzML` files,
  1.71 GiB total): **9.90 s** matched (`0.155 s/file`, `173 MB/s`, **~215×**
  throughput vs single-worker boosted upstream) and **10.36 s** with full
  defaults (`0.162 s/file`, `165 MB/s`).
- **Large multi-gigabyte files & bounded streaming RSS**: 11.3 GB / 1.26B-point
  profile mzML (**~332 MB** peak RSS, **0 MB** temp spill), 13.1 GB / 1.42B-point
  profile mzML (**~447 MB** peak RSS, **0 MB** temp spill), and 4.25 GB /
  1.27M-spectrum (786k MS2) IM+PASEF mzML (**~845 MB** peak RSS) — streaming with
  sliding-prefix `munmap`, inline profile post-filtering, bounded `pread()` spill
  stores (`--scan-cache-mb`, respecting `MASSCUBEX_TMPDIR`/`TMPDIR`), and in-place
  EIC indexing.

Set `MASSCUBEX_DECODE_THREADS=N` to tune single-file parallelism (default up to
8; automatically pinned to 1 per worker in multi-worker batches), `MASSCUBEX_TMPDIR`
to override the spill directory, or `MASSCUBEX_PURE_PYTHON=1` to force the
pure-Python/Numba reference path.

## Methods and license

As of v0.19.0, MassCubeX pairs native `float64` preprocessing, universal 2D
noise & column-bleed filtering, apex-SNR hysteresis, weighted-`m/z` tracing with
physical gap limits, non-overlapping valley segmentation, MAP MS/MS association,
and dual-step (`+1/z`, `+2/z`) DAG isotope/adduct/ISF grouping with an optional
bit-for-bit identical C++17 native engine. See
[algorithm changes](docs/UPSTREAM_COMPARISON.md).

[CLI reference](docs/USAGE.md) · [Methods](docs/METHODS.md) ·
[Calibration](docs/AUTO_TUNING.md) · [Ion grouping](docs/ION_GROUPING.md) ·
[DIA detection](docs/ACQUISITION.md) · [Development](docs/DEVELOPMENT.md)

Apache License 2.0, with retained BSD notices for NumPy/SciPy compatibility
code. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [third-party licenses](licenses).
