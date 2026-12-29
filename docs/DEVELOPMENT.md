# Development

Install the development dependencies and run the checks:

```bash
python -m pip install -e '.[dev]'
ruff check src tests
python -m pytest -q
# Pure-Python/Numba parity check:
MASSCUBEX_PURE_PYTHON=1 python -m pytest -q tests/test_v018_upgrades.py tests/test_v019_upgrades.py tests/test_ms2_seeding.py tests/test_study_pipeline.py
python -m build
```

Tests generate small synthetic mzML/mzXML fixtures in temporary directories.
Downloaded raw datasets, feature tables and benchmark reports are not required
or bundled. The CI matrix tests source and installed-wheel behavior on Linux,
macOS and Windows with Python 3.10–3.13.

## Code structure

### Stage 1 (single-file extraction)
- `pipeline.py` owns calibration, extraction, grouping and atomic table/JSON publication.
- `cli.py` schedules Stage 1 batch extraction and dispatches Stage 2 study commands.
- `readers.py`, `formats.py` and `acquisition.py` decode and screen input files.
- `upstream.py` contains the pinned MassCube scientific reference bodies;
  `upstream_adapter.py` connects them to streaming input.
- `features.py`, `summary.py`, `measurements.py` and `chromatograms.py` implement
  trace tracking, splitting and measurement execution.
- `noise.py`, `noise_regions.py` and `centroid.py` implement adaptive MS1 noise and mass detection.
- `consistency_noise.py`, `consistency_kernels.py`, `consistency_cache.py` and
  `profile_noise.py` implement the optional intensity-consistency estimator.
- `tuning.py`, `calibration.py`, `pilot_sampling.py` and `mass_tolerance*.py`
  select qualified representatives and estimate regional tolerances.
- `ms2.py`, `gapfill.py` and `gapfill_refinement.py` perform MAP MS2 association,
  PIF-weighted `best_ms2` selection, and qualitative MS2 seeding/bleed folding.
- `grouping*.py` implement dual-step DAG isotope, adduct and ISF assignments.
- `output.py` selects per-file columns and writes rounded TSV/Parquet tables (Schema v16).

### Stage 2 (study-scale pipeline & USI lookup)
- `study_io.py` defines study Parquet schemas (`samples`, `aligned_features`,
  `aligned_observations`, `ms2_index`), sample-table ingestion, and atomic IO.
- `cohorting.py` performs polarity splitting and optional heterogeneous cohort clustering.
- `rt_correction.py` implements CV-gated slope-bounded Huber-LOWESS RT warping.
- `alignment.py` runs 1-to-1 MS2-disambiguated alignment and emits `ms2_index.parquet`.
- `study_gapfill.py` runs streaming profile-aware locally-validated EIC gap filling.
- `ion_network.py` performs two-tier neutral-mass clique cross-sample ion networking.
- `normalization.py` implements LOO-CV guarded QC-RLSC and float64 PQN/TIC/median/ISTD.
- `ms2_io.py` and `annotation.py` provide on-demand MS2 reading, exact float64
  entropy/cosine similarity, and polarity-strict exact-match library search.
- `stats.py` implements pure NumPy/SciPy SVD PCA and differential statistics with BH-FDR.
- `usi.py` parses HUPO-PSI/MASST USIs and maps them back to aligned features and cohort quantification.
- `workflow.py` orchestrates `run_study()` (Stage 2) and `run_workflow()` (Stage 1 + Stage 2).

### Native C++17 accelerator
- `native_pipeline.py` and `_native_src/` (`common.hpp`, `xml_reader`, `core_ops`,
  `ms2_grouping`, `study_ops`, `module`) provide the optional bit-for-bit identical
  C++17 native engine for both Stage 1 and Stage 2 (`MASSCUBEX_PURE_PYTHON=1`
  forces pure-Python/Numba execution; `MASSCUBEX_DECODE_THREADS=N` sets Stage 1
  threads; `MASSCUBEX_STUDY_THREADS=N` sets Stage 2 C++ threads).

## Numerical and publication rules

Keep the pinned upstream bodies in `src/masscubex/upstream.py` and
`tests/upstream_masscube.py` unchanged, including their attribution. The saved
function hashes and independent reference comparisons guard those algorithms.
Preserve bit-for-bit C++17 vs pure-Python parity, round only when serializing,
and never enable fast-math on Numba kernels.

After changing a helper used by compiled modules, remove the generated Numba
`.nbc`/`.nbi` caches under `src/masscubex/__pycache__` before verification.
Never package caches or commit private local/server paths or benchmark dumps.
