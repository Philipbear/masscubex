# Ion grouping (DAG isotope envelopes, adducts, neutral losses and ISF)

Grouping runs by default and changes ion annotations (`adduct`, `charge`,
`group_id`, `isotope_state`, `is_in_source_fragment`, and optional
`ion_relations`), without altering feature intensities or MS2 ownership.
See [algorithm overview](UPSTREAM_COMPARISON.md).

## Stage 1: Dual-step (`+1/z`, `+2/z`) DAG isotope envelopes

Before adduct matching, MassCubeX discovers isotope envelopes globally per
polarity in descending charge order (`z = 3, 2, 1`) using a directed acyclic
graph over `+1/z` and `+2/z` nuclear mass-defect bands with file-calibrated
differential mass tolerances, `n >= 3` shared positive scans, and EIC Pearson
correlation (default `>= 0.85`; `>= 0.88` for `z > 1`):

- Handles halogenated and sulfur-containing patterns (`Cl`, `Br`, `S`) where
  `M+1` is weak/absent or `M+2`/`M+4` exceeds `M+0`, peeling independent
  monoisotopic envelopes within connected components (recovering closely-eluting
  isomers) and selecting a unique best node per integer step.
- Rejects `+H2` (`+2.01565 Da`) non-isotope pairs across all steps `>= 2`
  (`M+0→M+2`, `M+1→M+3`, `M+2→M+4`, ...) via tight nuclear mass-defect bounds
  (`1.9950..2.0070 Da` for `+2`, 2-step differences capped below `2.0110/z`,
  cumulative offset capped at `step × 1.0055/z`) even under wide Q-TOF
  tolerances.
- Requires a genuine fractional `+1/z` edge in the committed envelope for
  `z > 1` so `+2/(z=2)` (`+1.00 Da`) never collides with `z=1` `13C`.
- Because `GroupingSpectra` stores post-noise-filter MS1 centroids while
  `ms2_seeded` features carry raw unfiltered MS1 traces, below-noise `ms2_seeded`
  features with `scan_count >= 3` also check direct trace correlation against
  MS1 parents.
- **Weak `ms2_seeded` leaf absorption**: `ms2_seeded` features with
  `scan_count < 3` (including `scan_count == 0` imputed/absent MS1) that
  co-elute tightly inside an MS1-supported (`>= 3`-scan) parent's bounds within
  the `+1/z` or `+2/z` nuclear mass-defect band (tight `<= 5 mDa` MS2 bound,
  `+1/z` capped below `1.0055/z` vs `+H`, universal `+H2` guard, unique
  unoccupied `(root, step)` slot, and parent intensity dominance) are absorbed
  strictly as leaf isotope children (`correlation: null`, `shared_scans: 0..2`,
  with Parquet/TSV parity). Weak leaves never become `M+0` roots, never infer
  `z > 1`, and never chain to further leaves.

## Stage 2: Adducts, neutral losses and MS2-supported ISF

Strongest unassigned monoisotopic roots start as `[M+H]+` / `[M-H]-` (or
`[M+zH]z+` / `[M-zH]z-` for confirmed `z > 1` envelopes, which do not enter
`z=1` adduct/dimer tables). Batched float64 CSR mass/RT queries (active on
both NumPy 1.x and 2.x) test catalog adducts, `neutral_loss` rules (exported
with `relation="neutral_loss"`), and best-MS2 product ions strictly below
`anchor.mz - max(0.5, r_ms1)` for in-source fragments (`is_in_source_fragment`).
Every correlation check requires at least 3 shared positive scans (`n < 3`
returns `NaN`, never `1.0`). When an adduct/ISF claims a monoisotopic root,
its DAG isotope envelope inherits the updated `group_id` and `adduct`.

Profile MS2 spectra are centroided before fragment matching.
`--isf-min-relative-intensity` defaults to 0 and `--isf-max-peaks` to 0
(unlimited). Polarity streams are grouped separately; `--no-group-ions`
disables grouping and `--no-isf` disables MS2 product matches. Grouping is not
DIA deconvolution.

## Selected ion catalog

IDs are stable. `masscubex adducts` shows exact ionic mass shifts; `--json`
also makes the catalog available to scripts. Enabled means considered during
grouping, which runs by default in 0.5.0. Use `--no-group-ions` to disable it.

| ID | Form | Enabled | Interpretation |
| ---: | --- | :---: | --- |
| 1 | `[M+H]+` | yes | Protonated |
| 2 | `[M+Na]+` | yes | Sodium |
| 3 | `[M+K]+` | yes | Potassium |
| 4 | `[M+NH4]+` | yes | Ammonium |
| 5 | `[M-H]-` | yes | Deprotonated |
| 6 | `[M+Cl]-` | yes | Chloride |
| 7 | `[M+Br]-` | yes | Bromide |
| 8 | `[M+HCOO]-` | yes | Formate |
| 9 | `[M+CH3COO]-` | yes | Acetate |
| 10 | `[M+H+CH3CN]+` | yes | Acetonitrile |
| 11 | `[M+H+CH3OH]+` | yes | Methanol |
| 12 | `[2M+H]+` | yes | Protonated dimer |
| 13 | `[2M+Na]+` | yes | Sodium dimer |
| 14 | `[2M+NH4]+` | yes | Ammonium dimer |
| 15 | `[2M-H]-` | yes | Deprotonated dimer |
| 16 | `[M+2H]2+` | no | Doubly protonated |
| 17 | `[M+3H]3+` | no | Triply protonated |
| 18 | `[M-2H]2-` | no | Doubly deprotonated |
| 19 | `[M-3H]3-` | no | Triply deprotonated |
| 20 | `[3M+H]+` | no | Protonated trimer |
| 21 | `[3M-H]-` | no | Deprotonated trimer |
| 22 | `[M+H-H2O]+` | yes | Neutral loss from `[M+H]+` |
| 23 | `[M+H-2H2O]+` | yes | Two water losses from `[M+H]+` |

## Custom ions and reproducibility

For example, save this JSON list to `ions.json`:

```json
[
  {
    "id": 100,
    "name": "[M+Li]+",
    "charge": 1,
    "molecules": 1,
    "mass_shift": 7.015454857
  }
]
```

```bash
masscubex adducts --adduct-file ions.json --adducts 1-15,22,23,100
masscubex extract sample.mzML -o grouped --group-ions \
  --adduct-file ions.json --adducts 1-15,22,23,100
```

IDs and names must be unique, including against disabled built-ins. `mass_shift`
is the **total ionic shift**, not a per-charge m/z offset. Optional `kind` is
`adduct` or `neutral_loss`; a loss also needs `parent`, naming an enabled ordinary
ion of the same charge and molecule count with a higher mass shift. No formula
parser silently infers custom masses. The exact selected definitions and all
settings are saved in each table's JSON sidecar and participate in resume validation.
