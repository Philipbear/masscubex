"""Explicit, immutable settings shared safely by independent file workers."""

from dataclasses import asdict, dataclass, fields
import math

from .adducts import Adduct, DEFAULT_ADDUCT_IDS, selected_adducts
from .mass_tolerance import MassRegion


@dataclass(frozen=True)
class Config:
    scan_cache_mb: float = 64.0
    auto_tune: bool = True
    tuning_min_peaks: int = 20
    tuning_max_peaks: int = 100
    tuning_mz_regions: int | None = None  # Optional equal-width layout; None uses fixed breaks.
    tuning_mz_breaks: tuple[float, ...] = (200.0, 500.0)
    tuning_min_gaussian_similarity: float = 0.8
    tuning_mass_sigma: float = 3.0
    tuning_search_ppm: float = 50.0
    tuning_search_da: float = 0.025
    tuning_peak_limit: int = 128  # Per m/z region in each MS1 scan.
    tuning_block_scans: int = 512
    tuning_block_seconds: float = 120.0
    tuning_locked: tuple[str, ...] = ()
    mass_regions: tuple[MassRegion, ...] = ()
    mz_tolerance_ppm: float = 0.0
    mz_tolerance_da: float = (
        0.01  # Upstream fallback; successful calibration supplies regional radii.
    )
    centroid_mz_tolerance_da: float = 0.002
    noise_mode: str = "adaptive"
    noise_estimator: str = "robust"
    noise_layout: str = "bins"
    noise_fraction: float = 0.10
    noise_window_da: float = 100.0
    noise_sigma: float = 3.5
    noise_clip_sigma: float = 2.0
    noise_iterations: int = 2
    noise_min_neighbors: int = 5
    min_intensity: float = 0.0
    min_scans: int = 5
    max_gap_scans: int = 3
    max_gap_seconds: float = 0.0  # Auto-tuned when 0 and auto_tune=True.
    segment: bool = True
    peak_shape_guard: bool = True
    peak_noise_score_limit: float = 3.0
    smoothing_sigma: float = 0.6
    smoothing_seconds: float = 0.0
    peak_prominence: float = 0.03
    peak_distance: int = 3
    segmentation_passes: int = 2
    peak_distance_seconds: float = 0.0
    assume_centroid: bool = False
    infer_ms1_representation: bool = True
    profile_mode: str = "centroid"
    profile_min_points: int = 3
    profile_gap_factor: float = 4.0
    quant_method: str = "peak_height"
    include_peak_area: bool = True
    include_ion_relations: bool = False
    include_apex_noise_threshold: bool = False
    include_gaussian_similarity: bool = True
    include_tuning_representatives: bool = False
    associate_ms2: bool = True
    ms2_mz_tolerance_ppm: float = 0.0
    ms2_mz_tolerance_da: float = 0.1
    ms2_rt_tolerance: float = 0.0
    ms2_min_intensity: float | None = 0.0
    ms2_relative_intensity: float = 0.0
    ms2_max_isolation_width: float = 0.0
    ms2_seeded_features: bool = True
    ms2_gapfill_rt_window: float = 5.0
    ms2_seed_rt_tolerance: float = 5.0
    gapfill_mz_tolerance_ppm: float = 10.0
    gapfill_mz_tolerance_da: float = 0.002
    gapfill_noise_fraction: float = 0.1
    precursor_max_age_seconds: float = 15.0
    gapfill_max_gap_seconds: float = 15.0
    best_ms2: str = "purity_weighted"
    group_ions: bool = True
    group_isf: bool = True
    adduct_ids: tuple[int, ...] = DEFAULT_ADDUCT_IDS
    custom_adducts: tuple[Adduct, ...] = ()
    group_mz_tolerance_ppm: float = 0.0
    group_mz_tolerance_da: float = 0.01
    group_eic_mz_tolerance_da: float = 0.005
    isotope_rel_int_limit: float = 1.5
    group_rt_tolerance: float = 3.0
    group_min_correlation: float = 0.85
    isf_min_relative_intensity: float = 0.0
    isf_max_peaks: int = 0  # Zero retains all products from the selected spectrum.
    dia_policy: str = "process"
    ion_mobility_policy: str = "collapse"

    def __post_init__(self):
        if not isinstance(self.dia_policy, str) or self.dia_policy not in {
            "skip",
            "process",
            "error",
        }:
            raise ValueError("dia_policy must be 'skip', 'process' or 'error'")
        if not isinstance(self.ion_mobility_policy, str) or self.ion_mobility_policy not in {
            "collapse",
            "error",
        }:
            raise ValueError("ion_mobility_policy must be 'collapse' or 'error'")
        integer_minima = {
            "tuning_min_peaks": 20,
            "tuning_max_peaks": 20,
            "tuning_peak_limit": 32,
            "tuning_block_scans": 16,
            "noise_iterations": 0,
            "noise_min_neighbors": 2,
            "min_scans": 1,
            "max_gap_scans": 0,
            "peak_distance": 1,
            "profile_min_points": 3,
            "isf_max_peaks": 0,
            "segmentation_passes": 1,
        }
        for name, minimum in integer_minima.items():
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        booleans = {
            "auto_tune",
            "segment",
            "peak_shape_guard",
            "assume_centroid",
            "infer_ms1_representation",
            "include_peak_area",
            "include_ion_relations",
            "include_apex_noise_threshold",
            "include_gaussian_similarity",
            "include_tuning_representatives",
            "associate_ms2",
            "ms2_seeded_features",
            "group_ions",
            "group_isf",
        }
        for name in booleans:
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.noise_mode not in {"adaptive", "none"}:
            raise ValueError("noise_mode must be 'adaptive' or 'none'")
        if self.noise_estimator not in {"robust", "low_tail", "clipped", "consistency"}:
            raise ValueError(
                "noise_estimator must be 'robust', 'low_tail', 'clipped' or 'consistency'"
            )
        if self.noise_estimator in {"consistency", "robust"} and self.noise_layout != "bins":
            raise ValueError(f"{self.noise_estimator} noise uses fixed m/z bins")
        if self.noise_layout not in {"bins", "sliding"}:
            raise ValueError("noise_layout must be 'bins' or 'sliding'")
        if self.profile_mode not in {"centroid", "reject"}:
            raise ValueError("profile_mode must be 'centroid' or 'reject'")
        if self.quant_method not in {"peak_height", "peak_area"}:
            raise ValueError("quant_method must be peak_height or peak_area")
        if self.best_ms2 not in {
            "purity_weighted",
            "fragment_intensity",
            "precursor_intensity",
            "apex",
        }:
            raise ValueError(
                "best_ms2 must be purity_weighted, fragment_intensity, precursor_intensity or apex"
            )
        if not isinstance(self.custom_adducts, tuple):
            raise ValueError("custom_adducts must be a tuple")
        selected_adducts(self.adduct_ids, self.custom_adducts)
        if self.tuning_max_peaks < self.tuning_min_peaks:
            raise ValueError("tuning_max_peaks must be >= tuning_min_peaks")
        if self.tuning_mz_regions is not None and (
            type(self.tuning_mz_regions) is not int or not 1 <= self.tuning_mz_regions <= 100
        ):
            raise ValueError("tuning_mz_regions must be null or an integer from 1 to 100")
        if not isinstance(self.tuning_mz_breaks, tuple) or len(self.tuning_mz_breaks) > 99:
            raise ValueError("tuning_mz_breaks must be a tuple with at most 99 boundaries")
        previous = 0.0
        for boundary in self.tuning_mz_breaks:
            if (
                isinstance(boundary, bool)
                or not isinstance(boundary, (int, float))
                or not math.isfinite(boundary)
                or boundary <= previous
            ):
                raise ValueError(
                    "tuning_mz_breaks must contain strictly increasing positive numbers"
                )
            previous = boundary
        if not isinstance(self.mass_regions, tuple) or any(
            not isinstance(region, MassRegion) for region in self.mass_regions
        ):
            raise ValueError("mass_regions must be a tuple of MassRegion records")
        if any(a.upper != b.lower for a, b in zip(self.mass_regions, self.mass_regions[1:])):
            raise ValueError("mass_regions must be ordered and contiguous")
        if not isinstance(self.tuning_locked, tuple) or any(
            key not in TUNABLE_FIELDS for key in self.tuning_locked
        ):
            raise ValueError("tuning_locked must contain valid tunable parameter names")
        nonnegative = {
            "scan_cache_mb",
            "max_gap_seconds",
            "centroid_mz_tolerance_da",
            "ms2_min_intensity",
            "ms2_relative_intensity",
            "min_intensity",
            "mz_tolerance_da",
            "mz_tolerance_ppm",
            "ms2_mz_tolerance_da",
            "ms2_mz_tolerance_ppm",
            "ms2_rt_tolerance",
            "ms2_max_isolation_width",
            "group_mz_tolerance_da",
            "group_mz_tolerance_ppm",
            "group_rt_tolerance",
            "isf_min_relative_intensity",
            "smoothing_seconds",
            "peak_distance_seconds",
            "gapfill_mz_tolerance_da",
            "gapfill_mz_tolerance_ppm",
            "gapfill_noise_fraction",
            "tuning_min_gaussian_similarity",
            "peak_noise_score_limit",
        }
        excluded = (
            set(integer_minima)
            | booleans
            | {
                "noise_mode",
                "dia_policy",
                "ion_mobility_policy",
                "noise_estimator",
                "noise_layout",
                "profile_mode",
                "quant_method",
                "best_ms2",
                "adduct_ids",
                "custom_adducts",
                "tuning_locked",
                "mass_regions",
                "tuning_mz_regions",
                "tuning_mz_breaks",
            }
        )
        for field in fields(self):
            if field.name in excluded:
                continue
            value = getattr(self, field.name)
            if field.name == "ms2_min_intensity" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{field.name} must be a finite number")
            if not math.isfinite(value) or (value < 0 if field.name in nonnegative else value <= 0):
                raise ValueError(f"Invalid {field.name}: {value}")
        if self.mz_tolerance_da == 0 and self.mz_tolerance_ppm == 0:
            raise ValueError("At least one m/z tolerance must be positive")
        for prefix in ("ms2", "group"):
            if (
                getattr(self, prefix + "_mz_tolerance_da") == 0
                and getattr(self, prefix + "_mz_tolerance_ppm") == 0
            ):
                raise ValueError(f"At least one {prefix} m/z tolerance must be positive")
        if self.gapfill_mz_tolerance_da == 0 and self.gapfill_mz_tolerance_ppm == 0:
            raise ValueError("At least one gapfill m/z tolerance must be positive")
        for name in (
            "noise_fraction",
            "tuning_min_gaussian_similarity",
            "gapfill_noise_fraction",
            "group_min_correlation",
            "isf_min_relative_intensity",
        ):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be <= 1")
        if self.peak_prominence > 1:
            raise ValueError("peak_prominence must be <= 1")
        if self.ms2_relative_intensity > 1:
            raise ValueError("ms2_relative_intensity must be <= 1")

    def to_dict(self):
        result = asdict(self)
        result["adduct_ids"] = list(self.adduct_ids)
        result["custom_adducts"] = [asdict(ion) for ion in self.custom_adducts]
        result["tuning_locked"] = list(self.tuning_locked)
        result["tuning_mz_breaks"] = list(self.tuning_mz_breaks)
        result["mass_regions"] = [asdict(region) for region in self.mass_regions]
        return result

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a JSON object")
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
        values = dict(values)
        try:
            if "adduct_ids" in values:
                values["adduct_ids"] = tuple(values["adduct_ids"])
            if "tuning_locked" in values:
                values["tuning_locked"] = tuple(values["tuning_locked"])
            if "tuning_mz_breaks" in values:
                values["tuning_mz_breaks"] = tuple(values["tuning_mz_breaks"])
            if "mass_regions" in values:
                values["mass_regions"] = tuple(
                    MassRegion(**region) for region in values["mass_regions"]
                )
            if "custom_adducts" in values:
                values["custom_adducts"] = tuple(Adduct(**ion) for ion in values["custom_adducts"])
            return cls(**values)
        except (TypeError, KeyError) as error:
            raise ValueError(f"Invalid configuration: {error}") from error


TUNABLE_FIELDS = frozenset(
    {
        "mz_tolerance_ppm",
        "mz_tolerance_da",
        "ms2_mz_tolerance_ppm",
        "ms2_mz_tolerance_da",
        "gapfill_mz_tolerance_ppm",
        "gapfill_mz_tolerance_da",
        "max_gap_seconds",
        "ms2_rt_tolerance",
        "ms2_gapfill_rt_window",
        "ms2_seed_rt_tolerance",
        "precursor_max_age_seconds",
        "gapfill_max_gap_seconds",
        "group_mz_tolerance_ppm",
        "group_mz_tolerance_da",
        "group_eic_mz_tolerance_da",
        "group_rt_tolerance",
    }
)
