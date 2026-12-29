"""MassCubeX: streaming MS1/MS2 feature extraction and study-scale metabolomics workflows. Licensed under Apache-2.0."""

__version__ = "0.20.0"
__all__ = [
    "Config",
    "ProcessingResult",
    "process_file",
    "iter_feature_rows",
    "AlignConfig",
    "GapFillConfig",
    "GroupConfig",
    "NormalizeConfig",
    "AnnotateConfig",
    "StatsConfig",
    "StudyConfig",
    "WorkflowConfig",
    "align_inputs",
    "gapfill_study",
    "group_study",
    "normalize_study",
    "annotate_study",
    "stats_study",
    "run_study",
    "run_workflow",
    "partition_cohorts",
    "load_feature_matrix",
    "ParsedUSI",
    "USILookupResult",
    "parse_usi",
    "lookup_usis",
    "write_usi_lookup",
    "__version__",
]


def __getattr__(name):
    if name == "iter_feature_rows":
        from .output import iter_feature_rows

        return iter_feature_rows
    if name == "Config":
        from .config import Config

        return Config
    if name in {"ProcessingResult", "process_file"}:
        from . import pipeline

        return getattr(pipeline, name)
    if name in {"AlignConfig", "align_inputs"}:
        from . import alignment

        return getattr(alignment, name)
    if name in {"GapFillConfig", "gapfill_study"}:
        from . import study_gapfill

        return getattr(study_gapfill, name)
    if name in {"GroupConfig", "group_study"}:
        from . import ion_network

        return getattr(ion_network, name)
    if name == "load_feature_matrix":
        from .study_io import load_feature_matrix

        return load_feature_matrix
    if name in {"NormalizeConfig", "normalize_study"}:
        from . import normalization

        return getattr(normalization, name)
    if name in {"AnnotateConfig", "annotate_study"}:
        from . import annotation

        return getattr(annotation, name)
    if name in {"StatsConfig", "stats_study"}:
        from . import stats

        return getattr(stats, name)
    if name in {"StudyConfig", "WorkflowConfig", "run_study", "run_workflow"}:
        from . import workflow

        return getattr(workflow, name)
    if name == "partition_cohorts":
        from .cohorting import partition_cohorts

        return partition_cohorts
    if name in {"ParsedUSI", "USILookupResult", "parse_usi", "lookup_usis", "write_usi_lookup"}:
        from . import usi

        return getattr(usi, name)
    raise AttributeError(name)
