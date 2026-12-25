"""Bounded replay of decoded scans within a single file extraction.

Small files need one XML/decompression pass for calibration, extraction and raw
MS1 gap filling. On overflow we discard the cache and continue streaming. Large
profile files therefore cannot cause an unbounded whole-file allocation.
"""

from contextlib import closing
from dataclasses import fields, replace
import sys

import numpy as np

from .readers import MS2Scan, iter_scans


def _retained_size(scan):
    """Accurate charge for arrays, scan fields and the cache-list reference.

    Owned NumPy arrays already include ``nbytes`` in ``sys.getsizeof(value)``;
    only views need their owning buffer charged separately.
    """
    size = sys.getsizeof(scan) + 16
    for field in fields(scan):
        value = getattr(scan, field.name)
        size += sys.getsizeof(value)
        if isinstance(value, np.ndarray) and value.base is not None:
            owner = value
            while isinstance(owner.base, np.ndarray):
                owner = owner.base
            size += owner.nbytes
    return size


class ScanSource:
    """One reader configuration; replay MS2 metadata independently for each pass.

    Consumers treat raw MS1 arrays as read-only. MS2 consumers replace metadata
    and pruned arrays, so every pass gets a fresh shallow copy of each MS2 record.
    A partial or failed first pass never becomes a complete replayable source.
    """

    def __init__(self, path, config):
        self.path = path
        self.options = dict(
            assume_centroid=config.assume_centroid,
            infer_ms1_representation=config.infer_ms1_representation,
            include_ms2=config.associate_ms2,
            decode_ms2=config.associate_ms2,
            sum_ms2=config.best_ms2 == "fragment_intensity",
            ion_mobility_policy=config.ion_mobility_policy,
        )
        self.budget = int(config.scan_cache_mb * 1024**2)
        self._scans = []
        self._ms1_scans = []
        self._complete = False
        self._ms1_complete = False
        self._attempted = False
        self.stats = dict(budget_bytes=self.budget, peak_bytes=0, reader_passes=0, replay_passes=0)

    def scans(self, *, ms1_only=False, ms2_metadata_only_on_overflow=False):
        if self._complete:
            self.stats["replay_passes"] += 1
            for scan in self._scans:
                if not ms1_only or not isinstance(scan, MS2Scan):
                    yield replace(scan) if isinstance(scan, MS2Scan) else scan
            return
        if ms1_only and self._ms1_complete:
            self.stats["replay_passes"] += 1
            yield from self._ms1_scans
            return
        retaining = not ms1_only and not self._attempted and self.budget > 0
        retaining_ms1 = retaining
        if not ms1_only:
            self._attempted = True
        self.stats["reader_passes"] += 1
        retained = 0
        retained_ms1 = 0
        try:
            if ms1_only:
                options = {**self.options, "include_ms2": False, "decode_ms2": False, "sum_ms2": False}
            elif ms2_metadata_only_on_overflow:
                # While cache is filling, decode MS2 so small files replay in 1 pass;
                # once cache overflows, skip expensive MS2 array decompression for the rest
                # of calibration.
                options = {
                    **self.options,
                    "decode_ms2": (lambda: retaining and self.options["decode_ms2"]),
                    "sum_ms2": (lambda: retaining and self.options["sum_ms2"]),
                }
            else:
                options = self.options
            with closing(iter_scans(self.path, **options)) as scans:
                for scan in scans:
                    is_ms2 = isinstance(scan, MS2Scan)
                    if retaining:
                        size = _retained_size(scan)
                        if retained + size <= self.budget:
                            self._scans.append(replace(scan) if is_ms2 else scan)
                            retained += size
                            if not is_ms2:
                                retained_ms1 += size
                            self.stats["peak_bytes"] = max(self.stats["peak_bytes"], retained)
                        else:
                            # Combined MS1+MS2 overflowed; keep MS1 scans alone if they fit
                            # so ms2_gapfill avoids re-streaming multi-GB high-MS2 files.
                            if retaining_ms1:
                                self._ms1_scans = [s for s in self._scans if not isinstance(s, MS2Scan)]
                                if not is_ms2:
                                    if retained_ms1 + size <= self.budget:
                                        self._ms1_scans.append(scan)
                                        retained_ms1 += size
                                        self.stats["peak_bytes"] = max(
                                            self.stats["peak_bytes"], retained_ms1
                                        )
                                    else:
                                        self._ms1_scans.clear()
                                        retaining_ms1 = False
                            self._scans.clear()
                            retaining = False
                    elif retaining_ms1 and not is_ms2:
                        size = _retained_size(scan)
                        if retained_ms1 + size <= self.budget:
                            self._ms1_scans.append(scan)
                            retained_ms1 += size
                            self.stats["peak_bytes"] = max(self.stats["peak_bytes"], retained_ms1)
                        else:
                            self._ms1_scans.clear()
                            retaining_ms1 = False
                    yield scan
            self._complete = retaining
            if not self._complete and retaining_ms1:
                self._ms1_complete = True
        finally:
            if not self._complete:
                self._scans.clear()
            if not self._ms1_complete:
                self._ms1_scans.clear()

    def ms1(self):
        yield from self.scans(ms1_only=True)

    def release(self):
        """Release decoded arrays once all numerical passes have finished."""
        self._scans.clear()
        self._ms1_scans.clear()
        self._complete = False
        self._ms1_complete = False
