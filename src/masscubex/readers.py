"""Single-pass offline mzML/mzXML readers with optional MS2 metadata/peaks.

No byte-offset index, whole-file scan list, or downloaded CV is needed. The
reader follows PSI mzML 1.1 and mzXML 2/3 binary conventions. Unsupported
encodings fail explicitly instead of producing an apparently valid table.
"""

from dataclasses import dataclass
from pathlib import Path
import base64
import binascii
import math
import re
import struct
import zlib

from lxml import etree
from numba import njit
import numpy as np

from .array_validation import normalized_arrays
from .formats import file_format, open_xml
from .spectrum_types import NON_MS_SPECTRUM_TERMS


# PSI-MS scalar ion-mobility scan coordinates. Drift time and inverse reduced
# ion mobility (1/K0) vary within one LC frame and can be collapsed to 2D
# (m/z, RT). FAIMS compensation voltage steps on the chromatographic timescale
# and must not be collapsed across compensation voltages.
COLLAPSIBLE_IM_SCAN_TERMS = frozenset({"MS:1002476", "MS:1002815"})
FAIMS_CV_TERM = "MS:1001581"
# PSI-MS binaryDataArray accessions under MS:1002893 (ion mobility array).
ION_MOBILITY_ARRAY_TERMS = frozenset(
    {
        "MS:1002477",  # mean ion mobility drift time array
        "MS:1002816",  # mean ion mobility array
        "MS:1002893",  # ion mobility array
        "MS:1003006",  # mean inverse reduced ion mobility array
        "MS:1003007",  # raw ion mobility array
        "MS:1003008",  # raw inverse reduced ion mobility array
        "MS:1003153",  # raw ion mobility drift time array
        "MS:1003154",  # deconvoluted ion mobility array
        "MS:1003155",  # deconvoluted inverse reduced ion mobility array
        "MS:1003156",  # deconvoluted ion mobility drift time array
    }
)


@dataclass(slots=True)
class Scan:
    rt: float  # seconds
    mz: np.ndarray
    intensity: np.ndarray
    polarity: str = "unknown"
    native_id: str = ""
    centroided: bool = True
    spectrum_index: int = -1
    acquisition_range: tuple[float, float] | None = None
    invalid_acquisition_range: bool = False
    ion_mobility_scans: int = 0
    ion_mobility_array_collapsed: bool = False
    ion_mobility_profile_inferred: bool = False
    inferred_representation: bool = False
    collapsed_native_ids: tuple[str, ...] = ()
    _im_drift_seconds: float | None = None


@dataclass(slots=True)
class MS2Scan:
    rt: float | None
    native_id: str
    spectrum_index: int
    scan_number: int | None
    polarity: str
    precursor_mz: float | None = None
    precursor_intensity: float | None = None
    precursor_charge: int | None = None
    precursor_ref: str | None = None
    isolation_width: float | None = None
    isolation_target_mz: float | None = None
    isolation_lower_offset: float | None = None
    isolation_upper_offset: float | None = None
    precursor_count: int = 0
    precursor_mz_source: str = "missing"
    centroided: bool | None = None
    mz: np.ndarray | None = None
    intensity: np.ndarray | None = None
    intensity_source: str = "unavailable"
    fragment_intensity: float | None = None
    clean_fragment_intensity: float | None = None
    peak_count: int | None = None
    informative_peak_count: int | None = None
    precursor_purity: float | None = None
    polarity_source: str = "metadata"
    _intensity_polarity: str | None = None


def _scan_number(native_id):
    if native_id.isdecimal():
        return int(native_id)
    # PSI-MS 1001508: Agilent MassHunter uses scanId, not scan. A native
    # cycle/experiment tuple or an index remains a different identifier.
    agilent = re.fullmatch(r"scanId=(\d+)", native_id)
    if agilent:
        return int(agilent.group(1))
    match = re.search(r"(?:^|\s)scan=(\d+)(?:\s|$)", native_id)
    return int(match.group(1)) if match else None


def _optional_number(value, *, positive=False, allow_sentinel_negative=False):
    if value is None or value == "":
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Invalid spectrum metadata number: {value}")
    if number < 0 or (positive and number == 0):
        if allow_sentinel_negative:
            return None
        raise ValueError(f"Invalid spectrum metadata number: {value}")
    return number


def _acquisition_range(lower, upper):
    """Bad optional bounds must not discard an otherwise readable spectrum."""
    if lower is None and upper is None:
        return None, False
    try:
        lower, upper = float(lower), float(upper)
        if math.isfinite(lower) and math.isfinite(upper) and 0 <= lower < upper:
            return (lower, upper), False
    except (TypeError, ValueError):
        pass
    return None, True


def _polarity(params):
    if "MS:1000130" in params and "MS:1000129" in params:
        raise ValueError("Conflicting positive and negative polarity metadata")
    return (
        "positive"
        if "MS:1000130" in params
        else "negative"
        if "MS:1000129" in params
        else "unknown"
    )


def _local(element):
    tag = element.tag
    if not isinstance(tag, str):
        return ""
    end = tag.rfind("}")
    return tag[end + 1 :] if end != -1 else tag


def _release(element):
    element.clear()
    parent = element.getparent()
    if parent is not None:
        while element.getprevious() is not None:
            del parent[0]


def _params(element, groups):
    params = {}
    for child in element:
        name = _local(child)
        if name == "referenceableParamGroupRef":
            ref = child.get("ref")
            if ref not in groups:
                raise ValueError(f"Unresolved referenceableParamGroup: {ref}")
            params.update(groups[ref])
        elif name == "cvParam":
            params[child.get("accession")] = dict(child.attrib)
    return params


def _centroid(mode, assume_centroid, native_id):
    if mode is None and not assume_centroid:
        raise ValueError(
            f"Unknown centroid status in MS1 spectrum {native_id}; use assume_centroid=True "
            "(--assume-centroid) only if the file is known to be centroided"
        )


def _arrays(mz, intensity, *, profile=False):
    mz = np.ascontiguousarray(mz, dtype=np.float64)
    intensity = np.ascontiguousarray(intensity, dtype=np.float64)
    if mz.ndim != 1 or intensity.ndim != 1 or mz.size != intensity.size:
        raise ValueError("Mismatched m/z and intensity arrays")
    if normalized_arrays(mz, intensity, True, not profile):
        return mz, intensity
    if not np.all(np.isfinite(mz)) or not np.all(np.isfinite(intensity)):
        raise ValueError("Non-finite m/z or intensity")
    # Exact (mz == 0.0, intensity == 0.0) entries are dummy empty-scan placeholders
    # emitted by some vendor/ProteoWizard converters (e.g. Agilent Q-TOF empty MS2).
    if (
        np.any(mz < 0)
        or np.any((mz == 0) & (intensity != 0))
        or (not profile and np.any(intensity < 0))
    ):
        raise ValueError("m/z must be positive and intensity must be nonnegative")
    if profile:
        # Baseline-corrected profile exports can contain negative samples.
        intensity = np.maximum(intensity, 0)
        if np.any(mz == 0):
            keep = mz > 0
            mz, intensity = mz[keep], intensity[keep]
    else:
        positive = intensity > 0
        if not positive.all():
            mz, intensity = mz[positive], intensity[positive]
    if np.any(mz[1:] < mz[:-1]):
        order = np.argsort(mz, kind="stable")
        mz, intensity = mz[order], intensity[order]
    if profile and np.any(mz[1:] == mz[:-1]):
        starts = np.r_[0, np.flatnonzero(mz[1:] != mz[:-1]) + 1]
        mz, intensity = mz[starts], np.add.reduceat(intensity, starts)
        if not np.all(np.isfinite(intensity)):
            raise ValueError("Intensity overflow while merging duplicate centroids")
    return mz, intensity


def _base64(text):
    cleaned = "".join((text or "").split())
    try:
        return base64.b64decode(cleaned, validate=True)
    except binascii.Error as error:
        # Some converters (e.g. DMS_conversion) append an extra '=' when payload
        # length % 4 == 3. Strip excess trailing '=' and retry strict decoding;
        # downstream zlib and array-length checks still enforce data integrity.
        stripped = cleaned.rstrip("=")
        if len(stripped) < len(cleaned) and len(stripped) % 4 != 1:
            padded = stripped + "=" * ((-len(stripped)) % 4)
            try:
                return base64.b64decode(padded, validate=True)
            except binascii.Error:
                pass
        raise ValueError(str(error)) from error


@njit(cache=True, nogil=True)
def _decode_numpress_pic(data):
    """Safe MS-Numpress PIC decoder (avoids pynumpress C++ abort/segfault)."""
    n = len(data)
    if n == 0:
        return np.empty(0, dtype=np.float64), True
    out = np.empty(2 * n, dtype=np.float64)
    count = 0
    ri = 0
    half = False
    while ri < n:
        if ri == n - 1 and half and (data[ri] & 0x0F) == 0:
            break
        if not half:
            head = (data[ri] >> 4) & 0x0F
            half = True
        else:
            head = data[ri] & 0x0F
            ri += 1
            half = False
        if head > 8:
            return np.empty(0, dtype=np.float64), False
        if head == 8:
            out[count] = 0.0
            count += 1
            continue
        k = 8 - head
        val = np.uint64(0)
        for j in range(k):
            if ri >= n:
                return np.empty(0, dtype=np.float64), False
            if not half:
                nib = (data[ri] >> 4) & 0x0F
                half = True
            else:
                nib = data[ri] & 0x0F
                ri += 1
                half = False
            val |= np.uint64(nib) << np.uint64(4 * j)
        out[count] = float(val)
        count += 1
    return out[:count], True


@njit(cache=True, nogil=True)
def _decode_numpress_linear(data):
    """Safe MS-Numpress linear decoder, including valid 1-peak (12-byte) payloads."""
    n = len(data)
    if n < 8:
        return np.empty(0, dtype=np.float64), False
    if n == 8:
        return np.empty(0, dtype=np.float64), True
    if n < 12 or (n > 12 and n < 16):
        return np.empty(0, dtype=np.float64), False
    out = np.empty(2 * max(1, n - 16) + 2, dtype=np.int64)
    out[0] = (
        np.int64(data[8])
        | (np.int64(data[9]) << 8)
        | (np.int64(data[10]) << 16)
        | (np.int64(data[11]) << 24)
    )
    if n == 12:
        return out[:1].astype(np.float64), True
    out[1] = (
        np.int64(data[12])
        | (np.int64(data[13]) << 8)
        | (np.int64(data[14]) << 16)
        | (np.int64(data[15]) << 24)
    )
    count = 2
    ri = 16
    half = False
    while ri < n:
        if ri == n - 1 and half and (data[ri] & 0x0F) == 0:
            break
        if not half:
            head = (data[ri] >> 4) & 0x0F
            half = True
        else:
            head = data[ri] & 0x0F
            ri += 1
            half = False
        if head > 8:
            k = 16 - head
            val = np.uint32(0xFFFFFFFF) << np.uint32(4 * k)
        elif head == 8:
            k = 0
            val = np.uint32(0)
        else:
            k = 8 - head
            val = np.uint32(0)
        for j in range(k):
            if ri >= n:
                return np.empty(0, dtype=np.float64), False
            if not half:
                nib = (data[ri] >> 4) & 0x0F
                half = True
            else:
                nib = data[ri] & 0x0F
                ri += 1
                half = False
            val |= np.uint32(nib) << np.uint32(4 * j)
        diff = np.int64(np.int32(val))
        extrap = out[count - 1] + (out[count - 1] - out[count - 2])
        out[count] = extrap + diff
        count += 1
    return out[:count].astype(np.float64), True


def _decode_numpress(mode, raw, expected_length):
    if not raw:
        if expected_length == 0:
            return np.empty(0, dtype=np.float64)
        raise ValueError(f"Empty MS-Numpress {mode} payload for length {expected_length}")
    if mode == "slof":
        if len(raw) < 8 or (len(raw) - 8) % 2 != 0:
            raise ValueError("Corrupt MS-Numpress slof payload length")
        if len(raw) == 8:
            return np.empty(0, dtype=np.float64)
        fixed_point = struct.unpack(">d", raw[:8])[0]
        if not math.isfinite(fixed_point) or fixed_point == 0.0:
            raise ValueError("Invalid MS-Numpress slof fixed point")
        encoded = np.frombuffer(raw, dtype="<u2", offset=8)
        return np.exp(encoded.astype(np.float64) / fixed_point) - 1.0
    if mode == "linear":
        if len(raw) < 8:
            raise ValueError("Corrupt MS-Numpress linear payload")
        if len(raw) == 8:
            return np.empty(0, dtype=np.float64)
        fixed_point = struct.unpack(">d", raw[:8])[0]
        if not math.isfinite(fixed_point) or fixed_point == 0.0:
            raise ValueError("Invalid MS-Numpress linear fixed point")
        values, ok = _decode_numpress_linear(np.frombuffer(raw, dtype=np.uint8))
        if not ok:
            raise ValueError("Corrupt MS-Numpress linear payload")
        return values / fixed_point
    if mode == "pic":
        values, ok = _decode_numpress_pic(np.frombuffer(raw, dtype=np.uint8))
        if not ok:
            raise ValueError("Corrupt MS-Numpress pic payload")
        return values
    raise ValueError(f"Unsupported MS-Numpress mode: {mode}")


_NUMPRESS = {
    "MS:1002312": ("linear", False),
    "MS:1002313": ("pic", False),
    "MS:1002314": ("slof", False),
    "MS:1002746": ("linear", True),
    "MS:1002747": ("pic", True),
    "MS:1002748": ("slof", True),
}
_COMPRESSION = set(_NUMPRESS) | {"MS:1000574", "MS:1000576"}


def _mzml_binary(element, params, *, expected_length):
    compression = set(params) & _COMPRESSION
    unknown = [
        p.get("name", "")
        for k, p in params.items()
        if "compression" in p.get("name", "").lower() and k not in _COMPRESSION
    ]
    if not compression or unknown:
        raise ValueError(f"Unsupported or missing mzML compression: {unknown or list(params)}")
    if "MS:1000576" in compression and len(compression) > 1:
        raise ValueError("Conflicting mzML compression terms")
    numpress = list(set(params) & set(_NUMPRESS))
    if len(numpress) > 1:
        raise ValueError("Conflicting MS-Numpress encodings")
    dtype = np.float64
    if not numpress:
        precisions = set(params) & {"MS:1000521", "MS:1000523"}
        if len(precisions) != 1:
            raise ValueError("mzML arrays require one 32-bit or 64-bit floating-point type")
        # mzML 1.1 specifies little-endian binary arrays.
        dtype = "<f4" if "MS:1000521" in params else "<f8"
    binary = element.find("{*}binary")
    if binary is None:
        raise ValueError("Missing mzML binary element")
    raw = _base64(binary.text)
    # Some exporters omit even the zlib empty-stream header for zero values.
    # Only a declared empty array with no payload gets this compatibility path;
    # nonempty payloads must still pass decompression and array-length checks.
    if expected_length == 0 and not raw:
        encoded_length = element.get("encodedLength")
        if encoded_length not in (None, "", "0") and int(encoded_length) != 0:
            raise ValueError("Empty mzML binary payload has nonzero encodedLength")
        return np.empty(0, dtype=dtype)
    if "MS:1000574" in params or (numpress and _NUMPRESS[numpress[0]][1]):
        raw = zlib.decompress(raw)
    if numpress:
        return _decode_numpress(_NUMPRESS[numpress[0]][0], raw, expected_length)
    return np.frombuffer(raw, dtype=dtype)


def _validate_ion_mobility_policy(policy):
    if not isinstance(policy, str) or policy not in {"collapse", "error"}:
        raise ValueError("ion_mobility_policy must be 'collapse' or 'error'")


def _has_finite_param(params, accession):
    term = params.get(accession)
    if term is None:
        return False
    raw = term.get("value")
    if raw is None or str(raw).strip() == "":
        return False
    try:
        value = float(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid spectrum metadata number: {raw}") from error
    if math.isnan(value):
        # Some exporters (e.g. MSnbase) emit drift time value="nan" on non-IM scans.
        return False
    if not math.isfinite(value):
        raise ValueError(f"Invalid spectrum metadata number: {raw}")
    return True


def _ion_mobility_terms(spectrum_params, scan_params):
    # ProteoWizard/ThermoRawFileParser emit MS:1001581 (FAIMS CV) on <spectrum>,
    # while some converters place it on <scan>. Check both.
    has_faims = _has_finite_param(spectrum_params, FAIMS_CV_TERM) or _has_finite_param(
        scan_params, FAIMS_CV_TERM
    )
    has_collapsible = any(
        _has_finite_param(scan_params, accession) for accession in COLLAPSIBLE_IM_SCAN_TERMS
    )
    return has_faims, has_collapsible


def _count_profile_shoulders(mz, intensity, *, max_step_da=0.02, max_ratio=1.25, max_span_da=1.0):
    """Count strong local maxima with symmetric 5-point regular-grid profile shoulders."""
    if mz.size < 5:
        return 0
    maxima = np.flatnonzero(
        (intensity[1:-1] > intensity[:-2]) & (intensity[1:-1] > intensity[2:])
    ) + 1
    if maxima.size == 0:
        return 0
    count = min(maxima.size, 32)
    strongest = maxima[np.argpartition(intensity[maxima], -count)[-count:]]
    hits = 0
    for apex in strongest:
        if not 2 <= apex < mz.size - 2:
            continue
        left, inner_left, peak, inner_right, right = intensity[apex - 2 : apex + 3]
        if not (peak > inner_left > left and peak > inner_right > right):
            continue
        spacing = np.diff(mz[apex - 2 : apex + 3])
        smin = float(spacing.min())
        smax = float(spacing.max())
        if (
            0 < smin
            and smax <= max_ratio * smin
            and (max_step_da is None or smax <= max_step_da)
            and float(spacing.sum()) <= max_span_da
        ):
            hits += 1
    return hits


def _count_im_profile_shoulders(mz, intensity):
    """Count strong local maxima with symmetric 5-point regular-grid TOF-bin shoulders."""
    return _count_profile_shoulders(mz, intensity, max_step_da=0.02, max_ratio=1.25, max_span_da=1.0)


class _IMProfileDetector:
    """Bounded file-level profile detector for collapsed IM MS1 frames labelled centroid.

    Buffers at most ``max_frames`` collapsed IM MS1 frames (and up to ``max_bytes``
    of MS1 arrays, plus any interleaved MS2 records) to make one consistent
    file-level decision rather than flipping centroid/profile per scan. Non-IM
    scans and explicitly profile IM scans never enter this detector.
    """

    __slots__ = (
        "max_frames",
        "max_bytes",
        "decided",
        "inferred_profile",
        "frames_seen",
        "frames_with_hit",
        "total_hits",
        "ms1_buffered",
        "buffered_bytes",
        "buffer",
    )

    def __init__(self, max_frames=16, max_bytes=16 * 1024 * 1024):
        self.max_frames = max_frames
        self.max_bytes = max_bytes
        self.decided = False
        self.inferred_profile = False
        self.frames_seen = 0
        self.frames_with_hit = 0
        self.total_hits = 0
        self.ms1_buffered = 0
        self.buffered_bytes = 0
        self.buffer = []

    def _decide(self):
        return (self.total_hits >= 4 and self.frames_with_hit >= 2) or (
            self.frames_with_hit == 1 and self.total_hits >= 8
        )

    def _apply(self, item):
        if (
            self.inferred_profile
            and isinstance(item, Scan)
            and item.ion_mobility_scans > 0
            and item.centroided
        ):
            item.centroided = False
            item.ion_mobility_profile_inferred = True
        return item

    def push(self, item):
        if self.decided:
            yield self._apply(item)
            return
        if isinstance(item, Scan) and item.ion_mobility_scans > 0 and item.centroided:
            if item.mz.size >= 5:
                hits = _count_im_profile_shoulders(item.mz, item.intensity)
                self.frames_seen += 1
                self.total_hits += hits
                if hits > 0:
                    self.frames_with_hit += 1
            self.ms1_buffered += 1
            self.buffered_bytes += item.mz.nbytes + item.intensity.nbytes
            self.buffer.append(item)
            if self.total_hits >= 8 and self.frames_with_hit >= 3:
                self.inferred_profile = True
                self.decided = True
                yield from self._drain()
            elif self.frames_seen == 0 and len(self.buffer) >= 64:
                # Solvent-delay empty scans carry no shoulder evidence; flush
                # them to bound memory without locking the decision prematurely.
                yield from self._drain()
            elif (
                self.frames_seen >= self.max_frames
                or self.buffered_bytes >= self.max_bytes
                or (self.frames_seen > 0 and self.ms1_buffered >= 128)
            ):
                # Evaluate accumulated evidence when hitting buffer limits; never
                # force False on large timsTOF frames that exceed max_bytes in 1-2 frames.
                self.inferred_profile = self._decide()
                self.decided = True
                yield from self._drain()
            return
        if self.buffer:
            if item.mz is not None:
                self.buffered_bytes += item.mz.nbytes + item.intensity.nbytes
            self.buffer.append(item)
            if self.frames_seen == 0 and len(self.buffer) >= 64:
                yield from self._drain()
            elif self.buffered_bytes >= self.max_bytes or len(self.buffer) >= 8192:
                self.inferred_profile = self._decide()
                self.decided = True
                yield from self._drain()
            return
        yield item

    def _drain(self):
        items = self.buffer
        self.buffer = []
        self.ms1_buffered = 0
        self.buffered_bytes = 0
        for item in items:
            yield self._apply(item)

    def flush(self):
        if not self.decided:
            self.inferred_profile = self._decide()
            self.decided = True
        yield from self._drain()


class _UnlabelledMS1Detector:
    """Bounded file-level centroid/profile detector for MS1 scans missing mode metadata.

    Buffers up to ``max_frames`` unlabelled MS1 scans (or ``max_bytes``) so sparse
    or empty scans in an unlabelled profile file receive one consistent decision.
    """

    __slots__ = (
        "max_frames",
        "max_bytes",
        "decided",
        "inferred_profile",
        "frames_seen",
        "frames_with_hit",
        "total_hits",
        "ms1_buffered",
        "buffered_bytes",
        "buffer",
    )

    def __init__(self, max_frames=16, max_bytes=16 * 1024 * 1024):
        self.max_frames = max_frames
        self.max_bytes = max_bytes
        self.decided = False
        self.inferred_profile = False
        self.frames_seen = 0
        self.frames_with_hit = 0
        self.total_hits = 0
        self.ms1_buffered = 0
        self.buffered_bytes = 0
        self.buffer = []

    def _decide(self):
        return (self.total_hits >= 4 and self.frames_with_hit >= 2) or (
            self.frames_with_hit == 1 and self.total_hits >= 4
        )

    def _apply(self, item):
        if isinstance(item, Scan) and item.inferred_representation:
            if self.inferred_profile:
                item.centroided = False
            else:
                item.centroided = True
                if item.intensity.size and not np.all(item.intensity > 0):
                    keep = item.intensity > 0
                    item.mz = item.mz[keep]
                    item.intensity = item.intensity[keep]
        return item

    def push(self, item):
        if self.decided:
            yield self._apply(item)
            return
        if isinstance(item, Scan) and item.inferred_representation:
            if item.mz.size >= 5:
                hits = _count_profile_shoulders(
                    item.mz, item.intensity, max_step_da=None, max_ratio=1.5, max_span_da=1.0
                )
                self.frames_seen += 1
                self.total_hits += hits
                if hits > 0:
                    self.frames_with_hit += 1
            self.ms1_buffered += 1
            self.buffered_bytes += item.mz.nbytes + item.intensity.nbytes
            self.buffer.append(item)
            if self.total_hits >= 8 and self.frames_with_hit >= 2:
                self.inferred_profile = True
                self.decided = True
                yield from self._drain()
            elif self.frames_seen == 0 and len(self.buffer) >= 64:
                # Empty solvent-delay scans carry no profile/centroid evidence;
                # flush them to bound memory without locking the decision.
                yield from self._drain()
            elif (
                self.frames_seen >= self.max_frames
                or self.buffered_bytes >= self.max_bytes
                or (self.frames_seen > 0 and self.ms1_buffered >= 128)
            ):
                self.inferred_profile = self._decide()
                self.decided = True
                yield from self._drain()
            return
        if self.buffer:
            if item.mz is not None:
                self.buffered_bytes += item.mz.nbytes + item.intensity.nbytes
            self.buffer.append(item)
            if self.frames_seen == 0 and len(self.buffer) >= 64:
                yield from self._drain()
            elif self.buffered_bytes >= self.max_bytes or len(self.buffer) >= 8192:
                self.inferred_profile = self._decide()
                self.decided = True
                yield from self._drain()
            return
        yield item

    def _drain(self):
        items = self.buffer
        self.buffer = []
        self.ms1_buffered = 0
        self.buffered_bytes = 0
        for item in items:
            yield self._apply(item)

    def flush(self):
        if not self.decided:
            self.inferred_profile = self._decide()
            self.decided = True
        yield from self._drain()


def _collapse_duplicate_mz(mz, intensity):
    """Sum intensities at identical m/z values on a sorted array."""
    if mz.size <= 1 or not np.any(mz[1:] == mz[:-1]):
        return mz, intensity
    starts = np.r_[0, np.flatnonzero(mz[1:] != mz[:-1]) + 1]
    mz, intensity = mz[starts], np.add.reduceat(intensity, starts)
    if not np.all(np.isfinite(intensity)):
        raise ValueError("Intensity overflow while collapsing ion-mobility frame")
    return mz, intensity


class _IMFrameBuffer:
    """Buffer consecutive IM-resolved MS1 scans sharing one (polarity, rt) frame."""

    __slots__ = (
        "rt",
        "max_rt",
        "polarity",
        "native_id",
        "native_ids",
        "native_id_set",
        "centroided",
        "inferred_representation",
        "spectrum_index",
        "acquisition_range",
        "invalid_acquisition_range",
        "has_im_array",
        "first_drift_seconds",
        "last_drift_seconds",
        "mz_parts",
        "intensity_parts",
    )

    def __init__(self, scan):
        self.rt = scan.rt
        self.max_rt = scan.rt
        self.polarity = scan.polarity
        self.native_id = scan.native_id
        self.native_ids = [scan.native_id] if scan.native_id else []
        self.native_id_set = {scan.native_id} if scan.native_id else set()
        self.centroided = scan.centroided
        self.inferred_representation = scan.inferred_representation
        self.spectrum_index = scan.spectrum_index
        self.acquisition_range = scan.acquisition_range
        self.invalid_acquisition_range = scan.invalid_acquisition_range
        self.has_im_array = scan.ion_mobility_array_collapsed
        self.first_drift_seconds = scan._im_drift_seconds
        self.last_drift_seconds = scan._im_drift_seconds
        self.mz_parts = [scan.mz]
        self.intensity_parts = [scan.intensity]

    def matches(self, scan):
        if scan.polarity != self.polarity:
            return False
        if scan.rt == self.rt:
            return True
        # Handle Waters Synapt / Agilent IM-QTOF exports where scan.rt = frame_rt + drift_time.
        if (
            self.first_drift_seconds is not None
            and self.last_drift_seconds is not None
            and scan._im_drift_seconds is not None
            and scan._im_drift_seconds > self.last_drift_seconds
            and abs(
                (scan.rt - scan._im_drift_seconds) - (self.rt - self.first_drift_seconds)
            )
            <= 1e-3
        ):
            return True
        return False

    def add(self, scan):
        if scan.centroided != self.centroided:
            raise ValueError(
                f"Ion-mobility MS1 frame at {self.rt}s mixes centroid and profile spectra"
            )
        if scan.native_id:
            self.native_ids.append(scan.native_id)
            self.native_id_set.add(scan.native_id)
        if scan.rt > self.max_rt:
            self.max_rt = scan.rt
        self.inferred_representation |= scan.inferred_representation
        self.has_im_array |= scan.ion_mobility_array_collapsed
        self.invalid_acquisition_range |= scan.invalid_acquisition_range
        if scan._im_drift_seconds is not None:
            self.last_drift_seconds = scan._im_drift_seconds
        if scan.acquisition_range is not None:
            if self.acquisition_range is None:
                self.acquisition_range = scan.acquisition_range
            else:
                self.acquisition_range = (
                    min(self.acquisition_range[0], scan.acquisition_range[0]),
                    max(self.acquisition_range[1], scan.acquisition_range[1]),
                )
        self.mz_parts.append(scan.mz)
        self.intensity_parts.append(scan.intensity)

    def collapse(self):
        count = len(self.mz_parts)
        if count == 1:
            mz, intensity = _collapse_duplicate_mz(self.mz_parts[0], self.intensity_parts[0])
        else:
            nonempty = [
                (m, y) for m, y in zip(self.mz_parts, self.intensity_parts) if m.size > 0
            ]
            if not nonempty:
                mz = np.empty(0, dtype=np.float64)
                intensity = np.empty(0, dtype=np.float64)
            elif len(nonempty) == 1:
                mz, intensity = _collapse_duplicate_mz(nonempty[0][0], nonempty[0][1])
            else:
                single_min_da = None
                single_min_sqrt = None
                if not self.centroided:
                    for part, _ in nonempty:
                        if part.size >= 2:
                            da = float(np.min(np.diff(part)))
                            sq = float(np.min(np.diff(np.sqrt(part))))
                            if single_min_da is None or da < single_min_da:
                                single_min_da = da
                            if single_min_sqrt is None or sq < single_min_sqrt:
                                single_min_sqrt = sq
                mz = np.concatenate([m for m, _ in nonempty])
                intensity = np.concatenate([y for _, y in nonempty])
                order = np.argsort(mz, kind="stable")
                mz, intensity = mz[order], intensity[order]
                mz, intensity = _collapse_duplicate_mz(mz, intensity)
                if not self.centroided and mz.size > 1 and single_min_da is not None:
                    merged_min_da = float(np.min(np.diff(mz)))
                    merged_min_sqrt = float(np.min(np.diff(np.sqrt(mz))))
                    shifted = (
                        merged_min_da < 0.75 * single_min_da
                        and merged_min_sqrt < 0.75 * single_min_sqrt
                    )
                    if not shifted:
                        # Local interleaving check: on a shared grid, no foreign scan
                        # can insert points strictly inside a single scan's regular
                        # 3-point consecutive grid run.
                        for part, _ in nonempty:
                            if part.size < 3:
                                continue
                            steps = np.diff(part)
                            d_left = steps[:-1]
                            d_right = steps[1:]
                            regular = np.maximum(d_left, d_right) <= 1.25 * np.minimum(
                                d_left, d_right
                            )
                            if not np.any(regular):
                                continue
                            idx = np.searchsorted(mz, part)
                            gaps = np.diff(idx)
                            if np.any(regular & ((gaps[:-1] > 1) | (gaps[1:] > 1))):
                                shifted = True
                                break
                    if shifted:
                        raise ValueError(
                            "Profile ion-mobility MS1 scans do not share a common m/z grid "
                            "and cannot be collapsed without resampling"
                        )
        return Scan(
            self.rt,
            mz,
            intensity,
            self.polarity,
            self.native_id,
            self.centroided,
            self.spectrum_index,
            self.acquisition_range,
            self.invalid_acquisition_range,
            ion_mobility_scans=count,
            ion_mobility_array_collapsed=self.has_im_array,
            inferred_representation=self.inferred_representation,
            collapsed_native_ids=tuple(self.native_ids) if len(self.native_ids) > 1 else (),
        )


def _mzml_drift_seconds(scan_params):
    """Extract MS:1002476 ion mobility drift time converted to seconds, if present."""
    term = scan_params.get("MS:1002476")
    if term is None:
        return None
    raw = term.get("value")
    if raw is None or str(raw).strip() == "":
        return None
    value = float(raw)
    if not math.isfinite(value):
        return None
    unit = term.get("unitAccession") or term.get("unitName", "").lower()
    factors = {
        "UO:0000028": 0.001,
        "millisecond": 0.001,
        "UO:0000010": 1.0,
        "second": 1.0,
        "UO:0000029": 1e-6,
        "microsecond": 1e-6,
        "": 0.001,  # Default drift time unit in mzML is milliseconds.
    }
    factor = factors.get(unit)
    return value * factor if factor is not None else None


def _mzml_scan_params(element, groups):
    """Collect scan parameters across all <scanList>/<scan> children."""
    merged = {}
    for scan in element.findall("{*}scanList/{*}scan"):
        for key, value in _params(scan, groups).items():
            if key not in merged:
                merged[key] = value
    return merged


def _mzml_scan(
    element,
    groups,
    assume_centroid,
    include_ms2=False,
    decode_ms2=False,
    index=-1,
    sum_ms2=False,
    ion_mobility_policy="collapse",
    infer_ms1_representation=False,
    file_mode=None,
):
    params = _params(element, groups)
    if params.keys() & NON_MS_SPECTRUM_TERMS:
        return None
    if "MS:1000511" not in params:
        raise ValueError("mzML spectrum has no MS level")
    level = int(params["MS:1000511"]["value"])
    if level == 2 and include_ms2:
        do_decode = decode_ms2() if callable(decode_ms2) else bool(decode_ms2)
        do_sum = sum_ms2() if callable(sum_ms2) else bool(sum_ms2)
        return _mzml_ms2(
            element, groups, params, do_decode, index, do_sum, ion_mobility_policy
        )
    if level != 1:
        return None
    native_id = element.get("id", "")
    mode = False if "MS:1000128" in params else True if "MS:1000127" in params else file_mode
    inferred = mode is None and infer_ms1_representation and not assume_centroid
    _centroid(mode, assume_centroid or inferred, native_id)
    polarity = _polarity(params)
    scan_params = _mzml_scan_params(element, groups)
    has_faims, has_collapsible_im = _ion_mobility_terms(params, scan_params)
    if has_faims:
        raise ValueError(
            "FAIMS-resolved MS1 scans (MS:1001581) cannot be collapsed across "
            "compensation voltages; split by compensation voltage before extraction"
        )
    if has_collapsible_im and ion_mobility_policy == "error":
        raise ValueError("Ion-mobility-resolved MS1 scans must be collapsed before extraction")
    rt = _mzml_time(scan_params, native_id, required=True)
    drift_s = _mzml_drift_seconds(scan_params) if has_collapsible_im else None
    mz, intensity, has_im_array = _mzml_arrays(element, groups, profile=mode is False or inferred)
    if has_im_array and ion_mobility_policy == "error":
        raise ValueError("Ion-mobility-resolved MS1 scans must be collapsed before extraction")
    ranges, invalid = [], False
    # Read each window separately: flattening CV terms loses multiple windows.
    for window in element.findall("{*}scanList/{*}scan/{*}scanWindowList/{*}scanWindow"):
        terms = _params(window, groups)
        bounds, bad = _acquisition_range(
            terms.get("MS:1000501", {}).get("value"),
            terms.get("MS:1000500", {}).get("value"),
        )
        invalid |= bad
        if bounds is not None:
            ranges.append(bounds)
    acquired = (min(r[0] for r in ranges), max(r[1] for r in ranges)) if ranges else None
    is_im = has_collapsible_im or has_im_array
    return Scan(
        rt,
        mz,
        intensity,
        polarity,
        native_id,
        mode is not False,
        index,
        acquired,
        invalid,
        ion_mobility_scans=1 if is_im else 0,
        ion_mobility_array_collapsed=has_im_array,
        inferred_representation=inferred,
        _im_drift_seconds=drift_s,
    )


def _mzml_time(scan_params, native_id, required=False):
    time = scan_params.get("MS:1000016") or scan_params.get("MS:1000894")
    if time is None:
        if required:
            raise ValueError(f"MS1 spectrum {native_id} has no scan start time")
        return None
    unit = time.get("unitAccession") or time.get("unitName", "").lower()
    factors = {
        "UO:0000010": 1,
        "UO:0000031": 60,
        "UO:0000032": 3600,
        "UO:0000028": 0.001,
        "second": 1,
        "minute": 60,
        "hour": 3600,
        "millisecond": 0.001,
    }
    if unit not in factors:
        raise ValueError(f"Missing or unsupported scan time unit: {unit}")
    return float(time["value"]) * factors[unit]


def _mzml_arrays(element, groups, profile=False):
    expected = int(element.get("defaultArrayLength", "-1"))
    if expected < 0:
        raise ValueError("Missing or invalid defaultArrayLength")
    arrays = {}
    has_im_array = False
    for array in element.findall("{*}binaryDataArrayList/{*}binaryDataArray"):
        array_params = _params(array, groups)
        if array_params.keys() & ION_MOBILITY_ARRAY_TERMS:
            has_im_array = True
        keys = set(array_params) & {"MS:1000514", "MS:1000515"}
        if not keys:
            continue
        if len(keys) != 1:
            raise ValueError("Ambiguous binary array type")
        key = keys.pop()
        if key in arrays:
            raise ValueError("Duplicate mzML m/z or intensity array")
        values = _mzml_binary(array, array_params, expected_length=expected)
        if len(values) != expected:
            raise ValueError(f"Binary array length {len(values)} != defaultArrayLength {expected}")
        arrays[key] = values
    if expected and len(arrays) != 2:
        raise ValueError("Missing m/z or intensity array")
    mz, intensity = _arrays(
        arrays.get("MS:1000514", []), arrays.get("MS:1000515", []), profile=profile
    )
    return mz, intensity, has_im_array


def _ms2_arrays(result, mz, intensity, retain):
    """Score the complete exported spectrum before optional evidence pruning."""
    result.fragment_intensity = float(np.sum(intensity, dtype=np.float64))
    if not math.isfinite(result.fragment_intensity):
        raise ValueError("MS2 summed fragment intensity overflow")
    if retain:
        result.mz, result.intensity = mz, intensity


def _mzml_ms2(
    element,
    groups,
    params,
    decode,
    index,
    sum_ms2=False,
    ion_mobility_policy="collapse",
):
    native_id = element.get("id", "")
    scan_params = _mzml_scan_params(element, groups)
    mode = False if "MS:1000128" in params else True if "MS:1000127" in params else None
    result = MS2Scan(
        _mzml_time(scan_params, native_id),
        native_id,
        index,
        _scan_number(native_id),
        _polarity(params),
        centroided=mode,
    )
    precursors = element.findall("{*}precursorList/{*}precursor")
    selected = [
        (precursor, ion)
        for precursor in precursors
        for ion in precursor.findall("{*}selectedIonList/{*}selectedIon")
    ]
    result.precursor_count = max(len(precursors), len(selected))
    if result.precursor_count == 1:
        precursor = precursors[0]
        result.precursor_ref = precursor.get("spectrumRef")
        isolation = precursor.find("{*}isolationWindow")
        window = _params(isolation, groups) if isolation is not None else {}
        lower = _optional_number(
            window.get("MS:1000828", {}).get("value"), allow_sentinel_negative=True
        )
        upper = _optional_number(
            window.get("MS:1000829", {}).get("value"), allow_sentinel_negative=True
        )
        target_iso = _optional_number(
            window.get("MS:1000827", {}).get("value"),
            positive=True,
            allow_sentinel_negative=True,
        )
        result.isolation_target_mz = target_iso
        result.isolation_lower_offset = lower
        result.isolation_upper_offset = upper
        if lower is not None and upper is not None:
            result.isolation_width = lower + upper
        ions = _params(selected[0][1], groups) if selected else {}
        result.precursor_mz = _optional_number(
            ions.get("MS:1000744", {}).get("value"), positive=True, allow_sentinel_negative=True
        )
        result.precursor_mz_source = (
            "selected_ion" if result.precursor_mz is not None else "missing"
        )
        if result.precursor_mz is None and result.isolation_width is not None:
            result.precursor_mz = target_iso
            if result.precursor_mz is not None:
                result.precursor_mz_source = "isolation_target"
        result.precursor_intensity = _optional_number(
            ions.get("MS:1000042", {}).get("value"), allow_sentinel_negative=True
        )
        charge = ions.get("MS:1000041", {}).get("value")
        result.precursor_charge = int(charge) if charge not in (None, "") else None
    if sum_ms2 or decode:
        mz, intensity, has_im_array = _mzml_arrays(element, groups, profile=mode is False)
        if has_im_array and ion_mobility_policy == "collapse":
            mz, intensity = _collapse_duplicate_mz(mz, intensity)
        _ms2_arrays(result, mz, intensity, decode)
    return result


def _iter_mzml(
    stream,
    assume_centroid,
    include_ms2=False,
    decode_ms2=False,
    sum_ms2=False,
    ion_mobility_policy="collapse",
    infer_ms1_representation=False,
):
    groups = {}
    file_mode = None
    index = 0
    root_seen = False
    im_frames = {}
    deferred_ms2 = {}
    im_detector = _IMProfileDetector() if ion_mobility_policy == "collapse" else None
    unlabelled_detector = (
        _UnlabelledMS1Detector() if (infer_ms1_representation and not assume_centroid) else None
    )

    def emit(item):
        stream_items = [item]
        if unlabelled_detector is not None:
            stream_items = list(unlabelled_detector.push(item))
        for entry in stream_items:
            if im_detector is None:
                yield entry
            else:
                yield from im_detector.push(entry)

    def flush_polarity(pol):
        frame = im_frames.pop(pol, None)
        if frame is not None:
            yield from emit(frame.collapse())
            for ms2_scan in deferred_ms2.pop(pol, ()):
                yield from emit(ms2_scan)

    def flush_all():
        for pol in list(im_frames):
            yield from flush_polarity(pol)

    tags = tuple(
        "{*}" + name
        for name in (
            "mzML",
            "indexedmzML",
            "fileContent",
            "referenceableParamGroup",
            "spectrum",
            "chromatogram",
            "offset",
            "index",
        )
    )
    events = etree.iterparse(
        stream,
        events=("start", "end"),
        tag=tags,
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        huge_tree=True,
    )
    for event, element in events:
        tag = _local(element)
        if event == "start":
            if element.getparent() is None:
                if tag not in {"mzML", "indexedmzML"}:
                    raise ValueError("Expected an mzML document")
                root_seen = True
            continue
        if tag == "fileContent":
            content_params = _params(element, groups)
            if "MS:1000128" in content_params and "MS:1000127" not in content_params:
                file_mode = False
            elif "MS:1000127" in content_params and "MS:1000128" not in content_params:
                file_mode = True
            _release(element)
        elif tag == "referenceableParamGroup":
            groups[element.get("id")] = _params(element, groups)
            _release(element)
        elif tag == "spectrum":
            scan = _mzml_scan(
                element,
                groups,
                assume_centroid,
                include_ms2,
                decode_ms2,
                index,
                sum_ms2,
                ion_mobility_policy,
                infer_ms1_representation,
                file_mode,
            )
            index += 1
            _release(element)
            if scan is None:
                continue
            if isinstance(scan, MS2Scan):
                if not im_frames:
                    yield from emit(scan)
                else:
                    # Defer MS2 belonging to an active same-polarity IM frame
                    # (exact RT, matching precursor_ref, or tiny drift jitter <= 0.05s)
                    # without flushing opposite-polarity active frames.
                    target_pol = None
                    if scan.polarity in im_frames:
                        target_pol = scan.polarity
                    elif scan.polarity == "unknown" and len(im_frames) == 1:
                        target_pol = next(iter(im_frames))
                    frame = im_frames.get(target_pol) if target_pol is not None else None
                    if frame is not None and (
                        (scan.precursor_ref and scan.precursor_ref in frame.native_id_set)
                        or (
                            scan.rt is not None
                            and (
                                scan.rt == frame.rt
                                or (0.0 <= scan.rt - frame.max_rt <= 0.05)
                                or (
                                    frame.first_drift_seconds is not None
                                    and 0.0
                                    <= scan.rt - (frame.rt - frame.first_drift_seconds)
                                    <= 0.25
                                )
                            )
                        )
                    ):
                        deferred_ms2.setdefault(target_pol, []).append(scan)
                    else:
                        if target_pol is not None:
                            yield from flush_polarity(target_pol)
                        yield from emit(scan)
            elif scan.ion_mobility_scans > 0:
                if scan.rt is not None and (not math.isfinite(scan.rt) or scan.rt < 0):
                    raise ValueError(f"Invalid retention time in scan {scan.native_id}")
                frame = im_frames.get(scan.polarity)
                if frame is not None and frame.matches(scan):
                    frame.add(scan)
                else:
                    if frame is not None:
                        yield from flush_polarity(scan.polarity)
                    im_frames[scan.polarity] = _IMFrameBuffer(scan)
            else:
                if scan.polarity in im_frames:
                    yield from flush_polarity(scan.polarity)
                yield from emit(scan)
        elif tag in {"chromatogram", "offset", "index"}:
            _release(element)
    yield from flush_all()
    if unlabelled_detector is not None:
        for entry in unlabelled_detector.flush():
            if im_detector is None:
                yield entry
            else:
                yield from im_detector.push(entry)
    if im_detector is not None:
        yield from im_detector.flush()
    if not root_seen:
        raise ValueError("Expected an mzML document")


_DURATION = re.compile(
    r"P(?:(\d+(?:\.\d+)?)D)?(?:T(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?)?"
)


def _duration(value):
    match = _DURATION.fullmatch(value)
    if match is None or not any(match.groups()) or value.endswith("T"):
        raise ValueError(f"Invalid mzXML retentionTime: {value}")
    days, hours, minutes, seconds = (float(v or 0) for v in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _mzxml_scan(
    attrs,
    peaks,
    global_centroid,
    assume_centroid,
    include_ms2=False,
    decode_ms2=False,
    index=-1,
    precursors=(),
    sum_ms2=False,
    infer_ms1_representation=False,
):
    raw_level = attrs["msLevel"]
    if raw_level == "":
        return None
    level = int(raw_level)
    if level == 2 and include_ms2:
        do_decode = decode_ms2() if callable(decode_ms2) else bool(decode_ms2)
        do_sum = sum_ms2() if callable(sum_ms2) else bool(sum_ms2)
        return _mzxml_ms2(attrs, peaks, precursors, global_centroid, do_decode, index, do_sum)
    if level != 1:
        return None
    native_id = attrs.get("num", "")
    flag = attrs.get("centroided", global_centroid)
    if flag not in (None, "0", "1", "true", "false"):
        raise ValueError(f"Invalid centroided value: {flag}")
    inferred = flag is None and infer_ms1_representation and not assume_centroid
    _centroid(None if flag is None else flag in {"1", "true"}, assume_centroid or inferred, native_id)
    rt = _duration(attrs.get("retentionTime", ""))
    profile = flag in {"0", "false"}
    mz, intensity = _mzxml_arrays(attrs, peaks, profile or inferred)
    # startMz/endMz describe the acquisition; lowMz/highMz are observed extrema.
    acquired, invalid = _acquisition_range(attrs.get("startMz"), attrs.get("endMz"))
    return Scan(
        rt,
        mz,
        intensity,
        {"+": "positive", "-": "negative"}.get(attrs.get("polarity"), "unknown"),
        native_id,
        not profile,
        index,
        acquired,
        invalid,
        inferred_representation=inferred,
    )


def _mzxml_arrays(attrs, peaks, profile=False):
    count = int(attrs.get("peaksCount", "-1"))
    if count < 0:
        raise ValueError("Missing or invalid peaksCount")
    if peaks is None or (count == 0 and not (peaks.text or "").strip()):
        if count:
            raise ValueError("Missing mzXML peaks")
        values = np.empty((0, 2))
    else:
        compression = peaks.get("compressionType", "none")
        if compression not in {"none", "zlib"}:
            raise ValueError(f"Unsupported mzXML compression: {compression}")
        order = peaks.get("byteOrder", "network")
        if order not in {"network", "big", "little"}:
            raise ValueError(f"Unsupported mzXML byteOrder: {order}")
        precision = peaks.get("precision")
        if precision not in {"32", "64"}:
            raise ValueError(f"Unsupported mzXML precision: {precision}")
        content = peaks.get("pairOrder", peaks.get("contentType", "m/z-int"))
        if content not in {"m/z-int", "m/z-intensity"}:
            raise ValueError(f"Unsupported mzXML peak ordering: {content}")
        raw = _base64(peaks.text)
        if compression == "zlib":
            raw = zlib.decompress(raw)
        dtype = ("<" if order == "little" else ">") + ("f4" if precision == "32" else "f8")
        values = np.frombuffer(raw, dtype=dtype)
        if values.size != 2 * count:
            raise ValueError("mzXML binary array length does not match peaksCount")
        values = values.reshape(-1, 2)
    mz, intensity = _arrays(values[:, 0], values[:, 1], profile=profile)
    return mz, intensity


def _mzxml_ms2(attrs, peaks, precursors, global_centroid, decode, index, sum_ms2=False):
    flag = attrs.get("centroided", global_centroid)
    if flag not in (None, "0", "1", "true", "false"):
        raise ValueError(f"Invalid centroided value: {flag}")
    mode = None if flag is None else flag in {"1", "true"}
    native_id = attrs.get("num", "")
    time = attrs.get("retentionTime")
    result = MS2Scan(
        _duration(time) if time else None,
        native_id,
        index,
        _scan_number(native_id),
        {"+": "positive", "-": "negative"}.get(attrs.get("polarity"), "unknown"),
        precursor_count=len(precursors),
        centroided=mode,
    )
    if len(precursors) == 1:
        precursor, mass = precursors[0]
        result.precursor_mz = _optional_number(
            mass, positive=True, allow_sentinel_negative=True
        )
        result.precursor_mz_source = (
            "selected_ion" if result.precursor_mz is not None else "missing"
        )
        result.precursor_intensity = _optional_number(
            precursor.get("precursorIntensity"), allow_sentinel_negative=True
        )
        result.precursor_ref = precursor.get("precursorScanNum")
        result.isolation_width = _optional_number(
            precursor.get("windowWideness"), allow_sentinel_negative=True
        )
        charge = precursor.get("precursorCharge")
        result.precursor_charge = int(charge) if charge not in (None, "") else None
    if sum_ms2 or decode:
        mz, intensity = _mzxml_arrays(attrs, peaks, profile=mode is False)
        _ms2_arrays(result, mz, intensity, decode)
    return result


def _iter_mzxml(
    stream,
    assume_centroid,
    include_ms2=False,
    decode_ms2=False,
    sum_ms2=False,
    infer_ms1_representation=False,
):
    stack = []
    index = 0
    global_centroid = None
    root_seen = False
    unlabelled_detector = (
        _UnlabelledMS1Detector() if (infer_ms1_representation and not assume_centroid) else None
    )

    def emit(item):
        if unlabelled_detector is None:
            yield item
        else:
            yield from unlabelled_detector.push(item)

    tags = tuple(
        "{*}" + name
        for name in (
            "mzXML",
            "msRun",
            "scan",
            "peaks",
            "precursorMz",
            "dataProcessing",
            "offset",
            "index",
        )
    )
    events = etree.iterparse(
        stream,
        events=("start", "end"),
        tag=tags,
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        huge_tree=True,
    )
    for event, element in events:
        tag = _local(element)
        if event == "start":
            if element.getparent() is None:
                if tag not in {"mzXML", "msRun"}:
                    raise ValueError("Expected an mzXML document")
                root_seen = True
            if tag == "dataProcessing" and element.get("centroided") is not None:
                global_centroid = element.get("centroided")
            elif tag == "scan":
                if "msLevel" not in element.attrib:
                    raise ValueError("mzXML scan has no MS level")
                stack.append([dict(element.attrib), False, index, []])
                index += 1
        elif tag == "precursorMz":
            if stack:
                stack[-1][3].append((dict(element.attrib), element.text))
        elif tag == "peaks":
            if not stack:
                raise ValueError("mzXML peaks outside a scan")
            if stack[-1][1]:
                raise ValueError("Duplicate mzXML peaks element")
            scan = _mzxml_scan(
                stack[-1][0],
                element,
                global_centroid,
                assume_centroid,
                include_ms2,
                decode_ms2,
                stack[-1][2],
                stack[-1][3],
                sum_ms2,
                infer_ms1_representation,
            )
            stack[-1][1] = True
            _release(element)
            # Emit on peaks end, before nested MS2 scans can change document order.
            if scan is not None:
                yield from emit(scan)
        elif tag == "scan":
            attrs, emitted, scan_index, precursors = stack.pop()
            if not emitted:
                scan = _mzxml_scan(
                    attrs,
                    None,
                    global_centroid,
                    assume_centroid,
                    include_ms2,
                    decode_ms2,
                    scan_index,
                    precursors,
                    sum_ms2,
                    infer_ms1_representation,
                )
                if scan is not None:
                    yield from emit(scan)
            _release(element)
        elif tag in {"offset", "index"}:
            _release(element)
    if unlabelled_detector is not None:
        yield from unlabelled_detector.flush()
    if not root_seen:
        raise ValueError("Expected an mzXML document")


def iter_ms1(
    path, *, assume_centroid=False, ion_mobility_policy="collapse", infer_ms1_representation=False
):
    """Yield normalized MS1 scans in acquisition order, times in seconds.

    Explicit profile spectra retain their samples for mass detection.
    ``assume_centroid`` only allows missing centroid metadata; it never
    re-labels explicit profile data. Non-MS1 spectra skip binary decoding.
    """
    yield from iter_scans(
        path,
        assume_centroid=assume_centroid,
        include_ms2=False,
        ion_mobility_policy=ion_mobility_policy,
        infer_ms1_representation=infer_ms1_representation,
    )


def iter_scans(
    path,
    *,
    assume_centroid=False,
    include_ms2=True,
    decode_ms2=False,
    sum_ms2=False,
    ion_mobility_policy="collapse",
    infer_ms1_representation=False,
):
    """Yield MS1 arrays and MS2 metadata in acquisition order.

    MS2 arrays remain undecoded unless requested for fragment evidence or
    summed-intensity ranking. Summing alone immediately discards the arrays.
    Native scan numbers and zero-based spectrum indices are separate identifiers.
    """
    _validate_ion_mobility_policy(ion_mobility_policy)
    path = Path(path)
    kind = file_format(path)
    try:
        with open_xml(path) as stream:
            scans = (
                _iter_mzml(
                    stream,
                    assume_centroid,
                    include_ms2,
                    decode_ms2,
                    sum_ms2,
                    ion_mobility_policy,
                    infer_ms1_representation,
                )
                if kind == "mzml"
                else _iter_mzxml(
                    stream,
                    assume_centroid,
                    include_ms2,
                    decode_ms2,
                    sum_ms2,
                    infer_ms1_representation,
                )
            )
            last_ms1_rt: dict[str, float] = {}
            for scan in scans:
                if scan.rt is not None and (not math.isfinite(scan.rt) or scan.rt < 0):
                    raise ValueError(f"Invalid retention time in scan {scan.native_id}")
                if not isinstance(scan, MS2Scan):
                    # Drop empty zero-RT MS1 placeholder scans emitted mid-run by some
                    # vendor converters (e.g. Shimadzu LCMS-IT-TOF).
                    prev_rt = last_ms1_rt.get(scan.polarity)
                    if prev_rt is not None and scan.rt == 0.0 and scan.mz.size == 0:
                        continue
                    if scan.rt is not None:
                        last_ms1_rt[scan.polarity] = scan.rt
                yield scan
    except (ValueError, KeyError, etree.XMLSyntaxError, zlib.error) as error:
        raise ValueError(f"{path}: {error}") from error
