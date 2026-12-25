"""Lightweight input-format recognition for discovery and numerical readers."""

from contextlib import contextmanager
import gzip
from pathlib import Path
import re


_ROOT_TAG = re.compile(rb"<\s*(?:[A-Za-z_][\w.-]*:)?(indexedmzML|mzML|mzXML|msRun)\b")


@contextmanager
def open_xml(path):
    """Open plain/gzip XML by its bytes, including misnamed repository files."""
    with open(path, "rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
        stream.seek(0)
        if compressed:
            with gzip.GzipFile(fileobj=stream, mode="rb") as decoded:
                yield decoded
        else:
            yield stream


def _sniff_xml_format(path):
    """Inspect the leading XML bytes to resolve misnamed mzML/mzXML files."""
    try:
        with open_xml(path) as stream:
            head = stream.read(4096)
    except OSError:
        return None
    match = _ROOT_TAG.search(head)
    if match is None:
        return None
    tag = match.group(1)
    return "mzml" if tag in (b"indexedmzML", b"mzML") else "mzxml"


def file_format(path, *, sniff=True):
    name = str(path).lower()
    if name.endswith(".gz"):
        name = name[:-3]
    expected = None
    for suffix in ("mzml", "mzxml"):
        if name.endswith("." + suffix):
            expected = suffix
            break
    if expected is None:
        raise ValueError(f"Expected .mzML, .mzXML, .mzML.gz, or .mzXML.gz: {path}")
    if sniff and Path(path).is_file():
        detected = _sniff_xml_format(path)
        if detected is not None:
            return detected
    return expected
