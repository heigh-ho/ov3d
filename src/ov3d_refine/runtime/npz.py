"""The prediction archives' writer: ``np.savez_compressed`` at zlib level 1.

The archive has numpy's layout (``numpy.lib.npyio._savez``): one ZIP64 deflate member ``<key>.npy`` per
array, written by ``numpy.lib.format.write_array``. Level 1 instead of zlib's default 6 deflates the
per-vertex arrays about 3x faster, for archives 20-50% larger; ``np.load`` reads the same arrays.
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import BinaryIO

import numpy as np

LEVEL = 1


def savez_compressed(path: str | Path | BinaryIO, arrays: dict) -> None:
    """Write ``arrays`` like ``np.savez_compressed(path, **arrays)``: object arrays are refused (no pickling)
    and ``path`` is used as given (numpy appends ".npz" to a name without it)."""
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED, allowZip64=True,
                         compresslevel=LEVEL) as archive:
        for key, value in arrays.items():
            with archive.open(key + ".npy", "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=False)
