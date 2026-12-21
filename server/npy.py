"""Minimal .npy writer/reader (format v1.0) using only the standard library.

The real backends use NumPy's own np.save. This exists so the test backend and
the server's tests run with no third-party packages installed.
"""
from __future__ import annotations

import ast
import struct
from array import array
from typing import Sequence, Tuple

_MAGIC = b"\x93NUMPY"
_TYPECODES = {"<i4": "i", "<f4": "f", "<i2": "h"}


def dumps(values: Sequence, shape: Tuple[int, ...], dtype: str = "<i4") -> bytes:
    """Serialise a flat row-major sequence as a .npy file."""
    if dtype not in _TYPECODES:
        raise ValueError(f"unsupported dtype {dtype}")
    count = 1
    for dim in shape:
        count *= dim
    if count != len(values):
        raise ValueError("shape does not match number of values")
    shape_txt = "(" + ", ".join(str(d) for d in shape) + ("," if len(shape) == 1 else "") + ")"
    header = "{'descr': '%s', 'fortran_order': False, 'shape': %s, }" % (dtype, shape_txt)
    # Pad so the data starts on a 64-byte boundary, header ends with newline.
    total = len(_MAGIC) + 2 + 2 + len(header) + 1
    header = header + " " * ((64 - total % 64) % 64) + "\n"
    data = array(_TYPECODES[dtype], values)
    if data.itemsize * 8 != int(dtype[2:]) * 8:  # pragma: no cover - platform guard
        raise RuntimeError("unexpected item size")
    if struct.pack("=I", 1) != struct.pack("<I", 1):  # pragma: no cover - big endian host
        data.byteswap()
    return _MAGIC + b"\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin1") + data.tobytes()


def loads(blob: bytes):
    """Return (shape, dtype, flat list) for a v1/v2 .npy produced by dumps or NumPy."""
    if blob[:6] != _MAGIC:
        raise ValueError("not a .npy file")
    major = blob[6]
    if major == 1:
        (hlen,) = struct.unpack("<H", blob[8:10])
        start = 10
    else:
        (hlen,) = struct.unpack("<I", blob[8:12])
        start = 12
    header = ast.literal_eval(blob[start:start + hlen].decode("latin1"))
    dtype = header["descr"]
    if dtype not in _TYPECODES:
        raise ValueError(f"unsupported dtype {dtype}")
    data = array(_TYPECODES[dtype])
    data.frombytes(blob[start + hlen:])
    return tuple(header["shape"]), dtype, data.tolist()
