"""Lossless accelerated decoding for standard RGB PNG frames, with Pillow fallback."""

import ctypes
import os
import struct
from pathlib import Path

import numpy as np
from PIL import Image


PNG_HEADER = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'


def load_decoder(path):
    if os.environ.get('UG04_FAST_PNG') == '0':
        return None
    try:
        decode = ctypes.CDLL(os.fspath(path)).ug04_decode_rgb_png
    except (OSError, AttributeError):
        return None
    decode.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                       ctypes.c_uint32, ctypes.c_uint32)
    decode.restype = ctypes.c_int
    return decode


def decode_png(decode, path):
    if decode is None or Path(path).suffix.lower() != '.png':
        return None
    with open(path, 'rb') as stream:
        info = stream.read(29)
        if len(info) < 29 or not info.startswith(PNG_HEADER) or info[24:29] != b'\x08\x02\x00\x00\x00':
            return None
        width, height = struct.unpack_from('>II', info, 16)
        if not width or not height or width * height > 16_000_000:
            return None
        stream.seek(0)
        compressed = stream.read()
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    decoders = decode if isinstance(decode,tuple) else (decode,)
    for decoder in decoders:
        if decoder(compressed, len(compressed), pixels.ctypes.data, pixels.nbytes, width, height):
            return pixels
    return None


def open_png(decode, path):
    pixels = decode_png(decode, path)
    return Image.fromarray(pixels) if pixels is not None else None
