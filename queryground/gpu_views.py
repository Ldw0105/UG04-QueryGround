"""Bilinear RGB preprocessing on the active PyTorch CUDA device and stream."""

import ctypes as C
from functools import lru_cache

import numpy as np
import torch


def coefficients(length, side):
    scale = length / side
    support = max(1., scale)
    center = (np.arange(side, dtype=np.float64) + .5) * scale
    first = np.maximum(0, (center - support + .5).astype(np.int32))
    last = np.minimum(length, (center + support + .5).astype(np.int32))
    count = last - first
    offset = np.arange(int(count.max()))[None, :]
    distance = np.abs((offset + first[:, None] + .5 - center[:, None]) / support)
    weight = np.maximum(0., 1. - distance) * (offset < count[:, None])
    fixed = (weight / weight.sum(axis=1, keepdims=True) * (1 << 22) + .5).astype(np.int32)
    return np.stack([first, count], axis=-1), fixed


class GPUViews:
    def __init__(self, ptx_path, device):
        torch.cuda.current_stream(device)
        self.device = device
        self.driver = C.CDLL('libcuda.so.1')
        self.module = C.c_void_p()
        contents = ptx_path.read_bytes()
        self.check(self.driver.cuModuleLoadData(C.byref(self.module), contents))
        self.horizontal = self.kernel(b'horizontal')
        self.vertical = self.kernel(b'vertical')
        self.geometry = lru_cache(maxsize=12)(self._geometry)

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f'CUDA image preprocessing returned {code}')

    def kernel(self, name):
        kernel = C.c_void_p()
        self.check(self.driver.cuModuleGetFunction(C.byref(kernel), self.module, name))
        return kernel

    def _geometry(self, width, height, side):
        short = min(width, height)
        result = []
        for length in (width, height):
            starts, weights = [], []
            for offset, size in ((0, length), ((length-short)//2, short), (0, short), (length-short, short)):
                base, weight = coefficients(size, side)
                base[:, 0] += offset
                starts.append(base)
                weights.append(weight)
            stride = max(w.shape[1] for w in weights)
            packed = np.stack([np.pad(w, ((0, 0), (0, stride - w.shape[1]))) for w in weights])
            arrays = (torch.from_numpy(np.stack(starts)).to(self.device), torch.from_numpy(packed).to(self.device))
            result.append((*arrays, stride))
        return result

    def launch(self, kernel, rows, side, tensors, numbers, stream):
        args = [C.c_uint64(v.data_ptr()) for v in tensors] + [C.c_int(v) for v in numbers]
        pointers = (C.c_void_p * len(args))(*[C.addressof(v) for v in args])
        self.check(self.driver.cuLaunchKernel(kernel, (3 * side + 31)//32, (rows+7)//8, 4,
                                              32, 8, 1, 0, C.c_void_p(stream), pointers, None))

    def __call__(self, rgb, side=256):
        height, width, channels = rgb.shape
        if channels != 3 or rgb.dtype != np.uint8 or not rgb.flags.c_contiguous:
            raise ValueError('Expected a contiguous 8-bit RGB image')
        # frombuffer works with a read-only NumPy/Pillow buffer; only the copy on
        # the device is consumed by the kernels.
        raw = torch.from_numpy(rgb if rgb.flags.writeable else rgb.copy()).to(self.device)
        rows = torch.empty((4, height, side, 3), dtype=torch.uint8, device=self.device)
        out = torch.empty((4, side, side, 3), dtype=torch.uint8, device=self.device)
        (xs, xw, nx), (ys, yw, ny) = self.geometry(width, height, side)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.launch(self.horizontal, height, side, (raw, rows, xs, xw), (width, height, side, nx), stream)
        self.launch(self.vertical, side, side, (rows, out, ys, yw), (height, side, ny), stream)
        return out
