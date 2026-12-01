"""Portable visual encoder with row-wise INT8 weight storage and CUDA execution."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .views import views


def restore_parameters(encoder, folder):
    parameters = encoder.state_dict()
    names = json.loads((folder / 'parameters.json').read_text('utf-8'))
    if set(parameters) != set(names):
        raise ValueError('The visual graph does not match its packaged parameters.')
    with np.load(folder / 'parameters.npz', allow_pickle=False) as packed, torch.no_grad():
        stored = set(packed.files)
        for i, name in enumerate(names):
            parameter = parameters[name]
            if f'b{i}' in stored:
                packed_bytes = np.ascontiguousarray(packed[f'b{i}'].T)
                values = torch.from_numpy(packed_bytes.view('<f2'))
            else:
                values = torch.from_numpy(packed[f'w{i}'])
            if f's{i}' in stored:
                values = values.float() * torch.from_numpy(packed[f's{i}'].astype(np.float32))
            parameter.copy_(values.reshape(parameter.shape))


def open_rgb(path):
    with Image.open(path) as source:
        if source.format == 'JPEG':
            source.draft('RGB', (512, 512))
        return source.convert('RGB')


def load_encoder(folder, device=None):
    folder = Path(folder)
    torch.set_num_threads(2)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    dtype = torch.float16 if device.type == 'cuda' else torch.float32
    memory = torch.channels_last if device.type == 'cuda' else torch.contiguous_format
    spec = json.loads((folder / 'stem.json').read_text('utf-8'))
    activation = spec.pop('activation')
    conv = torch.nn.Conv2d(**spec)
    conv.load_state_dict(torch.load(folder / 'stem.pt', map_location='cpu', weights_only=True))
    stem = torch.nn.Sequential(conv, getattr(torch.nn, activation)()).to(device=device, dtype=dtype, memory_format=memory).eval()
    encoder = torch.jit.load(str(folder / 'visual.ts'), map_location='cpu').eval().to(dtype=torch.float32)
    restore_parameters(encoder, folder)
    encoder.to(device=device, dtype=dtype, memory_format=memory)
    with np.load(folder / 'queries.npz', allow_pickle=False) as query:
        descriptions = dict(zip(query['descriptions'].tolist(), range(len(query['descriptions']))))
        vectors = query['vectors'].astype(np.float32)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = False
    return {'stem': stem, 'encoder': encoder, 'device': device, 'dtype': dtype,
            'memory_format': memory, 'descriptions': descriptions, 'vectors': vectors}


@torch.inference_mode()
def forward_views(model, pixels, spatial=False):
    batch = torch.from_numpy(pixels).to(device=model['device'], dtype=model['dtype'],
                                        memory_format=model['memory_format'])
    result = model['encoder'](model['stem'](batch))
    if isinstance(result, tuple):
        pooled, grid = result
        if spatial:
            return pooled.float().cpu().numpy(), grid.float().cpu().numpy()
        result = pooled
    return result.float().cpu().numpy()


def image_vectors(model, image, spatial=False):
    return forward_views(model, views(image), spatial)
