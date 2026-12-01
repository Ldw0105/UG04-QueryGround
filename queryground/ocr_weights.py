"""Restore packed scene-text weights into the executable graphs."""
import json

import numpy as np
import torch


def load_packed(folder, device, dtype):
    spec = json.loads((folder/'ocr.json').read_text('utf-8'))
    metadata = folder/'transport.json'
    bits = json.loads(metadata.read_text('utf-8'))['bits'] if metadata.exists() else 8
    spec.update(device=device,dtype=dtype)
    for kind in ('detector','recognizer'):
        graph = torch.jit.load(str(folder/(kind+'.ts')),map_location='cpu').eval()
        names = json.loads((folder/(kind+'.json')).read_text('utf-8'))
        state = graph.state_dict()
        if set(names)!=set(state):
            raise ValueError('Unexpected OCR parameter list')
        with np.load(folder/(kind+'.npz'),allow_pickle=False) as stored, torch.no_grad():
            keys = set(stored.files)
            for i,name in enumerate(names):
                value = stored[f'w{i}']
                param = state[name]
                if f's{i}' in keys:
                    if bits < 8:
                        fields = np.unpackbits(value).reshape(-1,bits)
                        magnitude = fields @ (1 << np.arange(bits-1,-1,-1,dtype=np.uint8))
                        value = (magnitude.astype(np.int16)-((1 << (bits-1))-1)).reshape(-1,32)
                    value = (value.astype(np.float32)*stored[f's{i}'][:,None]).ravel()[:param.numel()]
                param.copy_(torch.from_numpy(value).reshape(param.shape))
        spec[kind+'_graph'] = graph.to(device=device,dtype=dtype,memory_format=torch.channels_last)
    return spec
