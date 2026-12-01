"""Load the image encoder and evaluate the compact action head."""
import json
import os
from pathlib import Path

import numpy as np

from .encoder import load_encoder
from .features import physical_adjustment

ROOT = Path(__file__).resolve().parents[1]


def load_head():
    folder = Path(os.environ.get('UG04_COMPACT_MODEL', ROOT / 'weights/vision'))
    path = Path(os.environ.get('UG04_COMPACT_HEAD', folder / 'head.json'))
    config = json.loads(path.read_text('utf-8'))
    for key in ('mean', 'scale', 'coef', 'bias'):
        config[key] = np.asarray(config[key], dtype=np.float32)
    model = load_encoder(folder)
    model.update(head=config, last={})
    return model


def score_features(model, features, task):
    head = model['head']
    scores = (features - head['mean']) / head['scale'] @ head['coef'].T + head['bias']
    return scores + physical_adjustment(task, head['physical'])
