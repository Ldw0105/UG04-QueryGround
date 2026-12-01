"""Offline image-grounded action selection with a calibrated target-mask head."""

import json
from pathlib import Path

import numpy as np

from . import vision
from . import inference
from .action_calibration import calibrate
from .fast_png import load_decoder
from .region_policy import refined, region_features
from .region_projection import install
from .region_targets import request

ROOT = Path(__file__).resolve().parents[1]


def score_regions(model,batch,task):
    pooled,local = vision.encode_outputs(model,batch)
    pooled=pooled.float().cpu().numpy()
    return score_outputs(model,pooled,local,task)


def score_outputs(model,pooled,local,task):
    base = vision.score_embeddings(model,pooled,task)
    scores = calibrate(base,task,model['action_calibration']) if 'action_calibration' in model else base
    backend = 'visual_calibrated' if np.argmax(scores)!=np.argmax(base) else 'visual'
    query = request(task)
    if query is None or any(name not in model['region_classes'] for name in query[0]):
        return scores,backend
    maps=local if isinstance(local,np.ndarray) else local.float().cpu().numpy()
    feature = region_features(maps,task,model['region_classes'])
    adjusted = refined(scores,feature,model['region_policy'],task)
    return adjusted,'visual_region' if np.argmax(adjusted)!=np.argmax(scores) else backend


def load_model(extra_configure=None):
    folder=ROOT/'weights/regions'
    def configure(model):
        if (folder/'weights.npz').is_file():
            install(model,folder/'weights.npz')
            policy=json.loads((folder/'policy.json').read_text('utf-8'))
            for k in ('coef','bias','mean','scale'): policy[k]=np.asarray(policy[k],np.float32)
            model['region_policy']=policy
            model['region_scores']=score_regions
            calibration=folder/'action_calibration.json'
            if calibration.is_file():
                model['action_calibration']=np.asarray(json.loads(calibration.read_text('utf-8')),np.float32)
        if extra_configure is not None:
            extra_configure(model)
    model=inference.load_model(configure)
    decoder=load_decoder(ROOT/'runtime/rgb_inflate.so')
    if decoder is not None:
        model['png']=tuple(d for d in (decoder,model.get('png')) if d is not None)
    settings=json.loads((ROOT/'weights/vision/inference.json').read_text('utf-8'))
    model['jpeg_side']=settings['jpeg_side']
    return model
