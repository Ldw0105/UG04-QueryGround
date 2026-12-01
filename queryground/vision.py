"""Prepare visual features and replay the encoder on supported CUDA devices."""

import os
from threading import Lock

import numpy as np
import torch
from PIL import Image

from .head import load_head, score_features
from .features import action_features
from .views import resized_views


def open_image(path, jpeg_side=512):
    with Image.open(path) as source:
        if source.format == 'JPEG':
            source.draft('RGB', (jpeg_side, jpeg_side))
        if source.mode == 'RGB':
            source.load()
            return source
        return source.convert('RGB')


def resize_views(image, size=256):
    if image.width != image.height:
        return resized_views(image, size)
    full = image.resize((size, size), Image.Resampling.BILINEAR)
    return np.repeat(np.asarray(full)[None], 4, axis=0)


def image_tensor(model, image):
    pixels = model['pixel_values'][resize_views(image)]
    batch = torch.from_numpy(pixels).permute(0, 3, 1, 2)
    return batch.to(device=model['device'], memory_format=model['memory_format'])


@torch.inference_mode()
def prime_graph(module, example):
    if example.device.type != 'cuda' or os.environ.get('UG04_CUDA_GRAPH') == '0':
        for _ in range(2):
            module(example)
        return None

    with torch.cuda.device(example.device):
        hot = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(hot)
        with torch.cuda.stream(stream):
            for _ in range(3):
                expected = module(example)
        hot.wait_stream(stream)
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = module(example)
            graph.replay()
            values = output if isinstance(output, tuple) else (output,)
            wanted = expected if isinstance(expected, tuple) else (expected,)
            if len(values) == len(wanted) and all(torch.equal(a,b) for a,b in zip(values,wanted)):
                return graph, example, output
        except RuntimeError:
            # The same eager encoder is available on devices without graph support.
            pass
    return None


@torch.inference_mode()
def prime_encoder(model):
    image = Image.new('RGB', (640, 360), (73, 118, 163))
    stem = model['stem'](image_tensor(model, image))
    replay = prime_graph(model['encoder'], stem)
    if replay is not None:
        model['replay'] = replay


def load_model(configure=None):
    model = load_head()
    model['pixel_values'] = (np.arange(256, dtype=np.float32) / 255.0).astype(
        np.float16 if model['dtype'] == torch.float16 else np.float32,
    )
    model['prediction_lock'] = Lock()
    if configure is not None:
        configure(model)
    prime_encoder(model)
    return model


@torch.inference_mode()
def encode(model, image):
    return encode_batch(model, image_tensor(model, image))


@torch.inference_mode()
def encode_batch(model, batch):
    return encode_outputs(model, batch).float().cpu().numpy()


@torch.inference_mode()
def encode_outputs(model, batch):
    stem = model['stem'](batch)
    if 'replay' not in model:
        return model['encoder'](stem)
    graph, capture_input, result = model['replay']
    try:
        capture_input.copy_(stem)
        graph.replay()
        return result
    except RuntimeError:
        del model['replay']
        return model['encoder'](stem)


def score_visual(model, image, task):
    return score_embeddings(model, encode(model, image), task)


def score_embeddings(model, visual, task):
    head = model['head']
    values = (visual, model['vectors'], model['descriptions'], task, head['mode'])
    scores = score_features(model, action_features(*values), task)
    if np.diff(np.sort(scores)).min() <= .001:
        scores = score_features(model, action_features(*values, reference_math=True), task)
    return scores
