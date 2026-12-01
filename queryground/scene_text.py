"""Read and characterize image text using the packaged PyTorch OCR models."""

import json
import math
import re
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image


class Runs:
    def __init__(self):
        self.parents = []
        self.spans = []

    def root(self, label):
        while self.parents[label] != label:
            self.parents[label] = self.parents[self.parents[label]]
            label = self.parents[label]
        return label

    def add(self, y, left, right):
        label = len(self.parents)
        self.parents.append(label)
        self.spans.append((y, left, right))
        return label


def connected_text(probability, threshold=0.3):
    """Find connected DB regions by merging adjacent foreground intervals."""
    mask = np.pad(probability >= threshold, ((0, 0), (1, 1)))
    edges = np.flatnonzero(mask[:, :-1] ^ mask[:, 1:])
    stride = probability.shape[1] + 1
    runs = Runs()
    previous = []
    current = []
    last_y, start = -3, 0
    for a, b in zip(edges[::2], edges[1::2]):
        y, left = divmod(int(a), stride)
        right = int(b) % stride
        if y != last_y:
            previous, current = (current if y == last_y + 1 else []), []
            last_y, start = y, 0
        idx = runs.add(y, left, right)
        while start < len(previous) and previous[start][1] < left:
            start += 1
        for old_left, _, earlier in previous[start:]:
            if old_left > right:
                break
            runs.parents[runs.root(earlier)] = runs.root(idx)
        current.append((left, right, idx))

    found = {}
    for label, (y, left, right) in enumerate(runs.spans):
        parent = runs.root(label)
        if parent in found:
            box = found[parent]
            box[0] = min(box[0], left)
            box[2] = max(box[2], right)
            box[3] = y + 1
            box[4] += right - left
        else:
            found[parent] = [left, y, right, y + 1, right - left]
    out = []
    for left, top, right, bottom, area in found.values():
        h, w = bottom - top, right - left
        if h >= 3 and w >= 4 and area >= 12 and max(w/h, h/w) <= 45:
            confidence = float(probability[top:bottom, left:right].mean())
            if confidence >= 0.35:
                out.append((left, top, right, bottom, confidence))
    return out


@dataclass(frozen=True)
class TextLine:
    xyxy: tuple
    detector: float
    confidence: float
    text: str

    @property
    def width(self):
        return self.xyxy[2] - self.xyxy[0]

    @property
    def height(self):
        return self.xyxy[3] - self.xyxy[1]

    @property
    def edge(self):
        left, top, right, bottom = self.xyxy
        return min(left, top, 1 - right, 1 - bottom)


def warm_ocr(model):
    side = model['side']
    height, width = model['rec_shape']
    settings = {'device': model['device'], 'dtype': model['dtype']}
    detector_input = torch.zeros((1, 3, side, side), **settings).contiguous(memory_format=torch.channels_last)
    recognizer_input = torch.zeros((6, 3, height, width), **settings).contiguous(memory_format=torch.channels_last)
    for _ in range(2):
        model['detector_graph'](detector_input)
        model['recognizer_graph'](recognizer_input)
    if model['device'].type == 'cuda':
        torch.cuda.synchronize(model['device'])


def tensor(images, config, mode):
    pixels = np.stack([np.asarray(image, dtype=np.float32) for image in images]) / 255.
    if mode == 'rec':
        pixels = pixels[..., ::-1].copy()
    pixels -= np.asarray(config[mode + '_mean'], dtype=np.float32)
    pixels /= np.asarray(config[mode + '_std'], dtype=np.float32)
    if mode == 'det':
        pixels = pixels[..., ::-1]
    batch = torch.from_numpy(np.ascontiguousarray(pixels.transpose(0, 3, 1, 2)))
    return batch.to(device=config['device'], dtype=config['dtype'], memory_format=torch.channels_last)


def normalize_line(image, height, width):
    if image.height > 1.7 * image.width:
        image = image.transpose(Image.Transpose.ROTATE_90)
    target = min(width, max(1, int(round(height * image.width / image.height))))
    line = image.resize((target, height), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (width, height), (127, 127, 127))
    canvas.paste(line, (0, 0))
    return canvas


@torch.inference_mode()
def infer_text(model, image, limit=6):
    side = model['side']
    scaled = image.copy()
    scaled.thumbnail((side - 16, side - 16), Image.Resampling.BILINEAR)
    w, h = scaled.size
    x, y = (side - w) // 2, (side - h) // 2
    canvas = Image.new('RGB', (side, side), (127, 127, 127))
    canvas.paste(scaled, (x, y))
    probability = model['detector_graph'](tensor([canvas], model, 'det'))[0, 0].float().cpu().numpy()
    regions = connected_text(probability[y:y+h, x:x+w])
    regions.sort(key=lambda row: row[4] * math.sqrt(min(row[2] - row[0], 160) * (row[3] - row[1])), reverse=True)
    crops, normalized = [], []
    iw, ih = image.size
    for left, top, right, bottom, confidence in regions[:limit]:
        dh = bottom - top
        pad = dh * 0.33
        box = ((left - pad) / w, (top - pad) / h, (right + pad) / w, (bottom + pad) / h)
        bounds = [int(round(min(1, max(0, p)) * (iw if i % 2 == 0 else ih))) for i, p in enumerate(box)]
        if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
            crops.append(normalize_line(image.crop(bounds), *model['rec_shape']))
            normalized.append((box, confidence))
    if not crops:
        return []
    valid = len(crops)
    crops += [crops[-1]] * (limit - valid)
    confidence, indices = model['recognizer_graph'](tensor(crops, model, 'rec'))
    probs, ids = confidence[:valid].float().cpu().numpy(), indices[:valid].cpu().numpy()
    alphabet = model['alphabet']
    lines = []
    for (box, detected), prob, tokens in zip(normalized, probs, ids):
        previous = np.r_[0, tokens[:-1]]
        mask = (tokens != previous) & (tokens > 0) & (tokens < len(alphabet))
        chars = [alphabet[token] for token in tokens[mask]]
        score = float(prob[mask].mean()) if chars else 0.0
        lines.append(TextLine(tuple(box), detected, score, ''.join(chars)))
    return lines


ENGLISH = re.compile(r'英语|英文|字母|品牌|英文字样')
CHINESE = re.compile(r'中文|汉字')
NUMBER = re.compile(r'日期|时间|编号|号码|码号|数值')
FEATURE_COUNT = 22


def text_features(lines, task):
    if not lines:
        return np.zeros(FEATURE_COUNT, dtype=np.float32)
    evidence = []
    for line in lines:
        compact = ''.join(line.text.split())
        n = len(compact)
        en = sum(c.isascii() and c.isalpha() for c in compact)
        zh = sum('\u3400' <= c <= '\u9fff' for c in compact)
        digit = sum(c.isdigit() for c in compact)
        language = 1.0
        if ENGLISH.search(task.instruction):
            language *= 0.35 + 0.65 * en / max(1, n)
        if CHINESE.search(task.instruction):
            language *= 0.35 + 0.65 * zh / max(1, n)
        if NUMBER.search(task.instruction):
            language *= 0.65 + 0.35 * min(digit / 3., 1.)
        content = line.confidence * min(1, n / 5.) * language
        margin = float(np.clip(line.edge / max(line.height, 0.02), -1., 1.))
        clipped = max(0., 1 - max(0., 3 * margin))
        ready = content * (1 - 0.75 * clipped) * (0.5 + 0.5 * line.detector)
        rank = 0.55 * content + 0.25 * line.detector + 1.2 * min(0.16, line.height)
        evidence.append([rank, ready, content * clipped, line.confidence, line.detector, min(n / 8., 1.5),
                         margin, min(1., line.width), min(1., line.height * 5), language, en / max(1, n),
                         zh / max(1, n), min(digit / 4., 1.), clipped])
    a = np.asarray(evidence, dtype=np.float32)
    best = a[a[:, 0].argmax()]
    collected = np.r_[best[1:], a[:, 1].max(), a[:, 2].max(), a[:, 3].mean(), a[:, 4].max(),
                      a[:, 5].max(), a[:, 7].max(), a[:, 8].max(), np.log1p(len(lines)),
                      np.mean(a[:, 3] >= 0.80)]
    if len(collected) != FEATURE_COUNT:
        raise ValueError('Scene text feature count changed.')
    return collected.astype(np.float32)
