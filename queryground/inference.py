"""Select a skill from the current RGB frame, instruction and task progress."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import vision
from .features import result_index
from .ocr_weights import load_packed
from .fast_png import decode_png, load_decoder
from .gpu_views import GPUViews
from .grounded_reading import needs_reading, reading_scores, summarize
from .scene_text import infer_text, warm_ocr
from .task import SKILLS, parse_task


ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def prepare_reader(reader):
    if reader['device'].type != 'cuda':
        warm_ocr(reader)
        return
    side = reader['side']
    for key, shape in (('detector_graph',(1,3,side,side)),('recognizer_graph',(6,3,*reader['rec_shape']))):
        module = reader[key]
        sample = torch.full(shape,.13,device=reader['device'],dtype=reader['dtype']).contiguous(
            memory_format=torch.channels_last)
        captured = vision.prime_graph(module,sample)
        if captured is not None:
            reader[key] = ReaderReplay(module,captured)


class ReaderReplay:
    def __init__(self,module,captured):
        self.module = module
        self.captured = captured

    def __call__(self,batch):
        if self.captured is not None:
            graph, capture_input, result = self.captured
            try:
                capture_input.copy_(batch)
                graph.replay()
                return result
            except RuntimeError:
                self.captured = None
        return self.module(batch)


def load_model(configure=None):
    model = vision.load_model(configure)
    runtime = ROOT/'runtime'
    model['png'] = load_decoder(runtime/'ug04_png.so')
    if model['device'].type == 'cuda':
        major, minor = torch.cuda.get_device_capability(model['device'])
        probe = np.random.default_rng(17).integers(256,size=(53,91,3),dtype=np.uint8)
        for program in (runtime/f'sm{major}{minor}.cubin',runtime/'resize.ptx'):
            if program.is_file():
                try:
                    gpu = GPUViews(program,model['device'])
                    if np.array_equal(gpu(probe).cpu().numpy(),vision.resize_views(Image.fromarray(probe))):
                        model['gpu_views'] = gpu
                        break
                except (OSError,RuntimeError,AttributeError):
                    continue
    ocr = ROOT/'weights/ocr'
    model['text_reader'] = load_packed(ocr,model['device'],model['dtype'])
    prepare_reader(model['text_reader'])
    reading = json.loads((ocr/'head.json').read_text('utf-8'))
    reading['coef'] = np.asarray(reading['coef'],dtype=np.float32)
    model['reading'] = reading
    return model


@torch.inference_mode()
def predict(model, sample):
    task = parse_task(sample)
    pixels = decode_png(model['png'],sample['image'])
    side = model.get('jpeg_side',512) if task.goal!='read_text' else 512
    image = vision.open_image(sample['image'],side) if pixels is None else None
    with model['prediction_lock']:
        gpu = model.get('gpu_views')
        if gpu is not None:
            frame = np.array(image) if pixels is None else pixels
            try:
                batch = gpu(frame).permute(0,3,1,2).float().div_(255).to(dtype=model['dtype'])
            except (RuntimeError,OSError):
                model.pop('gpu_views',None)
                gpu = None
        if gpu is None:
            if image is None:
                image = Image.fromarray(pixels)
            batch = vision.image_tensor(model,image)
        if 'region_scores' in model:
            scores,backend = model['region_scores'](model,batch,task)
        else:
            visual = vision.encode_batch(model,batch)
            scores = vision.score_embeddings(model,visual,task)
            backend = 'visual'
        if needs_reading(scores,task):
            if image is None:
                image = Image.fromarray(pixels)
            lines = infer_text(model['text_reader'],image)
            scores = reading_scores(scores,task,summarize(lines,task),model['reading'])
            backend = 'visual_text'
        model['last'] = dict(action=task.goal,logits=scores.tolist(),backend=backend,
                             gpu_views=gpu is not None,native_png=pixels is not None)
    return {'id':sample['id'],'skill_id':SKILLS[result_index(scores,task,sample)]}


def diagnostics(model):
    return model['last']
