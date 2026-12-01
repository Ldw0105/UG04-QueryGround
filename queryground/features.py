"""Object-conditioned evidence for visual readiness and the six legal skills."""

import re

import numpy as np

from .calibration import context_features
from .views import GENERAL, _anchors, prompt_list, similarity_features, vision_features
from .task import SKILLS, candidate_indices


OBJECT_STATES = (
    'a distant small {name} across the room',
    'a close-up of a partly occluded {name}',
    'only part of a {name} visible at the camera image edge',
    'an unobstructed complete view of a {name}',
)
TEXT_STATES = (
    'a sign with complete and sharp readable letters, all words within the frame',
    'a sign that is partly cut off by the frame with letters missing',
    'a distant sign with tiny text that cannot be read',
    'blurry letters on a display obscured by bright glare',
)
COLOR_NAMES = {
    '红': 'red', '黄': 'yellow', '蓝': 'blue', '绿': 'green',
    '白': 'white', '黑': 'black', '橙': 'orange', '灰': 'gray',
}
COLOR = re.compile(r'([红黄蓝绿白黑橙灰])色')
POSITION = re.compile(r'左侧|右侧|上方|下方|前方|后方|近端|远端|对面|旁边|两侧')
TRAVEL = re.compile(r'^(?:请|先|立即)?(?:到|前往|驶向|走到|沿.{0,8}到)')
VISIBLE_AREA = re.compile(r'有没有|是否有|有无|是否放|是否摆|是否栽')
FRAMING = re.compile(r'同时入画|同框|完整|全貌|拍清|无遮挡|四边|首尾')
STATE_COUNT = len(OBJECT_STATES)
BASE_FEATURES = 22
EXTRA_FEATURES = 36


def compact_prompts():
    descriptions, base = prompt_list()
    state_prompts = [pattern.format(name=name) for name in descriptions for pattern in OBJECT_STATES]
    color_prompts = [f'a clear photo of a {color} {name}' for name in descriptions for color in COLOR_NAMES.values()]
    return descriptions, [*base, *state_prompts, *TEXT_STATES, *color_prompts]


def task_features(task):
    return np.r_[context_features(task), float(bool(TRAVEL.search(task.instruction))),
                 float(bool(POSITION.search(task.instruction))), float(bool(VISIBLE_AREA.search(task.instruction))),
                 float(bool(FRAMING.search(task.instruction)))]


def condition_features(conditional, task):
    extra = conditional[BASE_FEATURES:BASE_FEATURES + EXTRA_FEATURES]
    text_q = extra[20:32] * (task.goal == 'read_text')
    crop_q = extra[8:20] * (task.framing or task.arrived)
    distance_q = extra[:8] * (task.route_open and not task.arrived)
    return np.r_[conditional, text_q, crop_q, distance_q]


def action_features(image_vectors, vectors, descriptions, task, mode='conditional', reference_math=False):
    n = len(descriptions)
    original_count = len(prompt_list()[1])
    queries = vectors[:original_count] if mode == 'legacy' else vectors
    if reference_math:
        base = vision_features(image_vectors, vectors[:original_count], descriptions, task)
        logits = image_vectors @ queries.T
    else:
        # Four short rows are cheaper as a single contraction without a threaded BLAS call.
        logits = np.einsum('id,jd->ij', image_vectors, queries, optimize=False)
        base = similarity_features(logits[:, :original_count], descriptions, task)
    if mode == 'legacy':
        return np.r_[base, context_features(task)]

    classes = logits[:, :n]
    names = _anchors(task.instruction)
    anchors = [descriptions[name] for name in names]
    target = classes[:, anchors]
    backgrounds = np.delete(classes, anchors, axis=1)
    prominence = target.max(axis=1) - np.percentile(backgrounds, 90, axis=1)
    size = target.max(axis=1)
    obj_end = original_count + STATE_COUNT * n
    hypotheses = logits[:, original_count:obj_end].reshape(len(image_vectors), n, STATE_COUNT)
    # Compare conditions for the named target instead of using scene-wide quality alone.
    relevant = hypotheses[:, anchors]
    state = (relevant - relevant.mean(axis=-1, keepdims=True)).max(axis=1)
    text = logits[:, obj_end:obj_end + len(TEXT_STATES)]
    text = text - text.mean(axis=1, keepdims=True)
    attribute = np.zeros(4, dtype=np.float32)
    color = COLOR.search(task.instruction)
    if color and names != [GENERAL]:
        symbols = tuple(COLOR_NAMES)
        offset = obj_end + len(TEXT_STATES)
        per_color = logits[:, offset:].reshape(len(image_vectors), n, len(symbols))[:, anchors]
        matching = per_color[:, :, symbols.index(color[1])] - per_color.mean(axis=-1)
        attribute[:3] = [matching[0].max(), matching.max(), matching[1:].min()]
        attribute[3] = 1

    extra = np.r_[prominence[0], prominence[1:].max(), prominence[1:].min(), prominence[1:].std(),
                  size[0], size[1:].max(), size[1:].min(), size[1:].std(),
                  state[0], state[1:].max(axis=0), state[1:].min(axis=0),
                  text[0], text[1:].max(axis=0), text[1:].min(axis=0), attribute]
    conditional = np.r_[base, 5 * extra, task_features(task)].astype(np.float32)
    return condition_features(conditional, task) if mode == 'statewise' else conditional


def physical_adjustment(task, strength):
    limits = np.zeros(4, dtype=np.float32)
    if task.arrived:
        limits[1] -= 2 * strength
    elif task.far and task.route_open:
        limits[3] -= 1.5 * strength
    return limits


def result_index(scores, task, sample):
    allowed = candidate_indices(sample)
    mapping = (0, 1, 2, SKILLS.index(task.goal))
    eligible = [lane for lane, skill in enumerate(mapping) if skill in allowed]
    return mapping[max(eligible, key=scores.__getitem__)] if eligible else allowed[0]
