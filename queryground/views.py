"""Image crops, vocabulary and vision-language similarities."""

import os
import re

# Constrain BLAS as well as the vision runtime on the Jetson.
for env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[env] = '2'

import numpy as np
from PIL import Image

VOCABULARY = {
    '灭火器|消防瓶': 'fire extinguisher',
    '平板车|推车|手推车': 'platform trolley',
    '堆高车|叉车|铲车': 'warehouse forklift',
    '配电柜|电气柜|控制柜|操作柜|配电箱': 'industrial electrical control cabinet',
    '显示器|监控屏|显示屏|屏幕': 'monitor screen',
    '指示灯|信号灯|红绿灯': 'traffic light or signal lamp',
    '拖把桶|清洁桶': 'mop bucket',
    '分拣|传送带|输送线': 'factory assembly conveyor belt',
    '货架|仓储架|横梁|储物架|木架': 'shelving rack',
    '车身|汽车|车辆|轿车|车轮|轮胎': 'car',
    '料盒|周转盒|收纳格|储物箱|托盘': 'plastic bin or crate',
    '机械臂|机器人单元': 'industrial robot arm',
    '指示牌|说明牌|标牌|门牌|木牌|路牌|标识|标志': 'sign with printed text',
    '标签|印字|编码|编号': 'printed label',
    '展柜|展示柜|陈列柜': 'glass display cabinet',
    '展台|展品|展厅陈列': 'museum exhibit',
    '海报|告示': 'poster on a wall',
    '骨架|骨骼': 'mounted animal skeleton',
    '半身像|雕像|塑像': 'sculpted bust',
    '椅子|扶手椅|座椅|木凳': 'chair',
    '沙发': 'sofa',
    '桌面|餐桌|木桌|办公桌|桌上|工位桌': 'table or desk',
    '书堆|打开的书|图书|摆放有书': 'books',
    '衣柜|储物柜|开放格|层板': 'storage cupboard',
    '床尾|床头|卧床|床的|整床': 'bed',
    '吊灯|多球灯|顶灯': 'chandelier',
    '门洞|主入口|拱门|玻璃门|侧门': 'building entrance or door',
    '楼梯|石阶|梯子|台阶': 'staircase',
    '斑马线|人行横道': 'pedestrian crossing',
    '学校|建筑|医院|外立面|校门': 'building facade',
    '行人|人员': 'pedestrian',
    '红色球|球形物|红球': 'small red ball',
    '树|藤蔓': 'tree or plants',
}
ANCHORS = [(re.compile(pattern), text) for pattern, text in VOCABULARY.items()]
GENERAL = 'an object in the scene'
QUALITY_PROMPTS = (
    'a close up photo of a foreground object clipped by the image border',
    'a partially occluded object',
    'a distant small object across an open walkway',
    'a clear centered object entirely visible from a good point of view',
    'large clear completely visible printed text',
    'blurry tiny unreadable or cropped lettering',
)
LOCATION_REQUEST = re.compile(r'找到|找出|找一下|查找|寻找|搜索|定位')


def prompt_list():
    descriptions = [*VOCABULARY.values(), GENERAL]
    return descriptions, [f'a photo of {d}' for d in descriptions] + list(QUALITY_PROMPTS)


def _anchors(instruction):
    found = [(match.start(), text) for pattern, text in ANCHORS if (match := pattern.search(instruction))]
    unique = list(dict.fromkeys(text for _, text in sorted(found)))
    return unique[:3] or [GENERAL]


def resized_views(image, size=256):
    width, height = image.size
    if width >= height:
        center = (width - height) // 2
        boxes = [(x, 0, x + height, height) for x in (center, 0, width - height)]
    else:
        center = (height - width) // 2
        boxes = [(0, y, width, y + width) for y in (center, 0, height - width)]
    crops = [image, *(image.crop(box) for box in boxes)]
    return np.stack([np.asarray(crop.resize((size, size), Image.Resampling.BILINEAR)) for crop in crops])


def views(image, size=256):
    data = resized_views(image, size)
    return np.ascontiguousarray(data.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0


def vision_features(image_embeddings, text_embeddings, description_index, task):
    similarities = image_embeddings @ text_embeddings.T
    return similarity_features(similarities, description_index, task)


def similarity_features(similarities, description_index, task):
    anchored_columns = [description_index[name] for name in _anchors(task.instruction)]
    target = similarities[:, anchored_columns]
    background = np.median(similarities[:, :len(description_index)], axis=1)
    relative = target - background[:, None]
    full = relative[0]
    best_crop = relative[1:].max(axis=0)
    edge = relative[2:].max(axis=0)
    quality = similarities[:, len(description_index):]
    return 5 * np.r_[
        np.max(full), np.mean(full), np.min(full),
        np.max(best_crop), np.mean(best_crop), np.min(best_crop),
        np.max(best_crop - full), np.mean(best_crop - full),
        np.max(edge - relative[1]), np.mean(edge - relative[1]),
        quality[0] - quality[0].mean(),
        quality[1:].max(axis=0) - quality[1:].mean(axis=1).mean(),
    ]
