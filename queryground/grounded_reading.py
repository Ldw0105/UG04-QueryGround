"""Match recognized lines to the kind, position and completeness of requested text."""

import math
import re
import unicodedata

import numpy as np


ENGLISH = re.compile(r'英文|英语|品牌|字母')
CHINESE = re.compile(r'中文|汉字')
DATE = re.compile(r'日期|年月日')
IDENTIFIER = re.compile(r'编号|编码|序列号|型号|号码')
DATE_VALUE = re.compile(r'\d{1,4}\s*[-./年月]\s*\d{1,2}')
SIDE = re.compile(r'(?:画面|图像|视野)(左|右)(?:半|侧|边)')
WORD_PAIR = re.compile(r'(?:两个|两组|2个)英文(?:单词|词)')
MESSAGE_TYPES = (
    (re.compile(r'通行提示|通行方向|交通指示|疏散指引|方向指示|出入规定'),
     re.compile(r'\b(?:exit|entry|enter|entrance|access|way|keep|turn|stop|yield|left|right|detour|'
                r'crossing|authorized|authorised|admission|route|lane)\b|出口|入口|通行|禁止|让行', re.I)),
    (re.compile(r'报警|警报|故障提示|警告(?:信息|标题|内容)'),
     re.compile(r'\b(?:alarm|warning|error|failure|fault|overload|overheat|malfunction|hazard|'
                r'emergency|danger|alert|critical|insufficient)\b|报警|故障|警告|过载', re.I)),
    (re.compile(r'质检判定|检验结论|检验结果|质检结果'),
     re.compile(r'\b(?:pass(?:ed)?|fail(?:ed)?|accept(?:ed)?|reject(?:ed)?|approved|defective|'
                r'qualified|verified)\b|合格|不良|通过', re.I)),
)


def line_candidate(line, instruction, side):
    text = unicodedata.normalize('NFKC', line.text).strip()
    letters = sum(c.isascii() and c.isalpha() for c in text)
    han = sum('\u3400' <= c <= '\u9fff' for c in text)
    digits = sum(c.isdigit() for c in text)
    count = letters + han + digits
    x, y, x2, y2 = line.xyxy
    h, w = y2 - y, x2 - x
    if not count or line.confidence < .50 or h <= 0 or w <= 0:
        return None
    cx, cy = (x+x2)/2, (y+y2)/2
    if side and ((side == '左' and cx > .52) or (side == '右' and cx < .48)):
        return None
    if ENGLISH.search(instruction) and letters < max(2, .52*count):
        return None
    if CHINESE.search(instruction) and han < max(1, .45*count):
        return None
    margin = min(x, y, 1-x2, 1-y2)/max(h, .015)
    clear = float(np.clip((margin - .035)/.36, 0., 1.))
    quality = line.confidence * (.4 + .6*line.detector) * min(1., count/(2. if han else 4.))
    # Larger characters and longer strings make a line more plausible as the
    # requested sign, without allowing numerous small background signs to vote.
    prominence = min(1., math.sqrt(h/.055)) * (.75+.25 * min(1., w/.18))
    return dict(text=text, x=cx, y=cy, h=h, w=w, length=count, letters=letters, han=han, digits=digits,
                words=len(re.findall(r'[A-Za-z]{2,}',text)), date=bool(DATE_VALUE.search(text)),
                quality=quality, strength=quality*prominence, clear=clear, confidence=line.confidence)


def near_line(a, b):
    return (abs(a['x']-b['x']) <= .75*(a['w']+b['w'])+1.4*max(a['h'], b['h'])
            and abs(a['y']-b['y']) <= 3.3*max(a['h'], b['h']))


def summarize(lines, task):
    instruction = task.instruction
    side = SIDE.search(instruction)
    candidates = [v for line in lines if (v := line_candidate(line, instruction, side[1] if side else None))]
    if not candidates:
        return None
    complete = max(candidates, key=lambda a:a['strength']*a['clear'])
    partial = max(candidates, key=lambda a:a['strength']*(1-a['clear']))
    full = complete['strength']*complete['clear']
    cut = partial['strength']*(1-partial['clear'])
    block = [v for v in candidates if near_line(complete,v) and v['clear'] >= .75 and v['confidence'] >= .68]
    distinct = [v for v in candidates if not near_line(complete,v) and v['strength'] >= .65*max(full,.01)]
    specific = bool(ENGLISH.search(instruction) or CHINESE.search(instruction) or
                    DATE.search(instruction) or IDENTIFIER.search(instruction))
    compatible = True
    if DATE.search(instruction):
        compatible = any(v['date'] for v in block)
        if re.search(r'和日期|与日期|及日期',instruction):
            compatible = compatible and any(v['letters'] >= 2 or v['han'] >= 2 for v in block)
    if IDENTIFIER.search(instruction):
        compatible = compatible and any(v['digits'] >= 2 or
                                        (v['letters'] >= 3 and v['digits'] >= 1) for v in block)
    if WORD_PAIR.search(instruction):
        compatible = compatible and sum(v['words'] for v in block) >= 2
    features = np.asarray([full, cut, full-cut, complete['quality'], partial['quality'],
                           complete['confidence'], partial['confidence'], complete['clear'], partial['clear'],
                           min(1., complete['length']/8), min(1., partial['length']/8),
                           min(1., complete['h']*10), min(1., partial['h']*10),
                           min(1., len(block)/3), min(1., len(distinct)/3)],dtype=np.float32)
    matching = next((meaning for request,meaning in MESSAGE_TYPES if request.search(instruction)),None)
    semantic = None
    if matching:
        relevant = [v for v in candidates if matching.search(v['text']) and v['confidence'] >= .82]
        for v in sorted(relevant,key=lambda a:a['strength'],reverse=True):
            if v['strength'] < .55:
                continue
            if DATE.search(instruction) and not any(a['date'] and a['clear']>.75 and near_line(a,v) for a in candidates):
                continue
            if any(not near_line(a,v) and a['strength']>.7*v['strength'] for a in relevant):
                break
            if v['clear'] >= .9 and v['length'] >= 3:
                semantic = (3,v['strength'])
            elif v['clear'] <= .12:
                semantic = (2,v['strength'])
            break
        if not relevant:
            plausible = [v for v in candidates if v['strength'] >= .32]
            other = [pattern for _,pattern in MESSAGE_TYPES if pattern is not matching]
            if plausible and all(v['clear'] >= .8 and v['confidence'] >= .82 and
                                 any(p.search(v['text']) for p in other) for v in plausible):
                semantic = (0,max(v['strength'] for v in plausible))
    return features, full, cut, compatible, specific, bool(distinct), semantic


def reading_scores(scores, task, evidence, head):
    if evidence is None or task.goal != 'read_text' or task.far:
        return scores
    features, full, cut, compatible, specific, clutter, semantic = evidence
    estimate = float(features @ head['coef'] + head['bias'])
    delta = 0.
    winner = int(np.argmax(scores))
    if cut >= .34 and cut > 1.2*full and estimate < -.2 and winner in (2,3):
        delta = -min(3.4, 1.25*abs(estimate)+.6*cut)
    if compatible and full >= .49 and full > 1.55*cut and estimate > .3:
        if winner in (2,3):
            delta = min(3.4, 1.15*estimate+.5*full)
        elif specific and not clutter and full >= .65:
            delta = min(3.8, 1.35*estimate+.6*full)
    if semantic is not None:
        stage, strength = semantic
        if stage == 3:
            delta = max(delta, 2.+2.4*strength)
        elif stage == 2 and winner in (2,3):
            delta = min(delta, -2.-1.4*strength)
        elif stage == 0:
            if not task.arrived and strength >= .6 and scores[winner]-scores[0] <= 1.8:
                adjusted = scores.copy()
                adjusted[0] += 1.+strength
                return adjusted
            return scores
    if delta == 0.:
        return scores
    adjusted = scores.copy()
    if delta < 0.:
        adjusted[2] -= delta
    else:
        adjusted[3] += delta
    return adjusted


def needs_reading(scores, task):
    if task.goal != 'read_text' or task.far:
        return False
    top = int(np.argmax(scores))
    if top == 3:
        return scores[3]-scores[2] <= 3.4
    cap = 4.4 if any(request.search(task.instruction) for request,_ in MESSAGE_TYPES) else 3.8
    return scores[top]-scores[3] <= cap
