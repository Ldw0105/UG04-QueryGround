"""Parse the action requested by the instruction and the supplied task progress."""

import re
from dataclasses import dataclass


SKILLS = (
    'search_target', 'approach_target', 'observe_target',
    'inspect_status', 'read_text', 'record_evidence',
)

ACTION = {
    'inspect_status': re.compile(r'检查|核对|确认|查看|看看|清点|判[断定]|查验|是否|是不是|有无|有没有|检验|测查'),
    'read_text': re.compile(r'逐字[读抄记录]*|读取|读[出下懂]|读一[读下]|辨读|抄[写录下]|念出|记下.{0,12}(?:编号|文字|号码|编码)'),
    'record_evidence': re.compile(r'拍摄|拍照|拍下|拍一[张下]|留档|取证|存证|录像|记录.{0,12}(?:画面|现场)|留[影照]'),
    'observe_target': re.compile(r'调整.{0,6}(?:视角|取景|机位)|换.{0,5}(?:角度|机位)|改善.{0,5}(?:可见性|观测)'),
    'approach_target': re.compile(r'靠近|接近|走近|驶近|前往|移动到|进入.{0,10}(?:范围|区域)'),
}

FAR = re.compile(r'[尚还仍]未.{0,10}(?:到达|到位|进入|抵达)|未到(?:达|位)|仍在.{0,12}入口|尚在.{0,12}入口|距.{0,10}(?:较远|过远)')
ARRIVED = re.compile(r'已到(?:达|位|.{0,16}(?:作业点|观察点|拍摄区|位置|范围))|底盘停稳|已停在|到达指定.{0,8}(?:点|位置)|拍摄区停车|已在.{0,14}(?:范围|作业区)')
OPEN = re.compile(r'(?:通道|道路|路线).{0,12}(?:放行|开放|畅通|可通行)|允许接近')
ADJUST = re.compile(r'(?:可在|允许在|可以|允许).{0,18}(?:调整|取景|换角度)')
FRAMING = re.compile(r'完整|全貌|四边|两端|全景|同时入画|同框|不被|无遮挡|清晰|正面|裁切|遮挡')
CLOSEUP = re.compile(r'近照|特写|靠近|走近|近距离')


def _as_words(value):
    if value is None:
        return ''
    if isinstance(value, dict):
        return '；'.join(f'{key}={_as_words(val)}' for key, val in value.items())
    if isinstance(value, (tuple, list)):
        return '；'.join(_as_words(item) for item in value)
    return str(value)


@dataclass(frozen=True)
class Task:
    instruction: str
    context: str
    steps: str
    goal: str
    arrived: bool
    far: bool
    route_open: bool
    allow_adjust: bool
    framing: bool
    closeup: bool


def parse_task(sample):
    instruction = str(sample.get('instruction') or '').strip()[:1500]
    state = sample.get('task_state') or {}
    progress = sample.get('task_progress') or {}
    if not isinstance(state, dict):
        state = {'context': state}
    if not isinstance(progress, dict):
        progress = {'current_stage': progress}
    context = '；'.join(filter(None, (_as_words(state), _as_words(progress.get('current_stage')))))[:1200]
    steps = '；'.join(filter(None, (_as_words(state.get('completed_steps')), _as_words(progress.get('completed_steps')))))[:1200]
    situation = context + '；' + steps
    far = bool(FAR.search(situation))
    arrived = not far and bool(ARRIVED.search(situation))

    substantive = SKILLS[3:]
    actions = sorted((match.start(), skill) for skill in substantive if (match := ACTION[skill].search(instruction)))
    remaining = [skill for _, skill in actions if not ACTION[skill].search(steps)]
    if remaining:
        goal = remaining[0]
    elif actions:
        goal = actions[-1][1]
    else:
        goal = next((skill for skill in SKILLS[1:3] if ACTION[skill].search(instruction)), SKILLS[0])

    return Task(instruction, context, steps, goal, arrived, far, bool(OPEN.search(situation)),
                bool(ADJUST.search(situation)), bool(FRAMING.search(instruction)), bool(CLOSEUP.search(instruction)))


def candidate_indices(sample):
    candidates = sample.get('candidate_skills') or SKILLS
    ids = {skill.get('skill_id') if isinstance(skill, dict) else skill for skill in candidates}
    return tuple(index for index, name in enumerate(SKILLS) if name in ids) or tuple(range(len(SKILLS)))
