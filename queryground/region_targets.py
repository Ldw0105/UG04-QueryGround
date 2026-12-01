"""Resolve the named object and any second object explicitly required in frame."""

import re

from .task import ACTION


# LVIS instance category IDs are only used by the offline training loader.
OBJECTS = {
    'extinguisher': ('灭火器|消防瓶', (442,)),
    'forklift': ('堆高车|叉车|铲车', (470,)),
    'cart': ('平板车|手推车|推车', (219,537)),
    'bucket': ('拖把桶|清洁桶|水桶', (160,)),
    'screen': ('监控屏|显示器|显示屏|屏幕|监视器', (698,1077)),
    'cabinet': ('衣柜|储物柜|橱柜|展柜|展示柜|陈列柜|配电柜|控制柜|操作柜', (181,346,438)),
    'shelf': ('书架|货架|仓储架|木架', (128,)),
    'crate': ('周转盒|料盒|储物箱|木箱|纸箱', (220,324)),
    'chair': ('扶手椅|椅子|座椅|木椅', (19,232,358,464,889)),
    'stool': ('木凳|凳子|脚凳', (468,710,1018)),
    'sofa': ('沙发', (982,301)),
    'table': ('办公桌|工位桌|木桌|桌面|桌上|餐桌', (285,361,367,610,1050)),
    'bed': ('床头|床尾|卧床|床的|整床', (77,170)),
    'book': ('图书|书堆|打开的书|摆放有书|书本', (127,542,758)),
    'car': ('汽车|车辆|轿车|车身', (207,300)),
    'wheel': ('车轮|轮胎|轮组', (1178,)),
    'lamp': ('吊灯|多球灯|顶灯', (235,626)),
    'traffic_light': ('交通信号灯|三色信号灯|红绿灯', (1112,)),
    'sign': ('路牌|木牌|标牌|指示牌|标志牌|门牌', (959,1019,1026)),
    'poster': ('海报|告示', (835,)),
    'statue': ('半身像|雕像|塑像', (928,1008)),
    'ladder': ('梯子|扶梯', (621,1012)),
    'person': ('行人|人员', (793,)),
    'ball': ('球形物体|红色球|小球|红球', (41,57,62,71,142,980,1078,1147)),
}
PATTERNS = [(re.compile(words),name) for name,(words,_) in OBJECTS.items()]
TOGETHER = re.compile(r'同框|同时入画|一同入画|均可辨|两者|三者|相对位置|并排|和相邻|及相邻|与相邻')
MULTIPLE = re.compile(r'(?:两|三|四|[2-4])(?:具|辆|把|只|个|台|盏|件|块)')
LOCATION_END = re.compile(r'后方|前方的|下的|上的|边的|附近的|区域内|沿墙摆放的|尽头的')
PART = re.compile(r'挂点|是否亮|是否点亮|安装位置|正面|后侧|背面|侧面|把手|型号|特写|局部')
EXISTENCE = re.compile(r'有无|有没有|是否(?:挂有|装有|摆有|放有|存在|缺失)')


def mentions(text):
    hits = sorted((m.start(),name) for pattern,name in PATTERNS for m in pattern.finditer(text))
    return list(dict.fromkeys(name for _,name in hits))


def request(task):
    if task.goal not in ('inspect_status','record_evidence'):
        return None
    text = task.instruction
    if task.goal=='inspect_status' and EXISTENCE.search(text):
        # An empty but visible mounting position can itself answer the question.
        return None
    action = ACTION[task.goal].search(text)
    if action:
        text = text[action.start():]
    text = re.split(r'完成后|之后再|随后再',text,maxsplit=1)[0]
    parts = re.split(r'[，。；,;]|确保|呈现',text,maxsplit=1)
    main = parts[0]
    local = LOCATION_END.split(main)[-1]
    names = mentions(local) or mentions(main)
    joint = bool(TOGETHER.search(text))
    if joint:
        names = list(dict.fromkeys([*names,*mentions(text)]))
    if not names:
        return None
    count = bool(MULTIPLE.search(text))
    if joint and len(names)==1 and not count and re.search(r'与|及其相邻|和相邻',main):
        return None
    return tuple(names[:3]), joint, count, bool(PART.search(text))
