"""Resolve the working target and measure image evidence for its preconditions."""
import re
import numpy as np

from .task import ACTION


# English names refer to the pretrained text embeddings in model_compact.
VOCAB = {
    'extinguisher': ('灭火器|消防瓶','fire extinguisher','灭火器'),
    'cart': ('低位平板车|平板车|推车|手推车','platform trolley','平板车'),
    'forklift': ('堆高车|叉车|铲车','warehouse forklift','叉车'),
    'bucket': ('拖把桶|清洁桶|水桶','mop bucket','水桶'),
    'panel': ('配电柜|电气柜|配电箱|控制柜','industrial electrical control cabinet','配电柜'),
    'console': ('操作柜|操作台|控制台','industrial electrical control cabinet','操作柜'),
    'screen': ('监控屏|显示屏|显示器|监视器|屏幕|电视机|电视','monitor screen','显示器'),
    'sign': ('指示牌|标志牌|标牌|门牌|木牌|路牌|说明牌','sign with printed text','指示牌'),
    'poster': ('海报|宣传画|墙画|告示','poster on a wall','海报'),
    'label': ('标签|铭牌|贴纸','printed label','标签'),
    'crate': ('周转盒|料盒|收纳箱|储物箱|塑料箱|纸箱|木箱|托盘','plastic bin or crate','储物箱'),
    'shelf': ('货架|木架|书架|置物架|储物架|仓储架','shelving rack','书架'),
    'carbody': ('白色车身|车身检验|裸车身|车壳','car','裸车身'),
    'robot': ('机械臂|工业机器人','industrial robot arm','机械臂'),
    'conveyor': ('输送线|传送带|流水线','factory assembly conveyor belt','传送带'),
    'showcase': ('玻璃柜|玻璃展柜|展柜|展示柜|陈列柜|展台','glass display cabinet','展柜'),
    'skeleton': ('骨架|骨骼','mounted animal skeleton','骨架'),
    'statue': ('雕像|半身像|塑像','sculpted bust','雕像'),
    'chair': ('扶手椅|椅子|木椅|座椅|办公椅|餐椅','chair','椅子'),
    'sofa': ('沙发','sofa','沙发'),
    'table': ('办公桌|工位桌|餐桌|木桌|书桌|桌面|茶几|桌子','table or desk','办公桌'),
    'cabinet': ('衣柜|储物柜|橱柜|文件柜|矮柜','storage cupboard','储物柜'),
    'book': ('图书|书堆|书本|打开的书','books','书本'),
    'bed': ('床头|床尾|卧床|床的|整床|床铺|单人床|双人床','bed','床铺'),
    'lamp': ('多球灯|吊灯|顶灯|台灯|灯具|落地灯','chandelier','灯具'),
    'stairs': ('楼梯|石阶|台阶','staircase','楼梯'),
    'door': ('门洞|主入口|拱门|玻璃门|侧门|房门|门扇','building entrance or door','房门'),
    'person': ('行人|人员|工作人员','pedestrian','行人'),
    'light': ('交通信号灯|三色信号灯|红绿灯|交通灯','traffic light or signal lamp','交通信号灯'),
    'crossing': ('斑马线|人行横道','pedestrian crossing','斑马线'),
    'car': ('黑色车辆|车辆|汽车|轿车|车轮|轮组|轮胎','car','汽车'),
    'building': ('建筑|医院|学校|外立面|校门','building facade','建筑'),
    'plant': ('绿植|盆栽|盆景|绿树|树木|棵树','tree or plants','盆栽'),
}
NAMES=tuple(VOCAB)
MATCH=[(k,re.compile(v[0])) for k,v in VOCAB.items()]
JOIN=re.compile(r'同框|同时入画|同时拍|相对位置|两者|三者|分别入画|一并入画|位置关系')
COUNT=re.compile(r'两[把块台具只辆个盏]|两侧|两个|两处|三件|三者|各设|成对')
EXISTS=re.compile(r'是否(?:摆放|放有|装有|挂有|设有|栽有|存在)|有无|有没有')
DETAIL=re.compile(r'特写|近照|近距离|正面|侧面|背面|部位|挂点|安装|标签|清晰可辨')
LANDMARK=re.compile(r'附近的|相邻的|下方的|下的|旁边的|旁的|后面的|后的|尽头的|上的')
PARTS={'car':{'forklift','cart','carbody'},'label':{'crate','extinguisher','panel'},
       'screen':{'console','panel'}}

def matches(text):
    hits=sorted((m.start(),-len(m[0]),k) for k,p in MATCH for m in p.finditer(text))
    out=[]
    for _,_,k in hits:
        if k not in out:out.append(k)
    return out

def query(task):
    text=task.instruction
    action=ACTION.get(task.goal)
    start=action.search(text) if action else None
    section=text[start.start():] if start else text
    section=re.split(r'完成后|之后再|随后再',section,maxsplit=1)[0]
    clause=re.split(r'[，。；,;]|确保|呈现',section,maxsplit=1)[0]
    nouns=matches(clause)
    if task.goal=='read_text':
        choices=matches(section)
        nouns=[k for k in choices if k in ('sign','poster','screen','label')] or nouns
    elif EXISTS.search(clause):
        anchor=matches(EXISTS.split(clause,maxsplit=1)[0])
        nouns=anchor or nouns
    else:
        localized=LANDMARK.split(clause)
        if len(localized)>1 and matches(localized[-1]): nouns=matches(localized[-1])
    if not nouns:
        nouns=matches(text)
    if not nouns:return None
    if 'carbody' in nouns and 'car' in nouns:nouns.remove('car')
    if 'panel' in nouns and 'conveyor' in nouns:nouns.remove('conveyor')
    if 'screen' in nouns and any(k in nouns for k in ('table','shelf')) and not EXISTS.search(clause):
        nouns=['screen']+[k for k in nouns if k!='screen']
    joint=bool(JOIN.search(section))
    subject=nouns[0]
    others=[]
    if joint:
        for k in matches(section):
            if k!=subject and k not in others and subject not in PARTS.get(k,set()):
                others.append(k)
    return (subject,*others[:1]),(joint,bool(COUNT.search(section)),bool(DETAIL.search(section)),
                                 bool(EXISTS.search(section)))


def map_stats(m,depth=None):
    full=m[0]
    sorted_full=np.sort(full.ravel())
    zoom=m[1:].max((1,2))
    soft=1/(1+np.exp(-np.clip(full,-20,20)))
    fg=full>max(-.25,float(full.max())-2.5)
    inner=full[1:-1,1:-1]
    edge=np.r_[full[0],full[-1],full[1:-1,0],full[1:-1,-1]]
    h,w=np.where(fg)
    mass=np.maximum(soft-.45,0)
    total=max(float(mass.sum()),1e-6)
    border=mass.sum()-mass[1:-1,1:-1].sum()
    top=np.argpartition(full.ravel(),-4)[-4:]
    metric=np.zeros(3,np.float32) if depth is None else np.asarray([
        depth[0].ravel()[top].mean(),depth[0].ravel()[top].std(),depth[0].mean()],np.float32)
    return np.r_[[full.max(),sorted_full[-4:].mean(),sorted_full[-12:].mean(),full.mean(),
        inner.max(),edge.max(),zoom.max(),zoom.min(),zoom.std(),(soft>.50).mean(),(soft>.75).mean(),
        soft.mean(),(np.ptp(w)+1)/8 if len(w) else 0.,(np.ptp(h)+1)/8 if len(h) else 0.,
        (w.mean()-3.5)/3.5 if len(w) else 0.,(h.mean()-3.5)/3.5 if len(h) else 0.,
        border/total,(mass[:,:2].sum()-mass[:,-2:].sum())/total],metric].astype(np.float32)


def evidence(planes,selected,names,flags,depth=None):
    items=[map_stats(planes[...,names[k]],depth) for k in selected]
    ordered=sorted(items,key=lambda v:v[0])
    a,b=ordered[0],ordered[-1]
    return np.r_[a,b-a,flags,float(len(items)>1)].astype(np.float32)
