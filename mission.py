"""UG04 decision entry point for 200-group 3-station replay and Jetson cockpit."""
import json
import math
import re
from functools import lru_cache

from qwen_runtime import (
    answer_open_vqa,
    compare_saved_views,
    decide,
    explicit_observation,
    load,
    motion_payload,
    score_binary_vqa,
)

SKILLS = {
    "search_target": "寻找、找到或定位指令中的物体或地点，获取它的位置",
    "approach_target": "接近目标，或回到之前定位的地点",
    "observe_target": "调整观察位置或角度，例如前进、左转、右转",
    "inspect_status": "检查物体或地点的状态、外观或颜色，例如是否异常、破损、存在或是什么颜色",
    "read_text": "按用户读字的要求，读出门牌、标签或标识写了什么",
    "record_evidence": "把本点已经执行的任务回执存入本轮记忆",
}

POLICY = (
    "你为机器人选择一个下一步技能。以用户当前指令为准，用当前画面确认场景，用真实回执理解已完成的步骤。"
    "询问位置、确认地图坐标或寻找物体，选择定位。要求车辆当前立即靠近、到达或回到某处，才选择接近；"
    "若指令说『请找到某处，稍后还要回来』，当前一步只选择定位。"
    "有匹配的已存证定位时选择引用该定位，不编造坐标，也不借用另一个同类目标的位置。"
    "改变视角、看全貌、绕开遮挡或小幅转向和前进用调整观察。"
    "判断好坏、状态、异常或缺陷用异常检测；读出可见字样、门牌内容用读取文字。"
    "保存当前任务点的技能反馈用记录证据。"
)


def _normalize_candidates(candidate_skills):
    ids = [item["skill_id"] if isinstance(item, dict) else item for item in candidate_skills]
    return {key: SKILLS[key] for key in ids if key in SKILLS}


def _valid_xyz(coords):
    return (
        isinstance(coords, list)
        and len(coords) == 3
        and all(type(v) in (int, float) and math.isfinite(v) for v in coords)
    )


def _resolve_frame_for_pose(memory, pose_item):
    """Exact 1-to-1 lookup binding localization task_id / pose frame_id to its saved image."""
    by_task = memory.get("saved_frames_by_task", {})
    by_id = memory.get("saved_frames_by_id", {})
    by_point = memory.get("saved_frames", {})
    tid = pose_item.get("task_id")
    pose_fid = (pose_item.get("pose") or {}).get("frame_id")

    if tid and tid in by_task:
        fr = by_task[tid]
        return fr["image"], fr.get("id") or pose_fid or tid
    if pose_fid and pose_fid in by_id:
        fr = by_id[pose_fid]
        return fr["image"], fr.get("id") or pose_fid
    pt_frame = by_point.get(pose_item.get("point"))
    if pt_frame and (
        pt_frame.get("task_id") == tid
        or (pose_fid and pt_frame.get("id") == pose_fid)
        or pt_frame.get("id") == tid
    ):
        return pt_frame["image"], pt_frame.get("id") or pose_fid or tid
    return None, None


def _select_latest_valid_poses(poses, current_session=None):
    """Order valid target poses while preserving latest valid per (point, task_id)."""
    valid = []
    for item in poses or []:
        pose = item.get("pose") or {}
        if item.get("task_id") and _valid_xyz(pose.get("xyz_m")) and pose.get("mapping_session_id"):
            valid.append(item)
    if current_session:
        same_map = [p for p in valid if (p.get("pose") or {}).get("mapping_session_id") == current_session]
        if same_map:
            return same_map
    return valid


def _find_fresh_workshop_pose(receipts, current_session):
    """Find the most recent valid current-station search_target receipt on the active map."""
    for rec in reversed(receipts or []):
        if "point" in rec:
            continue
        if rec.get("skill_id") != "search_target" or rec.get("status") != "completed":
            continue
        pose = rec.get("result") or (rec.get("located") or {}).get("pose") or {}
        if (
            pose.get("frame_id")
            and _valid_xyz(pose.get("xyz_m"))
            and pose.get("mapping_session_id") == current_session
        ):
            return pose
    return None


def predict(image, instruction, candidate_skills, memory, *, include_parameters=True):
    """Select one of the supplied skill IDs. Memory is scoped to the current run."""
    available = _normalize_candidates(candidate_skills)
    if not available:
        raise ValueError("empty candidate skill set")
    memory = memory or {}
    progress = memory.get("task_progress", {})
    workshop = "mapping_session_id" in memory

    # 1. Cockpit Station 3 (Point 7) multi-step compound instructions
    if "final_steps" in progress:
        parts = plan(instruction)
        steps = progress["final_steps"]
        if len(steps) >= len(parts):
            raise ValueError("没有待执行的子任务")
        local = dict(memory, task_progress={"receipts": steps})
        current = parts[len(steps)]
        poses = memory.get("target_poses", [])
        named = [item for item in poses if item.get("target_id") and item["target_id"] in current]
        if fresh_location(current):
            local["target_poses"] = []
        elif named:
            local["target_poses"] = named[-1:]
        elif re.search(r"靠近|接近|返回|回到|前往|到达", current):
            st_match = _explicit_station(current, workshop=False)
            if st_match is not None:
                st_poses = [item for item in poses if item.get("point") == st_match]
                local["target_poses"] = st_poses[-1:] if st_poses else []
            elif re.search(r"它|那里|该目标|刚才的位置|刚才那", current):
                pt7 = [item for item in poses if item.get("point") == 7]
                local["target_poses"] = pt7[-1:] if pt7 else poses[-1:]
            elif not visual_reference(current, local, workshop=False):
                local["target_poses"] = []

        point = named_question(current, memory, workshop=False)
        if point is not None:
            result = answer_from_memory(local, point, current, is_binary(current))
        else:
            q = historical_question(current)
            if q:
                st_num, binary = q
                result = answer_from_memory(local, {1: 2, 2: 5}[st_num], current, binary)
            else:
                result = predict(image, current, candidate_skills, local, include_parameters=include_parameters)
        result["continue_task"] = len(steps) + 1 < len(parts)
        return result

    probe = "evidence_probe" in progress
    if not probe:
        if fresh_location(instruction):
            memory = dict(memory, target_poses=[])

        # 2. Historical image QA (explicit station reference OR stored target name reference)
        query = historical_question(instruction)
        if query:
            station, binary = query
            point = station if workshop else {1: 2, 2: 5}[station]
            return answer_from_memory(memory, point, instruction, True if workshop else binary)

        named_pt = named_question(instruction, memory, workshop=workshop)
        if named_pt is not None:
            return answer_from_memory(memory, named_pt, instruction, True if workshop else is_binary(instruction))

        # 2a. Visual-matched historical QA fallback (e.g. "刚才看到的蓝色大楼门上有标牌吗？")
        if (
            is_binary(instruction)
            and re.search(r"刚才|此前|之前|前面|先前|历史|拍到|看到|存证", instruction)
            and not re.search(r"返回|回到|靠近|接近|前往|定位|找到|寻找", instruction)
            and memory.get("saved_frames")
        ):
            linked_qa = match_saved_view(memory, instruction)
            if linked_qa is not None:
                pose_item, fid = linked_qa
                img_raw, exact_fid = _resolve_frame_for_pose(memory, pose_item)
                if img_raw is not None:
                    ans = read_frame(img_raw, instruction, True)
                    return dict(skill_id="inspect_status", frame_id=exact_fid or fid, answer=ans)

        # 2b. Explicit micro-motion adjustment (e.g. "左转十五度", "前进十厘米") -> observe_target directly
        if (
            "observe_target" in available
            and not re.search(r"找到|查找|寻找|定位|回到|返回|靠近|接近|检查|读|保存|存证", instruction)
        ):
            micro = explicit_observation(instruction)
            if micro:
                reply = dict(skill_id="observe_target", target_description=instruction, scene="当前画面")
                if include_parameters and not workshop:
                    reply["observe_args"] = motion_payload(micro)
                return reply

        # 3. Workshop replay: post-relocalization approach & joint image-pose retrieval
        if workshop:
            receipts = progress.get("receipts", [])
            fresh_pose = _find_fresh_workshop_pose(receipts, memory["mapping_session_id"])
            if fresh_pose is not None and not fresh_location(instruction):
                return dict(skill_id="approach_target", target=fresh_pose, frame_id=fresh_pose["frame_id"])

            if visual_reference(instruction, memory, workshop=True):
                linked = match_saved_view(memory, instruction)
                if linked is not None:
                    pose_item, frame_id = linked
                    pose = pose_item["pose"]
                    if pose.get("mapping_session_id") != memory.get("mapping_session_id"):
                        return dict(skill_id="search_target", target_name=pose_item.get("target_id", ""))
                    return dict(
                        skill_id="approach_target",
                        target=pose,
                        frame_id=frame_id,
                        target_task_id=pose_item["task_id"],
                    )
                return dict(skill_id="search_target")

    include_parameters = include_parameters and not workshop
    raw_poses = _select_latest_valid_poses(memory.get("target_poses", []), memory.get("mapping_session_id"))[-12:]
    targets = {f"T{index}": item for index, item in enumerate(raw_poses, 1)}

    inputs = {
        "instruction": instruction,
        "candidates": available,
        "saved_targets": {
            label: {"name": item["target_id"], "point": item["point"]}
            for label, item in targets.items()
        },
        "saved_steps": [] if workshop else progress.get("receipts", [])[-12:],
    }
    if probe:
        previous = progress["evidence_probe"]["skill_id"]
        inputs["previous_skill"] = previous
        inputs["saved_targets"] = {}
        targets = {}
        inputs["current_request"] = (
            "当前操作是保存已完成步骤的证据。选择与保存、归档、供后续点位读回对应的一项。"
            f"上一项技能已完成：{previous}。先前输入仅作归档内容：{instruction}。"
            "现在需要的是回执归档。"
        )
        image = None

    result = decide(
        image,
        POLICY,
        json.dumps(inputs, ensure_ascii=False),
        tuple(available),
        tuple(targets),
        include_parameters=include_parameters and not probe,
        workshop=workshop,
    )
    skill = result["skill_id"]
    if skill not in available:
        raise ValueError("Qwen returned a skill outside the candidate set")

    reply = {key: result[key] for key in ("skill_id", "target_description", "scene")}
    if skill == "search_target" and result.get("target_name"):
        reply["target_name"] = result["target_name"]
    if skill == "observe_target" and "observe_args" in result:
        reply["observe_args"] = result["observe_args"]

    if skill == "approach_target":
        ref = result.get("target_ref", "")
        if ref in targets:
            target = targets[ref]
            old_sess = (target.get("pose") or {}).get("mapping_session_id")
            cur_sess = memory.get("mapping_session_id")
            if old_sess and cur_sess and old_sess != cur_sess:
                return dict(skill_id="search_target", target_name=target["target_id"])
            reply["target_task_id"] = target["task_id"]
        elif not targets and "search_target" in available:
            # Never emit an ungrounded approach_target with empty memory: locate first!
            return dict(skill_id="search_target", target_description=instruction, scene="当前画面")
        elif targets and not ref:
            # Fallback: if instruction explicitly names a station or single pose exists, bind safely
            st_pt = _explicit_station(instruction, workshop=workshop)
            st_matches = [t for t in targets.values() if t["point"] == st_pt] if st_pt is not None else []
            chosen = st_matches[-1] if st_matches else (list(targets.values())[-1] if len(targets) == 1 else None)
            if chosen is not None:
                old_sess = (chosen.get("pose") or {}).get("mapping_session_id")
                cur_sess = memory.get("mapping_session_id")
                if old_sess and cur_sess and old_sess != cur_sess:
                    return dict(skill_id="search_target", target_name=chosen["target_id"])
                reply["target_task_id"] = chosen["task_id"]
            elif "search_target" in available:
                return dict(skill_id="search_target", target_description=instruction, scene="当前画面")
    return reply


def _explicit_station(text, *, workshop):
    match = re.search(r"第([一二12])(?:个)?(?:站|任务点|点位)|([25二五])号点", text)
    if not match:
        return None
    station = 1 if match[1] in ("一", "1") or match[2] in ("2", "二") else 2
    return station if workshop else {1: 2, 2: 5}[station]


def fresh_location(text):
    # Strip future-intent trailing clauses like "，稍后还要回来" / "，一会儿还要返回这里"
    head = re.sub(
        r"[，,；;]\s*(?:稍后|待会儿?|一会儿?|后面|之后|等会|随后|未来|以后).{0,12}(?:回来|返回|回到|靠近|接近|前往|再去).*$",
        "",
        text,
    )
    return bool(re.search(r"定位|找到|查找|寻找|搜索|坐标|位置", head)) and not bool(
        re.search(r"返回|回到|前往|接近|靠近|到达|历史|之前|先前|此前|刚才", head)
    )


def visual_reference(text, memory=None, *, workshop=True):
    if not re.search(r"返回|回到|接近|靠近|前往|到达|去", text):
        return False
    # If instruction directly points to a single explicit station without comparative wording, use station pose
    if re.search(r"第[一二12](?:个)?(?:站|任务点|点位)|[25二五]号点", text) and not re.search(r"和|与|中|里|哪个|哪栋", text):
        return False
    has_visual_cue = bool(
        re.search(
            r"照片|图片|画面|观测|证据|看到|见到|拍到|标牌|招牌|牌子|标志|颜色|外墙|墙面|门牌|门前|门上|"
            r"屋顶|顶棚|红色|蓝色|绿色|白色|黑色|灰色|黄色|橙色|紫色|棕色|粉色|[带有]\S+的|外观|特征",
            text,
        )
    )
    if not has_visual_cue:
        return False
    if memory is not None:
        poses = memory.get("target_poses", [])
        if not poses:
            return False
        # If the instruction uniquely matches a stored target_id AND there is only 1 pose, let normal pose binding work
        # unless multiple poses exist with frames (where visual disambiguation shines!).
        has_linked = any(_resolve_frame_for_pose(memory, p)[0] is not None for p in poses)
        return has_linked
    return True


def match_saved_view(memory, text):
    poses = memory.get("target_poses", [])
    if not poses:
        return None
    # Prefer latest valid pose per (point, task_id) that has a verifiable linked image
    candidates = []
    seen_tid = set()
    for item in reversed(poses):
        tid = item.get("task_id")
        if tid in seen_tid:
            continue
        img_raw, fid = _resolve_frame_for_pose(memory, item)
        if img_raw is not None and fid:
            seen_tid.add(tid)
            candidates.append({"item": item, "image": img_raw, "frame_id": fid})
    candidates.reverse()
    if not candidates:
        return None
    best = compare_saved_views(candidates, text)
    if best is None:
        return None
    return best["item"], best["frame_id"]


@lru_cache(maxsize=16)
def plan(text):
    """Split compound Point-7 instructions strictly preserving original wording and order."""
    if re.search(r"^(?:请)?(?:不要|不必|禁止|无需)|如果.{1,20}(?:就|则)|除非", text):
        raise ValueError("请先明确本次需要执行的动作")
    if not re.search(r"[，,。；;？?！!]|接着|然后|随后|最后|并|再|之后|接下来|同时|完后", text.rstrip("。？?！!")):
        return (text,)
    import torch

    model, processor, device = load()
    prompt = (
        "将机器人指令按执行顺序拆成独立动作或问题，每个动作、每个问题各占一行。"
        "只在原文中插入换行，不得改字、增删、改序、编号或回答。"
        "例：检查门是否完好，路牌是什么颜色，并回到车库\n"
        "输出：检查门是否完好，\n路牌是什么颜色，\n并回到车库\n原文：" + text
    )
    chat = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(text=[chat], return_tensors="pt").to(device)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=min(600, len(text) * 2 + 32), do_sample=False)
    raw = processor.tokenizer.decode(ids[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)

    def clean(part):
        return re.sub(r"^(?:然后再?|接着|随后|最后|并且?|再|接下来|先)", "", part.strip(" ，,。；;？?！!")).strip()

    def split_parts(items):
        return tuple(v for v in map(clean, items) if v)

    clauses = split_parts(
        re.split(
            r"[，,。；;？?！!]+|然后再?|接着|随后|最后|并且|再(?=向|左|右|前|靠|接|找|读|检|定位|保存|回答)|并(?=返回|回到|靠近|接近|定位|保存|读|检查|回答)",
            text,
        )
    )
    proposed = split_parts(raw.splitlines())
    if len(proposed) > 1 and len(proposed) >= len(clauses) and "".join(proposed) == "".join(clauses):
        return proposed
    return clauses


def is_binary(text):
    return bool(
        re.search(r"是否|有没有|是不是|有无|能否|吗|可否|对不对|在不在|能不能|有还是没有", text)
        and not re.search(r"什么颜色|哪种颜色|啥颜色|什么字|多少|几个|什么样", text)
    )


def named_question(text, memory, *, workshop=False):
    """Detect historical QA referring to a previously saved target by name (returns None if current scene!)."""
    if re.search(r"^(?:请)?(?:先)?(?:返回|回到|靠近|接近|定位|找到|寻找|前往|保存|记录)", text):
        return None
    if historical_question(text):
        return None
    if re.search(r"当前|现在|眼前|面前|这里|本站", text):
        return None
    is_qa = bool(
        re.search(
            r"颜色|什么色|哪种色|是什么|什么字|写了什么|几个|多少|外观|什么样|灰色|红色|蓝色|绿色|白色|黑色|黄色|橙色|"
            r"是否|有没有|是不是|有无|吗|回答|标牌|招牌|门上|右侧|左侧",
            text,
        )
    )
    if not is_qa:
        return None

    valid_pts = (1, 2) if workshop else (2, 5)
    names = {
        t["target_id"]: t["point"]
        for t in memory.get("target_poses", [])
        if t.get("point") in valid_pts and t.get("target_id") and t["target_id"] in text
    }
    if names:
        return names[max(names, key=len)]

    # Check stored receipt instructions for matching named entities (e.g. "实验小学")
    tokens = re.findall(r"[\u4e00-\u9fff]{2,12}(?:小学|中学|医院|图书馆|大厦|大楼|配电室|车库|展厅|车站)", text)
    if tokens:
        refs = {
            step["point"]
            for step in memory.get("task_progress", {}).get("receipts", [])
            if step.get("point") in valid_pts
            and step.get("status") == "completed"
            and any(tok in step.get("instruction", "") for tok in tokens)
        }
        if len(refs) == 1:
            return refs.pop()
    return None


def answer_from_memory(memory, point, text, binary):
    saved = memory.get("saved_frames", {}).get(point)
    if not saved:
        # Fallback: check saved_frames_by_task for matching point
        for fr in reversed(list(memory.get("saved_frames_by_task", {}).values())):
            if fr.get("point") == point:
                saved = fr
                break
    if not saved:
        return dict(skill_id="inspect_status", recall_error="该站没有已存证的图片")
    answer = read_frame(saved["image"], text, binary)
    return dict(skill_id="inspect_status", frame_id=saved["id"], answer=answer)


def historical_question(text):
    match = re.search(r"第([一二12])(?:个)?(?:站|任务点|点位)|([25二五])号点", text)
    if not match:
        return None
    station = 1 if match[1] in ("一", "1") or match[2] in ("2", "二") else 2
    if re.search(r"什么颜色|哪种颜色|啥颜色|几种颜色|写了什么|多少|几个|是什么|什么字|哪种|什么样", text):
        return station, False
    if re.search(r"是否|有没有|是不是|有无|能否|吗|可否|对不对|在不在|可见|能不能|有还是没有", text):
        return station, True
    if re.search(r"靠近|回到|接近|前往|定位|寻找|返回", text):
        return None
    return (station, False) if re.search(r"什么|哪[个位]|[？?]", text) else None


def read_frame(raw, text, binary):
    q = re.sub(r"第[一二12](?:个)?(?:站|任务点|点位)|[二五25]号点", "图中", text)
    if re.search(r"右边|左边|右侧|左侧", q):
        q = "先准确找到参照物，再观察其指定方向的物体，看不清请回答无法判断。" + q
    elif ("楼" in q or "建筑" in q) and ("色" in q or "颜色" in q):
        q = "这是建筑外观的照片或示意图，请观察主体外墙颜色而非窗户或阴影。" + q
    if binary:
        ans, _ = score_binary_vqa(raw, q, max_side=896)
        return ans
    return answer_open_vqa(raw, q, max_side=896)
