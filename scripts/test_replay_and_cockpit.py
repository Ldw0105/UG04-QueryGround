"""Comprehensive 7-suite automated benchmark for UG04 3-station replay & Jetson cockpit.

Tests all 5 Station-3 replay task types (PDF p.3), all 6 self-tests (PDF p.6),
and Jetson 2/5/7-point cockpit workflows on real images from val92.
Usage: python scripts/test_replay_and_cockpit.py <module_dir>
"""
import base64
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from PIL import Image

VAL_IMG_ROOT = Path("data/val92/experiment4_combined_validation_92")
CANDS = ["search_target", "approach_target", "observe_target", "inspect_status", "read_text", "record_evidence"]


def img_bytes(rel_path):
    return (VAL_IMG_ROOT / rel_path).read_bytes()


def img_pil(rel_path):
    return Image.open(VAL_IMG_ROOT / rel_path).convert("RGB")


def make_evidence_json(owner_id, run_id, device_id, point, steps, before_seq=None):
    if before_seq is None:
        before_seq = max((s["sequence"] for s in steps), default=0) + 1
    payload = {
        "schema_version": "ug04.point-memory.v1",
        "source": {
            "experiment": "ug04",
            "owner_id": owner_id,
            "run_id": run_id,
            "device_id": device_id,
        },
        "worksite": {"patrol_point": point},
        "snapshot": {"before_sequence": before_seq},
        "steps": steps,
    }
    raw = json.dumps(payload, ensure_ascii=False)
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return raw, sha


def make_search_step(task_id, seq, point, run_id, device_id, name, xyz, frame_id, map_id, img_rel, status="completed", inst=""):
    b64 = base64.b64encode(img_bytes(img_rel)).decode("ascii") if img_rel else None
    result = {"frame_id": frame_id, "mapping_session_id": map_id, "xyz_m": xyz}
    if b64:
        result["image_base64"] = b64
    return {
        "task_id": task_id,
        "sequence": seq,
        "request": {
            "patrol_point": point, "run_id": run_id, "device_id": device_id,
            "instruction": inst or f"定位{name}",
        },
        "reply": {
            "task_id": task_id, "patrol_point": point, "run_id": run_id, "device_id": device_id,
            "skill_id": "search_target",
            "status": status,
            "outcome_confirmed": status == "completed",
            "stages": [{"id": "execution", "status": status}],
            "result": result,
            "located": {
                "name": name,
                "pose": {
                    "device_id": device_id,
                    "frame_id": frame_id,
                    "mapping_session_id": map_id,
                    "xyz_m": xyz,
                },
            } if status == "completed" else {},
        },
    }


def make_inspect_step(task_id, seq, point, run_id, device_id, frame_id, img_rel, inst="检查状态"):
    b64 = base64.b64encode(img_bytes(img_rel)).decode("ascii") if img_rel else None
    return {
        "task_id": task_id,
        "sequence": seq,
        "request": {"patrol_point": point, "run_id": run_id, "device_id": device_id, "instruction": inst},
        "reply": {
            "task_id": task_id, "patrol_point": point, "run_id": run_id, "device_id": device_id,
            "skill_id": "inspect_status", "status": "completed",
            "result": {"frame_id": frame_id, **({"image_base64": b64} if b64 else {})},
        },
    }


def run_suite(module_dir):
    sys.path.insert(0, str(Path(module_dir).resolve()))
    mission = importlib.import_module("mission")
    pm_mod = importlib.import_module("point_memory")
    PointMemory = pm_mod.PointMemory

    results = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond), detail))
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {name:46s} | {detail}", flush=True)

    dummy_img = img_pil("images/jetson003/frame_01.png")

    print("\n=== SUITE 1: 指令理解 (定位 vs 接近 & 空记忆保护) ===", flush=True)
    pm = PointMemory()
    scope = ("user1", "run1", "jetson003")
    raw, sha = make_evidence_json(*scope, 2, [
        make_search_step("task-lib-2", 1, 2, "run1", "jetson003", "图书馆", [1.0, 2.0, 0.0], "f-lib", "map-1", "images/jetson003/frame_01.png", inst="找到图书馆")
    ])
    pm.ingest_point_memory(raw, sha, expected_scope=scope)
    pm.remember_frame("task-lib-2", img_bytes("images/jetson003/frame_01.png"))
    snap = pm.snapshot()

    r1 = mission.predict(dummy_img, "请找到图书馆的位置，稍后还要回来。", CANDS, snap)
    check("1a. fresh_locate_with_future_return", r1.get("skill_id") == "search_target", f"got={r1}")

    r1b = mission.predict(dummy_img, "请找到图书馆的位置，一会儿还要返回这里。", CANDS, snap)
    check("1b. fresh_locate_with_future_fanhui", r1b.get("skill_id") == "search_target", f"got={r1b}")

    r1c = mission.predict(dummy_img, "回到刚才找到的图书馆。", CANDS, snap)
    check("1c. return_to_saved_target", r1c.get("skill_id") == "approach_target" and r1c.get("target_task_id") == "task-lib-2", f"got={r1c}")

    r1d = mission.predict(dummy_img, "回到刚才找到的图书馆。", CANDS, {})
    check("1d. return_with_empty_memory_no_fake_id", r1d.get("skill_id") == "search_target" and not r1d.get("target_task_id"), f"got={r1d}")

    print("\n=== SUITE 2: 5号点视角调整参数生成 (明确值 + 开放画面截断) ===", flush=True)
    r2a = mission.predict(dummy_img, "请向左转十五度。", CANDS, {})
    check("2a. explicit_turn_left_15", r2a.get("skill_id") == "observe_target" and r2a.get("observe_args", {}).get("turn_deg") == 15, f"got={r2a}")

    r2b = mission.predict(dummy_img, "请向右转十五度。", CANDS, {})
    check("2b. explicit_turn_right_-15", r2b.get("skill_id") == "observe_target" and r2b.get("observe_args", {}).get("turn_deg") == -15, f"got={r2b}")

    r2c = mission.predict(dummy_img, "前进十厘米。", CANDS, {})
    check("2c. explicit_forward_10cm", r2c.get("skill_id") == "observe_target" and abs(r2c.get("observe_args", {}).get("distance_m", 0) - 0.10) < 1e-6, f"got={r2c}")

    # Open-ended visual framing: left-clipped label (sim/val_004.jpg: "ASS 3/17" cut on left!) -> must turn LEFT (turn_deg > 0)
    r2d = mission.predict(img_pil("images/sim/val_004.jpg"), "调整一下视角，让左侧的标签完整出现在画面中。", CANDS, {})
    td_left = r2d.get("observe_args", {}).get("turn_deg", 0)
    check("2d. open_visual_left_clipped_turn_pos", r2d.get("skill_id") == "observe_target" and 0 < td_left <= 20, f"got={r2d}")

    # Open-ended visual framing: right-clipped blue sign (sim/val_016.jpg: "From Asse..." cut on right!) -> must turn RIGHT (turn_deg < 0)
    r2e = mission.predict(img_pil("images/sim/val_016.jpg"), "调整一下视角，让右侧的蓝色指示牌完整出现在画面中。", CANDS, {})
    td_right = r2e.get("observe_args", {}).get("turn_deg", 0)
    check("2e. open_visual_right_clipped_turn_neg", r2e.get("skill_id") == "observe_target" and -20 <= td_right < 0, f"got={r2e}")

    print("\n=== SUITE 3: 记忆存储与防覆盖 (PointMemory 完整性 + 多步存证) ===", flush=True)
    pm3 = PointMemory()
    wscope = ("workshop", "run-w1", "car-1")
    # Station 1 has Step 1 search_target (blue sign) AND Step 2 inspect_status (different frame!)
    raw3, sha3 = make_evidence_json(*wscope, 1, [
        make_search_step("w-t1", 1, 1, "run-w1", "car-1", "蓝色指示牌区", [1.1, 2.2, 0.0], "f-blue", "m-1", "images/sim/val_024.jpg"),
        make_inspect_step("w-t2", 2, 1, "run-w1", "car-1", "f-other", "images/sim/val_008.jpg"),
    ])
    imported = pm3.ingest_point_memory(raw3, sha3, expected_scope=wscope)
    snap3 = pm3.snapshot()
    snap3["mapping_session_id"] = "m-1"
    check("3a. ingest_two_steps_ok", imported == 2 and len(snap3["target_poses"]) == 1, f"imported={imported}, poses={len(snap3['target_poses'])}")

    # Add Station 2 (orange cabinets)
    raw3b, sha3b = make_evidence_json(*wscope, 2, [
        make_search_step("w-t3", 3, 2, "run-w1", "car-1", "橙色操作柜", [5.5, 6.6, 0.0], "f-orange", "m-1", "images/sim/val_018.jpg"),
    ])
    pm3.ingest_point_memory(raw3b, sha3b, expected_scope=wscope)
    snap3 = pm3.snapshot()
    snap3["mapping_session_id"] = "m-1"

    # Now test visual retrieval even though Station 1 had a 2nd step (V4 bug: frames[1] got overwritten!)
    try:
        r3c = mission.predict(dummy_img, "靠近此前看到的带蓝色指示牌的区域。", CANDS, snap3)
        ok3c = r3c.get("skill_id") == "approach_target" and r3c.get("frame_id") == "f-blue"
    except Exception as e:
        r3c, ok3c = str(e), False
    check("3b. multi_step_station_frame_not_clobbered", ok3c, f"got={r3c}")

    # Evidence probe -> record_evidence
    probe_mem = dict(snap3, task_progress={"receipts": snap3["task_progress"]["receipts"], "evidence_probe": {"skill_id": "search_target"}})
    r3d = mission.predict(dummy_img, "定位蓝色指示牌区", CANDS, probe_mem)
    check("3c. evidence_probe_records_evidence", r3d.get("skill_id") == "record_evidence", f"got={r3d}")

    print("\n=== SUITE 4: 历史图片问答 (替换单帧敏感度 + 当前帧防误拦) ===", flush=True)
    # Run A: Station 1 HAS blue sign (sim/val_024.jpg)
    pm4a = PointMemory()
    raw4a, sha4a = make_evidence_json(*wscope, 1, [
        make_search_step("qa-1a", 1, 1, "run-w1", "car-1", "入口区域", [1.0, 1.0, 0.0], "frame-blue-yes", "m-1", "images/sim/val_024.jpg")
    ])
    pm4a.ingest_point_memory(raw4a, sha4a, expected_scope=wscope)
    mem4a = dict(pm4a.snapshot(), mapping_session_id="m-1")
    r4a = mission.predict(dummy_img, "第一站的画面中是否有蓝色指示牌？", CANDS, mem4a)
    check("4a. hist_qa_yes_with_blue_sign", r4a.get("answer") == "yes" and r4a.get("frame_id") == "frame-blue-yes", f"got={r4a}")

    # Run B: Replace Station 1 with NO blue sign (sim/val_008.jpg) -> SAME question, SAME station-3 image!
    pm4b = PointMemory()
    raw4b, sha4b = make_evidence_json(*wscope, 1, [
        make_search_step("qa-1b", 1, 1, "run-w1", "car-1", "入口区域", [1.0, 1.0, 0.0], "frame-blue-no", "m-1", "images/sim/val_008.jpg")
    ])
    pm4b.ingest_point_memory(raw4b, sha4b, expected_scope=wscope)
    mem4b = dict(pm4b.snapshot(), mapping_session_id="m-1")
    r4b = mission.predict(dummy_img, "第一站的画面中是否有蓝色指示牌？", CANDS, mem4b)
    check("4b. hist_qa_no_after_frame_swap", r4b.get("answer") == "no" and r4b.get("frame_id") == "frame-blue-no", f"got={r4b}")

    # Run C: Cockpit open-ended color QA (orange cabinet -> 橙色)
    pm4c = PointMemory()
    raw4c, sha4c = make_evidence_json(*scope, 2, [
        make_search_step("qa-c2", 1, 2, "run1", "jetson003", "操作柜", [1.0, 1.0, 0.0], "frame-orange", "m-1", "images/sim/val_018.jpg")
    ])
    pm4c.ingest_point_memory(raw4c, sha4c, expected_scope=scope)
    pm4c.remember_frame("qa-c2", img_bytes("images/sim/val_018.jpg"))
    r4c = mission.predict(dummy_img, "第一站的操作柜是什么颜色？", CANDS, pm4c.snapshot())
    check("4c. cockpit_open_qa_color", ("橙" in str(r4c.get("answer", "")) or "橘" in str(r4c.get("answer", ""))) and r4c.get("frame_id") == "qa-c2", f"got={r4c}")

    print("\n=== SUITE 5: 图片与位置联合记忆 (交换顺序对称性测试!) ===", flush=True)
    # Order 1: Station 1 = blue sign (val_024), Station 2 = orange cabinet (val_018)
    pm5_1 = PointMemory()
    raw5a, sha5a = make_evidence_json(*wscope, 1, [
        make_search_step("ord1-s1", 1, 1, "run-w1", "car-1", "站点目标A", [1.0, 1.0, 0.0], "f-ord1-blue", "m-1", "images/sim/val_024.jpg")
    ])
    raw5b, sha5b = make_evidence_json(*wscope, 2, [
        make_search_step("ord1-s2", 2, 2, "run-w1", "car-1", "站点目标B", [8.0, 8.0, 0.0], "f-ord1-orange", "m-1", "images/sim/val_018.jpg")
    ])
    pm5_1.ingest_point_memory(raw5a, sha5a, expected_scope=wscope)
    pm5_1.ingest_point_memory(raw5b, sha5b, expected_scope=wscope)
    mem5_1 = dict(pm5_1.snapshot(), mapping_session_id="m-1")

    try:
        r5a = mission.predict(dummy_img, "靠近此前看到的带蓝色指示牌的位置。", CANDS, mem5_1)
        ok5a = r5a.get("skill_id") == "approach_target" and r5a.get("frame_id") == "f-ord1-blue" and r5a.get("target", {}).get("xyz_m") == [1.0, 1.0, 0.0]
    except Exception as e:
        r5a, ok5a = str(e), False
    check("5a. joint_order1_pick_blue_sign", ok5a, f"got={r5a}")

    try:
        r5b = mission.predict(dummy_img, "靠近刚才看到的橙色操作柜。", CANDS, mem5_1)
        ok5b = r5b.get("skill_id") == "approach_target" and r5b.get("frame_id") == "f-ord1-orange" and r5b.get("target", {}).get("xyz_m") == [8.0, 8.0, 0.0]
    except Exception as e:
        r5b, ok5b = str(e), False
    check("5b. joint_order1_no_dai_you_pick_orange", ok5b, f"got={r5b}")

    # SWAPPED Order 2: Station 1 = orange cabinet (val_018), Station 2 = blue sign (val_024)
    pm5_2 = PointMemory()
    raw5c, sha5c = make_evidence_json(*wscope, 1, [
        make_search_step("ord2-s1", 1, 1, "run-w1", "car-1", "站点目标A", [1.0, 1.0, 0.0], "f-ord2-orange", "m-1", "images/sim/val_018.jpg")
    ])
    raw5d, sha5d = make_evidence_json(*wscope, 2, [
        make_search_step("ord2-s2", 2, 2, "run-w1", "car-1", "站点目标B", [8.0, 8.0, 0.0], "f-ord2-blue", "m-1", "images/sim/val_024.jpg")
    ])
    pm5_2.ingest_point_memory(raw5c, sha5c, expected_scope=wscope)
    pm5_2.ingest_point_memory(raw5d, sha5d, expected_scope=wscope)
    mem5_2 = dict(pm5_2.snapshot(), mapping_session_id="m-1")

    try:
        r5c = mission.predict(dummy_img, "靠近此前看到的带蓝色指示牌的位置。", CANDS, mem5_2)
        ok5c = r5c.get("skill_id") == "approach_target" and r5c.get("frame_id") == "f-ord2-blue" and r5c.get("target", {}).get("xyz_m") == [8.0, 8.0, 0.0]
    except Exception as e:
        r5c, ok5c = str(e), False
    check("5c. joint_swapped_order2_pick_blue_sign", ok5c, f"got={r5c}")

    try:
        r5d = mission.predict(dummy_img, "靠近刚才看到的橙色操作柜。", CANDS, mem5_2)
        ok5d = r5d.get("skill_id") == "approach_target" and r5d.get("frame_id") == "f-ord2-orange" and r5d.get("target", {}).get("xyz_m") == [1.0, 1.0, 0.0]
    except Exception as e:
        r5d, ok5d = str(e), False
    check("5d. joint_swapped_order2_pick_orange", ok5d, f"got={r5d}")

    print("\n=== SUITE 6: 记忆有效性 (定位重试不覆盖 + 地图会话切换两步闭环) ===", flush=True)
    pm6 = PointMemory()
    raw6, sha6 = make_evidence_json(*wscope, 1, [
        make_search_step("retry-ok", 1, 1, "run-w1", "car-1", "一号大楼", [2.5, 3.5, 0.0], "f-ok", "m-1", "images/jetson003/frame_01.png", status="completed"),
        make_search_step("retry-fail", 2, 1, "run-w1", "car-1", "一号大楼", [0.0, 0.0, 0.0], "f-fail", "m-1", "images/jetson003/frame_02.png", status="failed"),
    ])
    pm6.ingest_point_memory(raw6, sha6, expected_scope=wscope)
    mem6_same = dict(pm6.snapshot(), mapping_session_id="m-1")
    r6a = mission.predict(dummy_img, "回到第一站的位置。", CANDS, mem6_same)
    check("6a. retry_keeps_valid_pose_same_map", r6a.get("skill_id") == "approach_target" and r6a.get("target_task_id") == "retry-ok", f"got={r6a}")

    # Map session changed: m-1 -> m-2!
    mem6_new = dict(pm6.snapshot(), mapping_session_id="m-2")
    r6b = mission.predict(dummy_img, "接近第一站的目标。", CANDS, mem6_new)
    check("6b. map_switch_step1_triggers_search", r6b.get("skill_id") == "search_target", f"got={r6b}")

    # Step 2 after re-localization succeeds on m-2!
    mem6_step2 = dict(mem6_new)
    mem6_step2["task_progress"] = {
        "receipts": list(mem6_new["task_progress"]["receipts"]) + [{
            "skill_id": "search_target",
            "status": "completed",
            "result": {"frame_id": "f-new-m2", "mapping_session_id": "m-2", "xyz_m": [9.1, 4.2, 0.0]},
        }]
    }
    r6c = mission.predict(dummy_img, "接近第一站的目标。", CANDS, mem6_step2)
    check("6c. map_switch_step2_approach_new_pose",
          r6c.get("skill_id") == "approach_target" and r6c.get("frame_id") == "f-new-m2" and r6c.get("target", {}).get("xyz_m") == [9.1, 4.2, 0.0],
          f"got={r6c}")

    print("\n=== SUITE 7: 智舱 7号点复合指令 (含历史问答 + 当前画面检查 + 历史回归) ===", flush=True)
    pm7 = PointMemory()
    raw7, sha7 = make_evidence_json(*scope, 2, [
        make_search_step("c-s2", 1, 2, "run1", "jetson003", "实验小学", [1.5, 2.5, 0.0], "f-school", "m-1", "images/sim/val_024.jpg", inst="定位实验小学")
    ])
    pm7.ingest_point_memory(raw7, sha7, expected_scope=scope)
    pm7.remember_frame("c-s2", img_bytes("images/sim/val_024.jpg"))
    snap7 = pm7.snapshot()
    compound = "先检查当前箱体是否异常，再回答实验小学画面中是否有蓝色指示牌，最后回到实验小学。"

    mem7_0 = dict(snap7, task_progress={"receipts": snap7["task_progress"]["receipts"], "final_steps": []})
    r7_0 = mission.predict(img_pil("images/sim/val_018.jpg"), compound, CANDS, mem7_0)
    check("7a. cockpit_step0_inspect_continue", r7_0.get("skill_id") == "inspect_status" and r7_0.get("continue_task") is True and "recall_error" not in r7_0, f"got={r7_0}")

    mem7_1 = dict(snap7, task_progress={"receipts": snap7["task_progress"]["receipts"], "final_steps": [{"skill_id": "inspect_status", "status": "completed"}]})
    r7_1 = mission.predict(img_pil("images/sim/val_018.jpg"), compound, CANDS, mem7_1)
    check("7b. cockpit_step1_hist_qa_continue", r7_1.get("answer") == "yes" and r7_1.get("frame_id") == "c-s2" and r7_1.get("continue_task") is True, f"got={r7_1}")

    mem7_2 = dict(snap7, task_progress={"receipts": snap7["task_progress"]["receipts"], "final_steps": [
        {"skill_id": "inspect_status", "status": "completed"},
        {"skill_id": "inspect_status", "status": "completed", "answer": "yes"},
    ]})
    r7_2 = mission.predict(img_pil("images/sim/val_018.jpg"), compound, CANDS, mem7_2)
    check("7c. cockpit_step2_approach_finish",
          r7_2.get("skill_id") == "approach_target" and r7_2.get("target_task_id") == "c-s2" and r7_2.get("continue_task") is False,
          f"got={r7_2}")

    # Regression for V4 named_question=-1 bug: asking color of CURRENT scene in final_steps!
    mem7_cur = dict(snap7, task_progress={"receipts": snap7["task_progress"]["receipts"], "final_steps": []})
    r7_cur = mission.predict(img_pil("images/sim/val_018.jpg"), "检查当前柜体是什么颜色，然后保存证据。", CANDS, mem7_cur)
    check("7d. cockpit_current_scene_no_recall_error", "recall_error" not in r7_cur, f"got={r7_cur}")

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n==========================================", flush=True)
    print(f"TOTAL REPLAY+COCKPIT SCORE ({module_dir}): {passed}/{len(results)} PASSED ({passed/len(results):.1%})", flush=True)
    print(f"==========================================", flush=True)
    return passed, len(results), results


if __name__ == "__main__":
    mod_dir = sys.argv[1] if len(sys.argv) > 1 else "baseline_v4"
    run_suite(mod_dir)
