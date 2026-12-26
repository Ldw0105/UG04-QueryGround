"""Verified, per-run cross-station memory for UG04 workshop replay and Jetson cockpit.

Improvements over V4 baseline:
1. Strict 1-to-1 binding between localization task_id, pose frame_id, and saved image bytes
   via saved_frames_by_task and saved_frames_by_id, preventing a later non-search step at the
   same patrol point from clobbering the localization frame needed for joint image-pose retrieval.
2. Strict finite numeric validation (rejecting bool/NaN/Inf/malformed xyz_m) and retry safety:
   later failed localization attempts never overwrite or invalidate earlier valid poses.
3. Full backward compatibility with V4 PointMemory API (ingest_point_memory, remember_frame,
   snapshot) and all cryptographic/scope integrity checks.
"""
import base64
import copy
import hashlib
import hmac
import json
import math


def _is_finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _valid_xyz(coords):
    return (
        isinstance(coords, list)
        and len(coords) == 3
        and all(_is_finite_number(v) for v in coords)
    )


class PointMemory:
    def __init__(self, *, enabled=True):
        self.enabled = enabled
        self._scope = None
        self._steps = {}
        self._frames = {}
        self._frames_by_task = {}
        self._frames_by_id = {}

    def ingest_point_memory(self, memory_json, expected_sha256, *, expected_scope):
        if not self.enabled:
            return 0
        digest = hashlib.sha256(memory_json.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(digest, expected_sha256):
            raise ValueError("evidence digest mismatch")
        payload = json.loads(memory_json)
        source = payload["source"]
        scope = tuple(source[key] for key in ("owner_id", "run_id", "device_id"))
        if scope != tuple(expected_scope) or (self._scope is not None and scope != self._scope):
            raise ValueError("evidence outside current session")
        if payload["schema_version"] != "ug04.point-memory.v1" or source["experiment"] != "ug04":
            raise ValueError("unsupported evidence format")
        point = payload["worksite"]["patrol_point"]
        boundary = payload["snapshot"]["before_sequence"]
        if type(point) is not int or point <= 0 or type(boundary) is not int:
            raise ValueError("invalid evidence point or sequence")
        staged = {}
        for step in payload["steps"]:
            request, reply = step["request"], step["reply"]
            ident, sequence = step["task_id"], step["sequence"]
            if (
                not isinstance(ident, str)
                or ident != reply["task_id"]
                or type(sequence) is not int
                or not 1 <= sequence < boundary
                or reply["status"] not in ("completed", "failed")
            ):
                raise ValueError("invalid evidence step")
            for record in (request, reply):
                if (
                    record.get("patrol_point", point) != point
                    or record.get("run_id", scope[1]) != scope[1]
                    or record.get("device_id", scope[2]) != scope[2]
                ):
                    raise ValueError("evidence step outside current point")
            identity = (point, sequence, reply.get("skill_id"), reply["status"])
            previous = staged.get(ident) or self._steps.get(ident)
            if previous is not None:
                if previous[0] != identity:
                    raise ValueError("conflicting evidence step")
                continue
            staged[ident] = (identity, step)
        self._steps.update(staged)
        self._scope = scope
        return len(staged)

    def remember_frame(self, ident, raw):
        if ident in self._steps:
            identity, step = self._steps[ident]
            point, _, skill, status = identity
            if status == "completed" and skill != "record_evidence":
                entry = dict(id=ident, task_id=ident, point=point, skill_id=skill, image=raw)
                self._frames_by_task[ident] = entry
                self._frames_by_id[ident] = entry
                # Keep point-level latest frame, but prefer search_target frame if already saved
                prev = self._frames.get(point)
                if prev is None or skill == "search_target" or prev.get("skill_id") != "search_target":
                    self._frames[point] = entry
                located = (step.get("reply") or {}).get("located") or {}
                pose_fid = (located.get("pose") or {}).get("frame_id")
                if pose_fid:
                    self._frames_by_id[pose_fid] = dict(entry, id=pose_fid)

    def snapshot(self):
        frames = dict(self._frames)
        frames_by_task = dict(self._frames_by_task)
        frames_by_id = dict(self._frames_by_id)
        receipts, targets = [], []

        for identity, step in sorted(self._steps.values(), key=lambda entry: entry[0][1]):
            point, sequence, skill, status = identity
            reply = step["reply"]
            task_id = step["task_id"]
            receipt = {
                "point": point,
                "sequence": sequence,
                "task_id": task_id,
                "skill_id": skill,
                "status": status,
                "instruction": str(step["request"].get("instruction", ""))[:500],
            }
            result = reply.get("result") or {}
            if (
                self._scope is not None
                and self._scope[0] == "workshop"
                and status == "completed"
                and result.get("image_base64")
                and result.get("frame_id")
            ):
                img_bytes = base64.b64decode(result["image_base64"], validate=True)
                frame_entry = dict(
                    id=result["frame_id"],
                    task_id=task_id,
                    point=point,
                    skill_id=skill,
                    image=img_bytes,
                )
                frames_by_task[task_id] = frame_entry
                frames_by_id[result["frame_id"]] = frame_entry
                # Point-level frame: keep latest valid frame, preferring localization frame over auxiliary steps
                prev = frames.get(point)
                if prev is None or skill == "search_target" or prev.get("skill_id") != "search_target":
                    frames[point] = frame_entry

            if skill == "observe_target":
                receipt["measurements"] = {
                    key: value
                    for key, value in result.items()
                    if _is_finite_number(value)
                }
            receipts.append(receipt)

            located = reply.get("located") or {}
            pose = located.get("pose") or {}
            coords = pose.get("xyz_m")
            if (
                status == "completed"
                and skill == "search_target"
                and located.get("name")
                and reply.get("outcome_confirmed") is not False
                and any(
                    stage.get("id") == "execution" and stage.get("status") == "completed"
                    for stage in reply.get("stages", [])
                )
                and self._scope is not None
                and pose.get("device_id") == self._scope[2]
                and pose.get("frame_id")
                and pose.get("mapping_session_id")
                and _valid_xyz(coords)
            ):
                targets.append(
                    dict(
                        point=point,
                        sequence=sequence,
                        task_id=task_id,
                        target_id=located["name"],
                        pose=copy.deepcopy(pose),
                    )
                )

        return dict(
            task_progress={"receipts": receipts},
            target_poses=targets,
            saved_frames=frames,
            saved_frames_by_task=frames_by_task,
            saved_frames_by_id=frames_by_id,
        )
