"""Correct low-margin action scores using instruction preconditions."""
import re
import numpy as np

from .region_targets import PART, TOGETHER, MULTIPLE, EXISTENCE


def features(scores,task):
    framed=bool(TOGETHER.search(task.instruction) or MULTIPLE.search(task.instruction))
    part=bool(PART.search(task.instruction))
    empty=bool(EXISTENCE.search(task.instruction))
    near=float(task.arrived)
    travel=float(task.far or (task.route_open and not task.arrived))
    inspect=float(task.goal=='inspect_status')
    readiness=np.clip((scores[3]-scores[2])/3.,-1.,1.)
    located=np.clip((scores[1]-scores[0])/3.,-1.,1.)
    return np.asarray([1,near,travel,inspect,task.allow_adjust,framed,part,empty,
                       near*inspect,travel*inspect,near*framed,near*part,
                       readiness*near,readiness*inspect,located*travel],np.float32)


def calibrate(scores,task,coef):
    if task.goal not in ('record_evidence','inspect_status'): return scores
    delta=coef @ features(scores,task)
    return scores+np.clip(delta,-.85,.85)
