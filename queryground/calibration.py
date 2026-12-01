"""Four-way visual readiness calibration for the six-skill selector."""

import numpy as np



def context_features(task):
    return np.array([
        task.arrived, task.far, task.route_open and not task.arrived,
        task.allow_adjust, task.framing, task.closeup,
        task.goal == 'search_target', task.goal == 'read_text',
        task.goal == 'record_evidence', task.goal == 'approach_target',
        task.arrived and task.allow_adjust, task.route_open and task.closeup,
    ], dtype=np.float32)
