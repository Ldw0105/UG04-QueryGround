"""Choose between plausible visual actions using masks for the requested objects."""

import numpy as np

from .region_targets import request


Y, X = np.mgrid[:8,:8]
BORDER = (X==0)|(X==7)|(Y==0)|(Y==7)
CENTER = (X>=2)&(X<=5)&(Y>=2)&(Y<=5)


def describe(maps):
    # The first view is the complete field of view. Three square crops refine
    # presence, but cannot establish that the target is wholly inside the frame.
    full = maps[0]
    prob = 1/(1+np.exp(-np.clip(full,-24,24)))
    mass = np.maximum(prob-.40,0)
    total = float(mass.sum())
    peak = np.unravel_index(np.argmax(full),full.shape)
    far_peak = full[(np.abs(Y-peak[0])+np.abs(X-peak[1]))>=4].max()
    sorted_full = np.sort(full.ravel())
    zoom_max = maps[1:].max((1,2))
    denom = max(1e-5,total)
    mx = (mass*X).sum()/denom
    my = (mass*Y).sum()/denom
    return np.asarray([
        full.max(), sorted_full[-4:].mean(), sorted_full[-12:].mean(), full.mean(),
        prob.mean(), (prob>.55).mean(), (prob>.80).mean(), mass[BORDER].sum()/denom,
        full[CENTER].max(), full[BORDER].max()-full[CENTER].max(),
        abs(mx-3.5)/3.5 if total else 0,abs(my-3.5)/3.5 if total else 0,
        np.sqrt((mass*(X-mx)**2).sum()/denom),np.sqrt((mass*(Y-my)**2).sum()/denom),
        far_peak, far_peak-full.max(), zoom_max.max(), zoom_max.min(), zoom_max.std(),
        zoom_max.max()-full.max(),
    ],np.float32)


def region_features(maps,task,classes):
    query = request(task)
    if query is None: return None
    names,joint,count,part = query
    if any(n not in classes for n in names): return None
    active = [maps[:,:,:,classes[n]] for n in names]
    # Sort by evidence for the weakest required entity. A strong distractor
    # should not compensate for a second object that is outside the picture.
    ranked = sorted((describe(m) for m in active),key=lambda a:a[0])
    separation = 0.
    if len(active)>1:
        positions=np.asarray([np.unravel_index(np.argmax(m[0]),(8,8)) for m in active])
        separation=float(np.ptp(positions,axis=0).max())/7
    return np.r_[ranked[0],ranked[-1]-ranked[0],float(joint or count),float(count),
                 float(part),separation].astype(np.float32)


def refined(scores,feature,policy,task=None):
    if feature is None: return scores
    evidence = (feature-policy['mean'])/policy['scale'] @ policy['coef'].T + policy['bias']
    proposed = int(np.argmax(evidence))
    current = int(np.argmax(scores))
    if current==proposed: return scores
    if task is not None:
        if task.arrived and current>=2 and proposed<2: return scores
        if task.far and current<2 and proposed>=2: return scores
    margin = float(evidence[proposed]-evidence[current])
    # A visual probe may vote for a neighboring action only within its
    # calibrated confidence and total intervention budget.
    if margin < policy['min_evidence']: return scores
    bonus = min(policy['limit'],policy['weight']*margin)
    adjusted = scores.copy()
    adjusted[proposed]+=bonus
    return adjusted
