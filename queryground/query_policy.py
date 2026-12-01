"""Combine a compact spatial classifier with the current task-stage scores."""
import numpy as np


def as_arrays(policy):
    for key in ('mean','scale','coef','bias','tree_bias'):
        policy[key]=np.asarray(policy[key],dtype=np.float32)
    # March all shallow trees through their nodes together. Terminal nodes
    # point to themselves, so each comparison is a fixed-size array operation.
    feature=[];threshold=[];left=[];right=[];roots=[];labels=[];depth=0
    for label,nodes in policy['trees']:
        start=len(feature);roots.append(start);labels.append(label)
        pending=[(0,0)]
        while pending:
            node,level=pending.pop();f,_,l,r=nodes[node]
            depth=max(depth,level)
            if f>=0:pending.extend(((l,level+1),(r,level+1)))
        for j,(f,value,l,r) in enumerate(nodes):
            feature.append(max(0,f));threshold.append(value)
            left.append(start+(j if f<0 else l));right.append(start+(j if f<0 else r))
    policy['forest']=(np.asarray(feature,dtype=np.intp),np.asarray(threshold,dtype=np.float64),
                      np.asarray(left),np.asarray(right),np.asarray(roots),np.asarray(labels),depth)
    return policy


def decision_logits(features,policy):
    linear=(features-policy['mean'])/policy['scale']@policy['coef'].T+policy['bias']
    feature,value,left,right,positions,labels,depth=policy['forest']
    for _ in range(depth):
        positions=np.where(features[feature[positions]]<=value[positions],left[positions],right[positions])
    tree=policy['tree_bias']+np.bincount(labels,weights=value[positions],minlength=4)
    return .48*linear+.52*tree


def adjusted(scores,proposal,task,flags,config,feature):
    current=int(scores.argmax())
    vote=proposal.copy()
    if task.arrived:vote[1]=-100.
    if task.far and current<2:vote[2:]=-100.
    if flags[3]:vote[0]=-100.
    winner=int(vote.argmax())
    if winner==current:return scores
    margin=float(vote[winner]-proposal[current])
    if margin<config['margin']:return scores
    missing=(current==0 or winner==0)
    # Evidence for a generic object is weaker than evidence for the specified
    # instance. Require localization across views before reversing a search.
    if current==0:
        if flags[0] or flags[1] or flags[3]:return scores
        if min(feature[0],feature[6])<config['located']:return scores
    # Cropped parts can be small even at short range. A proposed approach must
    # have independent metric support when the original policy was ready/observing.
    if winner==1 and current>=2 and not task.far:
        if feature[18]<config['range'] or not task.route_open:return scores
    # A clearly visible second entity can justify reframing, even when the
    # weakest requested object has fallen outside the frame.
    if flags[0] and winner==0 and current>=2:return scores
    limit=config['presence'] if missing else config['geometry']
    if current==0:limit=min(limit,config['acquire'])
    if not missing and current>=2 and winner>=2 and not (task.framing or task.closeup or flags[0] or flags[2]):
        limit*=.40
    bonus=min(limit,max(0.,margin-config['margin']*.5)*config['weight'])
    if bonus<=0:return scores
    out=scores.copy();out[winner]+=bonus
    return out
