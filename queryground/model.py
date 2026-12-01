"""Select the next skill using query-conditioned regions and monocular range."""
from pathlib import Path
import json
import numpy as np

from . import vision
from . import inference
from . import region_scoring
from .query_grounding import evidence,query
from .query_policy import adjusted,as_arrays,decision_logits
from .region_projection import ProjectedEncoder

ROOT = Path(__file__).resolve().parents[1]


def score_queries(model,batch,task):
    pooled,planes=vision.encode_outputs(model,batch)
    pooled=pooled.float().cpu().numpy()
    found=query(task) if task.goal in ('record_evidence','inspect_status') else None
    if found is None:
        return region_scoring.score_outputs(model,pooled,planes,task)
    selected,flags=found
    maps=planes.float().cpu().numpy()
    scores,backend=region_scoring.score_outputs(model,pooled,maps,task)
    start=model['old_count']
    policy=model['query_policy']
    if any(n not in policy['trusted'] for n in selected):return scores,backend
    leaders=np.sort(scores)
    if leaders[-1]-leaders[-2]>max(policy['routing']['presence'],policy['routing']['geometry']):
        return scores,backend
    f=evidence(maps[...,start:-1],selected,model['query_names'],flags,maps[...,-1])
    proposal=decision_logits(f,policy)
    updated=adjusted(scores,proposal,task,flags,policy['routing'],f)
    return updated,'visual_query' if updated.argmax()!=scores.argmax() else backend


def configure(model):
    directory=ROOT/'weights/queries'
    old=model['encoder']
    saved={k:getattr(old,attr).detach().cpu().numpy() for k,attr in
           [('weights','weight'),('context','context'),('bias','bias')]}
    model['old_count']=len(saved['bias'])
    with np.load(directory/'maps.npz',allow_pickle=False) as maps:
        model['query_names']={n:i for i,n in enumerate(maps['names'].tolist())}
        with np.load(directory/'range.npz',allow_pickle=False) as depth:
            values={k:np.concatenate([old_part,maps[k],depth[k]]) for k,old_part in saved.items()}
    model['encoder']=ProjectedEncoder(old.encoder,values,model['device']).eval()
    policy=as_arrays(json.loads((directory/'actions.json').read_text('utf-8')))
    policy['trusted']=frozenset(policy['trusted'])
    model['query_policy']=policy
    model['region_scores']=score_queries


def load_model():return region_scoring.load_model(configure)

predict=inference.predict
diagnostics=inference.diagnostics
