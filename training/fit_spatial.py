"""Fit target maps and a monocular range projection on annotated RGB images."""
import argparse
import json
from pathlib import Path

import numpy as np
from queryground.query_grounding import NAMES, VOCAB


ROOT=Path(__file__).resolve().parents[1]
IDX={name:i for i,name in enumerate(NAMES)}


def encode(records, data_dir, cache):
    import torch
    from queryground.encoder import load_encoder, open_rgb
    from queryground.views import views

    model=load_encoder(ROOT/'weights/vision')
    count=len(records)
    grid=np.lib.format.open_memmap(cache/'grid.npy',mode='w+',shape=(count,4,8,8,512),dtype='float16')
    vec=np.lib.format.open_memmap(cache/'pool.npy',mode='w+',shape=(count,4,512),dtype='float16')
    cached_path=photo=None
    with torch.inference_mode():
        for start in range(0,count,6):
            batch=[]
            for r in records[start:start+6]:
                if cached_path!=r['image']:
                    cached_path=r['image'];photo=open_rgb(data_dir/cached_path)
                w,h=photo.size
                crop=tuple(round(a*s) for a,s in zip(r['crop'],(w,h,w,h)))
                batch.append(views(photo.crop(crop)))
            pix=torch.from_numpy(np.concatenate(batch)).to(device=model['device'],dtype=model['dtype'],memory_format=model['memory_format'])
            p,g=model['encoder'](model['stem'](pix))
            n=len(batch); grid[start:start+n]=g.reshape(n,4,8,8,512).cpu().numpy()
            vec[start:start+n]=p.reshape(n,4,512).cpu().numpy()
            if start%600==0:print('RGB crop features',start,'/',count,flush=True)
    grid.flush();vec.flush()
    print('Exact-backbone features ready',count,flush=True)


def masks(records):
    # Fraction of each 8x8 cell covered by a box. Multiple instances share one map.
    out=np.full((len(records),len(NAMES),8,8),-1,dtype=np.float16)
    row=np.arange(8)/8.
    for i,r in enumerate(records):
        for n in r['negative']:out[i,IDX[n]]=0
        for n,(a,b,c,d) in r['boxes']:
            x=np.clip(np.minimum(c,row+.125)-np.maximum(a,row),0,.125)*8
            y=np.clip(np.minimum(d,row+.125)-np.maximum(b,row),0,.125)*8
            out[i,IDX[n]]=np.maximum(out[i,IDX[n]],np.outer(y,x))
    return out


def sample(mask,indices,cap,rng):
    coords=np.argwhere(mask)
    if len(coords)>cap:coords=coords[rng.choice(len(coords),cap,replace=False)]
    coords[:,0]=indices[coords[:,0]]
    return coords


def fit_maps(records, data_dir, cache, output):
    from scipy.optimize import minimize
    from scipy.special import expit
    from threadpoolctl import threadpool_limits
    from sklearn.metrics import average_precision_score,roc_auc_score
    old=np.load(data_dir/'instance_masks.npz')
    oldnames={n:i for i,n in enumerate(old['names'].tolist())}
    oldnames['light']=oldnames['traffic_light']
    oldgrid,oldpool,oldtargets,oldpart=old['grids'],old['pooled'],old['targets'],old['split']
    g=np.load(cache/'grid.npy',mmap_mode='r'); p=np.load(cache/'pool.npy',mmap_mode='r')
    t=masks(records)
    parts=np.asarray([r['part'] for r in records]);sources=np.asarray([r['source'] for r in records])
    queries=np.load(ROOT/'weights/vision/queries.npz')
    text=queries['vectors'][:len(queries['descriptions'])]
    vocab=queries['descriptions'].tolist()
    # Frozen contrastive text priors stabilize low-count industrial categories.
    prior=np.stack([text[vocab.index(VOCAB[n][1])]-text.mean(0) for n in NAMES])
    weights=[];context=[];bias=[];summary={}
    take_train=np.flatnonzero(parts=='train')
    oldtrain=np.flatnonzero(oldpart=='train')
    for ci,name in enumerate(NAMES):
        rng=np.random.default_rng(519+ci)
        xs=[];ys=[];ws=[]
        def add(gg,pp,tt,ix,cap,mass):
            yy=tt[ix]
            pos=sample(yy>.31,ix,cap,rng);neg=sample(yy==0,ix,cap*2,rng)
            if len(pos)<3 or len(neg)<5:return
            ijk=np.concatenate([pos,neg]);ii,j,k=ijk.T
            feat=np.c_[gg[ii,j,k].astype(np.float32)*17.,pp[ii].astype(np.float32)*6.]
            xs.append(feat)
            ys.append(np.r_[np.ones(len(pos)),np.zeros(len(neg))])
            # Small photo collections cannot overwhelm the pretrained prior.
            mass*=min(1.,len(pos)/70.)
            ws.append(np.r_[np.full(len(pos),mass*.5/len(pos)),np.full(len(neg),mass*.5/len(neg))])
        if name in oldnames:add(oldgrid,oldpool,oldtargets[:,oldnames[name]],oldtrain,1700,.36)
        for course,cap,mass in [(True,900,.48),(False,2000,.46)]:
            ix=take_train[(sources[take_train]=='course')==course]
            add(g[:,0],p[:,0],t[:,ci],ix,cap,mass)
        # The prior is an offset, not a pseudo-label. The trainable residual sees only training images.
        prior_coef=np.r_[23.*prior[ci]/17.,np.zeros(512)]
        base=np.r_[prior_coef,-2.0]
        if xs:
            x=np.concatenate(xs).astype(np.float64); y=np.concatenate(ys);w=np.concatenate(ws)
            def objective(theta):
                z=x@theta[:-1]+theta[-1]
                prob=expit(z);dp=w*(prob-y)
                diff=theta-base
                reg=np.r_[np.full(1024,.017),.002]
                return np.sum(w*(np.logaddexp(0,z)-y*z))+.5*np.dot(reg,diff*diff),np.r_[x.T@dp,dp.sum()]+reg*diff
            with threadpool_limits(limits=2):
                opt=minimize(objective,base,jac=True,method='L-BFGS-B',options={'maxiter':90,'ftol':2e-8})
            theta=opt.x
        else:theta=base
        wloc=(17.*theta[:512]).astype(np.float32);wctx=(6.*theta[512:1024]).astype(np.float32); b=float(theta[-1])
        # Calibration is by source group. Report presence AUC and pixel precision
        # only on groups not seen while fitting the mask probe.
        report={}
        for domain in ('course','sun'):
            ix=np.flatnonzero((parts=='cal')&((sources=='course')==(domain=='course'))&(t[:,ci].max((1,2))>=0))
            if not len(ix):continue
            target=t[ix,ci]
            planes=g[ix,0].astype(np.float32)@wloc+(p[ix,0].astype(np.float32)@wctx+b)[:,None,None]
            keep=(target==0)|(target>.31);truth=target[keep]>.31;present=target.max((1,2))>.15
            report[domain]={'n':len(ix),'pos':int(present.sum()),
                    'ap':float(average_precision_score(truth,planes[keep])) if truth.any() else None,
                    'auc':float(roc_auc_score(present,planes.max((1,2)))) if len(np.unique(present))==2 else None}
        summary[name]=report
        weights.append(wloc);context.append(wctx);bias.append(b)
    np.savez_compressed(output/'maps.npz',names=NAMES,weights=np.asarray(weights,dtype='float16'),
                        context=np.asarray(context,dtype='float16'),bias=np.asarray(bias,dtype='float32'))
    (output/'map_metrics.json').write_text(json.dumps(summary,indent=2),'utf-8')
    print('Fitted object maps',len(weights),flush=True)


def fit_range(rows,cache,output):
    from sklearn.linear_model import Ridge
    from threadpoolctl import threadpool_limits
    grid=np.load(cache/'grid.npy',mmap_mode='r');pool=np.load(cache/'pool.npy',mmap_mode='r')
    xs=[];ys=[];parts=[]
    for i,r in enumerate(rows):
        # Perspective changes after a synthetic crop. Only original frames supervise range.
        for _,(a,b,c,d),z in r.get('metric',[]):
            if not .45<=z<=8.5 or (c-a)*(d-b)<.004:continue
            x=int(np.clip((a+c)*4,0,7));y=int(np.clip((b+d)*4,0,7))
            xs.append(np.r_[grid[i,0,y,x]*8.,pool[i,0]*7.]);ys.append(np.log(z));parts.append(r['part'])
    x=np.asarray(xs,dtype=np.float32);y=np.asarray(ys);parts=np.array(parts)
    with threadpool_limits(limits=2):
        model=Ridge(alpha=30.).fit(x[parts=='train'],y[parts=='train'])
        preds=model.predict(x)
    stats={}
    for p in ('train','cal','test'):
        mask=parts==p; hz=np.exp(y[mask]); pr=np.exp(preds[mask])
        stats[p]=dict(n=int(mask.sum()),median_error_m=float(np.median(abs(pr-hz))),
                      constant_median_error_m=float(np.median(abs(np.median(np.exp(y[parts=='train']))-hz))),
                      corr=float(np.corrcoef(pr,hz)[0,1]))
    np.savez(output/'range.npz',weights=(8*model.coef_[None,:512]).astype('float16'),
             context=(7*model.coef_[None,512:]).astype('float16'),bias=np.array([model.intercept_],np.float32))
    (output/'range_metrics.json').write_text(json.dumps(stats,indent=2),'utf-8')
    print('RGB foreground range',stats,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path,help="Directory containing views.json, images and instance_masks.npz")
    parser.add_argument("--cache",type=Path,default=Path("outputs/spatial-cache"))
    parser.add_argument("--output",type=Path,default=Path("outputs/training"))
    parser.add_argument("--stage",choices=("all","encode","maps","range"),default="all")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    args.cache.mkdir(parents=True,exist_ok=True)
    records=json.loads((args.data/"views.json").read_text("utf-8"))
    if args.stage in ("all","encode"):
        encode(records,args.data,args.cache)
    if args.stage in ("all","maps"):
        fit_maps(records,args.data,args.cache,args.output)
    if args.stage in ("all","range"):
        fit_range(records,args.cache,args.output)


if __name__=="__main__":
    main()
