"""Validation measures shared across the original methods, A2, A3 and A4."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/'data/processed/retail'
OUT=HERE/'tables'
OLD=HERE/'reference'
sys.path.insert(0,str(ROOT/'scripts'))
from evaluation import read_predictions, evaluate_recommendation, canonical_ranking

ACCURACY=['ndcg_at_10','recall_at_20','hit_rate_at_20']
DISCOVERY=['repeat_recall20','explore_recall20','explore_hr20','repeat_slot_ratio','all_repeat_list_rate']
SCORES=ACCURACY+DISCOVERY
TOTALS=SCORES+['catalog_coverage_at_20']

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')

def save(path,frame):
    path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False,float_format='%.12g')

def targets():
    samples=pd.read_parquet(DATA/'validation_samples.parquet')
    catalog=set(pd.read_parquet(DATA/'catalog.parquet').product_id)
    bs=pd.read_parquet(DATA/'baskets.parquet',filters=[('split','in',['train','validation'])],
                       columns=['customer_id','timestamp','basket_id','product_ids'])
    lookup={b.basket_id:(b.customer_id,b.timestamp,set(b.product_ids)&catalog) for b in bs.itertuples()}
    truth,valid={},{}
    assert len(samples)==3636 and samples.sample_id.is_unique and set(samples.split)=={'validation'}
    for r in samples.itertuples():
        seq=[lookup[x] for x in r.history_basket_ids]
        assert len(seq)==r.history_count and all(u==r.customer_id and t<r.target_time for u,t,_ in seq)
        assert all(i[1]<j[1] for i,j in zip(seq,seq[1:]))
        k=r.sample_id
        truth[k]=set(r.target_product_ids)
        y=truth[k]&catalog
        seen=set.union(*(b for _,_,b in seq))
        assert y==set(r.positive_product_ids) and len(y&seen)==r.repeat_positive_count
        if y:
            valid[k]=(r.customer_id,len(seq),y,seen)
    assert len(valid)==3566
    return catalog,truth,valid

def discovery(y,seen,top):
    repeat=y&seen
    new=y-seen
    share=len(repeat)/len(y)
    group='0%' if not repeat else '100%' if not new else '(0%,50%]' if share<=.5 else '(50%,100%)'
    return dict(repeat_share_bin=group,repeat_recall20=len(repeat&top)/len(repeat) if repeat else np.nan,
                explore_recall20=len(new&top)/len(new) if new else np.nan,
                explore_hr20=float(bool(new&top)) if new else np.nan,repeat_slot_ratio=len(top&seen)/len(top),
                all_repeat_list_rate=float(top<=seen))

def score(inputs,file,name,reference=None):
    catalog,truth,valid=inputs
    _,pred=read_predictions(file,'recommendation','validation',name)
    result=evaluate_recommendation(truth,pred,catalog)
    if reference:
        assert result['metrics']==reference['metrics'] and result['population']==reference['population']
    assert all(len(items)==20 for items in pred.values())
    rows=[]
    for point in result['per_sample']:
        if not point['eligible']:
            continue
        k=point['sample_id']
        user,n,y,seen=valid[k]
        ids=tuple(canonical_ranking(pred[k],catalog))
        assert len(set(ids))==20
        rows.append(dict(sample_id=k,user=user,history=n,seen_items=len(seen),top=ids,
                         **{m:point[m] for m in ACCURACY},**discovery(y,seen,set(ids))))
    frame=pd.DataFrame(rows).set_index('sample_id')
    assert len(frame)==3566 and frame.explore_hr20.count()==2826 and frame.repeat_recall20.count()==3257
    return frame,result

def summarize(frame):
    return dict(baskets=len(frame),customers=frame.user.nunique(),baskets_with_new=frame.explore_hr20.count(),
                baskets_hitting_new=int(frame.explore_hr20.sum()),baskets_with_repeat=frame.repeat_recall20.count(),
                **frame[SCORES].mean().to_dict(),
                catalog_coverage_at_20=len(set().union(*frame.top))/4226)

def paired(a,b,columns=SCORES,draws=5000,seed=650):
    """Resample customers with replacement, then average over eligible baskets per metric."""
    assert a.index.equals(b.index) and a.user.equals(b.user)
    x=a[columns].to_numpy()
    y=b[columns].to_numpy()
    assert np.array_equal(np.isnan(x),np.isnan(y))
    keys,index=np.unique(a.user,return_inverse=True)
    mask=np.isfinite(x)
    observations=np.column_stack([np.nan_to_num(x-y),mask])
    grouped=np.zeros((len(keys),observations.shape[1]))
    np.add.at(grouped,index,observations)
    rng=np.random.default_rng(seed)
    reps=np.empty((draws,len(columns)))
    for start in range(0,draws,100):
        size=min(draws-start,100)
        ids=rng.integers(len(keys),size=(size,len(keys)))
        counts=np.array([np.bincount(r,minlength=len(keys)) for r in ids])
        sums,ns=np.hsplit(counts@grouped,2)
        reps[start:start+size]=np.divide(sums,ns,out=np.full_like(sums,np.nan),where=ns>0)
    out=[]
    for j,col in enumerate(columns):
        good=mask[:,j]
        if not good.any():
            continue
        low,high=np.nanquantile(reps[:,j],[.025,.975])
        out.append(dict(metric=col,baskets=int(good.sum()),customers=len(set(index[good])),
                        left=x[good,j].mean(),right=y[good,j].mean(),delta=(x[good,j]-y[good,j]).mean(),
                        low=low,high=high,draws=int(np.isfinite(reps[:,j]).sum())))
    return out

def prefix(inputs,a,b,seed):
    """Same target occurrences and semantic codebook for both systems."""
    f='outputs/stage3/product_code_mapping.json'
    assert sha(ROOT/f)==read(ROOT/'reports/stage3/sid_quality/audit.json')['sha256'][f]
    sid={p['product_id']:tuple(p['semantic_code'][:2]) for p in read(ROOT/f)}
    assert set(sid)==inputs[0] and a.index.equals(b.index)
    hits=np.zeros((2,2),dtype=int)
    total=0
    for key,left,right in zip(a.index,a.top,b.top):
        missed=inputs[2][key][2]-set(left)-set(right)
        total+=len(missed)
        for j,rank in enumerate((left,right)):
            ab={sid[p] for p in rank}
            coarse={code[0] for code in ab}
            hits[j,0]+=sum(sid[p][0] in coarse for p in missed)
            hits[j,1]+=sum(sid[p] in ab for p in missed)
    return [dict(seed=seed,method=name,common_exact_misses=total,same_first_token=i,same_two_tokens=j,
                 first_token_rate=i/total,two_token_rate=j/total)
            for name,(i,j) in zip(('semantic','permuted'),hits)]

