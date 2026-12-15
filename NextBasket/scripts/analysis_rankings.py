"""Post-hoc diagnostics. Read archived lists only. Labels never enter a ranker."""
from pathlib import Path
import sys,json
from collections import Counter
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'supplement'))
from measures import (sha,read,save,write,discovery,summarize,prefix,ACCURACY,DATA)
from evaluation import evaluate_recommendation,canonical_ranking,read_predictions
DEST=ROOT/'reports/final/analysis'
ARCH=ROOT/'reports/final_evaluation'
VALID={'uniform':(2,'random'),'popularity':(2,'popularity'),'repurchase':(2,'repurchase'),
       'semantic':(3,'semantic'),'permuted':(3,'random'),'sasrec':(3,'sasrec')}
HASHES={}
def checked(path,expected=None):
    f=path.relative_to(ROOT).as_posix()
    h=sha(path)
    if expected and h!=expected:
        raise ValueError(f'Changed archive file {f}')
    HASHES[f]=h
    return path

def mean_cosine(x):
    # Every row is a unit vector. Expand ||sum_i x_i||^2 to get all distinct pairs.
    n=len(x)
    return (np.square(x.sum(axis=0)).sum()-np.square(x).sum())/(n*(n-1))

def history_group(n):
    assert n>=1
    return '1' if n==1 else '2-3' if n<=3 else '4-9' if n<=9 else '10+'

def sample_cases(valid,frames,labels,desc):
    a,b=frames['semantic'],frames['repurchase']
    rng=np.random.default_rng(650)
    specs=[('discovery',4),('repeat_loss',3),('both_miss',3)]
    pools={name:[] for name,_ in specs}
    for k in sorted(valid):
        user,n,y,seen=valid[k]
        left=set(a.at[k,'top'])
        right=set(b.at[k,'top'])
        if (y-seen)&(left-right):pools['discovery'].append(k)
        if y&seen&(right-left):pools['repeat_loss'].append(k)
        if not (y&(left|right)):pools['both_miss'].append(k)
    used=set()
    cases=[]
    for group,count in specs:
        for k in rng.permutation(pools[group]):
            user,n,y,seen=valid[k]
            if user in used:continue
            used.add(user)
            left,right=a.at[k,'top'],b.at[k,'top']
            if group=='discovery':
                pid=next(p for p in left if p in y-seen and p not in right)
                note=f'Semantic ID found a first purchase at rank {left.index(pid)+1}. Repurchase missed it.'
            elif group=='repeat_loss':
                pid=next(p for p in right if p in y&seen and p not in left)
                note=f'Repurchase placed this earlier purchase at rank {right.index(pid)+1}. Semantic ID missed it.'
            else:
                pid=sorted(y)[0]
                note=f'Neither top 20 contained any of the {len(y)} eligible targets.'
            def show(ids):
                return ' | '.join(f'{p} {desc[p]}' for p in ids)
            cases.append(dict(case=f'V{len(cases)+1:02d}',validation_row=labels[k][0],
                date=labels[k][1],group=group,history_baskets=n,targets=len(y),repeat_targets=len(y&seen),
                focal_id=pid,description=desc[pid],purchase_type='repeat' if pid in seen else 'first',
                semantic_rank=left.index(pid)+1 if pid in left else None,
                repurchase_rank=right.index(pid)+1 if pid in right else None,
                semantic_ndcg10=a.at[k,'ndcg_at_10'],repurchase_ndcg10=b.at[k,'ndcg_at_10'],
                target_descriptions=show(sorted(y)),semantic_top5=show(left[:5]),repurchase_top5=show(right[:5]),
                draft_comment=note))
            count-=1
            if count==0:break
        assert count==0
    assert len(used)==10
    save(DEST/'cases.csv',pd.DataFrame(cases))
    return {g:len(pool) for g,pool in pools.items()}

def main():
    test=read(checked(ARCH/'test_run.json'))
    base=read(checked(ROOT/'reports/stage3/validation_training/verified_checkpoints.json'))
    for r in base['inputs']+test['inputs']:
        checked(ROOT/r['path'],r['sha256'])
    checked(ROOT/'scripts/evaluation.py',base['files_sha256']['scripts/evaluation.py'])
    refs=pd.read_csv(checked(ARCH/'test_metrics.csv',test['metrics_sha256'])).set_index('method')
    digests=read(checked(ROOT/'reports/stage3/sid_quality/audit.json'))['sha256']
    for f,h in digests.items():
        if f.startswith('outputs/'):checked(ROOT/f,h)
    info=read(ROOT/'outputs/stage3/product_code_mapping.json')
    desc={p['product_id']:p['description'] for p in info}
    ids=list(desc)
    ix={p:i for i,p in enumerate(ids)}
    assert ids==pd.read_parquet(DATA/'catalog.parquet').sort_values('item_index').product_id.tolist()
    catalog=set(ids)
    x=np.load(ROOT/'outputs/stage3/catalog_embeddings.npy').astype('float64')
    assert len(x)==4226 and np.isfinite(x).all() and (np.linalg.norm(x,axis=1)>0).all()
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    bs=pd.read_parquet(DATA/'baskets.parquet')
    counts=Counter(p for row in bs[bs.split=='train'].product_ids for p in set(row))
    assert counts==read(checked(ROOT/'outputs/stage2/recommendation_popularity_counts.json'))
    perc=pd.Series([counts[p] for p in ids]).rank(method='average',pct=True).to_numpy()*100
    earlier={r.basket_id:(r.customer_id,r.timestamp,set(r.product_ids)&catalog) for r in bs.itertuples()}
    split_stats=[];groups=[];by_history=[];quality=[];miss=[]
    for split in ['validation','test']:
        valid={};truth={};labels={};frames={}
        for i,r in enumerate(pd.read_parquet(DATA/(split+'_samples.parquet')).itertuples()):
            key=r.sample_id
            assert r.split==split and key not in truth
            truth[key]=set(r.target_product_ids)
            y=truth[key]&catalog
            assert y==set(r.positive_product_ids)
            if not y:continue
            prev=[earlier[h] for h in r.history_basket_ids]
            assert all(u==r.customer_id and t<r.target_time for u,t,_ in prev)
            seen=set.union(*(z for _,_,z in prev))
            assert len(y&seen)==r.repeat_positive_count
            valid[key]=(r.customer_id,len(prev),y,seen)
            labels[key]=(i,str(r.target_time.date()))
        repeats=sum(len(y&seen) for _,_,y,seen in valid.values())
        positives=sum(len(y) for _,_,y,_ in valid.values())
        split_stats.append(dict(split=split,all_baskets=len(truth),eligible=len(valid),positives=positives,
                                repeat=repeats,new=positives-repeats,repeat_share=repeats/positives))
        assert len(valid)==(3566 if split=='validation' else 6198)
        for name in (VALID if split=='validation' else refs.index):
            if split=='validation':
                stage,method=VALID[name]
                f=f'outputs/stage{stage}/recommendation_{method}_validation.jsonl'
                expected=base['files_sha256'][f]
                report=f'reports/stage{stage}/'+('recommendation_' if stage==2 else '')+method+'_metrics.json'
                ref=read(checked(ROOT/report,base['files_sha256'][report]))['metrics']
            else:
                method=name;f=f'outputs/final_evaluation/{name}.jsonl'
                expected=test['files'][f];ref=refs.loc[name]
            _,pred=read_predictions(checked(ROOT/f,expected),'recommendation',split,method)
            res=evaluate_recommendation(truth,pred,catalog)
            assert all(abs(v-ref[k])<1e-11 for k,v in res['metrics'].items())
            data=[]
            for row in res['per_sample']:
                if not row['eligible']:continue
                k=row['sample_id'];user,n,y,seen=valid[k]
                top=tuple(canonical_ranking(pred[k],catalog))
                assert len(top)==20
                pos=[ix[p] for p in top]
                data.append(dict(key=k,user=user,top=top,bin=history_group(n),mean_cosine=mean_cosine(x[pos]),
                       popularity_percentile=perc[pos].mean(),**discovery(y,seen,set(top)),
                       **{m:row[m] for m in ACCURACY}))
            df=pd.DataFrame(data).set_index('key')
            if name in ('semantic','permuted','repurchase'):frames[name]=df
            def metrics(part):
                return dict(split=split,method=name,**summarize(part),similarity=part.mean_cosine.mean(),
                            diversity=1-part.mean_cosine.mean(),mean_popularity_percentile=part.popularity_percentile.mean())
            quality.append(metrics(df))
            for g,part in df.groupby('repeat_share_bin'):
                groups.append(dict(repeat_share_bin=g,**metrics(part)))
            for g,part in df.groupby('bin'):
                by_history.append(dict(history=g,**metrics(part)))
            print('Verified',split,name,flush=True)
        for row in prefix((catalog,truth,valid),frames['semantic'],frames['permuted'],650):
            miss.append(dict(split=split,**row))
        if split=='validation':pools=sample_cases(valid,frames,labels,desc)
    assert len(quality)==19 and len(groups)==len(by_history)==76
    for name,data in [('methods',quality),('split_counts',split_stats),('repeat_bins',groups),
                      ('history_bins',by_history),('common_misses',miss)]:
        save(DEST/(name+'.csv'),pd.DataFrame(data))
    write(DEST/'audit.json',dict(passed=True,seed=650,scope='Descriptive only, saved rankings, no tuning.',
         input_hashes=HASHES,methods_verified=len(quality),case_pools=pools,
         scripts={p.name:sha(p) for p in [Path(__file__),ROOT/'supplement/measures.py']},
         outputs={p.name:sha(p) for p in sorted(DEST.glob('*.csv'))}))

if __name__=='__main__':
    main()
