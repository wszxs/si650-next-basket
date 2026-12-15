"""Post-hoc analysis of saved rankings only. Does not run or fit any model."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
import math
import numpy as np
import pandas as pd
from evaluation import canonical_ranking, read_predictions, dcg

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'reports/final_evaluation'
DEST = ROOT/'reports/error_analysis'
OUTPUT = ROOT/'outputs/final_evaluation'
DATA = ROOT/'data/processed/retail'
HYBRID = 'history_semantic'
# Purposefully selected contrasting examples. The export uses aliases and date only.
CASES = {'A1':'16986:2011-11-09T15:52:00', 'A2':'16986:2011-11-10T11:55:00',
         'B':'17323:2011-11-24T17:29:00','C':'12381:2011-12-05T12:44:00',
         'D':'14434:2011-10-10T15:45:00'}
KEYS = ['ndcg_at_10','recall_at_20','hit_rate_at_20','repeat_recall_at_20','new_to_user_recall_at_20']


def check(ok,message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(name,obj):
    (DEST/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def inputs():
    run = read(BASE/'test_run.json')
    expected = {ROOT/r['path']:r['sha256'] for r in run['inputs']}
    expected.update({ROOT/f:h for f,h in run['files'].items()})
    expected[BASE/'test_metrics.csv'] = run['metrics_sha256']
    expected[BASE/'frozen_protocol.json'] = run['protocol_sha256']
    plan = read(BASE/'frozen_protocol.json')
    for f in ['scripts/evaluation.py','reports/final_evaluation/selection.json']:
        expected[ROOT/f] = plan['hashes'][f]
    mapping = 'outputs/stage3/product_code_mapping.json'
    expected[ROOT/mapping] = read(ROOT/'reports/stage3/sid_quality/audit.json')['sha256'][mapping]
    for path,h in expected.items():
        check(digest(path)==h,f'Input changed: {path}')
    info = {r['product_id']:r for r in read(ROOT/mapping)}
    catalog = set(pd.read_parquet(DATA/'catalog.parquet').product_id)
    check(catalog == set(info),'Catalog and mapping mismatch')
    by_id = {r.basket_id:r for r in pd.read_parquet(DATA/'baskets.parquet',
             columns=['basket_id','timestamp','customer_id','product_ids']).itertuples()}
    rows = {}
    samples = pd.read_parquet(DATA/'test_samples.parquet')
    for s in samples.itertuples():
        baskets = [by_id[i] for i in s.history_basket_ids]
        check(s.split=='test' and s.sample_id not in rows and len(baskets)==s.history_count and
              all(b.customer_id==s.customer_id and b.timestamp<s.target_time for b in baskets)
              and all(a.timestamp<b.timestamp for a,b in zip(baskets,baskets[1:])), 'Invalid history')
        history = [set(b.product_ids) & catalog for b in baskets]
        seen = set().union(*history)
        target = set(s.target_product_ids)
        pos = target & catalog
        repeat,new = pos & seen,pos-seen
        check(pos==set(s.positive_product_ids) and len(repeat)==s.repeat_positive_count and
              bool(pos)==s.eligible_for_main_metrics,'Positive definition mismatch')
        if pos:
            rows[s.sample_id] = dict(customer=s.customer_id,history=history,seen=seen,
                recent=set().union(*history[-20:]),pos=pos,repeat=repeat,new=new,target=target)
    check(len(rows)==samples.eligible_for_main_metrics.sum(),'Missing samples')
    hashes = {str(p.relative_to(ROOT).as_posix()):h for p,h in expected.items()}
    return samples,rows,info,plan,hashes


def stats_for_row(r,ranking):
    """Order-independent recall groups share one ranking and use all observed history."""
    predicted = set(ranking)
    G,R,N = r['pos'],r['repeat'],r['new']
    rh,nh = len(predicted&R),len(predicted&N)
    top = [int(p in G) for p in ranking[:10]]
    old = R-r['recent']
    return dict(ndcg_at_10=dcg(top)/dcg([1]*min(10,len(G))),recall_at_20=(rh+nh)/len(G),
        hit_rate_at_20=int(rh+nh>0), repeat_recall_at_20=rh/len(R) if R else np.nan,
        new_to_user_recall_at_20=nh/len(N) if N else np.nan,repeat_hits=rh,new_hits=nh,
        new_slots=len(predicted-r['seen']),old_repeat_hits=len(predicted&old),
        recent_repeat_hits=len(predicted&(R-old)),top10_hits=sum(top))


def attributes(r):
    n = len(r['history'])
    k = len(r['pos'])
    return dict(customer=r['customer'],prior_baskets=n,positive_items=k,all_items=len(r['target']),
        repeat_targets=len(r['repeat']),new_targets=len(r['new']),old_repeat_targets=len(r['repeat']-r['recent']),
        history_bin='1' if n==1 else '2-5' if n<=5 else '6-20' if n<=20 else '21+',
        size_bin='1-5' if k<=5 else '6-20' if k<=20 else '21+',
        composition='repeat_only' if not r['new'] else 'new_only' if not r['repeat'] else 'mixed',
        outside='some' if k<len(r['target']) else 'none')


def aggregate(frame, name, dimension, level):
    return dict(method=name,dimension=dimension,level=level,baskets=len(frame),customers=frame.customer.nunique(),
        with_repeat=int((frame.repeat_targets>0).sum()),with_new=int((frame.new_targets>0).sum()),
        **frame[KEYS].mean().to_dict(),mean_new_slots=frame.new_slots.mean(),
        all_repeat_lists=int((frame.new_slots==0).sum()),zero_hits=int((frame.hit_rate_at_20==0).sum()),
        no_hit_in_first_10=int((frame.top10_hits==0).sum()),only_hit_after_10=int(((frame.top10_hits==0)&(frame.hit_rate_at_20==1)).sum()),
        repeat_hits=frame.repeat_hits.sum(),new_hits=frame.new_hits.sum(),
        catalog_recall_ceiling=(np.minimum(frame.positive_items,20)/frame.positive_items).mean(),
        full_basket_recall=((frame.repeat_hits+frame.new_hits)/frame.all_items).mean())


def quota_audit(before,after,row):
    check(before[:19]==after[:19],'Unexpected rank changes')
    change = before!=after
    check(change==(set(before)<=row['seen']) and bool(set(after)-row['seen']),'Invalid minimum')
    if not change:
        return 'unchanged'
    added,removed = after[-1] in row['pos'],before[-1] in row['pos']
    return {(1,0):'gain',(0,1):'loss',(1,1):'both_hit',(0,0):'neither_hit'}[added,removed]


def rank(items,p):
    return items.index(p)+1 if p in items else None


def case_details(case_lists,rows,info,params):
    records = []
    examples = []
    for tag,sid in CASES.items():
        r=rows[sid]
        lists = case_lists[tag]
        examples.append(dict(case=tag,date=sid.split(':')[1][:10],history_baskets=len(r['history']),
            target=sorted(r['pos']),outside_catalog=len(r['target']-r['pos']),
            rankings=lists))
        keys = set(r['pos']).union(*lists.values())
        prefixes = {tuple(info[p]['semantic_code'][:2]) for p in r['pos']}
        keys.update(p for p in r['seen'] if tuple(info[p]['semantic_code'][:2]) in prefixes)
        for p in sorted(keys):
            ages = [age for age,b in enumerate(reversed(r['history'])) if p in b]
            bonus = math.log1p(sum(params['decay']**a for a in ages if a<20))
            records.append(dict(case=tag,product_id=p,description=info[p]['description'],
                sid=str(info[p]['semantic_code']),target=p in r['pos'],seen=bool(ages),
                prior_baskets=len(ages),ages_from_latest=str(ages),history_bonus=bonus,
                **{m+'_rank':rank(ids,p) for m,ids in lists.items()}))
    save('case_rankings.json',examples)
    pd.DataFrame(records).convert_dtypes().to_csv(DEST/'case_items.csv',index=False)


def group_intervals(frames,attr):
    """Paired customer bootstrap. Empty groups do not contribute a zero recall."""
    pairs = [('semantic','permuted'),('semantic','sasrec'),(HYBRID,'repurchase'),
             (HYBRID,'history_permuted'),('discovery',HYBRID),('semantic',HYBRID)]
    results=[]
    for metric in ['repeat_recall_at_20','new_to_user_recall_at_20']:
        mask = frames['semantic'][metric].notna()
        _,index = np.unique(attr.customer[mask],return_inverse=True)
        sizes = np.bincount(index)
        totals = []
        for a,b in pairs:
            delta = (frames[a][metric]-frames[b][metric])[mask].to_numpy()
            check(np.isfinite(delta).all(),'Missing paired group')
            totals.append(np.bincount(index,weights=delta))
        totals = np.stack(totals,axis=1)
        rng = np.random.default_rng(650)
        dist = []
        for _ in range(50):
            draws = rng.integers(0,len(sizes),size=(100,len(sizes)))
            w = np.array([np.bincount(d,minlength=len(sizes)) for d in draws])
            dist.append((w@totals)/(w@sizes)[:,None])
        lo,hi = np.quantile(np.concatenate(dist),[.025,.975],axis=0)
        for j,(a,b) in enumerate(pairs):
            results.append(dict(metric=metric,method=a,reference=b,baskets=mask.sum(),customers=len(sizes),
                delta=totals[:,j].sum()/sizes.sum(),lower=lo[j],upper=hi[j]))
    pd.DataFrame(results).to_csv(DEST/'group_differences.csv',index=False)


def main():
    samples,rows,info,plan,hashes = inputs()
    DEST.mkdir(exist_ok=True,parents=True)
    ids=sorted(rows)
    attr=pd.DataFrame([attributes(rows[k]) for k in ids],index=ids)
    reference=pd.read_csv(BASE/'test_metrics.csv',index_col='method')
    frames,sections,errors,detail = {},[],[],[]
    cases={tag:{} for tag in CASES}
    quota=Counter()
    prefix={p:tuple(v['semantic_code'][:2]) for p,v in info.items()}
    universe=set(info)
    keys=set(samples.sample_id)
    for name in plan['main']+plan['extra']:
        _,pred = read_predictions(OUTPUT/f'{name}.jsonl','recommendation','test',name)
        check(set(pred)==keys and all(len(v)==20 for v in pred.values()),'Prediction population mismatch')
        ranks={k:canonical_ranking(v,universe) for k,v in pred.items()}
        del pred
        for tag,sid in CASES.items():
            cases[tag][name]=ranks[sid]
        if name==HYBRID:
            before=ranks
        if name=='discovery':
            quota.update(quota_audit(before[k],ranks[k],rows[k]) for k in ids)
        frame=pd.DataFrame([stats_for_row(rows[k],ranks[k]) for k in ids],index=ids)
        frozen=pd.read_csv(BASE/'per_sample'/f'{name}.csv',index_col='sample_id').loc[ids]
        np.testing.assert_allclose(frame[KEYS[:3]],frozen[KEYS[:3]],atol=1e-12,rtol=0)
        np.testing.assert_allclose(frame[KEYS].mean(),reference.loc[name,KEYS].astype(float),atol=1e-12,rtol=0)
        joined = attr.join(frame)
        frames[name]=frame
        sections.append(aggregate(joined,name,'all','all'))
        for dim in ['history_bin','size_bin','composition','outside']:
            for label,sub in joined.groupby(dim):
                sections.append(aggregate(sub,name,dim,label))
        missed = Counter()
        for key in ids:
            r=rows[key]
            present=set(ranks[key])
            returned_prefixes={prefix[p] for p in present}
            for category,target in [('repeat',r['repeat']),('new',r['new'])]:
                missing=target-present
                missed[category+'_missed']+=len(missing)
                missed[category+'_other_item_with_same_prefix']+=sum(prefix[p] in returned_prefixes for p in missing)
        errors.append(dict(method=name,**missed,
            older_than_window_targets=attr.old_repeat_targets.sum(),older_than_window_hits=frame.old_repeat_hits.sum(),
            in_window_targets=attr.repeat_targets.sum()-attr.old_repeat_targets.sum(),in_window_hits=frame.recent_repeat_hits.sum()))
        if name in ('repurchase','semantic',HYBRID,'discovery'):
            detail.append(joined.drop(columns='customer').assign(method=name,
                basket=[sha256(k.encode()).hexdigest()[:16] for k in ids]))
        print('Matched',name,flush=True)
    check(sum(quota.values())==len(ids),'Quota accounting')
    check((frames['discovery'].new_hits-frames[HYBRID].new_hits).sum()==quota['gain']+quota['both_hit'],'Added hits')
    check((frames[HYBRID].repeat_hits-frames['discovery'].repeat_hits).sum()==quota['loss']+quota['both_hit'],'Lost hits')
    check(np.array_equal(frames['discovery'].ndcg_at_10,frames[HYBRID].ndcg_at_10),'Changed top 10')
    report=pd.DataFrame(sections)
    report[report.dimension=='all'].to_csv(DEST/'repeat_discovery.csv',index=False)
    report[report.dimension!='all'].to_csv(DEST/'subgroups.csv',index=False)
    pd.DataFrame(errors).to_csv(DEST/'misses.csv',index=False)
    pd.concat(detail).to_csv(DEST/'basket_diagnostics.csv',index=False)
    case_details(cases,rows,info,plan['params']['semantic'])
    group_intervals(frames,attr)
    excluded=len(samples)-len(ids)
    save('audit.json',dict(eligible=len(rows),excluded=excluded,customers=attr.customer.nunique(),
        repeat_baskets=int((attr.repeat_targets>0).sum()),new_baskets=int((attr.new_targets>0).sum()),
        outside_catalog=int((attr.all_items-attr.positive_items).sum())+int(samples.loc[~samples.eligible_for_main_metrics,'target_size'].sum()),
        quota=dict(quota),checked_models=len(frames),source_sha256=hashes,script_sha256=digest(Path(__file__)),
        paired_resamples=5000,seed=650,analysis='Exploratory. Frozen predictions, no test tuning.'))
    print('Verified',len(rows),'eligible baskets',dict(quota))


if __name__=='__main__':
    main()
