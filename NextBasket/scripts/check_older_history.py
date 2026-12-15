"""Post-hoc validation probe of a small bonus for purchases before the 20-basket window."""
from final_retrieval import (ROOT, np, pd, read, sha, check, load_split, load_model, exact_log_scores,
                             history_scores, group_recall, catalog_predictions)
from stage3_common import dump, setup
from evaluation import evaluate_recommendation

DEST=ROOT/'reports/error_analysis'
BASE=ROOT/'reports/final_evaluation'


def older_frequencies(rows,n):
    """Return log1p(count) restricted to items absent from the recent window."""
    old=np.zeros((len(rows),n+1),dtype=np.float32)
    for j,r in enumerate(rows):
        cutoff=len(r['full'])-len(r['history'])
        for items in r['full'][:cutoff]:
            old[j,list(set(items))]+=1
        for items in r['history']:
            old[j,items]=0
    return np.log1p(old[:,1:])


def main():
    products,rows,truth,_,inputs=load_split('validation')
    plan=read(BASE/'frozen_protocol.json')
    check(sha(BASE/'frozen_protocol.json')==read(BASE/'test_run.json')['protocol_sha256'],'Protocol changed')
    p=plan['params']['semantic']
    device=setup()
    scores=exact_log_scores(load_model('semantic',products,device),rows,device).astype(np.float64)
    base=history_scores(rows,len(products),p['decay'])+p['weight']*scores
    old=older_frequencies(rows,len(products))
    catalog=set(products)
    groups={}
    for j,r in enumerate(rows):
        key=r['sample_id']
        target=truth[key]&catalog
        if not target:
            continue
        distant={products[i] for i in np.flatnonzero(old[j])}
        recent={products[i-1] for cart in r['history'] for i in cart if i}
        check(not (recent&distant),'Window overlap')
        groups[key]=(target&distant,target&recent,target-recent-distant)
    totals=[sum(len(parts[i]) for parts in groups.values()) for i in range(3)]
    results=[]
    for w in [0,.05,.1,.15,.2,.25,.3,.4,.5,.75,1]:
        pred=catalog_predictions(base+w*old,rows,products)
        result=evaluate_recommendation(truth,pred,catalog)
        by_type=group_recall(truth,pred,products,rows)
        hits=[0,0,0]
        for key,parts in groups.items():
            top={item['product_id'] for item in pred[key]}
            for i,subset in enumerate(parts):
                hits[i]+=len(top&subset)
        vals=dict(weight=w,**result['metrics'],**by_type,distant_hits=hits[0],recent_hits=hits[1],new_hits=hits[2])
        results.append(vals)
        print(w,hits,vals['ndcg_at_10'],vals['recall_at_20'],flush=True)
    reference=pd.read_csv(BASE/'validation_diagnostics.csv').set_index('method').loc['history_semantic']
    check(all(abs(results[0][k]-v)<1e-12 for k,v in reference.items()),'Changed reference')
    DEST.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(results).to_csv(DEST/'validation_older.csv',index=False)
    dump(DEST/'validation_older.json',dict(split='validation',post_hoc=True,inputs=inputs,
        targets=dict(distant=totals[0],recent=totals[1],new=totals[2]),
        score='Add weight * log1p(count before last 20 baskets) for items absent from those 20.',
        baseline_verified=True,script_sha256=sha(ROOT/'scripts/check_older_history.py'),
        note='Sensitivity analysis only. No test predictions, no replacement of selected models.'))


if __name__=='__main__':
    main()
