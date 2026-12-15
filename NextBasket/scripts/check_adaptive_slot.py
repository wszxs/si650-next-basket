"""Exploratory validation-only comparison after test diagnosis. No new test predictions."""
from final_retrieval import (ROOT, MANIFEST, np, pd, sha, read, check, load_split, load_model,
                             exact_log_scores, history_scores, top_indices, group_recall)
from stage3_common import setup,dump
from evaluation import evaluate_recommendation, scored_ranking

BASE = ROOT/'reports/final_evaluation'
DEST = ROOT/'reports/error_analysis'


def swap_candidates(scores,seen,top):
    """Best never-purchased item and its gap to rank 20. A list already containing one is unchanged."""
    if any(i not in seen for i in top):
        return None, float('inf')
    remaining = scores.copy()
    remaining[list(seen)] = -np.inf
    if not np.isfinite(remaining).any():
        return None, float('inf')
    candidate = int(remaining.argmax())
    return candidate,float(scores[top[-1]]-remaining[candidate])


def main():
    plan = read(BASE/'frozen_protocol.json')
    check(sha(MANIFEST)==read(BASE/'selection.json')['checkpoints_sha256'],'Model selection changed')
    for ckpt in plan['checkpoints'].values():
        check(sha(ROOT/ckpt['path'])==ckpt['sha256'],'Weights changed')
    device = setup()
    products, rows, truth, _, inputs = load_split('validation')
    params = plan['params']['semantic']
    joint = exact_log_scores(load_model('semantic',products,device),rows,device).astype('float64')
    scores = history_scores(rows,len(products),params['decay']) + params['weight']*joint
    original = top_indices(scores)
    proposals=[]
    for r,s,top in zip(rows,scores,original):
        seen = {i-1 for b in r['full'] for i in b if i}
        proposals.append(swap_candidates(s,seen,top))
    choices = [('none',-1),('gap_0.05',.05),('gap_0.10',.10),('gap_0.20',.20),
               ('gap_0.30',.30),('gap_0.50',.50),('always',float('inf'))]
    catalog=set(products)
    details=[]
    for name,limit in choices:
        preds={}
        swaps=gains=losses=0
        for row,top,(candidate,gap) in zip(rows,original,proposals):
            key=row['sample_id']
            ids=[products[i] for i in top]
            if candidate is not None and gap<=limit:
                new,old = products[candidate],ids[-1]
                if truth[key]&catalog:
                    swaps+=1
                    gains+=int(new in truth[key] and old not in truth[key])
                    losses+=int(old in truth[key] and new not in truth[key])
                ids[-1]=new
            preds[key]=scored_ranking(ids)
        vals=evaluate_recommendation(truth,preds,catalog)['metrics']
        group=group_recall(truth,preds,products,rows)
        details.append(dict(policy=name,eligible_swaps=swaps,gains=gains,losses=losses,**vals,**group))
        print(details[-1],flush=True)
    old=pd.read_csv(BASE/'validation_slots.csv').set_index('minimum')
    for row,minimum in [(details[0],0),(details[-1],1)]:
        for key in old.columns:
            check(abs(row[key]-old.loc[minimum,key])<1e-12,'Failed to reproduce validation reference')
    check(all(r['ndcg_at_10']==details[0]['ndcg_at_10'] for r in details),'Changed top ten')
    DEST.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(details).to_csv(DEST/'validation_gap.csv',index=False)
    dump(DEST/'validation_gap.json',dict(split='validation',post_hoc=True,inputs=inputs,
         rule='Only swap when all 20 items are repeats and the score gap from rank 20 to the best unseen item is at or below the threshold.',
         original_policies_reproduced=True,script_sha256=sha(ROOT/'scripts/check_adaptive_slot.py'),
         note='Exploratory sensitivity analysis only. No independent estimate or change to the test protocol.'))


if __name__=='__main__':
    main()
