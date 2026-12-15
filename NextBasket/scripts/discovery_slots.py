"""Optional validation-only choice of minimum new-to-customer slots below rank ten."""
from final_retrieval import (ROOT, MANIFEST, np, pd, sha, read, check, load_split, load_model, exact_log_scores,
                             history_scores, top_indices, group_recall)
from stage3_common import setup, dump
from evaluation import scored_ranking, evaluate_recommendation
from select_retrieval import DEST


def reserve(ranking, new_items, seen, minimum):
    """Protect ranks 1-10, replace the lowest ranked repeats with the top remaining novel items."""
    check(0 <= minimum <= 10 and len(ranking)==20, 'Invalid slot count or ranking')
    missing = max(0,minimum-sum(p not in seen for p in ranking))
    replace = [j for j in range(19,9,-1) if ranking[j] in seen][:missing]
    keep = [p for j,p in enumerate(ranking) if j not in replace]
    add = [p for p in new_items if p not in seen and p not in ranking][:len(replace)]
    check(len(add)==len(replace), 'Not enough unseen candidates')
    return keep+add


def variants(rows, products, semantic, hybrid, options):
    # Catalog is sorted lexicographically. Unknown ID 0 is never retrieved.
    original = top_indices(hybrid)
    unseen = semantic.copy()
    seen_sets = []
    for j,row in enumerate(rows):
        seen = {idx-1 for basket in row['full'] for idx in basket if idx}
        unseen[j,list(seen)] = -1e10
        seen_sets.append(seen)
    new = top_indices(unseen)
    for minimum in options:
        predictions = {}
        for row,ranking,novel,seen in zip(rows,original,new,seen_sets):
            ids = reserve(ranking.tolist(),novel.tolist(),seen,minimum)
            predictions[row['sample_id']] = scored_ranking([products[i] for i in ids])
        yield minimum,predictions


def main():
    check(not (DEST/'test_metrics.csv').exists(),'Selection is closed')
    selection = read(DEST/'selection.json')
    check(sha(MANIFEST)==selection['checkpoints_sha256'],'Changed models')
    products,rows,truth,_,inputs = load_split('validation')
    check(inputs==selection['inputs'],'Different validation set')
    device = setup()
    semantic = exact_log_scores(load_model('semantic',products,device),rows,device).astype(np.float64)
    p = selection['params']['semantic']
    hybrid = history_scores(rows,len(products),p['decay']) + p['weight']*semantic
    results = []
    for minimum,pred in variants(rows,products,semantic,hybrid,[0,1,2,3,4]):
        vals = evaluate_recommendation(truth,pred,set(products))['metrics']
        groups = group_recall(truth,pred,products,rows)
        results.append(dict(minimum=minimum,**vals,**groups))
        print(results[-1],flush=True)
    base = results[0]
    check(all(x['ndcg_at_10']==base['ndcg_at_10'] for x in results),'Protected top ten changed')
    eligible = [x for x in results if x['recall_at_20']>=base['recall_at_20']-0.01]
    chosen = max(eligible,key=lambda x:x['new_to_user_recall_at_20'])
    pd.DataFrame(results).to_csv(DEST/'validation_slots.csv',index=False)
    dump(DEST/'slots.json', dict(split='validation',minimum=chosen['minimum'],
        rule='Protect top ten. Maximize validation new-to-user recall with at most 0.01 absolute overall recall loss vs history_semantic. Prefer fewer slots on ties.',
        selection_sha256=sha(DEST/'selection.json'), script_sha256=sha(ROOT/'scripts/discovery_slots.py'),
        slots_grid_sha256=sha(DEST/'validation_slots.csv')))


if __name__=='__main__':
    main()
