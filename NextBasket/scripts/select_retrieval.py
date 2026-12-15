"""Tune additional history-aware retrieval on validation only. Does not open test samples."""
from final_retrieval import (CFG, DATA, K, MANIFEST, ROOT, OUT, REPORT, np, pd, sha, read, check,
                             load_split, load_model, exact_log_scores, history_scores, top_indices,
                             catalog_predictions, group_recall)
from stage3_common import setup, dump
from evaluation import read_predictions, evaluate_recommendation

DEST = ROOT/'reports/final_evaluation'
DECAYS = [1.0, 0.9, 0.75, 0.5]
WEIGHTS = [0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]


def labels(products, rows, truth):
    lookup = {p:j for j,p in enumerate(products)}
    relevant = np.zeros((len(rows),len(products)), dtype=bool)
    for j,r in enumerate(rows):
        relevant[j,[lookup[p] for p in truth[r['sample_id']] if p in lookup]] = True
    return relevant


def metrics(scores, relevant):
    """Compact validation grid evaluation. Winning rows also pass through the shared evaluator."""
    ids = top_indices(scores)
    n = relevant.sum(axis=1)
    keep = n>0
    hits = np.take_along_axis(relevant,ids,axis=1)[keep]
    discount = 1/np.log2(np.arange(2,12))
    norm = discount.cumsum()[np.minimum(10,n[keep])-1]
    return dict(ndcg_at_10=float(((hits[:,:10]*discount).sum(axis=1)/norm).mean()),
                recall_at_20=float((hits.sum(axis=1)/n[keep]).mean()),
                hit_rate_at_20=float(hits.any(axis=1).mean()),
                catalog_coverage_at_20=len(np.unique(ids[keep]))/scores.shape[1])


def tune(source, scores, rows, products, relevant, truth):
    grid = []
    # Each score uses history log-counts plus a weighted model log probability.
    for decay in DECAYS:
        history = history_scores(rows,len(products),decay)
        for weight in WEIGHTS:
            values = history + weight*scores
            grid.append(dict(source=source,decay=decay,weight=weight,**metrics(values,relevant)))
    best = max(grid,key=lambda p:p['ndcg_at_10'])
    print('Selected using validation',best,flush=True)
    selected = {k:best[k] for k in ('decay','weight')}
    mixed = history_scores(rows,len(products),best['decay']) + best['weight']*scores
    pred = catalog_predictions(mixed,rows,products)
    result = evaluate_recommendation(truth,pred,set(products))
    check(all(abs(best[k]-v)<1e-12 for k,v in result['metrics'].items()), 'Grid evaluation mismatch')
    return grid, selected, pred


def main():
    if (DEST/'test_metrics.csv').exists():
        raise RuntimeError('Test metrics already exist. Keep the recorded selection unchanged.')
    products,rows,truth,counts,inputs = load_split('validation')
    device = setup()
    relevant = labels(products,rows,truth)
    validation = read(MANIFEST)
    for path,digest in validation['files_sha256'].items():
        check(sha(ROOT/path)==digest, f'Modified input {path}')
    diagnostics = []
    def measure(name,predictions):
        values = evaluate_recommendation(truth,predictions,set(products))['metrics']
        groups = group_recall(truth,predictions,products,rows)
        diagnostics.append(dict(method=name,**values,**groups))
        print(name,values,groups,flush=True)
    for stage,name in [('stage2','repurchase'),('stage3','sasrec'),('stage3','semantic'),('stage3','random')]:
        path = ROOT/'outputs'/stage/f'recommendation_{name}_validation.jsonl'
        _,predictions = read_predictions(path,'recommendation','validation',name)
        measure('permuted' if name=='random' else name,predictions)
    all_grid, choices = [], {}
    for source in ('popularity','semantic'):
        if source=='popularity':
            scores = np.log(np.array([counts[p] for p in products],dtype=np.float64))
        else:
            model = load_model(source,products,device)
            scores = exact_log_scores(model,rows,device).astype(np.float64)
            measure('exact_semantic',catalog_predictions(scores,rows,products))
        grid,choice,pred = tune(source,scores,rows,products,relevant,truth)
        choices[source] = choice
        all_grid.extend(grid)
        measure('history_'+source,pred)
    DEST.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(all_grid).to_csv(DEST/'validation_grid.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(DEST/'validation_diagnostics.csv',index=False)
    dump(DEST/'selection.json', dict(split='validation', inputs=inputs, checkpoints_sha256=sha(MANIFEST),
         history=CFG['history_baskets'], decays=DECAYS, weights=WEIGHTS, params=choices,
         rule='Highest validation nDCG@10 per source. First grid entry wins ties. Permuted hybrid uses semantic settings.',
         score='log1p(sum(decay ** basket_age)) + weight * log(source). Popularity uses training basket counts. '
               'Generator uses full joint SID probabilities over valid codes without beam pruning.',
         seed=CFG['seed'], grid_sha256=sha(DEST/'validation_grid.csv'),
         implementation_sha256={s:sha(ROOT/'scripts'/s) for s in ['final_retrieval.py','select_retrieval.py']}))


if __name__=='__main__':
    main()
