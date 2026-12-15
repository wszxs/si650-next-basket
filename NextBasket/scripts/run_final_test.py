"""Verify the validation selection, freeze a protocol, then score the held-out period."""
import argparse
from datetime import datetime, timezone
from final_retrieval import (CFG, MANIFEST, ROOT, np, pd, read, sha, check, load_split, load_model,
                             baselines, exact_log_scores, history_scores, catalog_predictions, group_recall)
from stage3_common import dump, setup, environment
from train_stage3_recommendation import predict
from evaluation import evaluate_recommendation, write_predictions, read_predictions
from discovery_slots import variants
from select_retrieval import DEST

PRED = ROOT/'outputs/final_evaluation'
LOCK = DEST/'frozen_protocol.json'
MAIN = ['uniform','popularity','repurchase','sasrec','permuted','semantic']
EXTRA = ['repurchase20','exact_permuted','exact_semantic','history_popularity','history_permuted',
         'history_semantic','discovery']
PAIRS = [('semantic','permuted'),('semantic','sasrec'),('semantic','repurchase'),
         ('exact_semantic','semantic'),('exact_semantic','exact_permuted'),
         ('history_semantic','exact_semantic'),('history_semantic','repurchase'),
         ('history_semantic','repurchase20'),('history_semantic','history_popularity'),
         ('history_semantic','history_permuted'),('discovery','history_semantic')]


def protocol():
    selection = read(DEST/'selection.json')
    slots = read(DEST/'slots.json')
    check(selection['split']==slots['split']=='validation' and selection['history']==CFG['history_baskets'],
          'Invalid validation protocol')
    check(sha(DEST/'selection.json')==slots['selection_sha256'] and
          sha(DEST/'validation_grid.csv')==selection['grid_sha256'] and
          sha(DEST/'validation_slots.csv')==slots['slots_grid_sha256'], 'Validation outputs changed')
    check(sha(MANIFEST)==selection['checkpoints_sha256'], 'Different training manifest')
    for s,h in {**selection['implementation_sha256'],'discovery_slots.py':slots['script_sha256']}.items():
        check(sha(ROOT/'scripts'/s)==h, f'Validation implementation changed: {s}')
    meta = read(MANIFEST)
    for path,digest in meta['files_sha256'].items():
        check(sha(ROOT/path)==digest, f'Training artifact changed: {path}')
    for ckpt in meta['checkpoints'].values():
        check(sha(ROOT/ckpt['path'])==ckpt['sha256'], 'Changed weights')
    files = [ROOT/'scripts'/p for p in ['run_final_test.py','baseline_models.py','evaluation.py',
             'final_retrieval.py','discovery_slots.py','select_retrieval.py']]
    files.extend([ROOT/'data/frozen_manifest.json',ROOT/'configs/stage2.json',ROOT/'configs/stage3.json',
                  MANIFEST,DEST/'selection.json',DEST/'slots.json'])
    return dict(scope='Online Retail II test only, rolling observed histories, frozen train catalog and weights',
                main=MAIN, extra=EXTRA, primary_metric='ndcg_at_10', k=20, seed=CFG['seed'],
                checkpoints=meta['checkpoints'], params=selection['params'], minimum=slots['minimum'],
                paired_contrasts=PAIRS, bootstrap=dict(replicates=5000,seed=CFG['seed'],
                unit='customer',metrics=['ndcg_at_10','recall_at_20'],interval='percentile 95%, unadjusted'),
                hashes={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def freeze():
    check(not LOCK.exists(), 'Frozen protocol already exists')
    plan = protocol()
    plan['frozen_utc'] = datetime.now(timezone.utc).isoformat()
    dump(LOCK,plan)
    print('Frozen before test scoring',sha(LOCK),plan['params'],plan['minimum'])


def test():
    plan = read(LOCK)
    check({k:v for k,v in plan.items() if k!='frozen_utc'}==read_as_json(protocol()),'Protocol mismatch')
    check(not (DEST/'test_metrics.csv').exists(),'Results already saved. Use verify_final_test.py to recompute.')
    device = setup()
    check(device.type=='cuda','Use the CUDA validation environment')
    products,rows,truth,counts,inputs = load_split('test')
    catalog = set(products)
    PRED.mkdir(exist_ok=True,parents=True)
    sample_dir = DEST/'per_sample'
    sample_dir.mkdir(exist_ok=True)
    records, hashes = {}, {}
    print('Test baskets',len(rows),'catalog',len(products),flush=True)

    def publish(name, predictions):
        check(name not in records and name in MAIN+EXTRA,'Unexpected method')
        path = PRED/f'{name}.jsonl'
        write_predictions(path,'recommendation','test',name,predictions)
        _,saved = read_predictions(path,'recommendation','test',name)
        result = evaluate_recommendation(truth,saved,catalog)
        pop = result['population']
        check(all(x['ranking_length']==20 for x in result['per_sample']), 'Incomplete recommendation list')
        per = pd.DataFrame(result['per_sample'])
        csv = sample_dir/f'{name}.csv'
        per.to_csv(csv,index=False)
        groups = group_recall(truth,saved,products,rows)
        records[name] = dict(method=name,split='test',section='main' if name in MAIN else 'additional',
                             **result['metrics'],**groups,unique_products=pop['unique_recommended_products_at_20'],
                             all_baskets=pop['samples_total'], eligible_baskets=pop['samples_eligible'])
        for f in (path,csv):
            hashes[f.relative_to(ROOT).as_posix()] = sha(f)
        print(name,result['metrics'],groups,flush=True)

    for name,pred in baselines(products,rows,counts):
        publish(name,pred)
    params = plan['params']['popularity']
    prior = np.log(np.array([counts[p] for p in products],dtype=np.float64))
    pop_scores = history_scores(rows,len(products),params['decay']) + params['weight']*prior
    publish('history_popularity',catalog_predictions(pop_scores,rows,products))
    del pop_scores,pred
    params = plan['params']['semantic']
    history = history_scores(rows,len(products),params['decay'])
    for name in ('sasrec','permuted','semantic'):
        key = 'random' if name=='permuted' else name
        model = load_model(key,products,device)
        raw,_ = predict(model,key,rows,products,device)
        publish(name,raw)
        del raw
        if name!='sasrec':
            scores = exact_log_scores(model,rows,device).astype(np.float64)
            publish('exact_'+name,catalog_predictions(scores,rows,products))
            mixed = history + params['weight']*scores
            publish('history_'+name,catalog_predictions(mixed,rows,products))
            if name=='semantic':
                for _,pred in variants(rows,products,scores,mixed,[plan['minimum']]):
                    publish('discovery',pred)
            del scores,mixed
        del model
    check(set(records)==set(MAIN+EXTRA),'Some experiments missing')
    table = pd.DataFrame([records[m] for m in MAIN+EXTRA])
    table.to_csv(DEST/'test_metrics.csv',index=False)
    dump(DEST/'test_run.json',dict(protocol_sha256=sha(LOCK),inputs=inputs,environment=environment(),
         finished_utc=datetime.now(timezone.utc).isoformat(),files=hashes,
         metrics_sha256=sha(DEST/'test_metrics.csv')))


def read_as_json(data):
    # Normalize tuples to arrays when comparing the persisted protocol.
    import json
    return json.loads(json.dumps(data))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','test'])
    args = parser.parse_args()
    freeze() if args.action=='freeze' else test()
