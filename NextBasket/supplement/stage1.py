"""Rebuild A3 and three controls and preserve every validation ranking."""
from collections import Counter
from pathlib import Path
import json
import platform
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DEST = HERE/'stage1'
BASE = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parent
sys.path.insert(0,str(BASE/'scripts'))
from final_retrieval import (ROOT, load_split, load_model, frequency_ranking,
                             repurchase_ranking, torch, collate, read, sha, MANIFEST, np, pd)
from evaluation import evaluate_recommendation, scored_ranking, write_predictions, read_predictions

METHODS = ('repurchase_popularity','repurchase_sasrec','repurchase_semantic_beam50',
           'recent20_frequency','recent20_decay_id_tie','recent20_decay_popularity_tie')

def fill(first, candidates, k=20):
    result = list(dict.fromkeys(first))[:k]
    for item in candidates:
        if len(result)==k:
            break
        if item not in result:
            result.append(item)
    if len(result)!=k:
        raise ValueError('Not enough distinct candidates')
    return result

def recent_orders(history,counts,popular,k=20):
    recent,decay=Counter(),Counter()
    for age,basket in enumerate(reversed(history[-20:])):
        for item in set(basket):
            recent[item]+=1
            decay[item]+=0.9**age
    orders=(frequency_ranking(recent),frequency_ranking(decay),
            sorted(decay,key=lambda p:(-decay[p],-counts[p],p)))
    return [fill(order,popular,k) for order in orders]

def main():
    assert ROOT==BASE and DEST!=BASE
    DEST.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    device=torch.device('cpu')
    meta=read(MANIFEST)
    assert meta==read(HERE.parent/'reports/stage3/validation_training/verified_checkpoints.json')
    assert meta['split']=='validation'
    for name,digest in meta['files_sha256'].items():
        assert sha(BASE/name)==digest,name
    catalog,rows,truth,counts,inputs=load_split('validation')
    universe=set(catalog)
    popular=frequency_ranking(counts)
    preds={name:{} for name in METHODS}
    seen={}
    short=[]
    for row in rows:
        key=row['sample_id']
        hist=[[catalog[i-1] for i in t if i] for t in row['full']]
        rank,freq=repurchase_ranking(hist,universe,popular,20)
        seen[key]=frequency_ranking(freq)
        assert fill(seen[key],popular)==rank
        preds[METHODS[0]][key]=scored_ranking(rank)
        if len(freq)<20:
            short.append(row)
        else:
            for name in METHODS[1:3]:
                preds[name][key]=scored_ranking(rank)
        for name,ids in zip(METHODS[3:],recent_orders(hist,counts,popular)):
            preds[name][key]=scored_ranking(ids)
    for method,model_name in zip(METHODS[1:3],('sasrec','semantic')):
        model=load_model(model_name,catalog,device)
        with torch.inference_mode():
            for start in range(0,len(short),16):
                group=short[start:start+16]
                h=collate(group,device)['history']
                if model_name=='sasrec':
                    ids=torch.argsort(model.scores(*h),descending=True,stable=True)+1
                else:
                    ids,_=model.generate(h,beam_width=50)
                for row,indices in zip(group,ids.tolist()):
                    key=row['sample_id']
                    rank=fill(seen[key],(catalog[i-1] for i in indices))
                    preds[method][key]=scored_ranking(rank)
        del model
    previous=pd.read_csv(HERE/'reference/validation_comparison.csv').set_index('method')
    fingerprints={}
    for method,data in preds.items():
        path=DEST/(method+'.jsonl')
        write_predictions(path,'recommendation','validation',method,data)
        _,reloaded=read_predictions(path,'recommendation','validation',method)
        assert reloaded==data
        result=evaluate_recommendation(truth,reloaded,universe)
        assert result['population']['short_predictions_all']==0
        for metric,value in result['metrics'].items():
            assert abs(value-previous.loc[method,metric])<1e-10,(method,metric,value)
        fingerprints[path.name]=sha(path)
        print(method,result['metrics'])
    info=dict(scope='Validation only. Full repurchase order, popularity or model completion.',
              command='python -B supplement/stage1.py',base_git_commit='5cfb2f91ca2b7183ac88b316c3fcc3c5c13c6b59',
              history='Full ordered history for repurchase. Neural inputs and recent controls use last 20.',
              controls='Personal basket frequency or summed 0.9**age. Ties by ID or training frequency then ID. Popularity fallback.',
              checkpoints=meta['checkpoints'],inputs=inputs,manifest_sha256=sha(MANIFEST),
              comparisons_passed=6,output_sha256=fingerprints,script_sha256=sha(Path(__file__)),
              fill_candidates=len(short),device='cpu',beam_width=50,model_seed=650,
              python=platform.python_version(),torch=torch.__version__,pandas=pd.__version__,numpy=np.__version__)
    (DEST/'build.json').write_text(json.dumps(info,indent=2),encoding='utf8')

if __name__=='__main__':
    main()
