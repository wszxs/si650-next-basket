"""Fixed validation replay of the existing full-catalog formula. No tuning."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from stage3_common import setup,torch
from final_retrieval import (exact_log_scores,history_scores,load_model,load_split,
                             catalog_predictions,MANIFEST)
from evaluation import write_predictions
from measures import *

DEST=HERE/'stage1'/'fusion'
def main():
    source=ROOT/'reports/final_evaluation'
    selection=read(source/'selection.json')
    assert sha(MANIFEST)==selection['checkpoints_sha256']
    assert selection['split']=='validation' and selection['seed']==650 and selection['history']==20
    assert selection['params']['semantic']==selection['params']['popularity']=={'decay':.9,'weight':.1}
    for script,h in selection['implementation_sha256'].items():
        assert sha(ROOT/'scripts'/script)==h
    device=setup()
    assert device.type=='cuda'
    products,rows,truth,counts,inputs=load_split('validation')
    assert inputs==selection['inputs']
    reference=pd.read_csv(source/'validation_diagnostics.csv').set_index('method')
    history=history_scores(rows,len(products),.9)
    hashes={}
    def output(name,scores):
        path=DEST/(name+'.jsonl')
        predictions=catalog_predictions(scores,rows,products)
        write_predictions(path,'recommendation','validation',name,predictions)
        hashes[name]=sha(path)
        print('Saved',name)
    output('history_popularity',history+.1*np.log(np.array([counts[p] for p in products],dtype=np.float64)))
    for model,key in [('semantic','semantic'),('random','permuted')]:
        net=load_model(model,products,device)
        source_scores=exact_log_scores(net,rows,device).astype(np.float64)
        output('exact_'+key,source_scores)
        output('history_'+key,history+.1*source_scores)
        del net,source_scores
        torch.cuda.empty_cache()
    del history,rows,truth
    data=targets()
    summary=[]
    frames={}
    for name in hashes:
        path=DEST/(name+'.jsonl')
        frame,_=score(data,path,name)
        frames[name]=frame
        row=summarize(frame)
        if name in reference.index:
            for k in ACCURACY+['catalog_coverage_at_20','repeat_recall20','explore_recall20']:
                ref={'repeat_recall20':'repeat_recall_at_20','explore_recall20':'new_to_user_recall_at_20'}.get(k,k)
                assert abs(row[k]-reference.loc[name,ref])<1e-10,(name,k,row[k],reference.loc[name,ref])
        summary.append(dict(method=name,**row))
    intervals=[]
    for first,second in [('history_semantic','history_permuted'),('history_semantic','history_popularity'),
                         ('exact_semantic','exact_permuted')]:
        for r in paired(frames[first],frames[second]):
            intervals.append(dict(method=first,reference=second,**r))
    save(DEST/'summary.csv',pd.DataFrame(summary))
    save(DEST/'paired.csv',pd.DataFrame(intervals))
    write(DEST/'checks.json',dict(split='validation',passed=True,seed=650,decay=.9,weight=.1,
         note='Previous selection held fixed across semantic, permuted and popularity. No new grid search.',
         command='python -B supplement/fusion.py',selection_sha256=sha(source/'selection.json'),
         source_checks=['history_popularity','history_semantic','exact_semantic'],
         script_sha256=sha(Path(__file__)),prediction_sha256=hashes,inputs=inputs))
    print('Validation replay verified')

if __name__=='__main__':
    main()
