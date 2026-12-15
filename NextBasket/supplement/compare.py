"""Validation-only A2, A4 and SID diagnostic tables from independently checked rankings."""
from measures import *
import argparse

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--a2-only',action='store_true')
    args=parser.parse_args()
    audit=OUT/('verified_a2.json' if args.a2_only else 'verified_grid.json')
    verification=read(audit)
    assert verification['passed'] and verification['checks']==(5 if args.a2_only else 11)
    inputs=targets()
    assert len(inputs[0])==4226
    frames={}
    results=[]
    curves=[]
    for rec in verification['runs']:
        file=ROOT/rec['predictions']
        m=ROOT/rec['metrics']
        assert rec['prediction_sha256']==sha(file) and rec['metrics_sha256']==sha(m)
        report=read(m)
        name=rec['model']
        model='permuted' if name=='random' else name
        width=rec['history_limit']
        seed=rec['seed']
        frame,_=score(inputs,file,name,report)
        frames[model,width,seed]=frame
        key=dict(model=model,history_limit=width,seed=seed)
        curve=m.parent/(name+'_learning_curve.json')
        assert rec['curve_sha256']==sha(curve)
        points=read(curve)
        for p in points:
            curves.append(dict(**key,selected=p['epoch']==report['best_epoch'],
                               timing_outlier=p['training_seconds']>600,**p))
        results.append(dict(**key,**summarize(frame),best_epoch=rec['best_epoch'],
                            raw_training_seconds=report['training_seconds'],validation_seconds=report['validation_seconds_all_epochs'],
                            timing_outlier=any(p['training_seconds']>600 for p in points),
                            skipped_amp_steps=rec['amp_skipped_steps'],parameters=rec['parameters']))
        save(HERE/'eligible'/f"{rec['tag']}_{model}.csv",frame.drop(columns=['user','top']).reset_index())
    table=pd.DataFrame(results)
    rows=[]
    groups=[]
    for model in ('sasrec','semantic'):
        short=frames[model,5,650]
        full=frames[model,20,650]
        h=full.history
        for name,mask in [('all',h>=1),('gt5',h>5),('le5',h<=5)]:
            a,b=short[mask],full[mask]
            for width,df in [(5,a),(20,b)]:
                groups.append(dict(model=model,group=name,history_limit=width,seed=650,**summarize(df)))
            for r in paired(a,b):
                rows.append(dict(model=model,group=name,seed=650,**r))
    a2=pd.DataFrame(rows)
    save(OUT/'a2_windows.csv',pd.DataFrame(groups))
    save(OUT/'a2_5_minus_20.csv',a2)
    print(a2[a2.metric.isin(ACCURACY[:2])].round(6).to_string(index=False))
    if args.a2_only:
        return
    save(OUT/'neural_validation.csv',table)
    save(OUT/'learning_curves.csv',pd.DataFrame(curves))
    pairs,diagnostics=[],[]
    for seed in [650,651,652]:
        sem=frames['semantic',20,seed]
        perm=frames['permuted',20,seed]
        diagnostics.extend(prefix(inputs,sem,perm,seed))
        for other in ['permuted','sasrec']:
            ref=frames[other,20,seed]
            for point in paired(sem,ref):
                pairs.append(dict(comparison='semantic_minus_'+other,seed=seed,**point))
    save(OUT/'a4_paired.csv',pd.DataFrame(pairs))
    save(OUT/'a4_common_misses.csv',pd.DataFrame(diagnostics))
    tab=table[table.history_limit==20].set_index(['model','seed'])[TOTALS]
    groups={k:tab.loc[k].sort_index() for k in ('sasrec','semantic','permuted')}
    for other in ('permuted','sasrec'):
        groups['semantic_minus_'+other]=groups['semantic']-groups[other]
    rows=[]
    for name,data in groups.items():
        assert list(data.index)==[650,651,652]
        for metric,x in data.items():
            rows.append(dict(method=name,metric=metric,seed650=x[650],seed651=x[651],seed652=x[652],
                             mean=x.mean(),sample_sd=x.std(ddof=1)))
    stats=pd.DataFrame(rows)
    save(OUT/'a4_seeds.csv',stats)
    print(stats[stats.metric.isin(ACCURACY[:2])].round(6).to_string(index=False))
    write(OUT/'comparison.json',dict(split='validation',runs=len(table),total_epochs=len(curves),
          a2_difference='5 minus 20 baskets, seed 650, identical data, padding and encoder size',
          a4='Sample SD across three training seeds with codes and permutation fixed, 20 baskets',
          intervals='Paired 95% percentile by customer, 5000 resamples with seed 650 per comparison, unadjusted',
          reference_for_repeat='all earlier baskets, regardless of input window',
          audit_sha256=sha(audit),analysis_sha256=sha(Path(__file__)),measures_sha256=sha(HERE/'measures.py'),
          derived={p.name:sha(p) for p in OUT.glob('*.csv')}))

if __name__=='__main__':
    main()
