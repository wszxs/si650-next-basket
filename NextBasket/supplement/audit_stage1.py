"""Rescore original top 20 lists and A3. Use the same customer draws for each pair."""
from measures import *

def check_archive():
    archive=read(ROOT/'reports/stage3/validation_training/verified_checkpoints.json')
    for f,digest in archive['files_sha256'].items():
        assert sha(ROOT/f)==digest,f
    for record in archive['inputs']+list(archive['checkpoints'].values()):
        assert sha(ROOT/record['path'])==record['sha256']
    return archive

def main():
    archive=check_archive()
    inputs=targets()
    assert len(inputs[0])==4226
    raw=HERE/'stage1'
    build=read(raw/'build.json')
    assert sha(HERE/'stage1.py')==build['script_sha256']
    assert build['checkpoints']==archive['checkpoints']
    assert build['manifest_sha256']==sha(ROOT/'reports/stage3/validation_training/verified_checkpoints.json')
    original={'uniform':(2,'random'),'popularity':(2,'popularity'),'repurchase':(2,'repurchase'),
              'sasrec':(3,'sasrec'),'semantic':(3,'semantic'),'permuted':(3,'random')}
    methods={}
    for method,(stage,name) in original.items():
        file=ROOT/f'outputs/stage{stage}/recommendation_{name}_validation.jsonl'
        ref=ROOT/f'reports/stage{stage}'/(('recommendation_' if stage==2 else '')+name+'_metrics.json')
        methods[method]=(file,name,read(ref))
    for filename,digest in build['output_sha256'].items():
        assert sha(raw/filename)==digest
        name=Path(filename).stem
        methods[name]=(raw/filename,name,None)
    rows,by_group,frames,changes,intervals=[],[],{ },[],[]
    for method,(file,name,ref) in methods.items():
        frame,result=score(inputs,file,name,ref)
        frames[method]=frame
        rows.append(dict(method=method,**summarize(frame)))
        for group,sub in frame.groupby('repeat_share_bin'):
            by_group.append(dict(method=method,repeat_share_bin=group,**summarize(sub)))
        if ref is None:
            save(raw/(name+'_per_sample.csv'),pd.DataFrame(result['per_sample']))
            save(raw/(name+'_eligible.csv'),frame.drop(columns=['top','user']).reset_index())
        print('Rescored',method,rows[-1]['ndcg_at_10'])
    ref=frames['repurchase']
    assert frames['repurchase_popularity'].equals(ref)
    assert (ref.seen_items<20).sum()==358 and (ref.seen_items<10).sum()==151
    assert ref.user.nunique()==1713
    prior=pd.read_csv(OLD/'validation_comparison.csv').set_index('method')
    for method in list(methods)[len(original)+1:]:
        frame=frames[method]
        for group,mask in [('all',ref.seen_items>=0),('seen_lt_20',ref.seen_items<20)]:
            a,b=frame[mask],ref[mask]
            if group!='all' and method.startswith('recent20'):
                continue
            if method.startswith('repurchase_'):
                for n,l,r in zip(b.seen_items,a.top,b.top):
                    assert l[:n]==r[:n]
                assert np.allclose(a.repeat_slot_ratio,b.repeat_slot_ratio)
                assert a.repeat_recall20.equals(b.repeat_recall20)
                changes.append(dict(method=method,group=group,
                    changed_top10=sum(x[:10]!=y[:10] for x,y in zip(a.top,b.top)),
                    changed_top20=sum(x!=y for x,y in zip(a.top,b.top)),
                    gained_new_hit=int(((a.explore_hr20==1)&(b.explore_hr20==0)).sum()),
                    lost_new_hit=int(((a.explore_hr20==0)&(b.explore_hr20==1)).sum()),
                    **summarize(a)))
            for rec in paired(a,b):
                intervals.append(dict(method=method,reference='repurchase',group=group,**rec))
                metric=rec['metric']
                if group=='all' and metric in ACCURACY[:2]:
                    key=metric.replace('_at_','')
                    for label,field in [('delta','minus_repurchase'),('low','delta_ci_low'),('high','delta_ci_high')]:
                        assert abs(prior.loc[method,key+'_'+field]-rec[label])<1e-10
    for baseline in ('permuted','sasrec','repurchase'):
        for rec in paired(frames['semantic'],frames[baseline]):
            intervals.append(dict(method='semantic',reference=baseline,group='all',**rec))
    rows=pd.DataFrame(rows)
    bins=pd.DataFrame(by_group)
    new_prefix=pd.DataFrame(prefix(inputs,frames['semantic'],frames['permuted'],650))
    for source,now,keys,cols in [
        ('repurchase_discovery',pd.concat([rows.assign(repeat_share_bin='all'),bins]),['method','repeat_share_bin'],
         DISCOVERY+['baskets','baskets_with_new','baskets_hitting_new','baskets_with_repeat']),
        ('common_miss_prefix',new_prefix,['method'],list(new_prefix.columns)[2:])]:
        previous=pd.read_csv(OLD/'revised'/(source+'.csv')).query("split=='validation'").set_index(keys)
        np.testing.assert_allclose(now.set_index(keys).loc[previous.index,cols],previous[cols],atol=1e-9,rtol=0,equal_nan=True)
    for name,df in [('summary',rows),('repeat_bins',bins),('paired',pd.DataFrame(intervals)),
                    ('fill_impact',pd.DataFrame(changes)),('common_misses',new_prefix)]:
        save(raw/(name+'.csv'),df)
    write(raw/'checks.json',dict(passed=True,split='validation',methods_rescored=len(methods),
        original_files_checked=len(archive['files_sha256']),predictions_per_method=len(inputs[1]),
        eligible=len(ref),customers=ref.user.nunique(),previous_summary_and_intervals_match=True,
        repeat_order_and_recall_unchanged=True,previous_bins_and_prefix_counts_match=True,
        bootstrap=dict(unit='customer',draws=5000,seed=650,interval='unadjusted paired percentile 95%'),
        scripts={p.name:sha(p) for p in (HERE/'measures.py',HERE/'audit_stage1.py')},
        derived_csv={p.name:sha(p) for p in raw.glob('*.csv')}))
    print('Stage 1 checks passed')

if __name__=='__main__':
    main()
