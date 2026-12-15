"""Audit group partitions, swaps and illustrative score decompositions from frozen files."""
import json
from analyze_final_errors import (ROOT, BASE, OUTPUT, DEST, CASES, HYBRID, check, read, save, digest,
                                  pd,canonical_ranking)


def main():
    audit=read(DEST/'audit.json')
    for name,h in audit['source_sha256'].items():
        check(digest(ROOT/name)==h, f'Changed source {name}')
    check(audit['script_sha256']==digest(ROOT/'scripts/analyze_final_errors.py'),'Analysis changed')
    agg=pd.read_csv(DEST/'repeat_discovery.csv').set_index('method')
    ref=pd.read_csv(BASE/'test_metrics.csv').set_index('method')
    sub=pd.read_csv(DEST/'subgroups.csv')
    miss=pd.read_csv(DEST/'misses.csv').set_index('method')
    checks=read(BASE/'verification.json')
    for method,row in agg.iterrows():
        for _,g in sub[sub.method==method].groupby('dimension'):
            for col in ['baskets','zero_hits','with_new','with_repeat','new_hits','repeat_hits']:
                check(g[col].sum()==row[col],f'Partition mismatch {method} {col}')
            for col,weights in [('ndcg_at_10','baskets'),('recall_at_20','baskets'),
                                ('repeat_recall_at_20','with_repeat'),('new_to_user_recall_at_20','with_new')]:
                value=(g[col].fillna(0)*g[weights]).sum()/g[weights].sum()
                check(abs(value-ref.loc[method,col])<1e-12,f'Subgroup mismatch {col}')
        check(miss.loc[method,'older_than_window_hits']+miss.loc[method,'in_window_hits']==row.repeat_hits,
              'Disjoint windows fail to sum')
        for key,group in [('repeat','repeat'),('new','new_to_user')]:
            check(miss.loc[method,key+'_missed']+row[key+'_hits']==checks[group]['occurrences'],'Missing targets')
    check(agg.loc[HYBRID,'all_repeat_lists']==audit['eligible']-audit['quota']['unchanged'],'Swap count')
    grid=pd.read_csv(DEST/'group_differences.csv')
    for r in grid.itertuples():
        check(abs(ref.loc[r.method,r.metric]-ref.loc[r.reference,r.metric]-r.delta)<1e-12,'Incorrect pair')
    cases=read(DEST/'case_rankings.json')
    index={r['case']:r for r in cases}
    items=pd.read_csv(DEST/'case_items.csv',dtype={'product_id':str})
    universe={v['product_id'] for v in read(ROOT/'outputs/stage3/product_code_mapping.json')}
    sources={}
    for method in ref.index:
        with (OUTPUT/f'{method}.jsonl').open(encoding='utf-8') as f:
            selected={r['sample_id']:r['items'] for r in map(json.loads,f) if r['sample_id'] in CASES.values()}
        for label,key in CASES.items():
            check(canonical_ranking(selected[key],universe)==index[label]['rankings'][method],'Case rank error')
        sources[method]={label:{p['product_id']:p['score'] for p in selected[key]} for label,key in CASES.items()}
    weight=read(BASE/'selection.json')['params']['semantic']['weight']
    cases_out=[]
    for tag,pid in [('A1','85099C'),('A2','85099B'),('B','22384'),('C','21212')]:
        item=items[(items['case']==tag)&(items.product_id==pid)].iloc[0]
        base=sources['exact_semantic'][tag][pid]
        bonus=item.history_bonus
        hybrid=bonus+base*weight
        cutoff=min(sources[HYBRID][tag].values())
        stored=sources[HYBRID][tag].get(pid)
        check((stored is None and hybrid<cutoff) or
              (stored is not None and abs(hybrid-stored)<1e-10),'Inconsistent score trace')
        cases_out.append(dict(case=tag,product_id=pid,history_bonus=bonus,log_probability=base,weight=weight,
                              weighted_log_probability=base*weight,combined=hybrid,rank20_cutoff=cutoff,
                              in_hybrid_top20=stored is not None))
    pd.DataFrame(cases_out).to_csv(DEST/'score_trace.csv',index=False)
    for probe,script in [('gap','check_adaptive_slot.py'),('older','check_older_history.py')]:
        meta=read(DEST/f'validation_{probe}.json')
        check(meta['split']=='validation' and meta['post_hoc'] and meta['script_sha256']==digest(ROOT/'scripts'/script),
              'Wrong exploratory result')
    print('Verified',len(agg),'methods,',len(sub),'subgroups,',len(grid),'differences,',len(cases),'cases')
    print(pd.DataFrame(cases_out).to_string(index=False))


if __name__=='__main__':
    main()
