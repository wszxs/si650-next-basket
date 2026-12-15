"""Verify all saved test lists from disk, then bootstrap paired differences by customer."""
from final_retrieval import ROOT, DATA, np, pd, sha, read, check, load_split
from stage3_common import dump
from evaluation import read_predictions, evaluate_recommendation, canonical_ranking
from run_final_test import DEST, PRED, LOCK, protocol, read_as_json


def compare(scores, customers, plan, summary):
    """Preserve basket-macro weighting and correlation within each customer's sequence."""
    options = plan['bootstrap']
    unique, index = np.unique(customers,return_inverse=True)
    sizes = np.bincount(index)
    contrasts, columns = [], []
    for a,b in plan['paired_contrasts']:
        for key in options['metrics']:
            d = scores[a][key].to_numpy() - scores[b][key].to_numpy()
            gap = summary.loc[a,key] - summary.loc[b,key]
            check(abs(d.mean()-gap)<1e-12, 'Mismatch between paired and aggregate gap')
            columns.append(np.bincount(index,weights=d))
            contrasts.append(dict(method=a,reference=b,metric=key,delta=d.mean(),
                                  relative_change_pct=d.mean()/summary.loc[b,key]*100,
                                  wins=int((d>1e-12).sum()),losses=int((d< -1e-12).sum()),
                                  ties=int((abs(d)<=1e-12).sum())))
    totals = np.stack(columns,axis=1)
    rng = np.random.default_rng(options['seed'])
    dist = np.empty((options['replicates'],len(contrasts)))
    for start in range(0,len(dist),100):
        block = dist[start:start+100]
        draws = rng.integers(len(unique),size=(len(block),len(unique)))
        freq = np.array([np.bincount(sample,minlength=len(unique)) for sample in draws])
        block[:] = (freq @ totals)/(freq @ sizes)[:,None]
    lower,upper = np.quantile(dist,[.025,.975],axis=0)
    for item,lo,hi in zip(contrasts,lower,upper):
        item.update(ci_lower=lo,ci_upper=hi)
    return pd.DataFrame(contrasts)


def main():
    plan, run = read(LOCK),read(DEST/'test_run.json')
    check({k:v for k,v in plan.items() if k!='frozen_utc'} == read_as_json(protocol()),'Different protocol')
    check(sha(LOCK)==run['protocol_sha256'] and sha(DEST/'test_metrics.csv')==run['metrics_sha256'],
          'Changed protocol or summary')
    for path,digest in run['files'].items():
        check(sha(ROOT/path)==digest, f'Modified output {path}')
    summary = pd.read_csv(DEST/'test_metrics.csv',index_col='method')
    check(summary.index.tolist()==plan['main']+plan['extra'], 'Methods missing')
    products,rows,truth,_,inputs = load_split('test')
    check(inputs==run['inputs'],'Test data changed')
    catalog = set(products)
    groups,users = {},{}
    for row in rows:
        sid = row['sample_id']
        prior = {products[i-1] for cart in row['full'] for i in cart if i}
        target = truth[sid] & catalog
        if target:
            groups[sid] = (prior & target,target-prior)
            users[sid] = row['customer_id']
    eligible = sorted(groups)
    customer = [users[key] for key in eligible]
    stats = dict(eligible_baskets=len(eligible),eligible_customers=len(set(customer)),
                 history_over_20=sum(len(r['full'])>20 and r['sample_id'] in groups for r in rows))
    for i,group in enumerate(('repeat','new_to_user')):
        stats[group] = dict(baskets=sum(bool(v[i]) for v in groups.values()),
                            occurrences=sum(len(v[i]) for v in groups.values()))
    scores = {}
    for name,record in summary.iterrows():
        _,pred = read_predictions(PRED/f'{name}.jsonl','recommendation','test',name)
        result = evaluate_recommendation(truth,pred,catalog)
        pop = result['population']
        check(record.all_baskets==len(truth) and record.eligible_baskets==len(eligible)
              and record.unique_products==pop['unique_recommended_products_at_20']
              and all(len(r)==20 for r in pred.values()), f'Wrong count for {name}')
        if name=='uniform':
            stats['population'] = {k:v for k,v in pop.items() if k!='unique_recommended_products_at_20'}
        for key,value in result['metrics'].items():
            check(abs(value-record[key])<1e-12,f'Wrong {key} for {name}')
        per = pd.DataFrame(result['per_sample'])
        pd.testing.assert_frame_equal(per,pd.read_csv(DEST/'per_sample'/f'{name}.csv'),atol=1e-12,rtol=1e-12)
        scores[name] = per.set_index('sample_id').loc[eligible]
        recalls=[[],[]]
        for key in eligible:
            items = {item['product_id'] for item in pred[key]}
            for j,group in enumerate(groups[key]):
                if group:
                    recalls[j].append(len(items & group)/len(group))
        for j,metric in enumerate(('repeat_recall_at_20','new_to_user_recall_at_20')):
            check(abs(np.mean(recalls[j])-record[metric])<1e-12, 'Wrong subgroup average')
        if name=='history_semantic':
            protected = {k:canonical_ranking(v,catalog)[:10] for k,v in pred.items()}
        if name=='discovery':
            for row in rows:
                key = row['sample_id']
                ranking = canonical_ranking(pred[key],catalog)
                seen = {products[i-1] for cart in row['full'] for i in cart if i}
                check(protected[key]==ranking[:10] and len(set(ranking)-seen)>=plan['minimum'],
                      'Top ten or discovery constraint violated')
        print('Verified',name,flush=True)
    contrasts = compare(scores,customer,plan,summary)
    contrasts.to_csv(DEST/'paired_differences.csv',index=False)
    summary.loc[plan['main']].to_csv(DEST/'main_six.csv')
    summary.loc[plan['extra']].to_csv(DEST/'additional.csv')
    stats.update(methods=len(scores),verified_lists=len(scores)*len(truth),items_per_list=20,
                 bootstrap=plan['bootstrap'],protocol_sha256=sha(LOCK),
                 comparison_sha256=sha(DEST/'paired_differences.csv'))
    dump(DEST/'verification.json',stats)
    print(stats)


if __name__=='__main__':
    main()
