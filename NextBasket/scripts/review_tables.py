"""Build the review tables exclusively from archived data. No model imports."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'reports/final'
TABLES = OUTPUT / 'tables'
FE = 'reports/final_evaluation/'
SUP = 'supplement/'
SOURCES = {}
N, R = 'ndcg_at_10', 'recall_at_20'
SCORES = [N, R, 'hit_rate_at_20', 'catalog_coverage_at_20']
LABEL = dict(uniform='Uniform random', popularity='Popularity', repurchase='Repurchase',
             sasrec='Basket SASRec', permuted='Permuted ID · beam', semantic='Semantic ID · beam',
             repurchase20='Repurchase · last 20', exact_permuted='Permuted ID · exact',
             exact_semantic='Semantic ID · exact', history_popularity='History + popularity',
             history_permuted='History + permuted ID', history_semantic='History + semantic ID',
             discovery='Hybrid + discovery slot', repurchase_sasrec='SASRec fill',
             repurchase_semantic_beam50='Semantic fill · beam 50',
             recent20_decay_id_tie='Decay · ID tie', recent20_decay_popularity_tie='Decay · popularity tie',
             semantic_minus_permuted='Semantic − permuted', semantic_minus_sasrec='Semantic − SASRec')
SHORT = {N:'nDCG@10', R:'Recall@20', 'hit_rate_at_20':'HR@20','catalog_coverage_at_20':'Coverage@20',
         'repeat_recall20':'Repeat recall', 'explore_recall20':'New recall','explore_hr20':'Explore HR@20'}
LINKS = []

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def source(name, expected=None):
    path = ROOT / name
    actual = digest(path)
    if expected is not None and expected != actual:
        raise ValueError(f'Archive hash mismatch for {name}')
    SOURCES[name] = actual
    return path

def js(name, expected=None):
    return json.loads(source(name, expected).read_text(encoding='utf8'))

def csv(name, expected=None):
    return pd.read_csv(source(name, expected),float_precision='round_trip')

def md_table(header, rows):
    def row(values):
        return '| ' + ' | '.join(str(i).replace('|',r'\|') for i in values) + ' |'
    return '\n'.join([row(header), row(['---']*len(header)), *map(row,rows)])

def export(stem, title, df, note, header, rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES/(stem+'.csv'),index=False,lineterminator='\n')
    text = f'# {title}\n\n{note}\n\n' + md_table(header, rows)
    text += f'\n\n[Full CSV]({stem}.csv) · [Review guide](../README.md)\n'
    (TABLES/(stem+'.md')).write_text(text, encoding='utf8', newline='\n')
    LINKS.append((stem,title,len(df)))

def bootstrap(matrix, users, options):
    """One customer draw per shopper, with all of their rows and original basket weighting."""
    unique, index = np.unique(users, return_inverse=True)
    counts = np.bincount(index)
    totals = np.zeros((len(unique), matrix.shape[1]))
    np.add.at(totals,index,matrix)
    rng = np.random.default_rng(options['seed'])
    dist = np.empty((options['replicates'],matrix.shape[1]))
    for j in range(0,len(dist),100):
        block = dist[j:j+100]
        draws = rng.integers(len(unique),size=(len(block),len(unique)))
        freq = np.array([np.bincount(sample,minlength=len(unique)) for sample in draws])
        block[:] = (freq @ totals)/(freq @ counts)[:,None]
    return dist

def intervals(plan,run,diag):
    summary = csv(FE+'test_metrics.csv',run['metrics_sha256']).set_index('method')
    assert summary.index.tolist() == plan['main'] + plan['extra']
    opt = plan['bootstrap']
    assert opt['unit']=='customer' and opt['metrics']==[N,R]
    meta = {r['path']:r['sha256'] for r in run['inputs']}
    path = 'data/processed/retail/test_samples.parquet'
    samples = pd.read_parquet(source(path,meta[path]),columns=['sample_id','customer_id','positive_count'])
    samples = samples.set_index('sample_id',verify_integrity=True).sort_index()
    valid = samples.positive_count > 0
    users = samples.loc[valid,'customer_id'].to_numpy()
    keys, vectors = [], []
    for name in summary.index:
        k = FE+f'per_sample/{name}.csv'
        rows = csv(k,run['files'][k]).set_index('sample_id',verify_integrity=True).sort_index()
        assert rows.index.equals(samples.index) and rows.eligible.equals(valid)
        np.testing.assert_allclose(rows.loc[valid,SCORES[:3]].mean(),summary.loc[name,SCORES[:3]].astype(float),atol=1e-12,rtol=0)
        for m in (N,R):
            keys.append((name,m))
            vectors.append(rows.loc[valid,m].to_numpy())
    matrix = np.column_stack(vectors)
    assert np.isfinite(matrix).all()
    dist = bootstrap(matrix,users,opt)
    for i,(name,m) in enumerate(keys):
        lo,hi = np.quantile(dist[:,i],[.025,.975])
        summary.loc[name,m+'_low'] = lo
        summary.loc[name,m+'_high'] = hi
    checks = js(FE+'verification.json')
    assert checks['bootstrap']==opt and checks['eligible_customers']==len(set(users))
    paired = csv(FE+'paired_differences.csv',checks['comparison_sha256'])
    assert paired[['method','reference','metric']].values.tolist()==[[a,b,m] for a,b in plan['paired_contrasts'] for m in (N,R)]
    for r in paired.itertuples():
        i,j = [keys.index((x,r.metric)) for x in (r.method,r.reference)]
        lo,hi = np.quantile(dist[:,i]-dist[:,j],[.025,.975])
        np.testing.assert_allclose([lo,hi,(matrix[:,i]-matrix[:,j]).mean()],
                                   [r.ci_lower,r.ci_upper,r.delta],atol=1e-12,rtol=0)
    paired['marker'] = np.where(paired.ci_lower>0,'higher',np.where(paired.ci_upper<0,'lower','inconclusive'))
    paired.loc[(paired.ties==valid.sum()),'marker'] = 'all tied'
    d = diag.query("split=='test'").set_index('method').loc[summary.index]
    np.testing.assert_allclose(d[SCORES+['repeat_recall20','explore_recall20']],
                               summary[SCORES+['repeat_recall_at_20','new_to_user_recall_at_20']],atol=1e-10,rtol=0)
    summary = summary.join(d[['baskets_with_repeat','baskets_with_new','explore_hr20','repeat_slot_ratio']])
    return summary,paired,checks

def dataset(retail):
    splits = pd.DataFrame(retail['splits'])
    clean = pd.DataFrame(retail['cleaning'])
    assert (clean.before_rows-clean.removed_rows==clean.remaining_rows).all()
    assert clean.before_rows.iloc[0]==retail['raw_rows'] and clean.remaining_rows.iloc[-1]==retail['clean_rows']
    assert clean.before_rows.tolist()[1:]==clean.remaining_rows.tolist()[:-1]
    assert splits.baskets.sum()==retail['baskets'] and splits.transaction_rows.sum()==retail['clean_rows']
    assert (splits.samples_with_history-splits.empty_positive_samples==splits.main_metric_samples).all()
    export('T1a_splits','T1a · Chronological split',splits,
        f"The training catalog contains {retail['catalog_products']:,} products. Eligibility requires prior history and at least one in-catalog target. Repeat share counts in-catalog target occurrences.",
        ['Split','Observed dates','Users','Baskets','With history','Eligible','Repeat share'],
        [[r.split,f'{r.first_target_time[:10]} to {r.last_target_time[:10]}',f'{r.users:,}',f'{r.baskets:,}',
          f'{r.samples_with_history:,}',f'{r.main_metric_samples:,}',f'{r.repeat_fraction_in_catalog_positives:.2%}'] for r in splits.itertuples()])
    export('T1b_cleaning','T1b · Transaction cleaning',clean,
        f"Apply exclusions in order. The {retail['invoices']:,} retained invoices formed {retail['baskets']:,} baskets after combining same-time orders by shopper.",
        ['Rule','Before','Removed','Remaining'],
        [[r.rule.replace('_',' '),f'{r.before_rows:,}',f'{r.removed_rows:,}',f'{r.remaining_rows:,}'] for r in clean.itertuples()])

def validation(plan,stage,neural):
    fusion = csv(SUP+'stage1/fusion/summary.csv')
    base = pd.concat([stage,fusion]).set_index('method')
    slot = js(FE+'slots.json')
    choice = csv(FE+'validation_slots.csv',slot['slots_grid_sha256']).set_index('minimum').loc[plan['minimum']]
    assert slot['minimum']==plan['minimum']
    base.loc['discovery',SCORES] = choice[SCORES]
    base.loc['repurchase20'] = base.loc['recent20_frequency']
    extras = ['repurchase_sasrec','repurchase_semantic_beam50','recent20_decay_id_tie','recent20_decay_popularity_tie']
    methods = plan['main']+plan['extra']+extras
    table = base.loc[methods,SCORES].copy()
    table['split']='validation'
    table['method_label']=[LABEL[m] for m in methods]
    table['group']=['Supplement' if m in extras else 'Original' if m in plan['main'] else 'Additional' for m in methods]
    archived=csv(FE+'validation_diagnostics.csv').set_index('method')
    np.testing.assert_allclose(table.loc[archived.index,SCORES],archived[SCORES],rtol=0,atol=1e-10)
    for r in neural.query('seed==650 and history_limit==20').to_dict('records'):
        np.testing.assert_allclose([r[m] for m in SCORES],table.loc[r['model'],SCORES].astype(float),atol=1e-10,rtol=0)
    assert table[SCORES].notna().all().all()
    assert plan['minimum']==slot['minimum'] and plan['k']==20
    export('T2_validation','T2 · Validation results',table.reset_index(),
        f"All methods use the same {int(stage.iloc[0].baskets):,} eligible baskets. Neural runs use seed {plan['seed']}. The last-20 frequency control is the truncated repurchase baseline. A3 popularity fill duplicates full-history repurchase. Other training seeds and windows are in T4.",
        ['Group','Method',*[SHORT[m] for m in SCORES]],
        [[r['group'],r['method_label'],*[f'{r[m]:.5f}' for m in SCORES]] for r in table.to_dict('records')])

def test_tables(test,pairs,opts,checks):
    info = (f"{checks['eligible_baskets']:,} eligible test baskets from {checks['eligible_customers']:,} customers. "
            f"{opts['replicates']:,} paired customer resamples, seed {opts['seed']}, basket-weighted means and unadjusted 95% percentile intervals.")
    def ci(r,m):
        return f"{r[m]:.5f} [{r[m+'_low']:.5f}, {r[m+'_high']:.5f}]"
    export('T3a_test','T3a · Test estimates and intervals',test.reset_index(),
        info+' These intervals describe individual scores. See [T3b](T3b_contrasts.md) for paired comparisons.',
        ['Method','nDCG@10 [95% CI]','Recall@20 [95% CI]','HR@20','Coverage@20'],
        [[LABEL[k],ci(r,N),ci(r,R),f'{r.hit_rate_at_20:.5f}',f'{r.catalog_coverage_at_20:.2%}'] for k,r in test.iterrows()])
    export('T3b_contrasts','T3b · Prespecified paired test differences',pairs,
        info+' Differences are left minus right. ↑ and ↓ indicate an interval strictly above or below zero. An interval containing zero is inconclusive. “All tied” means every observed basket had the same metric. No multiplicity correction.',
        ['Left','Right','Metric','Difference','95% CI','Evidence'],
        [[LABEL[r.method],LABEL[r.reference],SHORT[r.metric],f'{r.delta:+.6f}',f'[{r.ci_lower:+.6f}, {r.ci_upper:+.6f}]',
          {'higher':'↑ Higher','lower':'↓ Lower','inconclusive':'Inconclusive','all tied':'All tied'}[r.marker]] for r in pairs.itertuples()])

def ablations(a2,a3,seed):
    def row(r):
        return [SHORT[r.metric],f'{r.left:.5f}',f'{r.right:.5f}',f'{r.delta:+.5f}',f'[{r.low:+.6f}, {r.high:+.6f}]']
    export('T4a_windows','T4a · History length',a2,
        'Validation, seed 650. Both training and prediction use the specified limit. A positive change favors five baskets. The subgroups use available history. Intervals resample customers.',
        ['Model','Group','Baskets','Metric','5 baskets','20 baskets','Change','95% CI'],
        [[LABEL[r.model],{'all':'All','le5':'≤5 prior','gt5':'>5 prior'}[r.group],r.baskets,*row(r)] for r in a2.itertuples()])
    export('T4b_fill','T4b · Repurchase first and model completion',a3,
        'Validation. Both methods preserve the full repeat ranking. Compare filling open slots with a model versus training popularity. “Open” means fewer than 20 distinct previous catalog products. Explore HR uses only baskets with first purchases.',
        ['Fill method','Group','Baskets','Metric','Model','Popularity','Change','95% CI'],
        [[LABEL[r.method],'All' if r.group=='all' else 'Open',r.baskets,*row(r)] for r in a3.itertuples()])
    export('T4c_seeds','T4c · Training stability',seed,
        'Validation, 20 baskets. Codes and permutation remain fixed. Differences are paired by seed. SD is the sample standard deviation across runs.',
        ['Model or difference','Metric','650','651','652','Mean','SD'],
        [[LABEL[r.method],SHORT[r.metric],*[f'{v:.5f}' for v in (r.seed650,r.seed651,r.seed652,r.mean,r.sample_sd)]] for r in seed.itertuples()])

def costs(verified,curve):
    out=[]
    for rec in verified['runs']:
        obj = js(rec['metrics'],rec['metrics_sha256'])
        name = 'permuted' if rec['model']=='random' else rec['model']
        c = curve[(curve.model==name)&(curve.seed==rec['seed'])&(curve.history_limit==rec['history_limit'])]
        assert len(c)==obj['epochs_run'] and c.selected.sum()==1
        seconds = c.validation_seconds.sum()
        np.testing.assert_allclose([c.training_seconds.sum(),seconds],
            [obj['training_seconds'],obj['validation_seconds_all_epochs']],rtol=1e-9)
        out.append(dict(model=name,history_limit=rec['history_limit'],seed=rec['seed'],epochs=len(c),
            best_epoch=obj['best_epoch'],parameters=obj['parameters'],training_seconds_raw=obj['training_seconds'],
            interrupted=bool(c.timing_outlier.any()),validation_seconds_per_pass=seconds/len(c),
            predictions_per_pass=obj['population']['samples_total'],gpu=obj['environment']['gpu'],
            peak_gpu_allocated_mb=obj['peak_gpu_allocated_mb'],amp_skips=rec['amp_skipped_steps']))
    t=pd.DataFrame(out).sort_values(['seed','history_limit','model'],ascending=[True,False,True])
    assert t.gpu.nunique()==t.predictions_per_pass.nunique()==1
    export('T5_cost','T5 · Recorded neural training and prediction times',t,
        f"GPU used for every run — {t.gpu.iloc[0]}. Prediction is mean elapsed time per full validation pass over {int(t.predictions_per_pass.iloc[0]):,} baskets. Includes batching and ranking. Training excludes validation. Two runs were interrupted and later completed. Their raw times remain in the CSV. No controlled latency benchmark was run.",
        ['Model','History','Seed','Parameters','Best epoch','Training (s)','Prediction (s/pass)','Peak MiB'],
        [[LABEL[r.model],r.history_limit,r.seed,f'{r.parameters:,}',r.best_epoch,'Interrupted' if r.interrupted else f'{r.training_seconds_raw:.1f}',
          f'{r.validation_seconds_per_pass:.2f}',f'{r.peak_gpu_allocated_mb:.1f}'] for r in t.itertuples()])

def build():
    LINKS.clear()
    SOURCES.clear()
    run=js(FE+'test_run.json')
    plan=js(FE+'frozen_protocol.json',run['protocol_sha256'])
    retail=js('reports/retail_summary.json')
    train=js('reports/stage3/validation_training/verified_checkpoints.json')
    config=js('configs/stage3.json',train['files_sha256']['configs/stage3.json'])
    diag=js('reports/final/analysis/audit.json')
    def audited(name):
        return csv('reports/final/analysis/'+name,diag['outputs'][name])
    test,pairs,checks=intervals(plan,run,audited('methods.csv'))
    misses=audited('common_misses.csv')
    comparison=js(SUP+'tables/comparison.json')
    verified=js(SUP+'tables/verified_grid.json',comparison['audit_sha256'])
    def result(name):
        return csv(SUP+'tables/'+name,comparison['derived'][name])
    first=js(SUP+'stage1/checks.json')
    def control(name):
        return csv(SUP+'stage1/'+name,first['derived_csv'][name])
    assert verified['passed'] and first['passed'] and diag['passed']
    stage=control('summary.csv')
    curve=result('learning_curves.csv')
    neural=result('neural_validation.csv')
    a2=result('a2_5_minus_20.csv')
    a2=a2[a2.metric.isin([N,R])]
    a3=control('paired.csv')
    a3=a3[a3.method.isin(['repurchase_sasrec','repurchase_semantic_beam50'])&a3.metric.isin([N,R,'explore_hr20'])]
    seeds=result('a4_seeds.csv')
    seeds=seeds[seeds.metric.isin([N,R])]
    assert len(a2)==12 and len(a3)==12 and len(seeds)==10
    dataset(retail)
    validation(plan,stage,neural)
    test_tables(test,pairs,plan['bootstrap'],checks)
    ablations(a2,a3,seeds)
    costs(verified,curve)
    return dict(plan=plan,retail=retail,config=config,test=test,pairs=pairs,checks=checks,
                curve=curve,misses=misses,a2=a2,seeds=seeds)
