"""Verify saved validation runs and export the selected checkpoints for later evaluation.

Run after train_stage3_recommendation.py --model all. No test labels or samples are loaded.
"""
import json
import hashlib

from stage3_common import CFG, ROOT, OUT, REPORT, pd, np, torch, sha, dump, verify_inputs
from evaluation import read_predictions, evaluate_recommendation

DEST = REPORT / 'validation_training'
BASELINES = {'random': 'Uniform random', 'popularity': 'Popularity', 'repurchase': 'Repurchase (full history)'}
NEURAL = {'sasrec': 'Basket SASRec', 'semantic': 'RQ-KMeans ID generator', 'random': 'Permuted ID generator'}
METRICS = ('ndcg_at_10', 'recall_at_20', 'hit_rate_at_20', 'catalog_coverage_at_20')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_predictions(path, name, report, truth, products):
    check(report['split'] == 'validation' and report['model'] == name, 'Wrong model or split')
    check(sha(path) == report['prediction_sha256'], f'Changed predictions in {path}')
    _, ranking = read_predictions(path, 'recommendation', 'validation', name)
    check(all(len(x) == CFG['decode']['return_k'] for x in ranking.values()), f'Wrong output count in {path}')
    recomputed = evaluate_recommendation(truth, ranking, set(products))
    for key in ('metrics', 'population'):
        check(recomputed[key] == report[key], f'{key} mismatch in {path}')
    return recomputed


def verify_checkpoint(name, report, curve, products, codes, n_train, n_val):
    path = OUT / 'checkpoints' / f'{name}.pt'
    check(sha(path) == report['checkpoint_sha256'], f'Checkpoint changed for {name}')
    check(report['checkpoint_reload_rankings_match'] and report['checkpoint_reload_samples'] == n_val,
          f'Incomplete validation replay for {name}')
    check(report['config_sha256'] == sha(ROOT/'configs/stage3.json') and report['seed'] == CFG['seed'],
          f'Config or seed mismatch for {name}')
    check(report['training_samples'] == n_train and report['epochs_run'] == CFG['epochs'],
          f'Wrong training count for {name}')
    check([x['epoch'] for x in curve] == list(range(1, CFG['epochs'] + 1)), f'Incomplete curve for {name}')
    for point in curve:
        order = np.random.default_rng(CFG['seed'] + point['epoch']).permutation(n_train)
        check(hashlib.sha256(order.tobytes()).hexdigest() == point['order_sha256'],
              f'Sample order changed for {name}')
    best = max(curve, key=lambda x: x['ndcg_at_10'])
    check(all(best[k] == report['metrics'][k] for k in METRICS), f'Wrong selected scores for {name}')
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    check(ckpt['name'] == name and ckpt['epoch'] == best['epoch'] == report['best_epoch'], f'Wrong epoch for {name}')
    check(ckpt['config'] == CFG and ckpt['catalog_product_ids'] == products, 'Checkpoint metadata mismatch')
    check(ckpt['code_file_sha256'] == report['code_file_sha256'] == sha(OUT/'product_codes.npz'),
          f'Code file mismatch for {name}')
    check(all(torch.isfinite(x).all() for x in ckpt['model'].values() if x.is_floating_point()),
          f'Non-finite weights for {name}')
    if name != 'sasrec':
        check(np.array_equal(ckpt['model']['history.codes'].numpy(), codes[name]), f'Wrong code assignment for {name}')
    return {'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path), 'epoch': best['epoch'],
            'validation_rankings_replayed': n_val, 'amp_skipped_steps': sum(x['amp_skipped_steps'] for x in curve)}


def main():
    torch.set_num_threads(2)
    retail = ROOT / 'data/processed/retail'
    inputs = verify_inputs([f'data/processed/retail/{f}.parquet'
                            for f in ('catalog', 'baskets', 'train_samples', 'validation_samples')])
    products = pd.read_parquet(retail/'catalog.parquet').sort_values('item_index').product_id.tolist()
    n_train = len(pd.read_parquet(retail/'train_samples.parquet', columns=['sample_id']))
    validation = pd.read_parquet(retail/'validation_samples.parquet', columns=['sample_id', 'target_product_ids'])
    truth = {r.sample_id: set(r.target_product_ids) for r in validation.itertuples()}
    check(len(truth) == len(validation), 'Repeated validation sample ID')
    with np.load(OUT/'product_codes.npz') as data:
        codes = {name: data[name] for name in ('semantic', 'random')}
    rows, points, checkpoints, hashes, model_reports = [], [], {}, {}, {}
    files = [ROOT/'scripts'/f'{s}.py' for s in ('train_stage3_recommendation', 'neural_recommendation',
             'stage3_common', 'evaluation', 'verify_validation_training')]
    files.extend([ROOT/'configs/stage3.json', OUT/'product_codes.npz', REPORT/'input_audit.json'])
    for kind, models in [('baseline', BASELINES), ('neural', NEURAL)]:
        for name, label in models.items():
            neural = kind == 'neural'
            report_path = (REPORT/f'{name}_metrics.json' if neural else
                           ROOT/'reports/stage2'/f'recommendation_{name}_metrics.json')
            pred_path = (OUT if neural else ROOT/'outputs/stage2')/f'recommendation_{name}_validation.jsonl'
            files.extend([report_path, pred_path])
            report = load_json(report_path)
            result = verify_predictions(pred_path, name, report, truth, products)
            pop = result['population']
            row = dict(method=label, split='validation', best_epoch=report.get('best_epoch', ''),
                       **result['metrics'], unique_products=pop['unique_recommended_products_at_20'],
                       all_baskets=pop['samples_total'], eligible_baskets=pop['samples_eligible'])
            rows.append(row)
            if not neural:
                continue
            model_reports[name] = report
            curve_path = REPORT/f'{name}_learning_curve.json'
            sample_path = REPORT/f'{name}_per_sample.csv'
            files.extend([curve_path, sample_path])
            pd.testing.assert_frame_equal(pd.read_csv(sample_path), pd.DataFrame(result['per_sample']),
                                          rtol=1e-12, atol=1e-12)
            curve = load_json(curve_path)
            checkpoints[name] = verify_checkpoint(name, report, curve, products, codes, n_train, len(truth))
            points.extend(dict(method=label, selected=p['epoch']==report['best_epoch'], **p) for p in curve)
            print('Verified', label, report['metrics'])
    initial = model_reports['semantic']['initial_parameter_sha256']
    check(initial and initial == model_reports['random']['initial_parameter_sha256'], 'Different initialization')
    check(model_reports['semantic']['parameters'] == model_reports['random']['parameters'], 'Generator sizes differ')
    check(all(r['inputs'] == inputs for r in model_reports.values()), 'Training input mismatch')
    for path in files:
        hashes[path.relative_to(ROOT).as_posix()] = sha(path)
    DEST.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(DEST/'validation_metrics.csv', index=False)
    pd.DataFrame(points).to_csv(DEST/'learning_curves.csv', index=False)
    delta = {key: model_reports['semantic']['metrics'][key]-model_reports['random']['metrics'][key]
             for key in METRICS}
    dump(DEST/'verified_checkpoints.json', dict(
        split='validation', selection=CFG['checkpoint_selection'], seed=CFG['seed'], inputs=inputs,
        training_samples=n_train, validation_samples=len(truth), checkpoints=checkpoints,
        generator_initial_parameter_sha256=initial, matched_epoch_orders=True,
        semantic_minus_permuted=delta, verified_prediction_files=len(rows), files_sha256=hashes))
    print('Semantic minus permuted', delta)


if __name__ == '__main__':
    main()
