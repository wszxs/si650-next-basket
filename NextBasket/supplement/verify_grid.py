"""Audit weights and all epochs. Independently rescore each saved validation JSONL."""
from train_variant import CFG, torch, BasketSASRec, CodeGenerator, load_data
from measures import *
from audit_stage1 import check_archive
import argparse,subprocess,tempfile

MODELS=('sasrec','semantic','random')
def inspect(width,seed,name,products,codes,archive,code_hash):
    original=width==20 and seed==650
    tag=f'h{width:02d}_s{seed}'
    folder=HERE/'runs'/tag
    reports=ROOT/'reports/stage3' if original else folder
    output=ROOT/'outputs/stage3' if original else folder
    config=CFG.copy()
    if not original:
        config.update(history_limit=width,seed=seed,codebook_seed=650)
        assert read(folder/'effective_config.json')==config
    m=read(reports/f'{name}_metrics.json')
    curve=read(reports/f'{name}_learning_curve.json')
    assert m['split']=='validation' and m['seed']==seed and m['model']==name
    assert m['inputs']==archive['inputs'] and m['config_sha256']==sha(ROOT/'configs/stage3.json')
    if not original:
        assert m['history_limit']==width and m['effective_config_sha256']==sha(folder/'effective_config.json')
        assert sha(HERE/'train_variant.py') in (folder/f'{name}.log').read_text(encoding='utf8')
    assert m['training_samples']==20555 and m['epochs_run']==len(curve)==CFG['epochs']==5
    assert m['checkpoint_reload_rankings_match'] and m['checkpoint_reload_samples']==3636
    assert (m['valid_id_rate'],m['duplicate_id_rate'],m['short_output_count'])==(1,0,0)
    for i,point in enumerate(curve,1):
        order=np.random.default_rng(seed+i).permutation(20555)
        assert point['epoch']==i and point['order_sha256']==hashlib.sha256(order.tobytes()).hexdigest()
        assert np.isfinite(point['training_loss'])
    best=max(curve,key=lambda p:p['ndcg_at_10'])
    assert best['epoch']==m['best_epoch'] and all(best[k]==v for k,v in m['metrics'].items())
    weights=output/'checkpoints'/f'{name}.pt'
    assert sha(weights)==m['checkpoint_sha256']
    checkpoint=torch.load(weights,map_location='cpu',weights_only=True)
    assert checkpoint['name']==name and checkpoint['epoch']==m['best_epoch']
    assert checkpoint['config']==config and checkpoint['catalog_product_ids']==products
    assert code_hash==checkpoint['code_file_sha256']==m['code_file_sha256']
    assert all(torch.isfinite(p).all() for p in checkpoint['model'].values() if p.is_floating_point())
    if name!='sasrec':
        assert np.array_equal(checkpoint['model']['history.codes'].numpy(),codes[name])
    torch.manual_seed(seed)
    model=BasketSASRec(len(products)) if name=='sasrec' else CodeGenerator(len(products),codes[name])
    h=hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().numpy().tobytes())
    init_hash=h.hexdigest()
    if original and name=='sasrec':
        assert m['initial_parameter_sha256'] is None
    else:
        assert m['initial_parameter_sha256']==init_hash
    assert m['parameters']==sum(p.numel() for p in model.parameters())
    model.load_state_dict(checkpoint['model'],strict=True)
    path=output/f'recommendation_{name}_validation.jsonl'
    assert sha(path)==m['prediction_sha256']
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        res=Path(tmp)/'scores.json'
        # Load the Python 3.10 Arrow wheel before stage2_io inserts the older .deps directory.
        runner=("import sys,pyarrow,runpy;from pathlib import Path;sys.argv.pop(0);"
                "sys.path.insert(0,str(Path(sys.argv[0]).parent));runpy.run_path(sys.argv[0],run_name='__main__')")
        subprocess.run([sys.executable,'-X','utf8','-B','-c',runner,str(ROOT/'scripts/evaluate_predictions.py'),
                        '--task','recommendation','--split','validation','--predictions',str(path),'--output',str(res)],
                        check=True,stdout=subprocess.DEVNULL)
        recomputed=read(res)
    assert recomputed['metrics']==m['metrics'] and recomputed['population']==m['population']
    assert recomputed['model']==name and recomputed['prediction_sha256']==m['prediction_sha256']
    pd.testing.assert_frame_equal(pd.read_csv(reports/f'{name}_per_sample.csv'),pd.DataFrame(recomputed['per_sample']),
                                  rtol=1e-12,atol=1e-12)
    result=dict(tag=tag,history_limit=width,seed=seed,model=name,original=original,
                weights=weights.relative_to(ROOT).as_posix(),predictions=path.relative_to(ROOT).as_posix(),
                metrics=(reports/f'{name}_metrics.json').relative_to(ROOT).as_posix(),
                metrics_sha256=sha(reports/f'{name}_metrics.json'),curve_sha256=sha(reports/f'{name}_learning_curve.json'),
                checkpoint_sha256=m['checkpoint_sha256'],prediction_sha256=m['prediction_sha256'],
                effective_config=config,environment=m['environment'],parameters=m['parameters'],
                initial_sha256=init_hash,initial_source='reconstructed only' if original and name=='sasrec' else 'logged and reconstructed',
                order_hashes=[p['order_sha256'] for p in curve],best_epoch=m['best_epoch'],
                amp_skipped_steps=sum(p['amp_skipped_steps'] for p in curve),
                independently_rescored=True,valid_id_rate=m['valid_id_rate'],replayed=m['checkpoint_reload_samples'],
                command=('python -B scripts/train_stage3_recommendation.py --model all' if original else
                         f'python -B supplement/train_variant.py --history {width} --seed {seed} --model {name}'))
    print(tag,name,round(m['metrics']['ndcg_at_10'],6),'verified')
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--a2-only',action='store_true')
    p.add_argument('--wait-for-training',action='store_true',help='Wait up to 15 minutes per missing run')
    args=p.parse_args()
    torch.set_num_threads(2)
    archive=check_archive()
    products,full,base_audit=load_data(20)
    catalog,short,short_audit=load_data(5)
    products=products.product_id.tolist()
    assert products==catalog.product_id.tolist() and len(products)==4226
    assert base_audit==read(ROOT/'reports/stage3/input_audit.json')
    assert short_audit==read(HERE/'runs/h05_s650/input_audit.json')
    for split,rows in full.items():
        assert len(rows)==len(short[split])
        for a,b in zip(rows,short[split]):
            assert dict(a,history=a['history'][-5:])==b
    del full,short
    codes_path=ROOT/'outputs/stage3/product_codes.npz'
    codes=np.load(codes_path)
    assert np.array_equal(codes['random'],codes['semantic'][codes['permutation']])
    runs=[]
    for width,seed in [(5,650),(20,650)]+([] if args.a2_only else [(20,652),(20,651)]):
        for name in (MODELS[:2] if width==5 else MODELS[::-1]):
            if args.wait_for_training and (width,seed)!=(20,650):
                import time
                path=HERE/f'runs/h{width:02d}_s{seed}/{name}_metrics.json'
                for attempt in range(180):
                    if path.exists():
                        break
                    if attempt==0:
                        print('Waiting for completion',name,seed)
                    time.sleep(5)
            runs.append(inspect(width,seed,name,products,codes,archive,sha(codes_path)))
        if seed!=650:
            assert read(HERE/f'runs/h20_s{seed}/input_audit.json')==base_audit
    seen={}
    for run in runs:
        key=(run['seed'],'sasrec' if run['model']=='sasrec' else 'generator')
        assert seen.setdefault(key,run['initial_sha256'])==run['initial_sha256']
        for other in runs:
            if run['seed']==other['seed']:
                assert run['order_hashes']==other['order_hashes']
            else:
                assert run['order_hashes']!=other['order_hashes']
    assert len(set(seen.values()))==len(seen)
    assert len({json.dumps(r['environment'],sort_keys=True) for r in runs})==1
    info=dict(passed=True,split='validation',a2_only=args.a2_only,checks=len(runs),
              history_suffixes_match=True,matched_initialization_within_generator_pairs=True,
              matched_sample_orders=True,fixed_codes_sha256=sha(codes_path),inputs=archive['inputs'],
              base_commit=read(HERE/'stage1/build.json')['base_git_commit'],
              scripts={str(x.relative_to(ROOT).as_posix()):sha(x) for x in [HERE/'train_variant.py',
              HERE/'run_grid.py',HERE/'verify_grid.py',ROOT/'scripts/evaluate_predictions.py',ROOT/'scripts/stage2_io.py']},
              frozen_manifest_sha256=sha(ROOT/'reports/stage3/validation_training/verified_checkpoints.json'),runs=runs)
    write(OUT/('verified_a2.json' if args.a2_only else 'verified_grid.json'),info)

if __name__=='__main__':
    main()
