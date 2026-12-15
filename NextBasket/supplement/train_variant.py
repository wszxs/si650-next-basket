"""Validation-only controlled variants. Keep the original encoder width and padding."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'))
from stage3_common import *
from train_stage3_recommendation import predict
import argparse
import time
import psutil
from neural_recommendation import BasketSASRec,CodeGenerator,collate
from evaluation import evaluate_recommendation,write_predictions,read_predictions

def load_data(limit):
    catalog=pd.read_parquet(ROOT/'data/processed/retail/catalog.parquet').sort_values('item_index')
    baskets=pd.read_parquet(ROOT/'data/processed/retail/baskets.parquet',filters=[('split','in',['train','validation'])])
    by_id={row.basket_id:(row.customer_id,row.timestamp,list(row.item_indices)) for row in baskets.itertuples()}
    lookup=dict(zip(catalog.product_id,catalog.item_index));data={};audit={}
    for split in ['train','validation']:
        frame=pd.read_parquet(ROOT/f'data/processed/retail/{split}_samples.parquet')
        rows=[];truncated=unknown=total_history=0
        for row in frame.itertuples():
            historical=[by_id[x] for x in list(row.history_basket_ids)[-limit:]]
            assert historical and all(user==row.customer_id and t<row.target_time for user,t,_ in historical)
            histories=[items for _,_,items in historical]
            targets=[int(lookup[p]) for p in row.positive_product_ids]
            truncated+=len(row.history_basket_ids)>limit
            unknown+=sum(sum(x==0 for x in h) for h in histories)
            total_history+=sum(len(h) for h in histories)
            rows.append({'sample_id':row.sample_id,'history':histories,'targets':targets,
                'truth':set(row.target_product_ids),'customer_id':row.customer_id})
        data[split]=rows
        audit[split]={'samples':len(rows),'empty_positive_samples':sum(not r['targets'] for r in rows),
            'history_truncated_samples':truncated,'unknown_history_item_occurrences':int(unknown),
            'retained_history_item_occurrences':total_history,'within_basket_item_truncation':0}
    return catalog,data,audit

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True,choices=[650,651,652])
    p.add_argument('--history',type=int,required=True,choices=[5,20])
    p.add_argument('--model',choices=['sasrec','semantic','random'],required=True)
    args=p.parse_args()
    assert (args.history,args.seed)!=(20,650), "Reuse the original seed 650 runs"
    assert CFG['history_baskets']==20 and CFG['seed']==650
    CFG.update(seed=args.seed,history_limit=args.history,codebook_seed=650)
    dest=HERE/'runs'/f'h{args.history:02d}_s{args.seed}'
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/f'{args.model}_metrics.json').exists():
        raise FileExistsError("Completed run already present")
    print('START',dest.name,args.model,flush=True)
    dump(dest/'effective_config.json',CFG)
    tests=json.loads((REPORT/'neural_tests.json').read_text());assert tests['passed']
    inputs=verify_inputs(['data/processed/retail/catalog.parquet','data/processed/retail/baskets.parquet',
        'data/processed/retail/train_samples.parquet','data/processed/retail/validation_samples.parquet'])
    catalog,data,audit=load_data(args.history);dump(dest/'input_audit.json',audit)
    products=catalog.product_id.tolist();truth={r['sample_id']:r['truth'] for r in data['validation']}
    code_audit=json.loads((REPORT/'code_audit.json').read_text())
    assert sha(OUT/'product_codes.npz')==code_audit['code_file_sha256']
    assert sha(ROOT/'configs/stage3.json')==code_audit['config_sha256']
    codes=np.load(OUT/'product_codes.npz')
    assert np.array_equal(codes['item_indices'],catalog.item_index.to_numpy())
    assert np.array_equal(codes['random'],codes['semantic'][codes['permutation']])
    assert len(truth)==len(data['validation'])
    checkpoint_dir=dest/'checkpoints';checkpoint_dir.mkdir(exist_ok=True)
    names=[args.model]
    for name in names:
        device=setup()
        if device.type!='cuda':raise RuntimeError('CUDA is required for this configured full pilot; check project dependencies.')
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        model=(BasketSASRec(len(products)) if name=='sasrec' else CodeGenerator(len(products),codes[name])).to(device)
        h=hashlib.sha256()
        for parameter in model.parameters():h.update(parameter.detach().cpu().numpy().tobytes())
        initial_hash=h.hexdigest()
        optimizer=torch.optim.AdamW(model.parameters(),lr=CFG['learning_rate'],weight_decay=CFG['weight_decay'])
        scaler=torch.amp.GradScaler('cuda')
        train=data['train'];assert all(row['targets'] for row in train)
        best=-1;best_epoch=None;curve=[];train_seconds=0;validation_seconds=0;rss_peak=0
        for epoch in range(1,CFG['epochs']+1):
            model.train();order=np.random.default_rng(CFG['seed']+epoch).permutation(len(train))
            start=time.perf_counter();loss_sum=0;skipped=0
            for first in range(0,len(order),CFG['batch_baskets']):
                rows=[train[i] for i in order[first:first+CFG['batch_baskets']]]
                batch=collate(rows,device);optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):loss=model.loss(batch)
                if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),CFG['gradient_clip_norm'])
                old_scale=scaler.get_scale()
                scaler.step(optimizer);scaler.update()
                skipped+=int(scaler.get_scale()<old_scale)
                loss_sum+=float(loss.detach())*len(rows)
                if first and first%(CFG['batch_baskets']*200)==0:
                    print(name,'epoch',epoch,'baskets',first,'/',len(order),flush=True)
            torch.cuda.synchronize();epoch_time=time.perf_counter()-start;train_seconds+=epoch_time
            predictions,infer_time=predict(model,name,data['validation'],products,device);validation_seconds+=infer_time
            result=evaluate_recommendation(truth,predictions,set(products));score=result['metrics']['ndcg_at_10']
            point={'epoch':epoch,'training_loss':loss_sum/len(train),'training_seconds':epoch_time,
                'amp_skipped_steps':skipped,'order_sha256':hashlib.sha256(order.tobytes()).hexdigest(),
                'validation_seconds':infer_time,**result['metrics']};curve.append(point)
            rss_peak=max(rss_peak,psutil.Process().memory_info().rss/1024**2)
            print(name,json.dumps(point),flush=True)
            dump(dest/f'{name}_learning_curve.json',curve)
            if score>best:
                best=score;best_epoch=epoch
                torch.save({'model':model.state_dict(),'epoch':epoch,'config':CFG,'name':name,
                    'catalog_product_ids':products,'code_file_sha256':sha(OUT/'product_codes.npz')},checkpoint_dir/f'{name}.pt')
                write_predictions(dest/f'recommendation_{name}_validation.jsonl','recommendation','validation',name,predictions)
        checkpoint=torch.load(checkpoint_dir/f'{name}.pt',map_location=device,weights_only=True)
        model.load_state_dict(checkpoint['model']);model.eval()
        # Replay every validation basket with the saved best weights.
        assert checkpoint['epoch']==best_epoch and checkpoint['catalog_product_ids']==products
        final_path=dest/f'recommendation_{name}_validation.jsonl'
        _,saved=read_predictions(final_path,'recommendation','validation',name)
        replay,_=predict(model,name,data['validation'],products,device)
        ids_match=replay.keys()==saved.keys() and all(
            [x['product_id'] for x in replay[k]]==[x['product_id'] for x in saved[k]] for k in replay)
        assert ids_match,'Reloaded checkpoint must reproduce stored rankings'
        result=evaluate_recommendation(truth,saved,set(products))
        assert result['metrics']['ndcg_at_10']==best
        universe=set(products)
        lists=[[x['product_id'] for x in items] for items in saved.values()]
        total=sum(map(len,lists))
        valid=sum(pid in universe for row in lists for pid in row)
        duplicates=sum(len(row)-len(set(row)) for row in lists)
        per_sample=result.pop('per_sample');pd.DataFrame(per_sample).to_csv(dest/f'{name}_per_sample.csv',index=False)
        result.update(model=name,split='validation',best_epoch=best_epoch,epochs_run=CFG['epochs'],seed=CFG['seed'],
            training_samples=len(train),initial_parameter_sha256=initial_hash,training_seconds=train_seconds,
            validation_seconds_all_epochs=validation_seconds,peak_gpu_allocated_mb=torch.cuda.max_memory_allocated()/1024**2,
            observed_process_rss_mb=rss_peak,parameters=sum(p.numel() for p in model.parameters()),
            valid_id_rate=valid/total,duplicate_id_rate=duplicates/total,short_output_count=result['population']['short_predictions_all'],
            checkpoint_reload_rankings_match=ids_match,checkpoint_reload_samples=len(replay),
            checkpoint_sha256=sha(checkpoint_dir/f'{name}.pt'),prediction_sha256=sha(final_path),
            history_limit=args.history,effective_config_sha256=sha(dest/'effective_config.json'),
            config_sha256=sha(ROOT/'configs/stage3.json'),code_file_sha256=sha(OUT/'product_codes.npz'),
            environment=environment(),inputs=inputs)
        dump(dest/f'{name}_metrics.json',result)
        del model,optimizer,scaler,checkpoint
        torch.cuda.empty_cache()
        print('COMPLETED',name,result['metrics'],flush=True)

if __name__=='__main__':main()
