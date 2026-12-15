"""Train three single-seed pilots and evaluate complete validation after each epoch."""
from stage3_common import *
import argparse
import time
import psutil
from neural_recommendation import BasketSASRec,CodeGenerator,load_data,collate
from evaluation import evaluate_recommendation,write_predictions,read_predictions

def predict(model,name,rows,products,device):
    model.eval();predictions={};start=time.perf_counter()
    with torch.inference_mode():
        for first in range(0,len(rows),32):
            batch_rows=rows[first:first+32];batch=collate(batch_rows,device)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                if name=='sasrec':
                    scores,indices=model.scores(*batch['history']).float().topk(CFG['decode']['return_k'],dim=1);indices=indices+1
                else:
                    indices,scores=model.generate(batch['history'],beam_width=CFG['decode']['beam_width'])
            for row,ids,values in zip(batch_rows,indices.cpu().tolist(),scores.cpu().tolist()):
                if len(ids)!=CFG['decode']['return_k'] or not all(1<=i<=len(products) for i in ids):
                    raise ValueError('Incomplete or out-of-catalog predictions')
                predictions[row['sample_id']]=[{'product_id':products[i-1],'score':float(s)} for i,s in zip(ids,values)]
    if device.type=='cuda':torch.cuda.synchronize()
    return predictions,time.perf_counter()-start

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['all','sasrec','semantic','random'],default='all')
    args=parser.parse_args()
    tests=json.loads((REPORT/'neural_tests.json').read_text());assert tests['passed']
    inputs=verify_inputs(['data/processed/retail/catalog.parquet','data/processed/retail/baskets.parquet',
        'data/processed/retail/train_samples.parquet','data/processed/retail/validation_samples.parquet'])
    catalog,data,audit=load_data();dump(REPORT/'input_audit.json',audit)
    products=catalog.product_id.tolist();truth={r['sample_id']:r['truth'] for r in data['validation']}
    code_audit=json.loads((REPORT/'code_audit.json').read_text())
    assert sha(OUT/'product_codes.npz')==code_audit['code_file_sha256']
    assert sha(ROOT/'configs/stage3.json')==code_audit['config_sha256']
    codes=np.load(OUT/'product_codes.npz')
    assert np.array_equal(codes['item_indices'],catalog.item_index.to_numpy())
    assert np.array_equal(codes['random'],codes['semantic'][codes['permutation']])
    assert len(truth)==len(data['validation'])
    checkpoint_dir=OUT/'checkpoints';checkpoint_dir.mkdir(exist_ok=True)
    names=['sasrec','semantic','random'] if args.model=='all' else [args.model]
    for name in names:
        device=setup()
        if device.type!='cuda':raise RuntimeError('CUDA is required for this configured full pilot; check project dependencies.')
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        model=(BasketSASRec(len(products)) if name=='sasrec' else CodeGenerator(len(products),codes[name])).to(device)
        initial_hash=None
        if name!='sasrec':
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
            dump(REPORT/f'{name}_learning_curve.json',curve)
            if score>best:
                best=score;best_epoch=epoch
                torch.save({'model':model.state_dict(),'epoch':epoch,'config':CFG,'name':name,
                    'catalog_product_ids':products,'code_file_sha256':sha(OUT/'product_codes.npz')},checkpoint_dir/f'{name}.pt')
                write_predictions(OUT/f'recommendation_{name}_validation.jsonl','recommendation','validation',name,predictions)
        checkpoint=torch.load(checkpoint_dir/f'{name}.pt',map_location=device,weights_only=True)
        model.load_state_dict(checkpoint['model']);model.eval()
        # Replay every validation basket with the saved best weights.
        assert checkpoint['epoch']==best_epoch and checkpoint['catalog_product_ids']==products
        final_path=OUT/f'recommendation_{name}_validation.jsonl'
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
        per_sample=result.pop('per_sample');pd.DataFrame(per_sample).to_csv(REPORT/f'{name}_per_sample.csv',index=False)
        result.update(model=name,split='validation',best_epoch=best_epoch,epochs_run=CFG['epochs'],seed=CFG['seed'],
            training_samples=len(train),initial_parameter_sha256=initial_hash,training_seconds=train_seconds,
            validation_seconds_all_epochs=validation_seconds,peak_gpu_allocated_mb=torch.cuda.max_memory_allocated()/1024**2,
            observed_process_rss_mb=rss_peak,parameters=sum(p.numel() for p in model.parameters()),
            valid_id_rate=valid/total,duplicate_id_rate=duplicates/total,short_output_count=result['population']['short_predictions_all'],
            checkpoint_reload_rankings_match=ids_match,checkpoint_reload_samples=len(replay),
            checkpoint_sha256=sha(checkpoint_dir/f'{name}.pt'),prediction_sha256=sha(final_path),
            config_sha256=sha(ROOT/'configs/stage3.json'),code_file_sha256=sha(OUT/'product_codes.npz'),
            environment=environment(),inputs=inputs)
        dump(REPORT/f'{name}_metrics.json',result)
        del model,optimizer,scaler,checkpoint
        torch.cuda.empty_cache()
        print('COMPLETED',name,result['metrics'],flush=True)

if __name__=='__main__':main()
