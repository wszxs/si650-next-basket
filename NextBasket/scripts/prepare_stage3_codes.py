"""Training-only semantic embeddings, residual codes, and random-ID control."""
from stage3_common import *
from collections import Counter,defaultdict
import time
from sklearn.cluster import KMeans
from transformers import AutoTokenizer,AutoModel

def coherence(embeddings,codes):
    total=pairs=0
    for group in sorted(set(codes[:,0])):
        x=embeddings[codes[:,0]==group];n=len(x)
        if n>1:
            total+=float(np.square(x.sum(axis=0)).sum()-np.square(x).sum())
            pairs+=n*(n-1)
    return total/pairs

def main():
    device=setup()
    inputs=verify_inputs(['data/processed/retail/catalog.parquet'])
    catalog=pd.read_parquet(ROOT/'data/processed/retail/catalog.parquet').sort_values('item_index')
    assert list(catalog.item_index)==list(range(1,len(catalog)+1))
    start=time.perf_counter()
    folder=ROOT/'models/sentence_encoder'
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model=AutoModel.from_pretrained(folder,local_files_only=True,use_safetensors=True,trust_remote_code=False).to(device).eval()
    vectors=[]
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for first in range(0,len(catalog),64):
            batch=tokenizer(catalog.text.iloc[first:first+64].tolist(),padding=True,truncation=True,
                max_length=CFG['semantic_codes']['max_text_tokens'],return_tensors='pt').to(device)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                hidden=model(**batch).last_hidden_state
            mask=batch.attention_mask.unsqueeze(-1).float()
            pooled=(hidden.float()*mask).sum(1)/mask.sum(1).clamp_min(1)
            vectors.append(torch.nn.functional.normalize(pooled,dim=1).cpu().numpy())
    embeddings=np.concatenate(vectors)
    np.save(OUT/'catalog_embeddings.npy',embeddings)
    embedding_seconds=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else None
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    print('Catalog embeddings ready:',embeddings.shape,flush=True)
    residual=embeddings.copy();levels=[];centers=[]
    start=time.perf_counter()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        for level in range(2):
            cluster=KMeans(n_clusters=32,n_init=CFG['semantic_codes']['kmeans_n_init'],
                max_iter=CFG['semantic_codes']['kmeans_max_iter'],random_state=CFG['seed']+level)
            codes=cluster.fit_predict(residual)
            levels.append(codes);centers.append(cluster.cluster_centers_)
            residual-=cluster.cluster_centers_[codes]
    pairs=np.column_stack(levels)
    seen=Counter();suffix=[]
    for pair in pairs:
        key=tuple(pair);suffix.append(seen[key]);seen[key]+=1
    semantic=np.column_stack([pairs,np.array(suffix)]).astype(np.int64)
    permutation=np.random.default_rng(CFG['seed']).permutation(len(catalog))
    random_codes=semantic[permutation].copy()
    assert len({tuple(x) for x in semantic})==len(catalog)
    assert sorted(map(tuple,semantic))==sorted(map(tuple,random_codes))
    np.savez(OUT/'product_codes.npz',semantic=semantic,random=random_codes,
        centers0=centers[0],centers1=centers[1],permutation=permutation,
        item_indices=catalog.item_index.to_numpy())
    mapping=[]
    for row,sem,rnd in zip(catalog.itertuples(),semantic,random_codes):
        mapping.append({'product_id':row.product_id,'item_index':int(row.item_index),'description':row.description,
            'semantic_code':sem.tolist(),'random_code':rnd.tolist()})
    dump(OUT/'product_code_mapping.json',mapping)
    manifest_path=ROOT/'models/source_manifest.json'
    if manifest_path.exists():
        source=json.loads(manifest_path.read_text())
    else:
        metadata=json.loads((folder/'source_metadata.json').read_text())
        source={'models':{'sentence_encoder':{'repo':metadata['id'],'revision':metadata['sha']}}}
    report={'catalog_size':len(catalog),'embedding_shape':list(embeddings.shape),
        'encoder':source['models']['sentence_encoder']['repo'],'encoder_revision':source['models']['sentence_encoder']['revision'],
        'code_lengths':3,'code_vocab_sizes':[32,32,int(semantic[:,2].max()+1)],
        'unique_code_pairs':len(seen),'colliding_pair_groups':sum(n>1 for n in seen.values()),
        'items_requiring_collision_suffix':sum(n-1 for n in seen.values()),
        'largest_collision_group':max(seen.values()),'unique_complete_codes':len(catalog),
        'random_same_code_multiset':True,'semantic_prefix_mean_cosine':coherence(embeddings,semantic),
        'random_prefix_mean_cosine':coherence(embeddings,random_codes),
        'embedding_seconds':embedding_seconds,'quantization_seconds':time.perf_counter()-start,
        'embedding_peak_gpu_allocated_mb':peak,'environment':environment(),'inputs':inputs,
        'code_file_sha256':sha(OUT/'product_codes.npz'),'config_sha256':sha(ROOT/'configs/stage3.json')}
    dump(REPORT/'code_audit.json',report)
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
