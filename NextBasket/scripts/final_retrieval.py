"""Inference on frozen baskets and checkpoints. The ranking functions receive no target items."""
from collections import Counter
import json

from stage3_common import CFG, OUT, ROOT, REPORT, np, pd, torch, sha, verify_inputs
from baseline_models import frequency_ranking, random_ranking, repurchase_ranking
from evaluation import scored_ranking, canonical_ranking
from neural_recommendation import BasketSASRec, CodeGenerator, collate

DATA = ROOT/'data/processed/retail'
MANIFEST = REPORT/'validation_training/verified_checkpoints.json'
K = CFG['decode']['return_k']


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_split(split):
    check(split in ('validation','test'), 'Invalid split')
    paths = ['catalog', 'baskets', split+'_samples']
    inputs = verify_inputs([f'data/processed/retail/{name}.parquet' for name in paths])
    cat = pd.read_parquet(DATA/'catalog.parquet').sort_values('item_index')
    products = cat.product_id.tolist()
    check(products == sorted(set(products)) and cat.item_index.tolist() == list(range(1,len(cat)+1)),
          'Expected unique, sorted IDs and one-based indices')
    lookup = dict(zip(products, range(1,len(products)+1)))
    baskets = pd.read_parquet(DATA/'baskets.parquet', filters=[('split','!=','test')] if split=='validation' else None)
    counts = Counter()
    by_id = {}
    for b in baskets.itertuples():
        if b.split == 'train':
            counts.update(set(b.product_ids))
        ids = list(map(int,b.item_indices))
        check(sorted(ids) == sorted(lookup.get(p,0) for p in b.product_ids), 'History indices differ')
        by_id[b.basket_id] = (b.customer_id,b.timestamp,ids)
    check(counts == read(ROOT/'outputs/stage2/recommendation_popularity_counts.json'), 'Training counts differ')
    frame = pd.read_parquet(DATA/f'{split}_samples.parquet')
    check(frame.sample_id.is_unique and (frame.split == split).all(), 'Duplicate or wrong split')
    rows, truth = [], {}
    universe = set(products)
    for r in frame.itertuples():
        previous = [by_id[x] for x in r.history_basket_ids]
        check(previous and len(previous)==r.history_count and
              all(c==r.customer_id and t<r.target_time for c,t,_ in previous) and
              all(a[1]<b[1] for a,b in zip(previous,previous[1:])), 'Invalid rolling history')
        history = [items for _,_,items in previous]
        # Empty targets let us reuse the training collator for inference without labels.
        rows.append(dict(sample_id=r.sample_id, customer_id=r.customer_id, full=history,
                         history=history[-CFG['history_baskets']:], targets=[]))
        truth[r.sample_id] = set(r.target_product_ids)
        check(truth[r.sample_id] & universe == set(r.positive_product_ids), 'Inconsistent positives')
    return products, rows, truth, counts, inputs


def load_model(name, products, device):
    meta = read(MANIFEST)['checkpoints'][name]
    path = ROOT/meta['path']
    check(sha(path)==meta['sha256'], f'Changed checkpoint {name}')
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    check(ckpt['config']==CFG and ckpt['name']==name and ckpt['epoch']==meta['epoch']
          and ckpt['catalog_product_ids']==products and ckpt['code_file_sha256']==sha(OUT/'product_codes.npz'),
          'Wrong weights or configuration')
    if name == 'sasrec':
        model = BasketSASRec(len(products))
    else:
        with np.load(OUT/'product_codes.npz') as archive:
            codes = archive[name]
        check(np.array_equal(codes,ckpt['model']['history.codes'].numpy()), 'Assignment mismatch')
        model = CodeGenerator(len(products),codes)
    model.load_state_dict(ckpt['model'])
    return model.to(device).eval()


def baselines(products, rows, counts):
    catalog = set(products)
    pop = frequency_ranking(counts)
    pop_list = scored_ranking(pop[:K])
    for name in ('uniform', 'popularity', 'repurchase', 'repurchase20'):
        result = {}
        for row in rows:
            key = row['sample_id']
            if name=='uniform':
                ids = random_ranking(products,key,CFG['seed'],K)
            elif name=='popularity':
                result[key] = pop_list
                continue
            else:
                history = row['full'] if name=='repurchase' else row['history']
                known = [[products[i-1] for i in basket if i] for basket in history]
                ids,_ = repurchase_ranking(known,catalog,pop,K)
            result[key] = scored_ranking(ids)
        yield name,result


@torch.inference_mode()
def exact_log_scores(model, rows, device, batch_size=8):
    """Compute joint log P(a,b,c | history) for every valid code, once per unique (a,b).

    Decoder self-attention is causal, so the three logits produced by teacher forcing
    give the same probabilities as autoregressive generation without beam pruning.
    Use the same full-vocabulary normalizations as the beam decoder.
    """
    codes = model.history.codes
    prefixes, inverse = torch.unique(codes[:,:2], sorted=True, return_inverse=True, dim=0)
    n = len(prefixes)
    output = np.empty((len(rows),len(codes)),dtype=np.float32)
    for start in range(0,len(rows),batch_size):
        chunk = rows[start:start+batch_size]
        history = collate(chunk,device)['history']
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type=='cuda'):
            memory, pad = model.history(*history)
            prefix = prefixes.repeat(len(chunk),1)
            hidden = model.decode(memory.repeat_interleave(n,dim=0),pad.repeat_interleave(n,dim=0),prefix)
            logps = [torch.log_softmax(head(hidden[:,j]).float(),-1) for j,head in enumerate(model.heads)]
            ab = sum(logps[j].gather(1,prefix[:,j:j+1]) for j in range(2))
            all_scores = (logps[2]+ab).reshape(len(chunk),n,-1)
            scored = all_scores[:,inverse,codes[:,2]]
        output[start:start+len(chunk)] = scored.cpu().numpy()
        if (start+batch_size) % 1024 == 0:
            print('Exhaustive scoring',start+batch_size,'/',len(rows),flush=True)
    check(np.isfinite(output).all(), 'Nonfinite joint log probabilities')
    return output


def history_scores(rows, n, decay):
    """Decayed basket frequency over the same 20 baskets visible to all neural models."""
    check(0 < decay <= 1, 'Decay must be in (0,1]')
    matrix = np.zeros((len(rows),n+1),dtype=np.float64)
    for j,row in enumerate(rows):
        for age,basket in enumerate(reversed(row['history'])):
            matrix[j,basket] += decay**age
    return np.log1p(matrix[:,1:])


def top_indices(scores, k=K):
    """Top k in descending order with ties broken by the ascending catalog index."""
    check(scores.ndim==2 and scores.shape[1]>=k and np.isfinite(scores).all(), 'Invalid catalog scores')
    idx = np.argpartition(-scores, k-1, axis=1)[:,:k]
    cutoff = np.take_along_axis(scores, idx[:,-1:],axis=1)
    ties = (scores==cutoff).sum(axis=1)>1
    if ties.any():
        idx[ties] = np.argsort(-scores[ties],kind='stable',axis=1)[:,:k]
    vals = np.take_along_axis(scores,idx,axis=1)
    return np.take_along_axis(idx,np.lexsort((idx,-vals),axis=1),axis=1)


def catalog_predictions(scores, rows, products):
    result = {}
    for row,indices,values in zip(rows,top_indices(scores),scores):
        result[row['sample_id']] = [dict(product_id=products[i],score=float(values[i])) for i in indices]
    return result


def group_recall(truth, preds, products, rows):
    catalog = set(products)
    metrics = {'repeat':[], 'new_to_user':[]}
    for r in rows:
        key = r['sample_id']
        pos = truth[key] & catalog
        if not pos:
            continue
        seen = {products[i-1] for basket in r['full'] for i in basket if i}
        top = set(canonical_ranking(preds[key],catalog)[:K])
        for name,subset in [('repeat',pos&seen), ('new_to_user',pos-seen)]:
            if subset:
                metrics[name].append(len(top & subset)/len(subset))
    return {name+'_recall_at_20':float(np.mean(values)) for name,values in metrics.items()}
