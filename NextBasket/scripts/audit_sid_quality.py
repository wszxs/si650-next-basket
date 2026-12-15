"""Reproduce and inspect the frozen Online Retail II RQ-KMeans codes without replacing them."""
from collections import Counter
import json
import os

from stage3_common import CFG, ROOT, OUT, REPORT, dump, np, pd, sha, verify_inputs

DEST = REPORT / 'sid_quality'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_codes(catalog, vectors, codes, mapping):
    n = len(catalog)
    sid = codes['semantic']
    control = codes['random']
    check(sid.shape == control.shape == (n, 3), 'Code shape')
    check(catalog.product_id.is_unique and catalog.product_id.is_monotonic_increasing, 'Product order')
    check(np.array_equal(codes['item_indices'], np.arange(1, n + 1)) and
          np.array_equal(catalog.item_index, codes['item_indices']), 'Item indices')
    check(vectors.shape == (n, 384) and np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-6),
          'Embedding dimensions or norms')
    check(len(mapping) == n, 'Mapping length')
    counts = Counter()
    for row, a, b, entry in zip(catalog.itertuples(), sid, control, mapping):
        key = tuple(a[:2])
        check(a[2] == counts[key], 'Non-sequential suffix')
        counts[key] += 1
        check(entry == dict(product_id=row.product_id, item_index=row.item_index, description=row.description,
                            semantic_code=a.tolist(), random_code=b.tolist()), 'Mapping discrepancy')
    perm = np.random.default_rng(CFG['seed']).permutation(n)
    check(np.array_equal(perm, codes['permutation']) and np.array_equal(control, sid[perm]), 'Random-ID permutation')
    check(len(set(map(tuple, sid))) == n, 'Non-unique complete codes')
    sizes = list(counts.values())
    return dict(unique_pairs=len(counts), singleton_pairs=sizes.count(1),
                shared_pairs=sum(s > 1 for s in sizes), products_in_shared_pairs=n-sizes.count(1),
                nonzero_suffixes=n-len(counts), largest_group=max(sizes), unique_complete_ids=n,
                size_histogram=dict(sorted(Counter(sizes).items())))


def reproduce(vectors, codes):
    # Independent float64 nearest-center check and a fresh fit in the original float32 precision.
    os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')
    import sklearn
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    cfg = CFG['semantic_codes']
    residual = vectors.astype(np.float64)
    refit = vectors.copy()
    errors = [float(np.square(residual).sum(axis=1).mean())]
    results = []
    with threadpool_limits(limits=4):
        for j in range(cfg['levels']):
            saved = codes[f'centers{j}'].astype(np.float64)
            expected = codes['semantic'][:, j]
            check(saved.shape == (cfg['centroids_per_level'], vectors.shape[1]), 'Centroid shape')
            distances = np.square(saved).sum(axis=1) - 2 * (residual @ saved.T)
            nearest = distances.argmin(axis=1)
            check(np.array_equal(nearest, expected), f'Nearest centroid differs at level {j+1}')
            residual -= saved[nearest]
            errors.append(float(np.square(residual).sum(axis=1).mean()))
            km = KMeans(n_clusters=len(saved), n_init=cfg['kmeans_n_init'],
                        max_iter=cfg['kmeans_max_iter'], random_state=CFG['seed']+j)
            labels = km.fit_predict(refit)
            refit -= km.cluster_centers_[labels]
            results.append(dict(level=j+1, seed=CFG['seed']+j, nearest_matches=len(nearest),
                                refit_matches=int((labels == expected).sum()),
                                max_abs_center_difference=float(np.abs(km.cluster_centers_-saved).max())))
    return dict(sklearn=sklearn.__version__, levels=results, mean_squared_residual_norm=errors,
                reduction_fraction=1-errors[-1]/errors[0])


def prefix_metrics(unit, codes, width):
    """Weight each unordered distinct product pair equally. Exclude singleton groups."""
    frame = pd.DataFrame(codes[:, :width])
    total, pairs = 0., 0
    for idx in frame.groupby(list(frame.columns)).indices.values():
        if len(idx) < 2:
            continue
        rows = unit[idx]
        sim = (rows @ rows.T)[np.triu_indices(len(rows), 1)]
        total += float(sim.sum())
        pairs += sim.size
    check(pairs > 0, 'No within-prefix product pairs')
    return dict(prefix_length=width, pairs=pairs, mean_cosine=total / pairs)


def examples(catalog, unit, sid, rnd):
    # Three manually selected variants and one automatically selected stress case.
    ids = catalog.product_id.tolist()
    selected = [('color', ids.index(a), ids.index(b)) for a, b in [('20866','20867'), ('21478','21479')]]
    selected.append(('size', ids.index('21545'), ids.index('21551')))
    groups = pd.DataFrame(sid[:, :2]).groupby([0, 1]).indices
    idx = max(groups.values(), key=len)
    i, j = np.triu_indices(len(idx), 1)
    pos = (unit[idx] @ unit[idx].T)[i, j].argmin()
    selected.append(('lowest cosine in largest group', idx[i[pos]], idx[j[pos]]))
    records = []
    for label, i, j in selected:
        for k in (i, j):
            records.append(dict(case=label, product_id=ids[k], description=catalog.description.iloc[k],
                                semantic=str(sid[k].tolist()), permuted=str(rnd[k].tolist()),
                                pair_cosine=float(unit[i] @ unit[j]), group_size=len(groups[tuple(sid[k, :2])])))
    return pd.DataFrame(records)


def main():
    paths = ['data/processed/retail/catalog.parquet', 'configs/stage1.json']
    verify_inputs(paths)
    prior = json.loads((REPORT/'code_audit.json').read_text())
    check(sha(OUT/'product_codes.npz') == prior['code_file_sha256'], 'Code file differs from original')
    check(sha(ROOT/'configs/stage3.json') == prior['config_sha256'], 'Config differs from original')
    catalog = pd.read_parquet(ROOT/paths[0]).sort_values('item_index').reset_index(drop=True)
    cutoff = json.loads((ROOT/paths[1]).read_text())['retail']['validation_start']
    check((catalog.first_seen < cutoff).all() and (catalog.description_source_time < cutoff).all()
          and (catalog.text == catalog.description).all(), 'Training description provenance')
    vectors = np.load(OUT/'catalog_embeddings.npy')
    mapping = json.loads((OUT/'product_code_mapping.json').read_text(encoding='utf-8'))
    with np.load(OUT/'product_codes.npz') as archive:
        codes = dict(archive)
    collision = verify_codes(catalog, vectors, codes, mapping)
    rq = reproduce(vectors, codes)
    unit = vectors.astype(np.float64)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    metrics = [dict(assignment=name, **prefix_metrics(unit, codes[name], width))
               for width in (1, 2) for name in ('semantic', 'random')]
    for a, b in zip(metrics[::2], metrics[1::2]):
        check(a['pairs'] == b['pairs'], 'Unmatched pair counts')
    for row in metrics[:2]:
        check(abs(row['mean_cosine'] - prior[row['assignment']+'_prefix_mean_cosine']) < 1e-6,
              'First-token coherence differs from original')
    paths += ['configs/stage3.json', 'reports/stage3/code_audit.json',
              'outputs/stage3/catalog_embeddings.npy', 'outputs/stage3/product_codes.npz',
              'outputs/stage3/product_code_mapping.json']
    summary = dict(catalog_size=len(catalog), encoder=prior['encoder'], revision=prior['encoder_revision'],
                   latest_description=str(catalog.description_source_time.max()), training_end_exclusive=cutoff,
                   quantizer=CFG['semantic_codes'], code_vocab_sizes=prior['code_vocab_sizes'],
                   collision=collision, residual_quantization=rq, prefix_metrics=metrics,
                   permutation_seed=CFG['seed'], verified_permutation=True, verified_catalog_mapping=True,
                   sha256={p:sha(ROOT/p) for p in paths})
    dump(DEST/'audit.json', summary)
    pd.DataFrame(metrics).to_csv(DEST/'prefix_metrics.csv', index=False)
    examples(catalog, unit, codes['semantic'], codes['random']).to_csv(DEST/'examples.csv', index=False)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
