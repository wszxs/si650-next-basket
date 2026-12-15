"""Shared, strict ranking evaluator. Pure Python core, no model dependencies."""
from __future__ import annotations
from collections import Counter
import json
import math
from pathlib import Path

GAINS = {'E': 1.0, 'S': 0.1, 'C': 0.01, 'I': 0.0}

def dcg(gains, k=10):
    """Direct gains, not (2**gain - 1); rank discounts are log2(rank + 1)."""
    return math.fsum(float(g) / math.log2(i + 2) for i, g in enumerate(list(gains)[:k]))

def mean(values):
    return math.fsum(values) / len(values) if values else None

def canonical_ranking(items, universe, require_complete=False):
    seen = set()
    scored = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {'product_id', 'score'}:
            raise ValueError('Each prediction item must contain exactly product_id and score')
        product, score = item['product_id'], item['score']
        if not isinstance(product, str) or not product:
            raise ValueError('product_id must be a nonempty string')
        if product in seen:
            raise ValueError(f'Duplicate product: {product}')
        if product not in universe:
            raise ValueError(f'Product outside candidate universe: {product}')
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError('Prediction scores must be finite numbers')
        seen.add(product)
        scored.append((product, float(score)))
    if require_complete and seen != set(universe):
        raise ValueError(f'Incomplete search candidates: {len(seen)} of {len(universe)}')
    return [product for product, _ in sorted(scored, key=lambda x: (-x[1], x[0]))]

def _validate_samples(truth, predictions):
    if not truth:
        raise ValueError('Ground truth population is empty')
    missing, extra = set(truth) - set(predictions), set(predictions) - set(truth)
    if missing or extra:
        raise ValueError(f'Prediction sample IDs do not match: {len(missing)} missing, {len(extra)} extra')

def evaluate_recommendation(truth, predictions, catalog):
    """truth maps sample_id to the FULL next basket, including out-of-catalog items."""
    catalog = set(catalog)
    if not catalog:
        raise ValueError('Training catalog is empty')
    _validate_samples(truth, predictions)
    details, retrieved = [], set()
    ndcgs, recalls, hits = [], [], []
    excluded = outside = target_items = short_all = short_eligible = 0
    for sample_id in sorted(truth):
        target = set(truth[sample_id])
        if not target:
            raise ValueError('Raw target basket must not be empty')
        positives = target & catalog
        ranking = canonical_ranking(predictions[sample_id], catalog)
        target_items += len(target)
        outside += len(target - catalog)
        short_all += len(ranking) < 20
        row = {'sample_id': sample_id, 'target_size': len(target), 'positive_count': len(positives),
            'outside_catalog_count': len(target - catalog), 'ranking_length': len(ranking),
            'eligible': bool(positives), 'ndcg_at_10': None, 'recall_at_20': None, 'hit_rate_at_20': None}
        if positives:
            gain = [int(p in positives) for p in ranking[:10]]
            ndcg = dcg(gain) / dcg([1] * min(10, len(positives)))
            matched = len(set(ranking[:20]) & positives)
            recall, hit = matched / len(positives), float(matched > 0)
            ndcgs.append(ndcg); recalls.append(recall); hits.append(hit)
            retrieved.update(ranking[:20])
            short_eligible += len(ranking) < 20
            row.update(ndcg_at_10=ndcg, recall_at_20=recall, hit_rate_at_20=hit)
        else:
            excluded += 1
        details.append(row)
    return {'metrics': {'ndcg_at_10': mean(ndcgs), 'recall_at_20': mean(recalls),
            'hit_rate_at_20': mean(hits),
            'catalog_coverage_at_20': len(retrieved) / len(catalog) if ndcgs else None},
        'population': {'samples_total': len(truth), 'samples_eligible': len(ndcgs),
            'empty_positive_samples': excluded, 'empty_positive_fraction': excluded / len(truth),
            'target_item_occurrences': target_items, 'outside_catalog_target_items': outside,
            'outside_catalog_target_fraction': outside / target_items,
            'catalog_size': len(catalog), 'unique_recommended_products_at_20': len(retrieved),
            'short_predictions_all': short_all, 'short_predictions_eligible': short_eligible},
        'per_sample': details}

def evaluate_search(truth, predictions):
    """truth maps query ID to {candidate product ID: ESCI label}."""
    _validate_samples(truth, predictions)
    details, ndcgs, precisions = [], [], []
    zero_idcg = short = 0
    for sample_id in sorted(truth):
        labels = truth[sample_id]
        if not labels or any(label not in GAINS for label in labels.values()):
            raise ValueError('Search truth requires a nonempty candidate set and valid ESCI labels')
        ranking = canonical_ranking(predictions[sample_id], set(labels), require_complete=True)
        ideal = dcg(sorted((GAINS[label] for label in labels.values()), reverse=True))
        ndcg = dcg([GAINS[labels[p]] for p in ranking[:10]]) / ideal if ideal > 0 else None
        precision = sum(labels[p] == 'E' for p in ranking[:10]) / 10
        if ndcg is None:
            zero_idcg += 1
        else:
            ndcgs.append(ndcg)
        precisions.append(precision)
        short += len(labels) < 10
        details.append({'sample_id': sample_id, 'candidate_count': len(labels), 'idcg_at_10': ideal,
            'ndcg_at_10': ndcg, 'exact_precision_at_10': precision})
    return {'metrics': {'ndcg_at_10': mean(ndcgs), 'exact_precision_at_10': mean(precisions)},
        'population': {'queries_total': len(truth), 'queries_ndcg_eligible': len(ndcgs),
            'zero_idcg_queries': zero_idcg, 'zero_idcg_fraction': zero_idcg / len(truth),
            'queries_fewer_than_10': short, 'fraction_fewer_than_10': short / len(truth)},
        'per_sample': details}

def read_predictions(path, task, split, model=None):
    predictions, models = {}, set()
    with Path(path).open(encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            record = json.loads(line)
            if set(record) != {'task', 'model', 'split', 'sample_id', 'items'}:
                raise ValueError(f'Invalid prediction record at line {number}')
            if record['task'] != task or record['split'] != split:
                raise ValueError('Prediction task or split mismatch')
            if not isinstance(record['model'], str) or not record['model']:
                raise ValueError('A nonempty model name is required')
            if not isinstance(record['sample_id'], str) or not record['sample_id'] or not isinstance(record['items'], list):
                raise ValueError('sample_id must be text and items must be a list')
            if record['sample_id'] in predictions:
                raise ValueError('Duplicate prediction sample')
            predictions[record['sample_id']] = record['items']
            models.add(record['model'])
    if len(models) != 1 or (model is not None and models != {model}):
        raise ValueError('Prediction file must contain exactly the intended model')
    return next(iter(models)), predictions

def write_predictions(path, task, split, model, predictions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for sample_id in sorted(predictions):
            f.write(json.dumps({'task': task, 'model': model, 'split': split,
                'sample_id': str(sample_id), 'items': predictions[sample_id]}, allow_nan=False) + '\n')

def scored_ranking(products):
    """Represent an already ordered list with unique, strictly descending rank scores."""
    return [{'product_id': str(p), 'score': float(len(products) - i)} for i, p in enumerate(products)]
