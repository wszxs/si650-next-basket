"""Rebuild the retail tables independently of the archived experiment."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'configs/stage1.json').read_text(encoding='utf-8'))
RAW = ROOT / 'data/raw'
OUT = ROOT / 'rebuild/data/processed'
REPORT = ROOT / 'rebuild/reports'

def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Canonical Arrow schema avoids pandas 3 nested ArrowDtype round-trip metadata errors.
    table = pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata(None)
    pq.write_table(table, path, compression='snappy')

def csv(df, name):
    path = REPORT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding='utf-8-sig')

def time_split(t):
    if t < pd.Timestamp(CFG['retail']['validation_start']):
        return 'train'
    if t < pd.Timestamp(CFG['retail']['test_start']):
        return 'validation'
    return 'test'

def stable_key(s):
    return hashlib.sha256(f"{CFG['seed']}:{s}".encode('utf-8')).hexdigest()

def prepare_retail():
    out = OUT / 'retail'
    out.mkdir(parents=True, exist_ok=True)
    cache = ROOT / 'rebuild/data/interim/retail_raw.parquet'
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        print('Reading both retail worksheets...', flush=True)
        sheets = pd.read_excel(RAW / 'online_retail_II.xlsx', sheet_name=None,
            dtype={'Invoice': str, 'StockCode': str, 'Customer ID': str, 'Description': str, 'Country': str})
        parts = []
        for sheet, part in sheets.items():
            part['source_sheet'] = sheet
            part['source_row'] = np.arange(2, len(part) + 2)
            parts.append(part)
        df = pd.concat(parts, ignore_index=True).rename(columns={
            'Invoice': 'invoice_id', 'StockCode': 'product_id', 'Description': 'description',
            'Quantity': 'quantity', 'InvoiceDate': 'timestamp', 'Price': 'unit_price',
            'Customer ID': 'customer_id', 'Country': 'country'})
        save(df, cache)
    raw_n = len(df)
    raw_columns = [c for c in df.columns if not c.startswith('source_')]
    exact_duplicate = df.duplicated(raw_columns)
    sheet_counts = df.groupby('source_sheet').size().to_dict()
    for col in ['invoice_id', 'product_id', 'customer_id']:
        df[col] = df[col].astype('string').str.strip().str.replace(r'\.0$', '', regex=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['description'] = df['description'].fillna('').astype(str).str.strip()
    for col in ['quantity', 'unit_price']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    removed, steps = [], []
    def reject(mask, rule):
        nonlocal df
        mask = mask.fillna(True)
        n_before = len(df)
        gone = df.loc[mask, ['source_sheet', 'source_row', 'customer_id', 'invoice_id', 'product_id']].copy()
        gone['reason'] = rule
        removed.append(gone)
        df = df.loc[~mask].copy()
        steps.append({'rule': rule, 'before_rows': n_before, 'removed_rows': len(gone), 'remaining_rows': len(df)})
    reject(df['customer_id'].isna() | df['customer_id'].eq(''), 'missing_customer_id')
    reject(df['invoice_id'].isna() | df['product_id'].isna() | df['timestamp'].isna(), 'missing_invoice_product_or_time')
    reject(df['invoice_id'].str.upper().str.startswith('C'), 'cancelled_invoice')
    reject(df['quantity'].isna() | df['quantity'].le(0), 'nonpositive_or_missing_quantity')
    reject(df['unit_price'].isna() | df['unit_price'].le(0), 'nonpositive_or_missing_price')
    merchandise = df['product_id'].str.fullmatch(CFG['retail']['product_code_regex'], na=False) | df['product_id'].isin(CFG['retail']['merchandise_code_exceptions'])
    nonmerch = ~merchandise
    code_report = df.loc[nonmerch].groupby('product_id', dropna=False).agg(
        rows=('product_id', 'size'), example_description=('description', 'first')).reset_index()
    csv(code_report, 'tables/retail_excluded_codes.csv')
    reject(nonmerch, 'non_merchandise_code')
    reject(exact_duplicate.loc[df.index], 'exact_duplicate_raw_row')
    reject((df['timestamp'] < pd.Timestamp(CFG['retail']['train_start'])) |
        (df['timestamp'] >= pd.Timestamp(CFG['retail']['end_exclusive'])), 'outside_study_dates')
    assert raw_n == len(df) + sum(s['removed_rows'] for s in steps)
    csv(pd.DataFrame(steps), 'tables/retail_cleaning.csv')
    save(pd.concat(removed, ignore_index=True), out / 'excluded_rows.parquet')
    df = df.sort_values(['timestamp', 'customer_id', 'invoice_id', 'product_id', 'source_sheet', 'source_row'])
    invoices = df.groupby(['customer_id', 'invoice_id'], sort=True).agg(
        timestamp=('timestamp', 'max'), first_line_time=('timestamp', 'min'),
        source_rows=('product_id', 'size')).reset_index()
    unusual_invoice_times = invoices[invoices.timestamp != invoices.first_line_time]
    csv(unusual_invoice_times, 'tables/invoices_with_multiple_times.csv')
    df = df.merge(invoices[['customer_id', 'invoice_id', 'timestamp']].rename(columns={'timestamp': 'basket_time'}),
        on=['customer_id', 'invoice_id'], how='left', validate='many_to_one')
    df['split'] = df['basket_time'].map(time_split)
    save(df, out / 'clean_transactions.parquet')
    baskets = df.groupby(['customer_id', 'basket_time'], sort=True).agg(
        product_ids=('product_id', lambda s: sorted(set(s))),
        invoice_ids=('invoice_id', lambda s: sorted(set(s))),
        transaction_rows=('product_id', 'size')).reset_index().rename(columns={'basket_time': 'timestamp'})
    baskets['basket_id'] = [f'{u}:{t.isoformat()}' for u, t in zip(baskets.customer_id, baskets.timestamp)]
    baskets['split'] = baskets.timestamp.map(time_split)
    baskets['basket_size'] = baskets.product_ids.map(len)
    assert baskets.basket_id.is_unique
    train = df[df.split == 'train']
    catalog_ids = sorted(train.product_id.unique())
    catalog_set = set(catalog_ids)
    nonempty = train[train.description.ne('')].drop_duplicates('product_id', keep='first').set_index('product_id')
    first_seen = train.groupby('product_id').timestamp.min()
    catalog = pd.DataFrame({'product_id': catalog_ids, 'item_index': np.arange(1, len(catalog_ids) + 1)})
    catalog['description'] = [nonempty.loc[p, 'description'] if p in nonempty.index else '' for p in catalog_ids]
    catalog['description_source_time'] = [nonempty.loc[p, 'timestamp'] if p in nonempty.index else pd.NaT for p in catalog_ids]
    catalog['first_seen'] = catalog.product_id.map(first_seen)
    catalog['text'] = [d if d else f'Product {p}' for p, d in zip(catalog.product_id, catalog.description)]
    save(catalog, out / 'catalog.parquet')
    index_map = dict(zip(catalog.product_id, catalog.item_index))
    baskets['item_indices'] = baskets.product_ids.map(lambda items: [int(index_map.get(x, 0)) for x in items])
    baskets['history_count'] = baskets.groupby('customer_id').cumcount()
    save(baskets, out / 'baskets.parquet')
    samples = []
    for user, group in baskets.groupby('customer_id', sort=True):
        history, seen, previous_time = [], set(), None
        for row in group.itertuples(index=False):
            assert previous_time is None or previous_time < row.timestamp
            if history:
                pos = sorted(set(row.product_ids) & catalog_set)
                samples.append({'sample_id': row.basket_id, 'customer_id': user, 'target_time': row.timestamp,
                    'split': row.split, 'history_basket_ids': history.copy(), 'history_count': len(history),
                    'target_product_ids': row.product_ids, 'positive_product_ids': pos,
                    'outside_catalog_product_ids': sorted(set(row.product_ids) - catalog_set),
                    'positive_count': len(pos), 'target_size': len(row.product_ids),
                    'repeat_positive_count': len(set(pos) & seen),
                    'repeat_target_count': len(set(row.product_ids) & seen),
                    'eligible_for_main_metrics': bool(pos), 'last_history_time': previous_time})
            history.append(row.basket_id)
            seen.update(row.product_ids)
            previous_time = row.timestamp
    samples = pd.DataFrame(samples)
    for split in ['train', 'validation', 'test']:
        save(samples[samples.split == split], out / f'{split}_samples.parquet')
    stats = []
    for split in ['train', 'validation', 'test']:
        b, s, tx = baskets[baskets.split == split], samples[samples.split == split], df[df.split == split]
        n_target = int(s.target_size.sum())
        n_pos = int(s.positive_count.sum())
        stats.append({'split': split, 'transaction_rows': len(tx), 'users': b.customer_id.nunique(),
            'products': tx.product_id.nunique(), 'baskets': len(b), 'samples_with_history': len(s),
            'no_history_baskets': int(b.history_count.eq(0).sum()),
            'main_metric_samples': int(s.eligible_for_main_metrics.sum()),
            'empty_positive_samples': int(s.positive_count.eq(0).sum()),
            'empty_positive_fraction': float(s.positive_count.eq(0).mean()),
            'target_item_occurrences': n_target, 'in_catalog_target_item_occurrences': n_pos,
            'outside_catalog_target_item_occurrences': n_target - n_pos,
            'target_catalog_coverage': n_pos / n_target,
            'repeat_fraction_all_target_items': float(s.repeat_target_count.sum() / n_target),
            'repeat_fraction_in_catalog_positives': float(s.repeat_positive_count.sum() / n_pos),
            'median_baskets_per_user_in_split': float(b.groupby('customer_id').size().median()),
            'median_basket_size': float(b.basket_size.median()),
            'median_history_baskets': float(s.history_count.median()),
            'first_target_time': str(s.target_time.min()), 'last_target_time': str(s.target_time.max())})
    csv(pd.DataFrame(stats), 'tables/retail_splits.csv')
    # Stratified, deterministic evidence packet; future data here selects audit cases only, never model inputs.
    chosen = {}
    def choose(users, reason, limit):
        count = 0
        for user in sorted(set(users), key=stable_key):
            if user not in chosen:
                chosen[user] = reason
                count += 1
                if count >= limit:
                    break
    choose(samples.loc[(samples.target_time - pd.Timestamp('2011-06-01')).abs() <= pd.Timedelta(days=7), 'customer_id'], 'near_validation_boundary', 4)
    choose(samples.loc[(samples.target_time - pd.Timestamp('2011-09-01')).abs() <= pd.Timedelta(days=7), 'customer_id'], 'near_test_boundary', 4)
    choose(samples.loc[samples.target_size > samples.positive_count, 'customer_id'], 'outside_catalog_targets', 4)
    choose(baskets.loc[baskets.invoice_ids.map(len) > 1, 'customer_id'], 'same_time_orders_merged', 4)
    choose(baskets.groupby('customer_id').size().loc[lambda x: x <= 2].index, 'short_history', max(0, 20 - len(chosen)))
    if len(chosen) < 20:
        choose(baskets.customer_id, 'deterministic_fill', 20 - len(chosen))
    assert len(chosen) == 20
    audit_summary, audit_lines, evidence = [], [], []
    for ordinal, (user, reason) in enumerate(chosen.items(), 1):
        group = baskets[baskets.customer_id == user]
        user_samples = samples[samples.customer_id == user]
        passed = bool(group.timestamp.is_monotonic_increasing and group.timestamp.is_unique
            and (user_samples.last_history_time < user_samples.target_time).all())
        audit_summary.append({'audit_user': f'U{ordinal:02d}', 'customer_id': user, 'selection_reason': reason,
            'baskets': len(group), 'eligible_history_samples': len(user_samples),
            'outside_catalog_target_items': int((user_samples.target_size - user_samples.positive_count).sum()),
            'strict_chronology_pass': passed, 'review_status': 'automated_checks_complete'})
        history = []
        for row in group.itertuples(index=False):
            audit_lines.append({'audit_user': f'U{ordinal:02d}', 'customer_id': user, 'basket_id': row.basket_id,
                'timestamp': row.timestamp, 'split': row.split, 'invoice_ids': row.invoice_ids,
                'product_ids': row.product_ids, 'positive_product_ids': sorted(set(row.product_ids) & catalog_set),
                'history_basket_ids': history.copy()})
            history.append(row.basket_id)
        evidence.append({'audit_user': f'U{ordinal:02d}', 'customer_id': user, 'reason': reason,
            'baskets': len(group), 'sample_count': len(user_samples),
            'split_counts': group.split.value_counts().to_dict(),
            'first_basket': str(group.timestamp.min()), 'last_basket': str(group.timestamp.max()),
            'merged_orders': int(group.invoice_ids.map(len).gt(1).sum()),
            'outside_catalog_target_items': int((user_samples.target_size - user_samples.positive_count).sum()),
            'max_history_baskets': int(group.history_count.max()), 'strict_chronology_pass': passed})
    csv(pd.DataFrame(audit_summary), 'audit/timeline_audit_20_users.csv')
    dump(REPORT / 'audit/timeline_audit_20_users.json', audit_lines)
    dump(REPORT / 'audit/timeline_review_evidence.json', evidence)
    audit_tx = df[df.customer_id.isin(chosen)].copy()
    save(audit_tx, REPORT / 'audit/source_transactions_20_users.parquet')
    summary = {'raw_rows': raw_n, 'sheet_rows': sheet_counts, 'clean_rows': len(df),
        'clean_users': df.customer_id.nunique(), 'clean_products': df.product_id.nunique(),
        'invoices': len(invoices), 'baskets': len(baskets), 'catalog_products': len(catalog),
        'catalog_empty_descriptions': int(catalog.description.eq('').sum()),
        'same_time_orders_merged': len(invoices) - len(baskets),
        'invoices_with_multiple_times': len(unusual_invoice_times),
        'all_samples': len(samples), 'cleaning': steps, 'splits': stats,
        'audit_users': len(chosen), 'audit_automated_pass': all(x['strict_chronology_pass'] for x in audit_summary)}
    dump(REPORT / 'retail_summary.json', summary)
    print('Retail complete:', {k: v for k, v in summary.items() if not isinstance(v, (dict, list))}, flush=True)


if __name__ == '__main__':
    REPORT.mkdir(parents=True, exist_ok=True)
    prepare_retail()
