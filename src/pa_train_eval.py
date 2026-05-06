"""Train V3 PA model with FULL feature set (no whitelist) + l2_2 params,
then evaluate on the same test window as _diagnose_pa_brier.py."""
import argparse
import gzip
import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

CSV_PATH = ROOT / 'combined_statcast_2024_2025.csv'
PROFILE_CACHE = ROOT / 'data' / 'profile_cache'

MODEL_OUT = ROOT / 'matchup_v3_full_model.txt'
CAL_OUT = ROOT / 'matchup_v3_full_calibrators.pkl'
META_OUT = ROOT / 'matchup_v3_full_meta.json'

PARAMS = {
    'objective': 'multiclass',
    'num_class': 7,
    'metric': 'multi_logloss',
    'learning_rate': 0.01,
    'num_leaves': 31,
    'max_depth': 6,
    'min_child_samples': 100,
    'feature_fraction': 0.5,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'lambda_l1': 5.0,
    'lambda_l2': 2.0,
    'min_gain_to_split': 0.5,
    'verbose': -1,
    'seed': 42,
}


def load_profiles(cutoff):
    path = PROFILE_CACHE / f'profiles_{cutoff}.pkl.gz'
    with gzip.open(path, 'rb') as f:
        prof = pickle.load(f)
    bd = prof.get('batters', prof.get('batter_profiles', {}))
    pdd = prof.get('pitchers', prof.get('pitcher_profiles', {}))
    print(f'  Loaded profiles_{cutoff}.pkl.gz ({len(bd)} batters, {len(pdd)} pitchers)')
    return bd, pdd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-start', default='2024-04-01')
    ap.add_argument('--cutoff', default='2025-09-01')
    ap.add_argument('--test-start', default='2025-09-08')
    ap.add_argument('--test-end', default='2025-09-14')
    args = ap.parse_args()

    print('=' * 70)
    print(' V3 FULL-FEATURE train + evaluate')
    print('=' * 70)
    print(f' Train: {args.train_start} -> {args.test_start} (exclusive)')
    print(f' Test:  {args.test_start} -> {args.test_end}')
    print()

    from train_matchup_model_v2 import _extract_season_samples_v3, V3_LABEL_MAP, V3_LABEL_NAMES
    n_classes = 7

    bd, pdd = load_profiles(args.cutoff)

    print(f'\nExtracting PAs {args.train_start} -> {args.test_end}...')
    t0 = time.time()
    rows, labels, _ = _extract_season_samples_v3(
        CSV_PATH, bd, pdd,
        date_start=args.train_start, date_end=args.test_end,
    )
    print(f'  Extracted {len(rows):,} PAs in {time.time()-t0:.1f}s')

    print('  Reading game_date metadata to split train/test...')
    df_meta = pd.read_csv(
        CSV_PATH,
        usecols=['game_date', 'events', 'game_pk', 'at_bat_number'],
        low_memory=False,
    )
    df_meta = df_meta[df_meta['events'].isin(V3_LABEL_MAP.keys())]
    df_meta = df_meta[(df_meta['game_date'] >= args.train_start) &
                      (df_meta['game_date'] <= args.test_end)]
    df_meta = df_meta.sort_values(['game_date', 'game_pk', 'at_bat_number']).reset_index(drop=True)
    if len(df_meta) != len(rows):
        n = min(len(df_meta), len(rows))
        print(f'  WARN: meta {len(df_meta)} vs extracted {len(rows)} - truncating to {n}')
        df_meta = df_meta.iloc[:n].copy()
        rows = rows[:n]
        labels = labels[:n]

    dates = df_meta['game_date'].values
    train_mask = dates < args.test_start
    test_mask = (dates >= args.test_start) & (dates <= args.test_end)

    feature_names = sorted({k for r in rows for k in r.keys()})
    print(f'\n  TOTAL feature columns discovered: {len(feature_names)}')

    print('  Building X matrix...')
    X_full = np.zeros((len(rows), len(feature_names)), dtype=np.float32)
    feat_to_idx = {f: i for i, f in enumerate(feature_names)}
    for ri, r in enumerate(rows):
        for k, v in r.items():
            j = feat_to_idx.get(k)
            if j is not None and v is not None:
                try:
                    X_full[ri, j] = float(v)
                except (TypeError, ValueError):
                    pass

    y_full = np.array(labels, dtype=np.int32)
    X_train_full = X_full[train_mask]
    y_train_full = y_full[train_mask]
    X_test = X_full[test_mask]
    y_test = y_full[test_mask]
    print(f'  Train: {len(y_train_full):,}  Test: {len(y_test):,}')

    indices = np.arange(len(X_train_full))
    idx_tv, idx_cal = train_test_split(indices, test_size=0.15, random_state=42, stratify=y_train_full)
    y_tv = y_train_full[idx_tv]
    idx_tr, idx_val = train_test_split(idx_tv, test_size=0.176, random_state=42, stratify=y_tv)

    df_tr = pd.DataFrame(X_train_full[idx_tr], columns=feature_names)
    df_val = pd.DataFrame(X_train_full[idx_val], columns=feature_names)
    df_cal = pd.DataFrame(X_train_full[idx_cal], columns=feature_names)
    y_tr = y_train_full[idx_tr]
    y_val = y_train_full[idx_val]
    y_cal = y_train_full[idx_cal]

    print(f'\n  Split: train={len(y_tr):,}  val={len(y_val):,}  cal={len(y_cal):,}')

    print('\nTraining LightGBM...')
    t0 = time.time()
    dtrain = lgb.Dataset(df_tr, label=y_tr)
    dval = lgb.Dataset(df_val, label=y_val, reference=dtrain)
    booster = lgb.train(
        PARAMS, dtrain,
        num_boost_round=3000,
        valid_sets=[dval], valid_names=['val'],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
    )
    print(f'  Trained in {time.time()-t0:.1f}s, best_iter={booster.best_iteration}')

    cal_raw = booster.predict(df_cal)
    calibrators = []
    for c in range(n_classes):
        ir = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds='clip')
        ir.fit(cal_raw[:, c], (y_cal == c).astype(float))
        calibrators.append(ir)

    booster.save_model(str(MODEL_OUT))
    with open(CAL_OUT, 'wb') as f:
        pickle.dump({'calibrators': calibrators}, f)
    json.dump({
        'version': 3,
        'architecture': 'single_7class_full',
        'feature_names': feature_names,
        'class_names': V3_LABEL_NAMES,
        'n_classes': n_classes,
        'n_features': len(feature_names),
        'trained': time.strftime('%Y-%m-%d %H:%M'),
        'params': PARAMS,
    }, open(META_OUT, 'w'), indent=2)
    print(f'  Saved {MODEL_OUT.name}, {CAL_OUT.name}, {META_OUT.name}')

    print('\n' + '=' * 70)
    print(' EVALUATION on test window')
    print('=' * 70)
    df_test = pd.DataFrame(X_test, columns=feature_names)
    raw = booster.predict(df_test)
    cal = np.column_stack([calibrators[i].predict(raw[:, i]) for i in range(n_classes)])
    cal = cal / cal.sum(axis=1, keepdims=True)

    one_hot = np.zeros((len(y_test), n_classes), dtype=np.float32)
    one_hot[np.arange(len(y_test)), y_test] = 1.0

    brier_raw = ((raw - one_hot) ** 2).sum(axis=1).mean()
    brier_cal = ((cal - one_hot) ** 2).sum(axis=1).mean()
    brier_per_class = ((cal - one_hot) ** 2).mean(axis=0)
    actual = one_hot.mean(axis=0)
    pred_mean = cal.mean(axis=0)

    eps = 1e-15
    cal_clip = np.clip(cal, eps, 1 - eps)
    log_loss = -np.log(cal_clip[np.arange(len(y_test)), y_test]).mean()
    pred_class = cal.argmax(axis=1)
    top1 = (pred_class == y_test).mean()

    print(f'\n  Multiclass Brier (sum):  raw={brier_raw:.5f}   cal={brier_cal:.5f}')
    print(f'  Log-loss (cal):          {log_loss:.4f}')
    print(f'  Top-1 accuracy:          {top1:.4f}')
    print()
    print(f'  {"class":<12}{"actual%":>9}{"pred%":>9}{"bias":>9}{"Brier":>10}')
    for c, name in enumerate(V3_LABEL_NAMES):
        print(f'  {name:<12}{actual[c]*100:>8.2f}%{pred_mean[c]*100:>8.2f}%'
              f'{(pred_mean[c]-actual[c])*100:>+8.2f}%{brier_per_class[c]:>10.5f}')

    print('\n  Top-1% bucket gap per class (actual - pred; + = underconf, - = overconf):')
    for c, name in enumerate(V3_LABEL_NAMES):
        p_c = cal[:, c]
        thresh = np.percentile(p_c, 99)
        m = p_c >= thresh
        if m.sum() < 5:
            print(f'    {name:<12} n/a')
            continue
        gap = (y_test == c).astype(float)[m].mean() - p_c[m].mean()
        tag = ''
        if gap > 0.03: tag = '  <- underconf'
        elif gap < -0.03: tag = '  <- OVERCONF'
        print(f'    {name:<12} n={int(m.sum()):>4d}  pred={p_c[m].mean():.4f}  '
              f'actual={(y_test == c).astype(float)[m].mean():.4f}  gap={gap:+.4f}{tag}')

    print('\n  Top-10% bucket gap per class:')
    for c, name in enumerate(V3_LABEL_NAMES):
        p_c = cal[:, c]
        thresh = np.percentile(p_c, 90)
        m = p_c >= thresh
        if m.sum() < 5:
            continue
        gap = (y_test == c).astype(float)[m].mean() - p_c[m].mean()
        tag = ''
        if gap > 0.03: tag = '  <- underconf'
        elif gap < -0.03: tag = '  <- OVERCONF'
        print(f'    {name:<12} n={int(m.sum()):>4d}  pred={p_c[m].mean():.4f}  '
              f'actual={(y_test == c).astype(float)[m].mean():.4f}  gap={gap:+.4f}{tag}')

    print('\n  Top-30 features by gain:')
    imp = booster.feature_importance(importance_type='gain')
    ranked = sorted(zip(feature_names, imp), key=lambda x: -x[1])
    for name, g in ranked[:30]:
        print(f'    {name:<32s}  {g:>10.1f}')


if __name__ == '__main__':
    main()
