"""K_PIT_FORM hyperparameter sweep.

Trains the V3 full PA model with each candidate K_PIT_FORM, then evaluates
PA Brier on the same OOS window. Best K → run full game backtest separately.

Usage: python _k_sweep.py
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
PYTHON = sys.executable
TRAIN = str(ROOT / '_pa_train_eval.py')

CANDIDATES = [100, 150, 200, 300, 500]

ARGS = [
    '--train-start', '2024-04-01',
    '--cutoff', '2025-06-30',
    '--test-start', '2025-07-01',
    '--test-end', '2025-09-28',
]


def parse_metrics(log_path: Path) -> dict:
    out = {'brier_raw': None, 'brier_cal': None, 'logloss': None, 'top1': None}
    with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            s = line.strip()
            if 'Multiclass Brier' in s:
                # ex: "Multiclass Brier (sum):  raw=0.70287   cal=0.70390"
                try:
                    raw_tok = [t for t in s.split() if t.startswith('raw=')][0]
                    cal_tok = [t for t in s.split() if t.startswith('cal=')][0]
                    out['brier_raw'] = float(raw_tok.split('=')[1])
                    out['brier_cal'] = float(cal_tok.split('=')[1])
                except (IndexError, ValueError):
                    pass
            elif 'Log-loss (cal)' in s:
                try:
                    out['logloss'] = float(s.split(':')[-1].strip())
                except ValueError:
                    pass
            elif 'Top-1 accuracy' in s:
                try:
                    out['top1'] = float(s.split(':')[-1].strip())
                except ValueError:
                    pass
    return out


def main():
    print(f'K_PIT_FORM sweep — candidates: {CANDIDATES}')
    print(f'Each run takes ~5-7 minutes (data extraction is cached after first run).\n')

    results = []
    for k in CANDIDATES:
        log_path = ROOT / f'_k_sweep_K{k}.txt'
        print(f'=== K_PIT_FORM={k} ===')
        env = os.environ.copy()
        env['K_PIT_FORM'] = str(float(k))
        env['PYTHONIOENCODING'] = 'utf-8'

        t0 = time.time()
        with open(log_path, 'w', encoding='utf-8') as logf:
            proc = subprocess.run(
                [PYTHON, '-u', TRAIN] + ARGS,
                env=env, stdout=logf, stderr=subprocess.STDOUT,
            )
        dt = time.time() - t0

        if proc.returncode != 0:
            print(f'  FAILED rc={proc.returncode} (see {log_path.name})')
            results.append({'K': k, 'error': True})
            continue

        m = parse_metrics(log_path)
        m['K'] = k
        m['runtime_s'] = dt
        results.append(m)
        print(f'  Brier raw={m["brier_raw"]}  cal={m["brier_cal"]}  '
              f'logloss={m["logloss"]}  top1={m["top1"]}  ({dt:.0f}s)')

    print('\n' + '=' * 60)
    print(' SUMMARY')
    print('=' * 60)
    print(f'{"K":>5} {"Brier_raw":>11} {"Brier_cal":>11} {"LogLoss":>10} {"Top1":>8}')
    for r in results:
        if r.get('error'):
            print(f'{r["K"]:>5}   ERROR')
            continue
        print(f'{r["K"]:>5} {r["brier_raw"]:>11.5f} {r["brier_cal"]:>11.5f} '
              f'{r["logloss"]:>10.4f} {r["top1"]:>8.4f}')

    valid = [r for r in results if not r.get('error') and r.get('brier_cal') is not None]
    if valid:
        best = min(valid, key=lambda r: r['brier_cal'])
        print(f'\nBest by Brier_cal: K={best["K"]}  ({best["brier_cal"]:.5f})')


if __name__ == '__main__':
    main()
