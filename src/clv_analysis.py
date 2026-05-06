"""Compare model predictions against closing market lines.

Three benchmarks on the same 1,154 games:
  1. Model raw_mc_away_win_pct  (uncalibrated 174f model)
  2. Model sim_away_win_pct     (raw + isotonic + alpha=1.0)
  3. Market closing_away_implied (Pinnacle/EU sharp consensus)

Outputs Brier, log loss, calibration buckets, and side-by-side
bucket comparisons so we can answer:
  - Is the market also overconfident in 70%+ buckets?
  - Where does the model disagree with the market?
  - When the model says 80% and the market says 65%, who wins?
"""
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from prediction_tracker import _get_db

db = _get_db()
rows = db.execute("""
    SELECT raw_mc_away_win_pct, sim_away_win_pct,
           closing_away_implied, closing_home_implied,
           actual_winner
    FROM predictions
    WHERE actual_winner IS NOT NULL
      AND raw_mc_away_win_pct IS NOT NULL
      AND closing_away_implied IS NOT NULL
""").fetchall()
db.close()

raw  = np.array([r['raw_mc_away_win_pct'] for r in rows])
cal  = np.array([r['sim_away_win_pct']     for r in rows])
mkt  = np.array([r['closing_away_implied'] for r in rows])
mkt_h = np.array([r['closing_home_implied'] for r in rows])
y    = np.array([1.0 if r['actual_winner'] == 'away' else 0.0 for r in rows])

# DB stores 0-1 scale
if raw.max() > 1.0: raw = raw / 100.0
if cal.max() > 1.0: cal = cal / 100.0

# Market overround removal: vig-adjust so away+home=1
mkt_total = mkt + mkt_h
mkt_fair = mkt / mkt_total

n = len(y)
print(f'Games: {n}')
print(f'Avg market overround: {((mkt_total - 1).mean() * 100):.1f} pp')
print()

print('=' * 60)
print('  HEADLINE METRICS')
print('=' * 60)
print(f'{"":>20}  {"Brier":>8}  {"LogLoss":>8}  {"Acc":>6}')
for name, p in [('raw model', raw), ('cal model', cal),
                ('market (vig)', mkt), ('market (fair)', mkt_fair)]:
    p_clip = np.clip(p, 1e-6, 1-1e-6)
    brier = brier_score_loss(y, p_clip)
    logloss = -(y * np.log(p_clip) + (1-y) * np.log(1-p_clip)).mean()
    acc = ((p > 0.5) == y).mean()
    print(f'{name:>20}  {brier:>8.4f}  {logloss:>8.4f}  {acc:>5.1%}')

# Skill score vs market (Brier reduction)
brier_mkt = brier_score_loss(y, np.clip(mkt_fair, 1e-6, 1-1e-6))
brier_cal = brier_score_loss(y, np.clip(cal, 1e-6, 1-1e-6))
brier_raw = brier_score_loss(y, np.clip(raw, 1e-6, 1-1e-6))
print()
print(f'Skill vs market: cal model {(brier_mkt - brier_cal):+.4f}  '
      f'(positive = model beats market)')
print(f'Skill vs market: raw model {(brier_mkt - brier_raw):+.4f}')

print()
print('=' * 60)
print('  CALIBRATION CURVES (away side)')
print('=' * 60)
print(f'{"bucket":>10}  {"src":>8}  {"n":>5}  {"pred":>7}  {"actual":>7}  {"gap":>7}')
for lo in range(0, 100, 10):
    hi = lo + 10
    for label, p in [('raw',raw),('cal',cal),('mkt_fair',mkt_fair)]:
        m = (p >= lo/100) & (p < hi/100)
        if lo == 90: m = (p >= lo/100) & (p <= hi/100)
        if m.sum() < 3: continue
        pm = p[m].mean() * 100
        am = y[m].mean() * 100
        gap = pm - am
        flag = ' *' if abs(gap) > 5 else ''
        print(f'{lo:>3d}-{hi:<3d}%  {label:>8}  {m.sum():>5d}  {pm:>6.1f}%  {am:>6.1f}%  {gap:>+6.1f}%{flag}')
    print()

print('=' * 60)
print('  WHERE DOES MODEL DISAGREE WITH MARKET?')
print('=' * 60)
disagreement = raw - mkt_fair
print(f'Mean |disagreement|: {np.abs(disagreement).mean()*100:.2f} pp')
print(f'Stdev:               {disagreement.std()*100:.2f} pp')
print(f'Max overcall (model - mkt): {disagreement.max()*100:+.2f} pp')
print(f'Max undercall:              {disagreement.min()*100:+.2f} pp')

# Bucket by disagreement size
print()
print(f'{"disagreement":>16}  {"n":>5}  {"model_pred":>10}  {"mkt_pred":>10}  {"actual":>7}  '
      f'{"model_brier":>11}  {"mkt_brier":>10}')
edges = [(-1.0,-0.20),(-0.20,-0.10),(-0.10,-0.05),(-0.05,0.05),
         (0.05,0.10),(0.10,0.20),(0.20,1.0)]
for lo,hi in edges:
    m = (disagreement >= lo) & (disagreement < hi)
    if m.sum() < 3: continue
    mb = brier_score_loss(y[m], np.clip(raw[m],1e-6,1-1e-6))
    kb = brier_score_loss(y[m], np.clip(mkt_fair[m],1e-6,1-1e-6))
    print(f'{lo*100:>+5.0f} to {hi*100:>+4.0f} pp  {m.sum():>5d}  '
          f'{raw[m].mean()*100:>9.1f}%  {mkt_fair[m].mean()*100:>9.1f}%  '
          f'{y[m].mean()*100:>6.1f}%  {mb:>11.4f}  {kb:>10.4f}')

print()
print('=' * 60)
print('  HIGH-CONFIDENCE MODEL PICKS vs MARKET')
print('=' * 60)
# Filter to games where model is >= 70% on either side
both = np.maximum(raw, 1 - raw)  # max-side confidence (0.5..1)
hi_conf = both >= 0.70
print(f'Games where model >= 70% on either side: {hi_conf.sum()}')
if hi_conf.sum() > 0:
    # Match side polarity
    model_side = np.where(raw >= 0.5, raw, 1-raw)
    market_side = np.where(raw >= 0.5, mkt_fair, 1-mkt_fair)
    actual_side = np.where(raw >= 0.5, y, 1-y)
    m = hi_conf
    print(f'  Model avg pred: {model_side[m].mean()*100:.1f}%')
    print(f'  Market avg:     {market_side[m].mean()*100:.1f}%')
    print(f'  Actual win pct: {actual_side[m].mean()*100:.1f}%')
    print(f'  Model Brier:    {brier_score_loss(actual_side[m], model_side[m]):.4f}')
    print(f'  Market Brier:   {brier_score_loss(actual_side[m], market_side[m]):.4f}')

# Same for >= 80%
hi80 = both >= 0.80
if hi80.sum() > 0:
    print(f'\nGames where model >= 80% on either side: {hi80.sum()}')
    model_side = np.where(raw >= 0.5, raw, 1-raw)
    market_side = np.where(raw >= 0.5, mkt_fair, 1-mkt_fair)
    actual_side = np.where(raw >= 0.5, y, 1-y)
    m = hi80
    print(f'  Model avg pred: {model_side[m].mean()*100:.1f}%')
    print(f'  Market avg:     {market_side[m].mean()*100:.1f}%')
    print(f'  Actual win pct: {actual_side[m].mean()*100:.1f}%')

print()
print('=' * 60)
print('  EDGE ANALYSIS (where model says >+5pp vs market)')
print('=' * 60)
# Side-aware edge: model picks side with positive edge
edge_away = raw - mkt_fair
edge_home = (1-raw) - (1-mkt_fair)
big_edge_away = edge_away >= 0.05
big_edge_home = edge_home >= 0.05
print(f'Bets with >=5pp edge (away side): {big_edge_away.sum()}')
print(f'Bets with >=5pp edge (home side): {big_edge_home.sum()}')

# Performance of those bets
correct_away = (big_edge_away & (y == 1)).sum()
correct_home = (big_edge_home & (y == 0)).sum()
total_bets = big_edge_away.sum() + big_edge_home.sum()
correct = correct_away + correct_home
print(f'Total: {total_bets} bets, {correct} correct ({correct/total_bets*100:.1f}%)')

# ROI assuming -110 to +130 typical pricing
print()
print('Hypothetical ROI at fair-decimal odds (no vig):')
profit = 0.0
for i in range(n):
    if big_edge_away[i]:
        # Bet $1 at fair odds = 1/mkt_fair
        if y[i] == 1:
            profit += (1/mkt_fair[i]) - 1
        else:
            profit -= 1
    if big_edge_home[i]:
        mkt_h_fair = 1 - mkt_fair[i]
        if y[i] == 0:
            profit += (1/mkt_h_fair) - 1
        else:
            profit -= 1
if total_bets > 0:
    print(f'  Profit on {total_bets} unit bets: {profit:+.2f}')
    print(f'  ROI: {profit/total_bets*100:+.2f}%')
