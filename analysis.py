"""Run the full analysis on the survey data and print every number used in Chapter 5.

Usage:  python analysis.py data/synthetic_responses.csv
The same script can be applied to the real Microsoft Forms export after renaming the
columns to the names used here (see README.md).
"""
import sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from smishing_scoring import KEY, SCALE, BEHAVIOR, score
warnings.filterwarnings('ignore')

path = sys.argv[1] if len(sys.argv) > 1 else 'data/synthetic_responses.csv'
raw = pd.read_csv(path)
print(f'Responses loaded: {len(raw)}')

# put behaviour answers in the same form as the Microsoft Forms export (Arabic words)
words = {v: k for k, v in SCALE.items()}
rename = {c: c.split()[0] for c in raw.columns if c.startswith('q3')}
df = raw.rename(columns=rename)
for c in BEHAVIOR + ['q36']:
    df[c] = df[c].map(words)

s = score(df)
n = len(s)
print(f'Excluded by attention check: {len(raw) - n}  |  valid n = {n}\n')
pct = lambda x: f'{x*100:.1f}%'

print('== Sample ==')
for c in ['gender', 'age', 'stage', 'major', 'training', 'freq']:
    print(c, '; '.join(f'{k}: {pct(v)}' for k, v in s[c].value_counts(normalize=True).items()))
for c in [c for c in s if c.startswith('ch_')]:
    print(c, pct(s[c].mean()))

print('\n== Per message (correct / wrong / not sure) ==')
for m, ans in KEY.items():
    v = s[f'm{m}'].value_counts(normalize=True)
    wrong = 'آمنة' if ans == 'احتيالية' else 'احتيالية'
    print(m, ans, pct(v.get(ans, 0)), pct(v.get(wrong, 0)), pct(v.get('غير متأكد', 0)))

fraud = [m for m, a in KEY.items() if a == 'احتيالية']; legit = [m for m in KEY if m not in fraud]
hits = sum((s[f'm{m}'] == 'احتيالية') for m in fraud)
legit_ok = sum((s[f'm{m}'] == 'آمنة') for m in legit)
false_alarm = sum((s[f'm{m}'] == 'احتيالية') for m in legit)
fooled = sum((s[f'm{m}'] == 'آمنة') for m in fraud) > 0
print(f'\nAccuracy mean {s.accuracy.mean():.2f} SD {s.accuracy.std():.2f} | fraud {hits.mean():.2f}/5 | '
      f'legit {legit_ok.mean():.2f}/5 | false alarms {false_alarm.mean():.2f} | fooled >=1: {pct(fooled.mean())}')

print('\n== Sender name vs link ==')
g = s['cue_اسم المرسل']; c2, p, _, _ = stats.chi2_contingency(pd.crosstab(g, s.m6 == 'آمنة'))
print(f'Fooled by msg 6: relied on sender {pct((s[g].m6=="آمنة").mean())} vs others {pct((s[~g].m6=="آمنة").mean())}, chi2={c2:.2f}, p={p:.4f}')
g = s['cue_عنوان الرابط']; t, p = stats.ttest_ind(s[g].accuracy, s[~g].accuracy, equal_var=False)
print(f'Link cue accuracy {s[g].accuracy.mean():.2f} vs {s[~g].accuracy.mean():.2f}, t={t:.2f}, p={p:.4f}')
print('Cues:', '; '.join(f'{c[4:]}: {pct(s[c].mean())}' for c in s if c.startswith('cue_')))

print('\n== Group comparisons ==')
for c in ['training', 'major', 'stage', 'age', 'hours', 'year']:
    F, p = stats.f_oneway(*[x.accuracy for _, x in s.groupby(c)])
    print(c, f'F={F:.2f} p={p:.4f} |', ', '.join(f'{k}: {v:.2f}' for k, v in s.groupby(c).accuracy.mean().items()))
for c, a, b in [('gender', 'ذكر', 'أنثى'), ('training', 'نعم', 'لا')]:
    x, y = s[s[c] == a].accuracy, s[s[c] == b].accuracy
    t, p = stats.ttest_ind(x, y, equal_var=False); d = (x.mean() - y.mean()) / np.sqrt((x.var() + y.var()) / 2)
    print(f't-test {c}: {x.mean():.2f} vs {y.mean():.2f}, t={t:.2f}, p={p:.4f}, d={d:.2f}')
fm = {'لا أتلقاها أبدًا': 1, 'نادرًا': 2, 'شهريًا': 3, 'أسبوعيًا': 4, 'يوميًا': 5}
r, p = stats.spearmanr(s.freq.map(fm), s.accuracy); print(f'Exposure frequency vs accuracy: rho={r:.2f}, p={p:.4f}')

print('\n== Security behaviour ==')
items = df.loc[s.index, BEHAVIOR].replace(SCALE).astype(int); items[['q35', 'q37']] = 6 - items[['q35', 'q37']]
k = items.shape[1]; alpha = k / (k - 1) * (1 - items.var(ddof=1).sum() / items.sum(axis=1).var(ddof=1))
r, p = stats.pearsonr(s.behavior, s.accuracy)
print(f'Mean {s.behavior.mean():.2f} SD {s.behavior.std():.2f} alpha {alpha:.2f} | r with accuracy {r:.2f} p={p:.4f}')
print('Items:', ', '.join(f'{c}: {items[c].mean():.2f}' for c in BEHAVIOR))

print('\n== Confidence ==')
mc = s[[f'c{m}' for m in KEY]].mean(axis=1)
r, p = stats.pearsonr(mc, s.accuracy); r11, _ = stats.pearsonr(s.q11, s.accuracy)
print(f'Mean confidence {mc.mean():.2f} ({(mc.mean()-1)/4*100:.1f}%) vs accuracy {s.accuracy.mean()*10:.1f}% | r={r:.2f} | general confidence r={r11:.2f}')
for gname, x in s.groupby('confidence_group'):
    print(f'{gname}: n={len(x)} ({len(x)/n*100:.1f}%) acc {x.accuracy.mean():.2f} conf {mc[x.index].mean():.2f} '
          f'deceived before {pct((x.q39=="نعم").mean())} training {pct((x.training=="نعم").mean())}')
q = s[s.q39.isin(['نعم', 'لا'])]; t, p = stats.ttest_ind(q[q.q39 == 'نعم'].accuracy, q[q.q39 == 'لا'].accuracy, equal_var=False)
print(f'Past victimization: {pct((s.q39=="نعم").mean())} | accuracy {q[q.q39=="نعم"].accuracy.mean():.2f} vs {q[q.q39=="لا"].accuracy.mean():.2f}, t={t:.2f}, p={p:.4f}')

print('\n== Multiple regression (accuracy) ==')
X = pd.get_dummies(s[['major', 'training', 'gender']], drop_first=True).astype(float); X['q11'] = s.q11; X['behavior'] = s.behavior
A = np.column_stack([np.ones(n), X.values]); y = s.accuracy.values.astype(float)
b = np.linalg.lstsq(A, y, rcond=None)[0]; e = y - A @ b; dof = n - A.shape[1]
se = np.sqrt(np.diag(e @ e / dof * np.linalg.inv(A.T @ A)))
print(f'R2 = {1 - e @ e / ((y - y.mean()) @ (y - y.mean())):.3f}')
for nm, bb, ss in zip(['const'] + list(X.columns), b, se):
    print(f'  {nm}: b={bb:.2f}, p={2*stats.t.sf(abs(bb/ss), dof):.4f}')
