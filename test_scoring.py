"""Test cases TC-03 to TC-10 from Table 5.1. Run: python test_scoring.py"""
import pandas as pd
from smishing_scoring import KEY, score, apply_attention_check, behavior_score

SAFE, FRAUD, UNSURE = 'آمنة', 'احتيالية', 'غير متأكد'
BASE = {f'm{m}': a for m, a in KEY.items()}
BASE.update({f'c{m}': 3 for m in KEY})
BASE.update({q: 'أحيانًا' for q in ['q33', 'q34', 'q35', 'q36', 'q37', 'q38']})
def row(**kw): r = dict(BASE); r.update(kw); return r
def run(r): return score(pd.DataFrame([r])).iloc[0]

def test_all():
    assert run(row()).accuracy == 10                                              # TC-03
    assert run(row(**{f'm{m}': UNSURE for m in KEY})).accuracy == 0               # TC-04
    assert run(row(**{f'm{m}': (SAFE if a == FRAUD else FRAUD) for m, a in KEY.items()})).accuracy == 0  # TC-05
    assert len(apply_attention_check(pd.DataFrame([row(q36='دائمًا'), row()]))) == 1  # TC-06
    safest = row(q33='دائمًا', q34='دائمًا', q35='أبدًا', q37='أبدًا', q38='دائمًا')
    riskiest = row(q33='أبدًا', q34='أبدًا', q35='دائمًا', q37='دائمًا', q38='أبدًا')
    assert behavior_score(pd.DataFrame([safest])).iloc[0] == 5.0                   # TC-07
    assert behavior_score(pd.DataFrame([riskiest])).iloc[0] == 1.0                 # TC-08
    r = row(**{f'c{m}': 5 for m in KEY}); r.update({f'm{m}': UNSURE for m in list(KEY)[2:]})
    out = run(r); assert out.accuracy == 2 and out.gap == 80 and out.confidence_group == 'Overconfident'   # TC-09
    out = run(row(**{f'c{m}': 1 for m in KEY}))
    assert out.gap == -100 and out.confidence_group == 'Underconfident'                                    # TC-10
    print('All test cases passed (TC-03 to TC-10).')

if __name__ == '__main__':
    test_all()
