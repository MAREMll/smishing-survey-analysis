"""Generate 1,000 synthetic survey responses for the smishing susceptibility survey.

Because ethical approval for real data collection was not granted within the project
timeline, the analysis was run on synthetic responses, as directed by the course supervisor.
Each synthetic participant has a latent awareness level (theta) that depends on major,
prior training and study level; each message has its own difficulty.
Output: data/synthetic_responses.csv
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(2611); N = 1000
def pick(o, p): return rng.choice(o, size=N, p=p)

d = pd.DataFrame()
d['gender'] = pick(['ذكر','أنثى'], [.44,.56])
d['age'] = pick(['18–21','22–25','26–30','>30'], [.46,.34,.12,.08])
d['stage'] = pick(['دبلوم','بكالوريوس','دراسات عليا'], [.07,.81,.12])
d['major'] = pick(['حاسب وتقنية','صحي وطبي','هندسي وعلمي','إنساني وإداري وتربوي','أخرى'], [.24,.20,.21,.30,.05])
d['year'] = pick(['1','2','3','4','5+'], [.21,.21,.23,.23,.12])
d['hours'] = pick(['<3','3–6','>6'], [.15,.44,.41])
d['training'] = pick(['نعم','لا','لا أتذكر'], [.34,.51,.15])
th = rng.normal(0,1,N) + np.where(d.major=='حاسب وتقنية',.55,0) + np.where(d.training=='نعم',.45,0) + np.where(d.stage=='دراسات عليا',.2,0)
sus = rng.normal(0,.6,N) + np.where(d.training=='نعم',.25,0)   # general suspicion
d['freq'] = pick(['لا أتلقاها أبدًا','نادرًا','شهريًا','أسبوعيًا','يوميًا'], [.04,.19,.30,.33,.14])
for k,p in {'SMS':.84,'تطبيقات المراسلة':.61,'البريد الإلكتروني':.38,'وسائل التواصل':.34}.items():
    d['ch_'+k] = (rng.random(N)<p) & (d.freq!='لا أتلقاها أبدًا')
d['ch_لا تصلني'] = d.freq=='لا أتلقاها أبدًا'
d['q11'] = np.clip(np.round(3.5+.3*th+rng.normal(0,.9,N)),1,5).astype(int)
cues = {'اسم المرسل':(.50,-.10),'عنوان الرابط':(.52,.18),'الاستعجال/التهديد':(.55,.10),'طلب بيانات/دفع':(.57,.12),'عرض مغرٍ/جائزة':(.45,.06),'أخطاء لغوية':(.35,.03)}
for k,(b,s) in cues.items(): d['cue_'+k] = rng.random(N) < np.clip(b+s*th,.03,.95)
cc = [c for c in d if c.startswith('cue_')]
none = d[cc].sum(axis=1)==0; d['cue_لم أعتمد على علامة'] = none
key = {1:1,2:0,3:1,4:0,5:0,6:1,7:1,8:0,9:0,10:1}          # 1 = fraudulent
diff = {7:1.7,1:1.3,10:1.0,3:.3,6:-.4, 2:1.5,8:.9,4:.4,9:.2,5:-.3}   # higher = easier
score = np.zeros(N)
for m in range(1,11):
    z = 1.0*th + diff[m] + (sus if key[m] else -sus) + rng.normal(0,.5,N)
    if m==6: z -= .9*(d['cue_اسم المرسل'] & ~d['cue_عنوان الرابط'])
    if m==3: z += .6*d['cue_عنوان الرابط']
    pc = 1/(1+np.exp(-z)); pu = .05+.13/(1+np.exp(1.2*th)); r = rng.random(N)
    cor = r < pc*(1-pu); un = (~cor) & (r < pc*(1-pu)+pu)
    R,W = ('احتيالية','آمنة') if key[m] else ('آمنة','احتيالية')
    d[f'm{m}'] = np.where(cor,R,np.where(un,'غير متأكد',W)); score += cor
    d[f'c{m}'] = np.clip(np.round(3.2+.3*(d.q11-3.5)+.35*cor-.9*un+.1*th+rng.normal(0,.8,N)),1,5).astype(int)
d['acc'] = score.astype(int)
items = {'q33 أتحقق من الرابط':0,'q34 أتحقق عبر القناة الرسمية':0,'q35 أضغط الروابط العاجلة (R)':1,'q37 أشارك OTP (R)':1,'q38 أبلغ 330330':0}
base = {'q33 أتحقق من الرابط':3.4,'q34 أتحقق عبر القناة الرسمية':3.3,'q35 أضغط الروابط العاجلة (R)':3.6,'q37 أشارك OTP (R)':4.1,'q38 أبلغ 330330':2.4}
for it,rev in items.items():
    v = np.clip(np.round(base[it]+.5*th+rng.normal(0,.85,N)),1,5).astype(int)
    d[it] = 6-v if rev else v
d['q36'] = np.where(rng.random(N)<.07, rng.choice([1,2,4,5],N), 3)
p_yes = 1/(1+np.exp(1.7+.7*th))
r = rng.random(N); d['q39'] = np.select([r<.03,r<.07,r<.15,r<.15+p_yes],['(بدون إجابة)','أفضل عدم الإجابة','لا أعرف','نعم'],'لا')

if __name__ == '__main__':
    d.to_csv('data/synthetic_responses.csv', index=False)
    print('Saved', len(d), 'responses to data/synthetic_responses.csv')
