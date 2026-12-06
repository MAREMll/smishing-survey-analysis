"""Draw Figures 5.1-5.4 of the report from the analysis results. Run: python make_figures.py"""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
P, S = '#c0392b', '#2e86ab'
def save(fig, name): fig.tight_layout(); fig.savefig(name, dpi=200); plt.close(fig)

lab = ['1\nParcel', '2\nAbsher', '3\nTikTok', '4\nUB', '5\nETEC', '6\nAbsher\n(fake)', '7\nJob', '8\nAlRajhi', '9\nSMSA', '10\niPhone']
v = [70.8, 72.4, 62.9, 56.0, 43.4, 44.4, 77.6, 62.6, 53.3, 67.1]; t = [1, 0, 1, 0, 0, 1, 1, 0, 0, 1]
fig, ax = plt.subplots(figsize=(7.5, 3.5)); ax.bar(range(10), v, color=[P if x else S for x in t])
for i, x in enumerate(v): ax.text(i, x + 1.5, f'{x:.1f}%', ha='center', fontsize=8.5)
ax.set_xticks(range(10)); ax.set_xticklabels(lab, fontsize=8.5); ax.set_ylim(0, 100); ax.set_ylabel('Correct answers (%)')
ax.legend(handles=[Patch(color=P, label='Fraudulent'), Patch(color=S, label='Legitimate')], loc='upper left', frameon=False, ncol=2)
save(fig, 'figures/fig5_1.png')

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3.1))
a1.bar(['Msg 2\n(legitimate)', 'Msg 6\n(fraudulent)'], [72.4, 44.4], color=[S, P], width=.55)
for i, x in enumerate([72.4, 44.4]): a1.text(i, x + 1.5, f'{x}%', ha='center')
a1.set_ylim(0, 100); a1.set_ylabel('Correct answers (%)'); a1.set_title('Same sender name "Absher"', fontsize=10)
a2.bar(['Relied on\nsender name', 'Did not rely on\nsender name'], [54.0, 39.8], color=['#e67e22', '#95a5a6'], width=.55)
for i, x in enumerate([54.0, 39.8]): a2.text(i, x + 1.5, f'{x}%', ha='center')
a2.set_ylim(0, 100); a2.set_ylabel('Deceived by message 6 (%)'); a2.set_title('Effect of relying on sender name', fontsize=10)
save(fig, 'figures/fig5_2.png')

fig, ax = plt.subplots(figsize=(7.5, 3.2))
labs = ['Training:\nYes', 'Training:\nNo', 'Computing\n& IT', 'Engineering\n& Science', 'Humanities,\nAdmin & Ed.', 'Health &\nMedical']
vals = [6.81, 5.77, 6.75, 6.03, 5.89, 5.77]
ax.bar(range(6), vals, color=['#27ae60', '#95a5a6'] + [S] * 4, width=.6)
for i, x in enumerate(vals): ax.text(i, x + .15, f'{x:.2f}', ha='center')
ax.set_xticks(range(6)); ax.set_xticklabels(labs, fontsize=8.5); ax.set_ylim(0, 10); ax.set_ylabel('Mean accuracy (0–10)'); ax.axvline(1.5, color='#ccc', ls='--')
save(fig, 'figures/fig5_3.png')

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3.1)); g = ['Overconfident\n(10.5%)', 'Calibrated\n(69.7%)', 'Underconfident\n(19.8%)']; c = [P, S, '#27ae60']
a1.bar(g, [2.43, 6.01, 8.39], color=c, width=.6); a1.set_ylim(0, 10); a1.set_ylabel('Mean accuracy (0–10)')
for i, x in enumerate([2.43, 6.01, 8.39]): a1.text(i, x + .2, f'{x}', ha='center')
a2.bar(g, [25.3, 14.7, 8.0], color=c, width=.6); a2.set_ylim(0, 30); a2.set_ylabel('Previously deceived (%)')
for i, x in enumerate([25.3, 14.7, 8.0]): a2.text(i, x + .6, f'{x}%', ha='center')
for a in (a1, a2): a.tick_params(axis='x', labelsize=8.5)
save(fig, 'figures/fig5_4.png')
print('Saved figures/fig5_1.png to fig5_4.png')
