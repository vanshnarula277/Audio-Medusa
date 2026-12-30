"""Plot the ten paired observations. One dot per speaker, never per clone."""
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from check_clones import analyze,check,OUT

df = pd.read_csv(OUT/'clone_scores.csv',float_precision='round_trip')
check(df,json.loads((OUT/'synthesis.json').read_text()))
summary,delta,stats = analyze(df)
delta = delta.sort_values()
fig,ax = plt.subplots(figsize=(8.6,5.1))
for i,(speaker,effect) in enumerate(delta.items()):
    c = '#0c796e' if effect>0 else '#b45429'
    ax.plot([0,effect],[i,i],color=c,lw=2)
    ax.scatter(effect,i,s=50,c=c,zorder=3)
ax.axvline(0,color='#3d4756',lw=1.1)
ax.axvline(stats['effect'],ls='--',lw=1.5,color='#345c91')
ax.set_yticks(range(len(delta)),delta.index.astype(str))
ax.set_ylabel('LibriSpeech speaker',labelpad=9)
lim = 1.10*np.abs(delta).max()
ax.set_xlim(-lim,lim)
ax.set_ylim(-.75,9.75)
ax.grid(axis='x',color='#e6e9ef')
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=6)
ax.set_xlabel('Difference in raw cosine drop  ·  positive favors the learned edit',labelpad=9)
fig.text(.045,.91,'Does learning improve on the constrained filter?',fontsize=16,weight='bold',color='#173552')
lo,hi = stats['ci']
fig.text(.045,.846,f"YourTTS  /  Mean difference {stats['effect']:+.4f} (dashed), 95% speaker bootstrap interval [{lo:+.4f}, {hi:+.4f}]",fontsize=10)
fig.subplots_adjust(left=.16,right=.95,top=.79,bottom=.16)
fig.savefig(OUT/'paired.png',dpi=170)
