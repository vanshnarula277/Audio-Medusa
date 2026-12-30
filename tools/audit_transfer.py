"""Speaker-paired comparisons on the original archived runs. No speech libraries required."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/followup'
PILOT = ROOT/'results/gpu/development-pilot'
OLD = ROOT/'results/archive/completed_30_speaker'
ADD = 'DELTA_e100_snr20'
WHITE = 'CTL_White_Noise__'+ADD
FILTER = 'CTL_Bandwidth_8k'


def interval(x):
    x = np.asarray(x,float)
    if x.ndim!=1 or not np.isfinite(x).all() or len(x)<2:
        raise ValueError('Expected finite paired speaker means')
    rng = np.random.default_rng(42)
    means = rng.choice(x,(10000,len(x))).mean(1)
    return np.percentile(means,[2.5,97.5])


def audit(folder, split, n):
    p = pd.read_csv(folder/'protection_individual.csv')
    c = pd.read_csv(folder/'clone_individual.csv')
    p = p[p.Split==split]
    c = c[c.Split==split]
    stats = []
    for control in (WHITE,FILTER):
        def paired(d, keys):
            left = d[d.Condition==ADD]
            right = d[d.Condition==control]
            merged = left.merge(right,on=keys,suffixes=('_a','_b'),validate='one_to_one')
            if len(merged)!=len(left) or len(left)!=len(right) or merged.Speaker.nunique()!=n:
                raise ValueError('Incomplete or duplicate trial')
            return merged
        keys = ['Speaker','File','Seed']
        quality = paired(p,keys)
        clones = paired(c,keys+['Cloner','Text'])
        clones['diff'] = clones.Norm_Drop_heldout_a-clones.Norm_Drop_heldout_b
        if not np.isfinite(clones['diff']).all():
            raise ValueError('Unscorable pair')
        by_speaker = clones.groupby('Speaker')['diff'].mean()
        low,high = interval(by_speaker)
        pq = (quality.PESQ_a-quality.PESQ_b).abs()<=.10
        joint = pq & ((quality.SNR_dB_a-quality.SNR_dB_b).abs()<=3) & ((quality.STOI_a-quality.STOI_b).abs()<=.02)
        stats.append(dict(sample=split,control=control,speakers=n,pairs=len(quality),
            matched=int(pq.sum()),joint=int(joint.sum()),method_PESQ=quality.PESQ_a.mean(),
            control_PESQ=quality.PESQ_b.mean(),method_SNR=quality.SNR_dB_a.mean(),
            control_SNR=quality.SNR_dB_b.mean(),additive=clones.groupby('Speaker').Norm_Drop_heldout_a.mean().mean(),
            comparator=clones.groupby('Speaker').Norm_Drop_heldout_b.mean().mean(),
            difference=by_speaker.mean(),lo=low,hi=high,positive=int((by_speaker>0).sum())))
    return stats


def main():
    table = pd.DataFrame(audit(PILOT,'dev',4)+audit(OLD,'test',20))
    print(table.round(5).to_string(index=False))
    raw = pd.read_csv(PILOT/'verifier_scores.csv')
    a = raw[raw.Condition==ADD].copy()
    a['raw_drop'] = a.CleanCloneCosine-a.ProtectedCloneCosine
    a['gap'] = a.CleanCloneCosine-a.ImpostorMean
    a['normalized'] = (a.raw_drop/a.gap.where(a.gap>1e-4)).clip(-1,1.5)
    by = a.groupby(['Group','Verifier','Cloner','Speaker'])[['raw_drop','normalized','gap']].mean()
    if len(by)!=32 or len(a)!=64 or by.isna().any().any():
        raise ValueError('Incomplete verifier coverage')
    print(by.groupby(level=[0,1,2]).mean().round(5))
    print(by.groupby(level=0).mean().round(5))
    q = pd.read_csv(OUT/'full_references.csv')
    expected = set(pd.read_csv(ROOT/'data/benchmark_utterances.csv').stem)
    if len(q)!=120 or q.duplicated(['file','condition']).any():
        raise ValueError('Wrong quality table')
    if set(q.condition)!={'raw_8k','gated_8k'} or any(set(g.file)!=expected for _,g in q.groupby('condition')):
        raise ValueError('Incomplete controls')
    if not np.isfinite(q[['PESQ','SNR','STOI','relative_rms']]).all().all():
        raise ValueError('Invalid audio quality')
    q['eligible'] = (q.PESQ>=3)&(q.SNR>=20)&(q.relative_rms>1e-5)
    print(q.groupby('condition').agg({'PESQ':'mean','STOI':'mean','SNR':'mean','eligible':'sum'}))


if __name__=='__main__':
    main()
