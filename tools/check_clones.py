"""Reconstruct speaker-level effects from audio-free scores and verify the pairing."""
import hashlib
import itertools
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from audit_transfer import ROOT, PILOT, OUT, interval

ENCODERS = ['wavlm_sv','resemblyzer']
METHODS = ['clean','raw_8k','gated_8k','warm','white_pesq']


def sign_flip(x):
    x = np.asarray(x,float)
    if x.ndim!=1 or not np.isfinite(x).all() or not 1<=len(x)<=15:
        raise ValueError('Expected 1 to 15 finite differences')
    signs = np.array(list(itertools.product([-1,1],repeat=len(x))))
    return float(np.mean(np.abs(signs@x) >= abs(x.sum())-1e-12))


def check(df,metadata):
    pilot = json.loads((PILOT/'run_manifest.json').read_text())
    if metadata['model']!='YourTTS' or metadata['language']!='en':
        raise ValueError('Unexpected speech model')
    if metadata['prompt']!='The quick brown fox jumps over the lazy dog near the quiet river bank.':
        raise ValueError('Unexpected prompt')
    for k,digest in pilot['model_identity']['coqui_checkpoints']['YourTTS'].items():
        if k!='config.json' and metadata['checkpoints'][k]!=digest:
            raise ValueError('Changed checkpoint '+k)
    prior = set(pd.read_csv(ROOT/'data/benchmark_utterances.csv').stem.str.split('_').str[0])
    prior.update(map(str,pilot['calibration_speakers']))
    speakers = df.speaker.astype(str)
    if len(df)!=50 or speakers.nunique()!=10 or set(speakers)&prior or df.uid.nunique()!=10:
        raise ValueError('Incorrect or overlapping cohort')
    if not speakers.equals(df.uid.str.split('-').str[0]):
        raise ValueError('Speaker identity mismatch')
    for uid,g in df.groupby('uid'):
        if len(g)!=5 or set(g.condition)!=set(METHODS):
            raise ValueError('Missing or duplicate condition')
        key = json.dumps([42,uid,'YourTTS',1],separators=(',',':')).encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:4],'big')
        if not g.seed.eq(seed).all():
            raise ValueError('Unpaired synthesis seeds')
    for name in ['sha256','clone_sha256']:
        if not df[name].str.fullmatch('[0-9a-f]{64}',na=False).all():
            raise ValueError('Missing audio fingerprint')
    if not np.isfinite(df[ENCODERS+['PESQ','SNR','STOI','relative_rms']]).all().all():
        raise ValueError('Missing audio scores')
    if (df[ENCODERS].abs()>1.000001).any().any() or not df.samples_16k.ge(1600).all():
        raise ValueError('Invalid clone')
    if not df.loc[df.condition=='warm','step'].isin([-1,0,1,2,3,4]).all():
        raise ValueError('Missing optimizer step')


def analyze(df):
    data = df.copy()
    data['eligible'] = (data.SNR>=20)&(data.PESQ>=3)&(data.relative_rms>1e-5)
    by = data.set_index(['speaker','condition']).sort_index()
    for name in ENCODERS:
        cos = by[name].unstack()
        by[name+'_drop'] = cos.rsub(cos.clean,axis=0).stack()
    by['drop'] = by[[name+'_drop' for name in ENCODERS]].mean(axis=1)
    summary = by.groupby(level='condition')[['PESQ','SNR','STOI','wavlm_sv_drop','resemblyzer_drop','drop']].mean()
    summary['pass_count'] = by.eligible.groupby(level='condition').sum()
    scores = by['drop'].unstack()
    delta = scores.warm-scores.gated_8k
    edits = by.xs('warm',level='condition')
    matches = {}
    for other in ('white_pesq','gated_8k','raw_8k'):
        control = by.xs(other,level='condition')
        matched = (edits.PESQ-control.PESQ).abs()<=.10
        joint = matched & ((edits.SNR-control.SNR).abs()<=3) & ((edits.STOI-control.STOI).abs()<=.02)
        matches[other] = dict(pesq=int(matched.sum()),joint=int(joint.sum()))
    stats = dict(effect=float(delta.mean()),ci=interval(delta).tolist(),p=sign_flip(delta),
                 positive=int((delta>0).sum()),steps=edits.step.astype(int).value_counts().to_dict(),
                 quality_matches=matches)
    return summary,delta,stats


def main(folder=OUT):
    df = pd.read_csv(folder/'clone_scores.csv',float_precision='round_trip')
    check(df,json.loads((folder/'synthesis.json').read_text()))
    summary,delta,stats = analyze(df)
    print(summary.round(6).to_string())
    print(delta.round(6).to_string())
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
