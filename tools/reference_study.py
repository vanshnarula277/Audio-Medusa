"""Rebuild the two reference quality controls and the new disjoint speaker cohort."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
from torchaudio.transforms import MelSpectrogram
from pystoi import stoi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from audio_medusa import evaluation as ev
from audio_medusa.training import pesq_wb, snr_db
from audio_medusa.transfer import gated_bandwidth, paired_edit

PILOT = json.loads((ROOT/'results/gpu/development-pilot/run_manifest.json').read_text())
WORK = ROOT/'runs/unseen'
CONDITIONS = ['clean','raw_8k','gated_8k','warm','white_pesq']


def encoders():
    from speechbrain.inference.speaker import SpeakerRecognition
    import requests
    ev.mark_lazy_module_metadata()
    models = {}
    for name, repo in [('ecapa','spkrec-ecapa-voxceleb'),('xvector','spkrec-xvect-voxceleb')]:
        directory = ROOT/'model-cache'/name
        directory.mkdir(parents=True,exist_ok=True)
        hashes = PILOT['model_identity']['verifier_checkpoints'][name]
        for filename,digest in hashes.items():
            if not filename.endswith(('.ckpt','.txt','.yaml')):
                continue
            target = directory/filename
            if not target.exists():
                url = f'https://huggingface.co/speechbrain/{repo}/resolve/{ev.VERIFIER_REVISIONS[name]}/{filename}'
                r = requests.get(url,timeout=120)
                r.raise_for_status()
                if hashlib.sha256(r.content).hexdigest()!=digest:
                    raise ValueError('Unexpected checkpoint')
                target.write_bytes(r.content)
            if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
                raise ValueError('Bad checkpoint '+filename)
        v = SpeakerRecognition.from_hparams(source=str(directory),savedir=str(WORK/name),
                      overrides={'pretrained_path':str(directory)},run_opts={'device':'cpu'})
        models[name] = v.eval().requires_grad_(False)
    return models


def prepare(archive):
    with open(archive,'rb') as src:
        if hashlib.file_digest(src,'md5').hexdigest()!='32fa31d27d2e1cad72775fee3f4849a9':
            raise ValueError('Unexpected archive')
    previous = set(pd.read_csv(ROOT/'data/benchmark_utterances.csv').stem.str.split('_').str[0])
    previous.update(str(s) for s in PILOT['calibration_speakers'])
    selected = {}
    with tarfile.open(archive,'r|gz') as tar:
        for entry in tar:
            if not entry.name.endswith('.flac') or not entry.isfile():
                continue
            name = Path(entry.name).stem
            spk = name.split('-')[0]
            if spk in previous or (spk in selected and selected[spk][0] <= name):
                continue
            x,sr = sf.read(io.BytesIO(tar.extractfile(entry).read()),frames=48000,dtype='float32')
            if sr==16000 and x.shape==(48000,):
                selected[spk] = (name,x)
    if len(selected)!=10:
        raise ValueError(f'Unexpected disjoint cohort: {len(selected)}')
    return selected


def measure(a,b):
    if a.shape!=b.shape:
        raise ValueError('Length mismatch')
    return dict(SNR=snr_db(a,b).item(),PESQ=pesq_wb(a,b),STOI=stoi(a[0].numpy(),b[0].numpy(),16000),
                relative_rms=float((a-b).norm()/a.norm()))


def controls():
    rows = []
    for stem in pd.read_csv(ROOT/'data/benchmark_utterances.csv').stem:
        x,sr = sf.read(ROOT/'data/benchmark'/(stem+'.wav'),dtype='float32')
        if sr!=16000 or x.ndim!=1:
            raise ValueError('Unexpected recording')
        a = torch.tensor(x[None,:])
        for key,b in [('raw_8k',ev._bandlimit(a).clamp(-1,1)),('gated_8k',gated_bandwidth(a))]:
            rows.append(dict(file=stem,condition=key,**measure(a,b)))
    pd.DataFrame(rows).to_csv(WORK/'full_references.csv',index=False)


def main(archive):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    WORK.mkdir(parents=True,exist_ok=True)
    if archive=='--controls':
        return controls()
    selected = prepare(archive)
    models = encoders()
    mel = [MelSpectrogram(sample_rate=16000,n_fft=n,hop_length=n//4,n_mels=80) for n in (512,1024,2048)]
    rows = []
    for spk,(uid,x) in sorted(selected.items()):
        a = torch.tensor(x[None,:])
        edit,step = paired_edit(a,models,PILOT['calibration'],mel)
        white = ev.make_matched_control('White_Noise',a,pesq_wb(a,edit),42)[0]
        variants = [a,ev._bandlimit(a).clamp(-1,1),gated_bandwidth(a),edit,white]
        for cond,b in zip(CONDITIONS,variants,strict=True):
            path = WORK/f'{uid}_{cond}.wav'
            sf.write(path,b[0].numpy(),16000,subtype='FLOAT')
            rows.append(dict(uid=uid,speaker=spk,condition=cond,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             **measure(a,b),step=step if cond=='warm' else None))
        print(uid,'prepared',flush=True)
    pd.DataFrame(rows).to_csv(WORK/'quality.csv',index=False)


if __name__=='__main__':
    main(sys.argv[1])
