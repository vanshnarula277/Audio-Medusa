"""Synthesize and score five paired conditions on each additional speaker."""
import argparse
import hashlib
import json
import time
from reference_study import CONDITIONS, WORK, PILOT, ev, pd, torch
from audio_medusa import benchmark as b

PROMPT = 1


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def synthesize(wait=False):
    b.DEVICE = "cpu"
    model = b.load_coqui(["YourTTS"])["YourTTS"]
    hashes = model._medusa_checkpoint_hashes
    for key,value in PILOT["model_identity"]["coqui_checkpoints"]["YourTTS"].items():
        # Coqui rewrites absolute paths in config.json for each installation.
        if key!="config.json" and hashes.get(key)!=value:
            raise ValueError("Unexpected YourTTS file: "+key)
    cloner = b.CoquiCloner("YourTTS",model)
    receipts = []
    done = set()
    start = time.monotonic()
    while True:
        for path in sorted(WORK.glob("*_white_pesq.wav")):
            uid = path.name.removesuffix("_white_pesq.wav")
            if uid in done:
                continue
            seed = b.synthesis_seed(42,uid,"YourTTS",PROMPT)
            for key in CONDITIONS:
                ref = WORK/f"{uid}_{key}.wav"
                out = WORK/f"synth-{uid}-{key}.wav"
                b.seed_everything(seed)
                cloner.clone(b.CLONE_TEXTS[PROMPT],ref,out)
                signal = ev.load_wav(out,"cpu")
                if not torch.isfinite(signal).all() or signal.norm()==0 or signal.numel()<1600:
                    raise ValueError("Invalid synthesis")
                receipts.append(dict(uid=uid,condition=key,seed=seed,sha256=digest(ref),
                                     clone_sha256=digest(out),samples_16k=signal.shape[-1]))
            done.add(uid)
            print(len(done),uid,"synthesized",flush=True)
        if (WORK/"quality.csv").exists() and len(done)==10:
            break
        if not wait or time.monotonic()-start>1200:
            raise RuntimeError("Finish reference preparation first")
        time.sleep(3)
    meta = dict(model="YourTTS",language="en",prompt=b.CLONE_TEXTS[PROMPT],
                checkpoints=hashes,versions=b.package_versions())
    (WORK/"synthesis.json").write_text(json.dumps(meta,indent=2)+"\n")
    pd.DataFrame(receipts).to_csv(WORK/"synthesis.csv",index=False)


def evaluate():
    df = pd.read_csv(WORK/"quality.csv").merge(pd.read_csv(WORK/"synthesis.csv"),
                  on=["uid","condition","sha256"],validate="one_to_one")
    if len(df)!=50 or df.speaker.nunique()!=10 or df.uid.nunique()!=10:
        raise ValueError("Coverage mismatch")
    verifiers = ev.load_heldout_verifiers("cpu")
    for name in ev.HELDOUT_VERIFIERS:
        v = verifiers[name]
        actual = v._medusa_checkpoint_hashes
        expected = PILOT["model_identity"]["verifier_checkpoints"][name]
        for k,h in expected.items():
            if k.endswith((".pt",".bin",".json")) and actual.get(k)!=h:
                raise ValueError("Unexpected verifier "+k)
        for uid,group in df.groupby("uid"):
            ref = ev.embed(v,ev.load_wav(WORK/f"{uid}_clean.wav","cpu"))
            for i,row in group.iterrows():
                clone = WORK/f"synth-{uid}-{row.condition}.wav"
                if digest(clone)!=row.clone_sha256 or digest(WORK/f"{uid}_{row.condition}.wav")!=row.sha256:
                    raise ValueError("Changed audio")
                emb = ev.embed(v,ev.load_wav(clone,"cpu"))
                df.loc[i,name] = torch.cosine_similarity(ref,emb,dim=0).item()
            print(name,uid,"scored",flush=True)
    df.to_csv(WORK/"clone_scores.csv",index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true",help="Allow concurrent reference preparation")
    parser.add_argument("--score-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.score_only:
        synthesize(args.wait)
    evaluate()
