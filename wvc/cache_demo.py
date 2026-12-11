"""Cache whisper-encoder outputs + speaker embeddings for the official demo samples."""
import glob, os, sys, time
import numpy as np, torch, librosa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import WhisperVC, Opts
from spk import SpeakerEncoder

torch.set_num_threads(os.cpu_count())
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
W = os.path.join(ROOT, "weights")
D = os.path.join(ROOT, "demo", "cn_w2n")
OUT = os.path.join(ROOT, "cache"); os.makedirs(OUT, exist_ok=True)

m = WhisperVC(Opts()); m.load(os.path.join(W, "whispervc_cn_v1.safetensors")); m.eval()
se = SpeakerEncoder(os.path.join(W, "wespeaker_samresnet34_ft", "avg_model.pt"))
for f in sorted(glob.glob(os.path.join(D, "whisper", "*.wav"))):
    b = os.path.basename(f).replace("_whisper.wav", "")
    p = os.path.join(OUT, b + ".pt")
    if os.path.exists(p):
        continue
    t0 = time.time()
    w16, _ = librosa.load(f, sr=16000)
    g16, _ = librosa.load(os.path.join(D, "gt", b + "_gt.wav"), sr=16000)
    enc = m.encode(w16)
    torch.save({"w16": w16, "enc": enc, "spk_gt": se.embed(torch.from_numpy(g16)),
                "spk_w": se.embed(torch.from_numpy(w16)), "gate": m.gate_prob(enc)}, p)
    print(b, enc.shape, "gate=%.3f" % m.gate_prob(enc), "%.1fs" % (time.time() - t0), flush=True)
