"""MotionAGFormer with H36M-pretrained weights (recovered from official ONNX)
fine-tuned under the strict protocol. NOTE: qkv/layer_scale tensors could not be
recovered from ONNX and remain randomly initialised; this is a PARTIAL pretrain.
"""
import paths as _paths
import os, sys, pickle, glob
import numpy as np
import torch
import torch.nn as nn

HERE = str(_paths.HERE)
sys.path.insert(0, os.path.join(HERE, "magf"))
from model.MotionAGFormer import MotionAGFormer

PROC = str(_paths.PROC)
FOLD = str(_paths.FOLD)
WEIGHTS = str(_paths.REPO / "code" / "magf" / "magf_h36m_pretrained.npz")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
T = 30  # our window length (model pos embedding supports longer)


class MAGFClf(nn.Module):
    def __init__(self, n_sev, n_frames=27):
        super().__init__()
        self.n_frames = n_frames
        self.enc = MotionAGFormer(
            n_layers=12, dim_in=3, dim_feat=64, dim_rep=512, dim_out=3,
            num_joints=17, n_frames=n_frames, num_heads=4,
            use_tcn=False, graph_only=False)
        d = np.load(WEIGHTS)
        sd = {k: torch.tensor(v) for k, v in d.items()}
        miss, unexp = self.enc.load_state_dict(sd, strict=False)
        self.loaded = len(sd) - len(unexp)
        self.missing = len(miss)
        D = 512  # dim_rep of MotionAGFormer representation
        self.head_sev = nn.Linear(D, n_sev)
        self.head_med = nn.Linear(D, 1)
        self.head_feat = nn.Linear(D, 15)

    def repr(self, x):
        if x.size(1) > self.n_frames:
            x = x[:, :self.n_frames]           # align to pretrained 27-frame model
        rep = self.enc(x, return_rep=True)     # [B, T, J, D] or [B, D]
        if rep.dim() == 4:
            rep = rep.mean(dim=(1, 2))
        elif rep.dim() == 3:
            rep = rep.mean(dim=1)
        return rep

    def forward(self, x):
        z = self.repr(x)
        return self.head_sev(z), self.head_med(z).squeeze(-1), self.head_feat(z)


def load_cohort(name):
    d = np.load(os.path.join(PROC, name + ".npz"))
    feat = d["feat"] if "feat" in d.files else d["features"]
    return d["joints"], d["severity"], d["medication"], feat, d["subject"]


def load_folds(name, protocol):
    fn = name + ("_6fold_participants.pkl" if protocol == "6fold" else "_23fold_participants.pkl")
    p = os.path.join(FOLD, fn)
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    with open(p, "rb") as f:
        obj = pickle.load(f)
    return list(obj.values()) if isinstance(obj, dict) else list(obj)


def run(name, protocol, epochs=50, bs=64):
    torch.manual_seed(SEED); np.random.seed(SEED)
    X, sev, med, feat, subj = load_cohort(name)
    med_np = np.asarray(med)
    Xs = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    ys = torch.tensor(sev, dtype=torch.long, device=DEVICE)
    ym_t = torch.tensor(med, dtype=torch.long, device=DEVICE)
    yf = torch.tensor(feat, dtype=torch.float32, device=DEVICE)
    folds = load_folds(name, protocol)
    n_cls = int(sev[sev >= 0].max()) + 1
    ys_all, ps_all, ym_all, pm_all = [], [], [], []
    for fi, fold in enumerate(folds):
        tr = np.isin(subj, np.array(fold.get("train", fold.get("train_subjects", [])), dtype=str))
        te = np.isin(subj, np.array(fold.get("eval", fold.get("test", [])), dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        model = MAGFClf(n_cls).to(DEVICE)
        if fi == 0:
            print("  loaded %d tensors, missing %d (qkv/layer_scale)" % (model.loaded, model.missing), flush=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        idx = np.where(tr & (sev >= 0))[0]
        for ep in range(epochs):
            model.train()
            perm = np.random.permutation(idx)
            for b0 in range(0, len(perm), bs):
                b = perm[b0:b0 + bs]
                s, m, f = model(Xs[b])
                loss = nn.functional.cross_entropy(s, ys[b])
                k = ym_t[b] >= 0
                if k.any():
                    loss = loss + nn.functional.binary_cross_entropy_with_logits(m[k], (ym_t[b][k] == 1).float())
                loss = loss + nn.functional.mse_loss(f, yf[b])
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            sel = np.where(te & (sev >= 0))[0]
            if len(sel):
                ps = model.head_sev(model.repr(Xs[sel])).argmax(-1).cpu().numpy()
                ys_all.append(sev[sel]); ps_all.append(ps)
            selm = np.where(te & (med_np >= 0))[0]
            if len(selm):
                pm = (model.head_med(model.repr(Xs[selm])) > 0).long().cpu().numpy()
                ym_all.append(med_np[selm]); pm_all.append(pm)
    from sklearn.metrics import f1_score, cohen_kappa_score
    if ys_all:
        y = np.concatenate(ys_all); p = np.concatenate(ps_all)
        print("RESULT %s %s sev win F1 %.3f acc %.3f kappa %.3f" %
              (name, protocol, f1_score(y, p, average="macro"), (y == p).mean(),
               cohen_kappa_score(y, p, weights="quadratic")), flush=True)
    if ym_all:
        y = np.concatenate(ym_all); p = np.concatenate(pm_all)
        print("RESULT %s %s med win F1 %.3f" % (name, protocol, f1_score(y, p, average="macro")), flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", default=["BMCLab|6fold", "PD-GaM|6fold", "3DGait|6fold"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    print("device", DEVICE, flush=True)
    for job in a.jobs:
        name, protocol = job.split("|")
        run(name, protocol, a.epochs, a.bs)
