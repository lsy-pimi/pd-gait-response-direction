"""GaitForeMer (MICCAI 2022) fine-tuned baseline under the strict protocol.
Official NTU-pretrained checkpoint -> encoder representation -> task heads.
Input: h36m 17-joint 3D windows [B, T, 17, 3]; pose_dim 51 = 17*3.
"""
import paths as _paths
import os, sys, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

GF = str(_paths.REPO / "code" / "GaitForeMer-main")
sys.path.insert(0, GF)
from models.PoseEncoderDecoder import pose_encoder_gcn, pose_decoder_mlp
from models.PoseTransformer import PoseTransformer
from utils import utils as gf_utils

PROC = str(_paths.PROC)
FOLD = str(_paths.FOLD)
CKPT = os.path.join(GF, "pre-model", "pre-trained_ntu_ckpt_epoch_0099.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
N_JOINTS, DOF, SRC = 17, 3, 30
MODEL_DIM, HEADS, FFN = 128, 4, 2048


class GaitForeMerClf(nn.Module):
    def __init__(self, n_sev, pretrained=True):
        super().__init__()
        params = dict(n_joints=N_JOINTS, input_features=DOF, model_dim=MODEL_DIM,
                      dropout=0.1, init_fn="xavier_init", pose_dim=N_JOINTS * DOF,
                      pose_format=None, num_stage=1)
        self.emb = pose_encoder_gcn(params)
        self.dec = pose_decoder_mlp(params)
        self.tf = PoseTransformer(
            pose_dim=N_JOINTS * DOF, input_dim=N_JOINTS * DOF,
            model_dim=MODEL_DIM, num_encoder_layers=4, num_decoder_layers=4,
            num_heads=HEADS, dim_ffn=FFN, dropout=0.1,
            target_seq_length=20, source_seq_length=40,
            init_fn=gf_utils.xavier_init_, non_autoregressive=True, use_query_embedding=True,
            pre_normalization=False, predict_activity=False, use_memory=False,
            pose_embedding=self.emb, pose_decoder=self.dec,
            copy_method="uniform_scan", query_selection=False,
            pos_encoding_params=(1, 500))
        if pretrained and os.path.isfile(CKPT):
            ck = torch.load(CKPT, map_location="cpu")
            # position encodings differ with seq len; keep model's own, load rest
            skip = {"_encoder_pos_encodings", "_decoder_pos_encodings", "_mask_look_ahead"}
            ck = {k: v for k, v in ck.items() if k not in skip and not k.startswith("_action_head")}
            missing, unexpected = self.tf.load_state_dict(ck, strict=False)
            print("  pretrained loaded: %d tensors, missing %d, unexpected %d" %
                  (len(ck), len(missing), len(unexpected)))
        self.head_sev = nn.Linear(MODEL_DIM * SRC, n_sev)
        self.head_med = nn.Linear(MODEL_DIM * SRC, 1)
        self.head_feat = nn.Linear(MODEL_DIM * SRC, 15)

    def repr(self, x):
        B = x.size(0)
        if x.dim() == 4:
            x = x.reshape(B, x.size(1), -1)   # [B, T, 17*3=51]
        h = self.emb(x)                       # [B, T, D]
        h = h.transpose(0, 1)                 # [T, B, D]
        pos = self.tf._encoder_pos_encodings[:h.size(0)]
        out = self.tf._transformer._encoder(h, pos)
        mem = out[0] if isinstance(out, (tuple, list)) else out
        return mem.transpose(0, 1).reshape(B, -1)   # [B, T*D]

    def forward(self, x):
        z = self.repr(x)
        return self.head_sev(z), self.head_med(z).squeeze(-1), self.head_feat(z)


def load_cohort(name):
    d = np.load(os.path.join(PROC, name + ".npz"))
    X = d["pose3d"] if "pose3d" in d.files else d["joints"]
    feat = d["feat"] if "feat" in d.files else d["features"]
    return X, d["severity"], d["medication"], feat, d["subject"]


def fold_file(name, protocol):
    if protocol == "6fold":
        return os.path.join(FOLD, name + "_6fold_participants.pkl")
    return os.path.join(FOLD, name + "_23fold_participants.pkl")


def load_folds(name, protocol):
    import pickle
    p = fold_file(name, protocol)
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
    ys_all, ps_all, ym_all, pm_all, subj_all = [], [], [], [], []
    for fi, fold in enumerate(folds):
        tr = np.isin(subj, np.array(fold.get("train", fold.get("train_subjects", [])), dtype=str))
        te = np.isin(subj, np.array(fold.get("eval", fold.get("test", [])), dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        model = GaitForeMerClf(n_cls).to(DEVICE)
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
                    loss = loss + nn.functional.binary_cross_entropy_with_logits(
                        m[k], (ym_t[b][k] == 1).float())
                loss = loss + nn.functional.mse_loss(f, yf[b])
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        from sklearn.metrics import f1_score, cohen_kappa_score
        with torch.no_grad():
            sel = np.where(te & (sev >= 0))[0]
            if len(sel):
                ps = model.head_sev(model.repr(Xs[sel])).argmax(-1).cpu().numpy()
                ys_all.append(sev[sel]); ps_all.append(ps); subj_all.append(subj[sel])
            selm = np.where(te & (med_np >= 0))[0]
            if len(selm):
                pm = (model.head_med(model.repr(Xs[selm])) > 0).long().cpu().numpy()
                ym_all.append(med_np[selm]); pm_all.append(pm)
        print("  %s %s fold%d done" % (name, protocol, fi), flush=True)
    from sklearn.metrics import f1_score, cohen_kappa_score
    if ys_all:
        y = np.concatenate(ys_all); p = np.concatenate(ps_all)
        print("RESULT %s %s sev win F1 %.3f acc %.3f kappa %.3f" %
              (name, protocol, f1_score(y, p, average="macro"), (y == p).mean(),
               cohen_kappa_score(y, p, weights="quadratic")), flush=True)
    if ym_all:
        y = np.concatenate(ym_all); p = np.concatenate(pm_all)
        print("RESULT %s %s med win F1 %.3f" %
              (name, protocol, f1_score(y, p, average="macro")), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", default=["BMCLab|6fold", "PD-GaM|6fold", "3DGait|6fold"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    print("device", DEVICE, "seed", SEED, flush=True)
    for job in a.jobs:
        name, protocol = job.split("|")
        run(name, protocol, a.epochs, a.bs)
