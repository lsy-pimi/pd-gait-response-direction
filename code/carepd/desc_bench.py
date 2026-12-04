# -*- coding: utf-8 -*-
"""描述量(T3)指标补跑 v2：MixSTE / MotionAGFormer / GaitForeMer / RandomForest。

- 训练配置与各基线原脚本保持一致（官方折、50ep、窗级、三损失联合训练）。
- 评估追加 15 维描述量的 MAE 与 Spearman rho，在训练折标准化尺度上计算。
- 维度 6/12 在三个队列中恒为 0（方差为 0），标准化无定义，故 MAE/rho 只在
  13 个非退化维上统计（各方法口径一致）。
"""
import paths as _paths
import os, sys, pickle, argparse, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = str(_paths.HERE)
PROC = str(_paths.PROC)
FOLD = str(_paths.FOLD)
RES = os.path.join(ROOT, "results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
AMP = False        # bf16 混合精度（仅用于加速重模型）
STD_FEAT = False   # 描述量头是否在训练折标准化尺度上以 smooth-L1 训练


def valid_mask(cohort):
    f = np.load(os.path.join(PROC, cohort + ".npz"))["feat"]
    return f.std(0) > 1e-3


def metrics_feat(y, p, mask):
    mae = float(np.mean(np.abs(y[:, mask] - p[:, mask])))
    rhos = [spearmanr(y[:, i], p[:, i]).statistic if len(np.unique(y[:, i])) > 1 else 0.0
            for i in np.where(mask)[0]]
    return mae, float(np.nanmean(rhos))


def load_folds(cohort, protocol):
    fn = cohort + ("_6fold_participants.pkl" if protocol == "6fold" else "_23fold_participants.pkl")
    with open(os.path.join(FOLD, fn), "rb") as f:
        obj = pickle.load(f)
    return list(obj.values()) if isinstance(obj, dict) else list(obj)


def load_cohort(cohort):
    d = np.load(os.path.join(PROC, cohort + ".npz"))
    return (d["joints"], d["severity"], d["medication"], d["feat"], d["subject"])


def save(method, cohort, protocol, y, p, fid, subj, mask):
    path = os.path.join(RES, f"desc_{method}_{cohort}_{protocol}_seed0.npz")
    np.savez(path, true_std=y, pred_std=p, fold=fid, subject=subj, valid=mask)
    return path


def report(method, cohort, protocol, y, p, fid, mask):
    mae, rho = metrics_feat(y, p, mask)
    per_mae, per_rho = [], []
    for f in np.unique(fid):
        m = fid == f
        if m.sum() < 5:
            continue
        a, b = metrics_feat(y[m], p[m], mask)
        per_mae.append(a); per_rho.append(b)
    line = (f"DESC {method:14s} {cohort:8s} {protocol:6s} n={len(y):5d} "
            f"MAE {mae:.3f} RHO {rho:.3f} | foldmean MAE {np.mean(per_mae):.3f}+-{np.std(per_mae):.3f} "
            f"RHO {np.mean(per_rho):.3f}+-{np.std(per_rho):.3f}")
    print(line, flush=True)
    return dict(method=method, cohort=cohort, protocol=protocol, mae=mae, rho=rho,
                mae_fm=float(np.mean(per_mae)), mae_fs=float(np.std(per_mae)),
                rho_fm=float(np.mean(per_rho)), rho_fs=float(np.std(per_rho)), n=int(len(y)))


# ---------------------------------------------------------------- MixSTE
def run_mixste(cohort, protocol, epochs, bs=64):
    from mixste_model import MixSTE
    joints, sev, med, feat, subj = load_cohort(cohort)
    mask = valid_mask(cohort)
    folds = load_folds(cohort, protocol)
    torch.manual_seed(SEED); np.random.seed(SEED)
    flat = int(np.prod(joints.shape[1:]))
    ys, ps, ss, fids = [], [], [], []
    for fi, sp in enumerate(folds):
        tr = np.isin(subj, np.array(sp["train"], dtype=str))
        te = np.isin(subj, np.array(sp["eval"], dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        jm = joints[tr].reshape(-1, flat).mean(0); js = joints[tr].reshape(-1, flat).std(0) + 1e-5
        fm = feat[tr].mean(0); fstd = feat[tr].std(0).copy(); fstd[fstd < 1e-3] = 1.0
        X = torch.tensor((joints.reshape(len(joints), -1) - jm) / js, dtype=torch.float32, device=DEVICE)
        X3 = X.reshape(len(joints), 30, 17, 3)
        Fn = torch.tensor((feat - fm) / fstd, dtype=torch.float32, device=DEVICE)
        model = MixSTE(ratio=64, depth=4, n_cls=int(sev[sev >= 0].max()) + 1).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        idx = np.where(tr)[0]
        model.train()
        for ep in range(epochs):
            perm = np.random.permutation(idx)
            for b0 in range(0, len(perm), bs):
                b = perm[b0:b0 + bs]
                sl, ml, fl = model(X3[b])
                sb = torch.tensor(sev[b], dtype=torch.long, device=DEVICE)
                mb = torch.tensor(med[b], dtype=torch.long, device=DEVICE)
                loss = (F.cross_entropy(sl, sb)
                        + F.binary_cross_entropy_with_logits(ml.float(), mb.float())
                        + F.smooth_l1_loss(fl, Fn[b]))
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        te_idx = np.where(te)[0]
        with torch.no_grad():
            for b0 in range(0, len(te_idx), 128):
                b = te_idx[b0:b0 + 128]
                _, _, fl = model(X3[b])
                ps.append(fl.cpu().numpy()); ys.append(Fn[b].cpu().numpy())
                ss.append(subj[b]); fids.append(np.full(len(b), fi))
        print(f"  mixste {cohort} {protocol} fold{fi} done", flush=True)
    y = np.concatenate(ys); p = np.concatenate(ps)
    save("mixste", cohort, protocol, y, p, np.concatenate(fids), np.concatenate(ss), mask)
    return report("MixSTE", cohort, protocol, y, p, np.concatenate(fids), mask)


# ------------------------------------------------------- MotionAGFormer
def run_magf(cohort, protocol, epochs, bs=64):
    sys.path.insert(0, os.path.join(ROOT, "magf"))
    from model.MotionAGFormer import MotionAGFormer
    WEIGHTS = str(_paths.REPO / "code" / "magf" / "magf_h36m_pretrained.npz")

    class MAGF(nn.Module):
        def __init__(self, n_sev, n_frames=27):
            super().__init__()
            self.n_frames = n_frames
            self.enc = MotionAGFormer(n_layers=12, dim_in=3, dim_feat=64, dim_rep=512,
                                      dim_out=3, num_joints=17, n_frames=n_frames,
                                      num_heads=4, use_tcn=False, graph_only=False)
            sd = {k: torch.tensor(v) for k, v in np.load(WEIGHTS).items()}
            self.enc.load_state_dict(sd, strict=False)
            self.head_sev = nn.Linear(512, n_sev)
            self.head_med = nn.Linear(512, 1)
            self.head_feat = nn.Linear(512, 15)

        def repr(self, x):
            if x.size(1) > self.n_frames:
                x = x[:, :self.n_frames]
            rep = self.enc(x, return_rep=True)
            return rep.mean(dim=(1, 2)) if rep.dim() == 4 else rep.mean(dim=1)

        def forward(self, x):
            z = self.repr(x)
            return self.head_sev(z), self.head_med(z).squeeze(-1), self.head_feat(z)

    joints, sev, med, feat, subj = load_cohort(cohort)
    mask = valid_mask(cohort)
    folds = load_folds(cohort, protocol)
    torch.manual_seed(SEED); np.random.seed(SEED)
    Xs = torch.tensor(joints, dtype=torch.float32, device=DEVICE)
    yf_all = torch.tensor(feat, dtype=torch.float32, device=DEVICE)
    ys, ps, ss, fids = [], [], [], []
    for fi, fp in enumerate(folds):
        tr = np.isin(subj, np.array(fp.get("train", fp.get("train_subjects", [])), dtype=str))
        te = np.isin(subj, np.array(fp.get("eval", fp.get("test", [])), dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        fm = feat[tr].mean(0); fstd = feat[tr].std(0).copy(); fstd[fstd < 1e-3] = 1.0
        Fn = ((feat - fm) / fstd).astype(np.float32)
        Fn_t = torch.tensor(Fn, dtype=torch.float32, device=DEVICE)
        model = MAGF(n_sev=int(sev[sev >= 0].max()) + 1).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        idx = np.where(tr)[0]
        for ep in range(epochs):
            model.train()
            perm = np.random.permutation(idx)
            for b0 in range(0, len(perm), bs):
                b = perm[b0:b0 + bs]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                    s, m, f = model(Xs[b])
                    loss = F.cross_entropy(s.float(), torch.tensor(sev[b], dtype=torch.long, device=DEVICE))
                    k = med[b] >= 0
                    if k.any():
                        mk = torch.tensor(k, device=DEVICE)
                        loss = loss + F.binary_cross_entropy_with_logits(
                            m[mk].float(), torch.tensor(med[b][k], dtype=torch.float32, device=DEVICE))
                    if STD_FEAT:
                        loss = loss + F.smooth_l1_loss(f.float(), Fn_t[b])
                    else:
                        loss = loss + F.mse_loss(f.float(), yf_all[b])
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        sel = np.where(te)[0]
        with torch.no_grad():
            for b0 in range(0, len(sel), 128):
                b = sel[b0:b0 + 128]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                    _, _, f = model(Xs[b])
                f = f.float().cpu().numpy()
                ps.append(f if STD_FEAT else (f - fm) / fstd)
                ys.append(Fn[b])
                ss.append(subj[b]); fids.append(np.full(len(b), fi))
        print(f"  magf {cohort} {protocol} fold{fi} done", flush=True)
    y = np.concatenate(ys); p = np.concatenate(ps)
    save("magf", cohort, protocol, y, p, np.concatenate(fids), np.concatenate(ss), mask)
    return report("MotionAGFormer", cohort, protocol, y, p, np.concatenate(fids), mask)


# ------------------------------------------------------------ GaitForeMer
def run_gaitformer(cohort, protocol, epochs=50, bs=64):
    GF = str(_paths.REPO / "code" / "GaitForeMer-main")
    sys.path.insert(0, GF)
    from models.PoseEncoderDecoder import pose_encoder_gcn, pose_decoder_mlp
    from models.PoseTransformer import PoseTransformer
    from utils import utils as gf_utils
    CKPT = os.path.join(GF, "pre-model", "pre-trained_ntu_ckpt_epoch_0099.pt")
    N_JOINTS, DOF, SRC, MODEL_DIM, HEADS, FFN = 17, 3, 30, 128, 4, 2048

    class GFM(nn.Module):
        def __init__(self, n_sev):
            super().__init__()
            params = dict(n_joints=N_JOINTS, input_features=DOF, model_dim=MODEL_DIM,
                          dropout=0.1, init_fn="xavier_init", pose_dim=N_JOINTS * DOF,
                          pose_format=None, num_stage=1)
            self.emb = pose_encoder_gcn(params)
            self.dec = pose_decoder_mlp(params)
            self.tf = PoseTransformer(
                pose_dim=N_JOINTS * DOF, input_dim=N_JOINTS * DOF, model_dim=MODEL_DIM,
                num_encoder_layers=4, num_decoder_layers=4, num_heads=HEADS, dim_ffn=FFN,
                dropout=0.1, target_seq_length=20, source_seq_length=40,
                init_fn=gf_utils.xavier_init_, non_autoregressive=True, use_query_embedding=True,
                pre_normalization=False, predict_activity=False, use_memory=False,
                pose_embedding=self.emb, pose_decoder=self.dec, copy_method="uniform_scan",
                query_selection=False, pos_encoding_params=(1, 500))
            if os.path.isfile(CKPT):
                ck = torch.load(CKPT, map_location="cpu")
                skip = {"_encoder_pos_encodings", "_decoder_pos_encodings", "_mask_look_ahead"}
                ck = {k: v for k, v in ck.items() if k not in skip and not k.startswith("_action_head")}
                self.tf.load_state_dict(ck, strict=False)
            self.head_sev = nn.Linear(MODEL_DIM * SRC, n_sev)
            self.head_med = nn.Linear(MODEL_DIM * SRC, 1)
            self.head_feat = nn.Linear(MODEL_DIM * SRC, 15)

        def repr(self, x):
            B = x.size(0)
            if x.dim() == 4:
                x = x.reshape(B, x.size(1), -1)
            h = self.emb(x).transpose(0, 1)
            pos = self.tf._encoder_pos_encodings[:h.size(0)]
            out = self.tf._transformer._encoder(h, pos)
            mem = out[0] if isinstance(out, (tuple, list)) else out
            return mem.transpose(0, 1).reshape(B, -1)

        def forward(self, x):
            z = self.repr(x)
            return self.head_sev(z), self.head_med(z).squeeze(-1), self.head_feat(z)

    joints, sev, med, feat, subj = load_cohort(cohort)
    mask = valid_mask(cohort)
    folds = load_folds(cohort, protocol)
    torch.manual_seed(SEED); np.random.seed(SEED)
    Xs = torch.tensor(joints, dtype=torch.float32, device=DEVICE)
    yf_all = torch.tensor(feat, dtype=torch.float32, device=DEVICE)
    ys, ps, ss, fids = [], [], [], []
    for fi, fp in enumerate(folds):
        tr = np.isin(subj, np.array(fp.get("train", fp.get("train_subjects", [])), dtype=str))
        te = np.isin(subj, np.array(fp.get("eval", fp.get("test", [])), dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        fm = feat[tr].mean(0); fstd = feat[tr].std(0).copy(); fstd[fstd < 1e-3] = 1.0
        Fn = ((feat - fm) / fstd).astype(np.float32)
        Fn_t = torch.tensor(Fn, dtype=torch.float32, device=DEVICE)
        model = GFM(int(sev[sev >= 0].max()) + 1).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        idx = np.where(tr)[0]
        for ep in range(epochs):
            model.train()
            perm = np.random.permutation(idx)
            for b0 in range(0, len(perm), bs):
                b = perm[b0:b0 + bs]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                    s, m, f = model(Xs[b])
                    loss = F.cross_entropy(s.float(), torch.tensor(sev[b], dtype=torch.long, device=DEVICE))
                    k = med[b] >= 0
                    if k.any():
                        mk = torch.tensor(k, device=DEVICE)
                        loss = loss + F.binary_cross_entropy_with_logits(
                            m[mk].float(), torch.tensor(med[b][k], dtype=torch.float32, device=DEVICE))
                    if STD_FEAT:
                        loss = loss + F.smooth_l1_loss(f.float(), Fn_t[b])
                    else:
                        loss = loss + F.mse_loss(f.float(), yf_all[b])
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        sel = np.where(te)[0]
        with torch.no_grad():
            for b0 in range(0, len(sel), 128):
                b = sel[b0:b0 + 128]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                    _, _, f = model(Xs[b])
                f = f.float().cpu().numpy()
                ps.append(f if STD_FEAT else (f - fm) / fstd)
                ys.append(Fn[b])
                ss.append(subj[b]); fids.append(np.full(len(b), fi))
        print(f"  gaitformer {cohort} {protocol} fold{fi} done", flush=True)
    y = np.concatenate(ys); p = np.concatenate(ps)
    save("gaitformer", cohort, protocol, y, p, np.concatenate(fids), np.concatenate(ss), mask)
    return report("GaitForeMer", cohort, protocol, y, p, np.concatenate(fids), mask)


# ---------------------------------------------------------- RandomForest
def run_rf(cohort, protocol, epochs=0, n_estimators=200):
    """RF 无扩散/无时序建模能力，此处用同一窗级输入（1530 维关节坐标）回归 15 维描述量。"""
    from sklearn.ensemble import RandomForestRegressor
    joints, sev, med, feat, subj = load_cohort(cohort)
    mask = valid_mask(cohort)
    folds = load_folds(cohort, protocol)
    flat = int(np.prod(joints.shape[1:]))
    ys, ps, ss, fids = [], [], [], []
    for fi, fp in enumerate(folds):
        tr = np.isin(subj, np.array(fp.get("train", fp.get("train_subjects", [])), dtype=str))
        te = np.isin(subj, np.array(fp.get("eval", fp.get("test", [])), dtype=str))
        if tr.sum() < 10 or te.sum() < 1:
            continue
        jm = joints[tr].reshape(-1, flat).mean(0); js = joints[tr].reshape(-1, flat).std(0) + 1e-5
        fm = feat[tr].mean(0); fstd = feat[tr].std(0).copy(); fstd[fstd < 1e-3] = 1.0
        X = (joints.reshape(len(joints), -1) - jm) / js
        rf = RandomForestRegressor(n_estimators=n_estimators, max_features="sqrt",
                                   n_jobs=-1, random_state=SEED)
        rf.fit(X[tr], feat[tr])
        pred = rf.predict(X[te])
        ps.append((pred - fm) / fstd); ys.append((feat[te] - fm) / fstd)
        ss.append(subj[te]); fids.append(np.full(int(te.sum()), fi))
        print(f"  rf {cohort} {protocol} fold{fi} done", flush=True)
    y = np.concatenate(ys); p = np.concatenate(ps)
    save("rf", cohort, protocol, y, p, np.concatenate(fids), np.concatenate(ss), mask)
    return report("RandomForest-joint", cohort, protocol, y, p, np.concatenate(fids), mask)


RUN = dict(mixste=run_mixste, magf=run_magf, gaitformer=run_gaitformer, rf=run_rf)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(RUN), required=True)
    ap.add_argument("--jobs", nargs="+", default=["BMCLab|6fold", "PD-GaM|6fold", "3DGait|6fold"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--amp", action="store_true", help="bf16 混合精度加速")
    ap.add_argument("--std-feat", action="store_true", help="描述量头按标准化尺度 + smooth-L1 训练")
    a = ap.parse_args()
    AMP = a.amp
    STD_FEAT = a.std_feat
    print("device", DEVICE, a.method, "epochs", a.epochs, "amp", AMP, "std_feat", STD_FEAT, flush=True)
    out = []
    for job in a.jobs:
        c, p = job.split("|")
        out.append(RUN[a.method](c, p, a.epochs))
    print("JSON", json.dumps(out, ensure_ascii=False), flush=True)
