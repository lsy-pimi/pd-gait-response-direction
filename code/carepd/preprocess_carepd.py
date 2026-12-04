"""把 CARE-PD canonical SMPL pickle 转成三任务实验用的 30fps 骨架窗口。

输出每个 cohort 一个 npz：
  joints      [N,30,17,3]  h36m 17 关节，单位米，骨盆居中
  severity    [N]          UPDRS-gait 0-3，-1 表示无标签
  medication  [N]          0=ON, 1=OFF，-1 表示无标签
  fo          [N]          0=nonfreezer, 1=freezer，-1 表示无标签
  feat        [N,15]       临床步态特征（窗口内计算）
  subject     [N]          受试者 id（字符串）
  walk        [N]          原始 walk id

严格按受试者隔离由官方 folds 完成；这里不做任何随机切分。
"""
import paths as _paths
import os
import pickle
import argparse
import numpy as np
import torch
import smplx

DATA = str(_paths.DATA)
ASSETS = str(_paths.HERE)
OUT_DIR = os.path.join(DATA, "processed")
WIN = 30
HOP = 15
TARGET_FPS = 30


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def build_model(device):
    model = smplx.create(
        model_path=os.path.join(ASSETS, "body_models"),
        model_type="smpl", gender="neutral", num_betas=10, use_face_contour=False,
    ).to(device).eval()
    reg = np.load(os.path.join(ASSETS, "smpl_assets.npz"))["J_regressor_h36m"]
    reg_t = torch.tensor(reg, dtype=torch.float32, device=device)
    return model, reg_t


def resample_pose(pose, trans, fps):
    T = pose.shape[0]
    if fps == TARGET_FPS:
        return pose, trans
    new_T = max(1, int(round(T * TARGET_FPS / fps)))
    src = np.arange(T, dtype=np.float32)
    dst = np.linspace(0, T - 1, new_T, dtype=np.float32)
    pose_r = np.stack([np.interp(dst, src, pose[:, j]) for j in range(pose.shape[1])], axis=1)
    trans_r = np.stack([np.interp(dst, src, trans[:, j]) for j in range(3)], axis=1)
    return pose_r.astype(np.float32), trans_r.astype(np.float32)


def joints_to_h36m(model, reg, pose, trans, device, batch=256):
    outs = []
    n = pose.shape[0]
    for s in range(0, n, batch):
        p = torch.tensor(pose[s:s + batch], dtype=torch.float32, device=device)
        t = torch.tensor(trans[s:s + batch], dtype=torch.float32, device=device)
        with torch.no_grad():
            out = model(body_pose=p[:, 3:], global_orient=p[:, :3],
                        betas=torch.zeros(p.shape[0], 10, device=device), transl=t)
            verts = out.vertices
            j = torch.einsum("ij,tjd->tid", reg, verts)
        outs.append(j.cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def compute_features(j):
    """按 CARE-PD 附录思路从 h36m 窗口计算 15 维步态特征。"""
    # h36m 索引: 0 pelvis,1 rhip,2 rknee,3 rankle,4 lhip,5 lknee,6 lankle,
    # 7 torso,8 neck,9 nose,10 head,11 lsho,12 lelbo,13 lwrist,14 rsho,15 relbo,16 rwrist
    pelvis = j[:, 0]
    r_ankle, l_ankle = j[:, 3], j[:, 6]
    neck, head = j[:, 8], j[:, 10]
    l_wrist, r_wrist = j[:, 13], j[:, 16]
    T = len(j)

    d = np.linalg.norm(l_ankle - r_ankle, axis=1)
    peaks = []
    for i in range(1, T - 1):
        if d[i] > d[i - 1] and d[i] >= d[i + 1] and d[i] > 0.02:
            if not peaks or i - peaks[-1] >= 8:
                peaks.append(i)
    peaks = np.array(peaks, dtype=int)

    if len(peaks) >= 2:
        strides = np.diff(peaks)
        step_time = strides / TARGET_FPS
        cadence = 60.0 / max(np.mean(step_time), 1e-3)
        step_len = np.abs(np.diff(l_ankle[peaks, 2] - r_ankle[peaks, 2]))
        step_width = np.abs(l_ankle[peaks, 0] - r_ankle[peaks, 0])
        step_len_m, step_len_s = float(np.mean(step_len)), float(np.std(step_len))
        step_w_m, step_w_s = float(np.mean(step_width)), float(np.std(step_width))
        step_t_m = float(np.mean(step_time))
        speed = float(abs(pelvis[-1, 2] - pelvis[0, 2]) / max((T - 1) / TARGET_FPS, 1e-3))
        step_asym = float(np.mean(np.abs(step_len)) / max(step_len_m + 1e-6, 1e-6))
    else:
        cadence = step_len_m = step_len_s = step_w_m = step_w_s = 0.0
        step_t_m = speed = step_asym = 0.0

    foot_lift = float(np.mean([np.ptp(l_ankle[:, 1]), np.ptp(r_ankle[:, 1])]))
    stoop = float(np.mean(pelvis[:, 2] - neck[:, 2]))
    arm_swing = float(np.mean([np.ptp(l_wrist[:, 2] - pelvis[:, 2]),
                               np.ptp(r_wrist[:, 2] - pelvis[:, 2])]))

    # eMoS 近似：XCoM = pelvis + v/sqrt(g/leg_len)，支撑区取踝关节
    leg_len = max(float(np.mean(np.linalg.norm(pelvis - l_ankle, axis=1))), 0.5)
    vel = np.gradient(pelvis, axis=0) * TARGET_FPS
    xcom = pelvis + vel / np.sqrt(9.81 / leg_len)
    mos_l = xcom[:, 0] - l_ankle[:, 0]
    mos_r = xcom[:, 0] - r_ankle[:, 0]
    emos = np.maximum.reduce([np.minimum(mos_l, -mos_r), np.zeros(T)])
    # 稳定裕度：取 XCoM 到支撑区的最小有符号距离，越小越不稳
    margin = np.minimum(np.abs(mos_l), np.abs(mos_r)) * -1.0
    emos_min = float(np.min(margin))
    emos_std = float(np.std(margin))

    stride_cv = float(np.std(np.diff(pelvis[:, 2])) / (np.mean(np.abs(np.diff(pelvis[:, 2]))) + 1e-6))

    return np.array([
        cadence, step_len_m, step_len_s, step_w_m, step_w_s, step_t_m,
        speed, foot_lift, stoop, arm_swing, emos_min, emos_std,
        stride_cv, step_asym, float(np.ptp(head[:, 1])),
    ], dtype=np.float32)


def med_code(v):
    if v is None:
        return -1
    v = str(v).lower()
    return 1 if v in ("off", "offmed", "off_med") else 0


def fo_code(v):
    if v is None:
        return -1
    v = str(v).lower()
    return 1 if ("freez" in v or "fog" in v) and "non" not in v and "no" not in v.replace("non", "") else 0


def walk_label(w, keys):
    out = []
    for k in keys:
        v = w.get(k, None)
        if k == "UPDRS_GAIT":
            out.append(int(v) if v is not None else -1)
        elif k == "medication":
            out.append(med_code(v))
        elif k == "other":
            out.append(fo_code(v))
    return out


def process_cohort(cohort, device):
    path = os.path.join(DATA, "Canonicalized_SMPL_pickles", f"{cohort}_canonical.pkl")
    if not os.path.exists(path):
        print("missing", path)
        return
    data = load_pkl(path)
    model, reg = build_model(device)
    joints, sev, med, fo, feats, subjects, walks = [], [], [], [], [], [], []
    for sid, ws in data.items():
        for wid, w in ws.items():
            pose = np.asarray(w["pose"], dtype=np.float32)
            trans = np.asarray(w["trans"], dtype=np.float32)
            fps = int(w["fps"])
            if len(pose) < 10:
                continue
            pose, trans = resample_pose(pose, trans, fps)
            if len(pose) < WIN:
                continue
            j = joints_to_h36m(model, reg, pose, trans, device)
            j = j - j[:, 0:1, :]  # 骨盆居中
            s, m, f = walk_label(w, ["UPDRS_GAIT", "medication", "other"])
            for st in range(0, len(j) - WIN + 1, HOP):
                win = j[st:st + WIN]
                joints.append(win)
                sev.append(s)
                med.append(m)
                fo.append(f)
                feats.append(compute_features(win))
                subjects.append(str(sid))
                walks.append(str(wid))

    out = dict(
        joints=np.stack(joints), severity=np.array(sev), medication=np.array(med),
        fo=np.array(fo), feat=np.stack(feats), subject=np.array(subjects), walk=np.array(walks),
    )
    os.makedirs(OUT_DIR, exist_ok=True)
    op = os.path.join(OUT_DIR, f"{cohort}.npz")
    np.savez_compressed(op, **out)
    print(cohort, "windows", len(joints), "->", op)
    for name, arr in [("severity", out["severity"]), ("medication", out["medication"]), ("fo", out["fo"])]:
        vals, cnt = np.unique(arr, return_counts=True)
        print("  ", name, dict(zip(vals.tolist(), cnt.tolist())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["PD-GaM", "BMCLab", "3DGait", "T-SDU-PD", "E-LC", "KUL-DT-T"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    dev = args.device if torch.cuda.is_available() else "cpu"
    for c in args.cohorts:
        process_cohort(c, dev)
