# -*- coding: utf-8 -*-
"""审稿修订补算：留一交叉拟合、MDC 阈值检出、按状态锚定、段时长、窗口长度鲁棒性、
修正特征（trans 速度/步幅 CV、真实步长不对称）后的轴、E-LC 配对单位。
输出 results/revision9_supplement.json
"""
import os, sys, json, pickle
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.contingency_tables import mcnemar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preprocess_carepd as pc
from p5_treatment_axis import load, FEAT_NAMES, COHORTS
from train_p1 import PROC, FOLD_DIR
from train_p2 import FIXED
from p6_metrology import walk_level_scores, icc1

OUT = {}
RES = os.path.join(HERE, "results")


def fl(x, n=3):
    return [round(float(v), n) for v in np.atleast_1d(x)]


# ---------- 通用：从任意特征矩阵推导轴 ----------
def axis_from_feat(feat, med, subj, tr_sub):
    tr = np.array([s in tr_sub for s in subj])
    mu = feat[tr].mean(0); sigma = feat[tr].std(0) + 1e-5
    Fn = (feat - mu) / sigma
    deltas, names = [], []
    for s in sorted(tr_sub):
        idx = np.where(tr & (subj == s))[0]
        on, off = idx[med[idx] == 0], idx[med[idx] == 1]
        if len(on) and len(off):
            deltas.append(Fn[on].mean(0) - Fn[off].mean(0)); names.append(s)
    D = np.stack(deltas)
    w = D.mean(0); w = w / np.linalg.norm(w)
    return mu, sigma, w, D, names


def paired_stats(scores, med, subj):
    aucs, dz, nwin = [], [], []
    for s in np.unique(subj):
        idx = np.where(subj == s)[0]
        on, off = idx[med[idx] == 0], idx[med[idx] == 1]
        if not len(on) or not len(off):
            continue
        aucs.append(roc_auc_score(np.r_[np.ones(len(on)), np.zeros(len(off))], np.r_[scores[on], scores[off]]))
        dz.append(scores[on].mean() - scores[off].mean()); nwin.append(len(idx))
    aucs, dz = np.array(aucs), np.array(dz)
    t, p = stats.ttest_1samp(dz, 0)
    return dict(n=int(len(dz)), auc_mean=float(aucs.mean()), auc_sd=float(aucs.std(ddof=1)),
                auc_min=float(aucs.min()), auc_max=float(aucs.max()),
                det=float((dz > 0).mean()), dz_mean=float(dz.mean()), dz_sd=float(dz.std(ddof=1)),
                srm=float(dz.mean() / (dz.std(ddof=1) + 1e-8)), t=float(t), p=float(p),
                subjects=[str(s) for s in np.unique(subj)])


def dl_meta(rows):
    b = np.array([r["beta"] for r in rows]); v = np.array([r["se"] ** 2 for r in rows]); k = len(b)
    Q = float(np.sum((b - np.average(b, weights=1 / v)) ** 2 / v))
    C = np.sum(1 / v) - np.sum(1 / v ** 2) / np.sum(1 / v)
    tau2 = max(0, (Q - (k - 1)) / C)
    wr = 1 / (v + tau2); pooled = float(np.sum(wr * b) / np.sum(wr)); se = float(np.sqrt(1 / np.sum(wr)))
    I2 = max(0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0
    return dict(beta=pooled, se=se, lo=pooled - 1.96 * se, hi=pooled + 1.96 * se,
                p=float(2 * stats.norm.sf(abs(pooled / se))), Q=Q, I2=float(I2), tau2=float(tau2),
                Q_p=float(stats.chi2.sf(Q, k - 1)), k=k)


def fit_std(rows):
    """与 anchor_regression.fit_cohort 同口径：x=UPDRS z、y=分数 z（均 ddof=1，队列内），OLS 斜率。"""
    rows = np.asarray(rows, float)
    x = (rows[:, 1] - rows[:, 1].mean()) / rows[:, 1].std(ddof=1)
    y = (rows[:, 0] - rows[:, 0].mean()) / rows[:, 0].std(ddof=1)
    lr = stats.linregress(x, y)
    lr_raw = stats.linregress(rows[:, 1], rows[:, 0])
    return dict(n=int(len(rows)), beta=float(lr.slope), se=float(lr.stderr), p=float(lr.pvalue),
                r=float(lr.rvalue), beta_raw=float(lr_raw.slope), se_raw=float(lr_raw.stderr),
                sd_score=float(rows[:, 0].std(ddof=1)), sd_updrs=float(rows[:, 1].std(ddof=1)))


def anchor_state(mu, sigma, w, mode):
    """mode: all(主口径：受试者窗口均值 + 段级众数) | on | off | subject_state(每个受试者-状态一个点)
    BMCLab 之外的队列无服药标签，on/off 模式下退回全部窗口（状态未知），subject_state 下每受试者一个点。"""
    rows = []
    for cohort in ["BMCLab", "PD-GaM", "3DGait"]:
        d = load(cohort)
        sc = ((d["feat"] - mu) / sigma) @ w
        sev, med, subj, walk = d["severity"], d["medication"], d["subject"], d["walk"]
        pts, nsub = [], 0
        for s in np.unique(subj):
            idx = subj == s
            if not (sev[idx] >= 0).any():
                continue
            if mode == "subject_state":
                states = np.unique(med[idx]) if (med[idx] >= 0).any() else np.array([-1])
            elif mode == "on":
                states = np.array([0])
            elif mode == "off":
                states = np.array([1])
            else:
                states = np.array([-1])
            any_pt = False
            for m in states:
                ii = idx if m < 0 else idx & (med == m)
                if ii.sum() == 0:
                    continue
                v = sev[ii][sev[ii] >= 0]
                if len(v) == 0:
                    continue
                up = float(np.bincount(v.astype(int), minlength=4).argmax())  # 段级众数口径
                pts.append((float(sc[ii].mean()), up, int(m)))
                any_pt = True
            nsub += any_pt
        if mode in ("on", "off") and cohort != "BMCLab" and not (med >= 0).any():
            continue  # 无服药标签的队列不参与状态分层
        if len(pts) >= 5:
            rows.append(dict(cohort=cohort, n_pts=len(pts), n_subjects=nsub,
                             n_on=sum(1 for p in pts if p[2] == 0), n_off=sum(1 for p in pts if p[2] == 1), **fit_std(pts)))
    if len(rows) >= 2:
        return rows, dl_meta(rows)
    return rows, None


# ---------- 1. 原始轴 ----------
d = load("BMCLab")
feat, med, subj, walk = d["feat"], d["medication"], d["subject"], d["walk"]
split = pickle.load(open(os.path.join(FOLD_DIR, FIXED["BMCLab"]), "rb"))[1]
tr_sub = set(str(s) for s in split["train"]); te_sub = set(str(s) for s in split["eval"])
mu, sigma, w, D, paired_train = axis_from_feat(feat, med, subj, tr_sub)
OUT["original_axis"] = dict(weights={FEAT_NAMES[j]: float(w[j]) for j in range(15)},
                           n_paired_train=len(paired_train), paired_train=paired_train,
                           train_subjects=sorted(tr_sub), test_subjects=sorted(te_sub))
print("[原轴] 配对 train", len(paired_train), "train", len(tr_sub), "test", len(te_sub))
full_internal = paired_stats(((feat - mu) / sigma) @ w, med, subj)
OUT["internal_full"] = full_internal
print("[内部-全轴] n=%d AUC %.3f±%.3f 检出 %.1f%% SRM %.3f p=%.2e" % (
    full_internal["n"], full_internal["auc_mean"], full_internal["auc_sd"], 100 * full_internal["det"], full_internal["srm"], full_internal["p"]))

# ---------- 2. 留一交叉拟合（16 名 train 配对受试者）----------
cross = []
for s in paired_train:
    rest = set(paired_train) - {s}
    mu_i, sig_i, w_i, _, _ = axis_from_feat(feat, med, subj, tr_sub)  # 占位，下面用 rest 重算
    # 仅用其余 train 受试者：缩放 + 轴
    tr_mask = np.array([x in (tr_sub - {s}) for x in subj])
    mu_i = feat[tr_mask].mean(0); sig_i = feat[tr_mask].std(0) + 1e-5
    Fn_i = (feat - mu_i) / sig_i
    Dl = []
    for t in rest:
        idx = np.where(tr_mask & (subj == t))[0]
        on, off = idx[med[idx] == 0], idx[med[idx] == 1]
        if len(on) and len(off):
            Dl.append(Fn_i[on].mean(0) - Fn_i[off].mean(0))
    w_i = np.mean(Dl, 0); w_i /= np.linalg.norm(w_i)
    sc_i = Fn_i @ w_i
    idx = np.where(subj == s)[0]
    on, off = idx[med[idx] == 0], idx[med[idx] == 1]
    auc_i = roc_auc_score(np.r_[np.ones(len(on)), np.zeros(len(off))], np.r_[sc_i[on], sc_i[off]])
    dz_i = sc_i[on].mean() - sc_i[off].mean()
    cross.append(dict(subject=s, n_paired_rest=len(Dl), cos_with_full=float(w_i @ w),
                      auc=float(auc_i), dz=float(dz_i), det=bool(dz_i > 0)))
cos_cross = np.array([c["cos_with_full"] for c in cross]); dz_cross = np.array([c["dz"] for c in cross])
auc_cross = np.array([c["auc"] for c in cross]); det_cross = np.array([c["det"] for c in cross])
t, p = stats.ttest_1samp(dz_cross, 0)
OUT["cross_fit"] = dict(n=len(cross), per_subject=cross,
                        cos_mean=float(cos_cross.mean()), cos_min=float(cos_cross.min()), cos_max=float(cos_cross.max()),
                        auc_mean=float(auc_cross.mean()), auc_sd=float(auc_cross.std(ddof=1)),
                        auc_min=float(auc_cross.min()), auc_max=float(auc_cross.max()),
                        det=float(det_cross.mean()), dz_mean=float(dz_cross.mean()), dz_sd=float(dz_cross.std(ddof=1)),
                        srm=float(dz_cross.mean() / (dz_cross.std(ddof=1) + 1e-8)), t=float(t), p=float(p))
print("[交叉拟合] n=%d AUC %.3f±%.3f 检出 %.1f%% Δz %+.3f±%.3f SRM %.3f p=%.2e cos(与全轴) %.3f [%.3f, %.3f]" % (
    len(cross), auc_cross.mean(), auc_cross.std(ddof=1), 100 * det_cross.mean(), dz_cross.mean(), dz_cross.std(ddof=1),
    OUT["cross_fit"]["srm"], p, cos_cross.mean(), cos_cross.min(), cos_cross.max()))
# 3 名 held-out 的 AUC/Δ（原稿 19 人口径）
held = [s for s in full_internal["subjects"] if s in te_sub]
OUT["held_out"] = dict(subjects=held, n=len(held))
print("[held-out 受试者]", held)

# ---------- 3. MDC 阈值检出 ----------
wl = walk_level_scores("BMCLab", mu, sigma, w)
sem = {}
for state, name in ((0, "ON"), (1, "OFF")):
    groups = [np.array(v) for (s, m), v in wl.items() if m == state and len(v) >= 2]
    icc, s_, msw, msb, k = icc1(groups)
    sem[name] = dict(icc=float(icc), sem=float(s_), mdc_walk=float(1.96 * np.sqrt(2) * s_), k_mean=float(k), n=int(len(groups)))
    print("[信度 %s] ICC %.3f SEM %.3f MDC95(walk) %.3f k=%.1f" % (name, icc, s_, sem[name]["mdc_walk"], k))
sev_arr = d["severity"]
sub_state = {}
for (s, m), v in wl.items():
    sub_state.setdefault((s, m), {})["axis"] = np.mean(v); sub_state[(s, m)]["k"] = len(v)
for s, m, se in zip(subj, med, sev_arr):
    key = (str(s), int(m))
    if m >= 0 and key in sub_state:
        sub_state[key].setdefault("sev", []).append(int(se))
pairs = []
for s in np.unique(subj):
    a = sub_state.get((str(s), 0)); b = sub_state.get((str(s), 1))
    if a and b and "sev" in a and "sev" in b:
        mdc_diff = 1.96 * np.sqrt(2) * np.sqrt(sem["ON"]["sem"] ** 2 / a["k"] + sem["OFF"]["sem"] ** 2 / b["k"])
        pairs.append(dict(subject=str(s), da=float(a["axis"] - b["axis"]), ds=float(np.mean(a["sev"]) - np.mean(b["sev"])),
                          k_on=a["k"], k_off=b["k"], mdc_diff=float(mdc_diff)))
da = np.array([q["da"] for q in pairs]); ds = np.array([q["ds"] for q in pairs])
mdc_i = np.array([q["mdc_diff"] for q in pairs])
print("[配对] n=%d, Δaxis %+.3f±%.3f, ΔUPDRS %+.3f±%.3f" % (len(pairs), da.mean(), da.std(ddof=1), ds.mean(), ds.std(ddof=1)))


def mcn(det_axis):
    pos_sev = ds < 0
    b_ = int(np.sum(det_axis & ~pos_sev)); c_ = int(np.sum(~det_axis & pos_sev))
    pv = 1.0 if b_ + c_ == 0 else float(mcnemar([[int(np.sum(det_axis & pos_sev)), b_], [c_, int(np.sum(~det_axis & ~pos_sev))]], exact=True).pvalue)
    return dict(det_axis=float(det_axis.mean()), det_updrs=float(pos_sev.mean()), n=int(len(ds)),
                axis_only=b_, updrs_only=c_, p_mcnemar=pv)


mdc_rows = []
for name, thr in [("逐人 MDC95(两均值之差)", mdc_i), ("固定 MDC95=0.284", np.full(len(da), 0.284)), ("固定 MDC95=0.267", np.full(len(da), 0.267)),
                  ("固定 MDC95(walk)=1.227", np.full(len(da), 1.227))]:
    r = mcn(da > thr); r["threshold"] = name
    r["thr_mean"] = float(np.mean(thr)); r["thr_min"] = float(np.min(thr)); r["thr_max"] = float(np.max(thr))
    mdc_rows.append(r)
    print("[MDC 检出] %s: 轴 %.1f%% vs UPDRS %.1f%%, 不一致 %d/%d, McNemar p=%.3f" % (name, 100 * r["det_axis"], 100 * r["det_updrs"], r["axis_only"], r["updrs_only"], r["p_mcnemar"]))
OUT["mdc_detection"] = dict(sem=sem, pairs=pairs, rows=mdc_rows, fixed_thr={str(t): mcn(da > t) for t in (0.0, 0.25, 0.5, 0.8, 1.0)})

# ---------- 4. 按状态锚定 ----------
OUT["anchor_state"] = {}
for mode in ["all", "on", "off", "subject_state"]:
    rows, pool = anchor_state(mu, sigma, w, mode)
    OUT["anchor_state"][mode] = dict(rows=rows, pooled=pool)
    print("[锚定 %s]" % mode, [(r["cohort"], r["n"], r["beta"], r["se"]) for r in rows], pool and {k: round(v, 3) for k, v in pool.items() if k in ("beta", "lo", "hi", "I2", "Q_p")})
# BMCLab 中 ON/OFF 严重度不同的配对
diff_cnt = 0; n_pairs_state = 0
for s in np.unique(subj):
    a = sub_state.get((str(s), 0)); b = sub_state.get((str(s), 1))
    if a and b and "sev" in a and "sev" in b:
        n_pairs_state += 1
        if np.mean(a["sev"]) != np.mean(b["sev"]):
            diff_cnt += 1
OUT["bmc_pairs_state_diff"] = dict(n_pairs=n_pairs_state, n_diff=int(diff_cnt))
print("[BMCLab 配对中 ON/OFF UPDRS 不同] %d/%d" % (diff_cnt, n_pairs_state))

# ---------- 5. 段时长 ----------
raw = pickle.load(open(os.path.join(pc.DATA, "Canonicalized_SMPL_pickles", "BMCLab_canonical.pkl"), "rb"), encoding="latin1") if False else pickle.load(open(os.path.join(pc.DATA, "Canonicalized_SMPL_pickles", "BMCLab_canonical.pkl"), "rb"))
durs, nwin_per_walk, nwalk_all = [], [], 0
for sid, ws in raw.items():
    for wid, rec in ws.items():
        nwalk_all += 1
        pose = np.asarray(rec["pose"], np.float32)
        if len(pose) < 10:
            continue
        pose, _ = pc.resample_pose(pose, np.asarray(rec["trans"], np.float32), int(rec["fps"]))
        if len(pose) < 30:
            continue
        durs.append(len(pose) / 30.0); nwin_per_walk.append((len(pose) - 30) // 15 + 1)
durs = np.array(durs); nwin_per_walk = np.array(nwin_per_walk)
OUT["segment_duration"] = dict(n_walks_total=int(nwalk_all), n_walks_used=int(len(durs)),
                               median=float(np.median(durs)), q1=float(np.percentile(durs, 25)), q3=float(np.percentile(durs, 75)),
                               p10=float(np.percentile(durs, 10)), p90=float(np.percentile(durs, 90)), min=float(durs.min()), max=float(durs.max()),
                               pct_ge2=float((durs >= 2).mean()), pct_ge3=float((durs >= 3).mean()), pct_ge5=float((durs >= 5).mean()),
                               windows_median=float(np.median(nwin_per_walk)), windows_p10=float(np.percentile(nwin_per_walk, 10)),
                               windows_p90=float(np.percentile(nwin_per_walk, 90)), windows_max=int(nwin_per_walk.max()),
                               hop_frames=pc.HOP, hop_seconds=pc.HOP / 30.0, win_seconds=pc.WIN / 30.0)
print("[段时长] n=%d 中位 %.2f s [IQR %.2f–%.2f], P10 %.2f, P90 %.2f, 范围 %.2f–%.2f, ≥2 s %.1f%%, ≥3 s %.1f%%; 窗/段 中位 %d [P10 %d, P90 %d], max %d" % (
    len(durs), np.median(durs), np.percentile(durs, 25), np.percentile(durs, 75), np.percentile(durs, 10), np.percentile(durs, 90), durs.min(), durs.max(),
    100 * (durs >= 2).mean(), 100 * (durs >= 3).mean(), np.median(nwin_per_walk), np.percentile(nwin_per_walk, 10), np.percentile(nwin_per_walk, 90), nwin_per_walk.max()))

# ---------- 6. 窗口长度鲁棒性（BMCLab_win60 / win90）----------
OUT["window_length"] = {}
for tag in ["BMCLab", "BMCLab_win45", "BMCLab_win60", "BMCLab_win90"]:
    dz_ = np.load(os.path.join(PROC, f"{tag}.npz"), allow_pickle=True)
    fz, mz, sz_ = dz_["feat"], dz_["medication"], dz_["subject"]
    mu_z, sig_z, w_z, D_z, pz = axis_from_feat(fz, mz, sz_, tr_sub)
    res = paired_stats(((fz - mu_z) / sig_z) @ w_z, mz, sz_)
    # BMCLab 锚定
    scz = ((fz - mu_z) / sig_z) @ w_z
    sevz = dz_["severity"]; pts = []
    for s in np.unique(sz_):
        idx = sz_ == s
        v = sevz[idx][sevz[idx] >= 0]
        if len(v) == 0:
            continue
        pts.append((float(scz[idx].mean()), float(np.bincount(v.astype(int), minlength=4).argmax())))
    lrf = fit_std(pts); lr = type("LR", (), dict(slope=lrf["beta"], stderr=lrf["se"]))()
    cosw = float(w_z @ w)
    comp = float((fz[:, 0] > 0).mean()); sls = float((fz[:, 2] > 0).mean())
    OUT["window_length"][tag] = dict(n_windows=int(len(fz)), win_sec=({"BMCLab": 1.0, "BMCLab_win45": 1.5, "BMCLab_win60": 2.0, "BMCLab_win90": 3.0}[tag]),
                                     cos_with_1s=float(w_z @ w), paired=res, beta_bmc=lrf,
                                     computable_frac=comp, step_len_std_nonzero=sls,
                                     speed_zero=bool(np.all(fz[:, 6] == 0)), stride_cv_zero=bool(np.all(fz[:, 12] == 0)),
                                     top_w={FEAT_NAMES[j]: float(w_z[j]) for j in np.argsort(-np.abs(w_z))[:6]})
    print("[窗长 %s] N=%d cos(1 s)=%.3f AUC %.3f±%.3f 检出 %.1f%% SRM %.3f | β_BMC %+.3f (se %.3f) | 可计算 %.1f%% step_len_std>0 %.1f%% | speed=0 %s stride_cv=0 %s | top: %s" % (
        tag, len(fz), cosw, res["auc_mean"], res["auc_sd"], 100 * res["det"], res["srm"], lr.slope, lr.stderr, 100 * comp, 100 * sls,
        OUT["window_length"][tag]["speed_zero"], OUT["window_length"][tag]["stride_cv_zero"],
        ", ".join("%s %+.2f" % (k, v) for k, v in OUT["window_length"][tag]["top_w"].items())))

# ---------- 7. 修正特征（trans 速度 / 步幅 CV / 真实步长不对称）----------
# 7a. 对每队列按 preprocess 的顺序重建每个窗口的 trans 切片，核对与 npz 的 (subject, walk) 序列一致
def walk_windows_trans(cohort):
    rawc = pickle.load(open(os.path.join(pc.DATA, "Canonicalized_SMPL_pickles", f"{cohort}_canonical.pkl"), "rb"))
    sub, wk, sp, cv = [], [], [], []
    for sid, ws in rawc.items():
        for wid, rec in ws.items():
            pose = np.asarray(rec["pose"], np.float32)
            if len(pose) < 10:
                continue
            pose, trans = pc.resample_pose(pose, np.asarray(rec["trans"], np.float32), int(rec["fps"]))
            if len(pose) < pc.WIN:
                continue
            for st in range(0, len(pose) - pc.WIN + 1, pc.HOP):
                tr = trans[st:st + pc.WIN]
                sub.append(str(sid)); wk.append(str(wid))
                sp.append(abs(tr[-1, 2] - tr[0, 2]) / ((pc.WIN - 1) / pc.TARGET_FPS))
                dd = np.diff(tr[:, 2])
                cv.append(float(np.std(dd) / (np.mean(np.abs(dd)) + 1e-6)))
    return np.array(sub), np.array(wk), np.array(sp), np.array(cv)


def step_asym_corrected(j):
    """与 compute_features 同样的峰值检测，但不对称度 = |偶数步均值 − 奇数步均值| / 步长均值"""
    l_ankle, r_ankle = j[:, 6], j[:, 3]
    T = len(j)
    dd = np.linalg.norm(l_ankle - r_ankle, axis=1)
    peaks = []
    for i in range(1, T - 1):
        if dd[i] > dd[i - 1] and dd[i] >= dd[i + 1] and dd[i] > 0.02:
            if not peaks or i - peaks[-1] >= 8:
                peaks.append(i)
    if len(peaks) < 4:
        return 0.0
    s = np.diff(l_ankle[peaks, 2] - r_ankle[peaks, 2])  # 有符号：左右交替
    sl = np.abs(s)
    return float(abs(sl[0::2].mean() - sl[1::2].mean()) / (sl.mean() + 1e-6))


OUT["corrected"] = {}
mu_c_by = {}
for cohort in ["BMCLab", "PD-GaM", "3DGait"]:
    dcz = load(cohort)
    s_, w_, sp, cv = walk_windows_trans(cohort)
    ok = (len(s_) == len(dcz["subject"])) and bool(np.all(s_ == dcz["subject"])) and bool(np.all(w_ == dcz["walk"]))
    print("[%s] trans 窗口对齐: %s (N=%d)" % (cohort, ok, len(s_)))
    fz = dcz["feat"].copy()
    # 验证：speed 与 cadence×step_len 的一致性（合理性检查）
    comp_mask = fz[:, 0] > 0
    rho_sp = stats.spearmanr(sp[comp_mask], (fz[comp_mask, 0] / 60.0) * fz[comp_mask, 1]).statistic
    # 重算 step_asym（需关节）
    asym = np.array([step_asym_corrected(j) for j in dcz["joints"]]) if cohort == "BMCLab" else None
    fz[:, 6] = sp; fz[:, 12] = cv
    if asym is not None:
        fz[:, 13] = asym
    OUT["corrected"][cohort] = dict(aligned=bool(ok), n=int(len(fz)), rho_speed_vs_cadence_step=float(rho_sp),
                                   speed_mean=float(sp[comp_mask].mean()), speed_sd=float(sp[comp_mask].std()),
                                   asym_nonzero=float((asym > 0).mean()) if asym is not None else None,
                                   asym_mean=float(asym[comp_mask].mean()) if asym is not None else None)
    print("   speed 均值 %.3f m/s, ρ(speed, cadence×step_len)=%.3f; asym>0 %.1f%% 均值 %.3f" % (
        sp[comp_mask].mean(), rho_sp, 100 * (asym > 0).mean() if asym is not None else -1, asym[comp_mask].mean() if asym is not None else -1))
    mu_c_by[cohort] = fz
# 7b. 修正后的轴（仅 BMCLab 推导）
fc = mu_c_by["BMCLab"]
mu_f, sig_f, w_f, D_f, p_f = axis_from_feat(fc, med, subj, tr_sub)
res_f = paired_stats(((fc - mu_f) / sig_f) @ w_f, med, subj)
rows_f = []
for cohort in ["BMCLab", "PD-GaM", "3DGait"]:
    dc = load(cohort); fz = mu_c_by[cohort]
    sc = ((fz - mu_f) / sig_f) @ w_f
    pts = []
    for s in np.unique(dc["subject"]):
        idx = dc["subject"] == s
        v = dc["severity"][idx][dc["severity"][idx] >= 0]
        if len(v) == 0:
            continue
        pts.append((float(sc[idx].mean()), float(np.bincount(v.astype(int), minlength=4).argmax())))
    rows_f.append(dict(cohort=cohort, **fit_std(pts)))
OUT["corrected"]["axis"] = dict(weights={FEAT_NAMES[j]: float(w_f[j]) for j in range(15)}, cos_with_original=float(w_f @ w),
                                paired=res_f, anchor=rows_f, pooled=dl_meta(rows_f),
                                speed_sd_train=float(fc[np.array([x in tr_sub for x in subj]), 6].std()),
                                stride_cv_sd_train=float(fc[np.array([x in tr_sub for x in subj]), 12].std()),
                                asym_sd_train=float(fc[np.array([x in tr_sub for x in subj]), 13].std()))
print("[修正轴] cos(原轴)=%.3f | AUC %.3f±%.3f 检出 %.1f%% SRM %.3f p=%.2e | β: %s | pooled %+.3f [%+.3f, %+.3f]" % (
    w_f @ w, res_f["auc_mean"], res_f["auc_sd"], 100 * res_f["det"], res_f["srm"], res_f["p"],
    ", ".join("%s %+.3f" % (r["cohort"], r["beta"]) for r in rows_f), OUT["corrected"]["axis"]["pooled"]["beta"],
    OUT["corrected"]["axis"]["pooled"]["lo"], OUT["corrected"]["axis"]["pooled"]["hi"]))
print("[修正轴] 权重:", ", ".join("%s %+.3f" % (FEAT_NAMES[j], w_f[j]) for j in np.argsort(-np.abs(w_f))))

# ---------- 8. E-LC 配对单位 ----------
de = load("E-LC")
el_pairs = []
for s in np.unique(de["subject"]):
    idx = np.where(de["subject"] == s)[0]
    on, off = idx[de["medication"][idx] == 0], idx[de["medication"][idx] == 1]
    if len(on) and len(off):
        el_pairs.append(dict(subject=str(s), n_on=int(len(on)), n_off=int(len(off)),
                             walks_on=int(len(np.unique(de["walk"][on]))), walks_off=int(len(np.unique(de["walk"][off])))))
nwalks_el = len(set(f"{s}|{k}" for s, k in zip(de["subject"], de["walk"])))
OUT["elc"] = dict(n_subjects=int(len(np.unique(de["subject"]))), n_walks=int(nwalks_el), n_windows=int(len(de["subject"])),
                  n_pairs=int(len(el_pairs)), pairs=el_pairs,
                  walks_per_pair_mean=float(np.mean([p["walks_on"] + p["walks_off"] for p in el_pairs])),
                  windows_per_walk_mean=float(len(de["subject"]) / nwalks_el))
print("[E-LC] 受试者 %d, 段 %d, 窗 %d, 配对 %d 对（受试者级）, 每对段数均值 %.1f" % (
    OUT["elc"]["n_subjects"], nwalks_el, len(de["subject"]), len(el_pairs), OUT["elc"]["walks_per_pair_mean"]))

# BMCLab 对照：每配对段数
bmc_pair_walks = []
for s in np.unique(subj):
    a = sub_state.get((str(s), 0)); b = sub_state.get((str(s), 1))
    if a and b:
        bmc_pair_walks.append(a["k"] + b["k"])
OUT["bmc_pair_walks_mean"] = float(np.mean(bmc_pair_walks))
print("[BMCLab] 配对受试者 %d，每对 ON+OFF 段数均值 %.1f" % (len(bmc_pair_walks), np.mean(bmc_pair_walks)))

# ---------- 9. 窗口/特征描述（恒定项证据）----------
OUT["feature_desc"] = dict(
    speed_all_zero=bool(np.all(feat[:, 6] == 0)), stride_cv_all_zero=bool(np.all(feat[:, 12] == 0)),
    step_asym_min=float(feat[feat[:, 0] > 0, 13].min()), step_asym_max=float(feat[feat[:, 0] > 0, 13].max()),
    step_len_std_zero_frac=float((feat[:, 2] == 0).mean()), cadence_zero_frac=float((feat[:, 0] == 0).mean()),
    step_asym_train_sd=float(feat[np.array([x in tr_sub for x in subj]), 13].std()),
    n_windows=int(len(feat)), n_subjects=int(len(np.unique(subj))), n_walks=int(len(set(f"{s}|{k}" for s, k in zip(subj, walk)))))

os.makedirs(RES, exist_ok=True)
with open(os.path.join(RES, "revision9_supplement.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("saved", os.path.join(RES, "revision9_supplement.json"))
