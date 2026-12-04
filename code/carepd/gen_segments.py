# -*- coding: utf-8 -*-
"""提取 PD-GaM 的整段（walk 级）H36M 关节序列，供段级分类器复现 GAITGen 的下游管线。

与 PD-GaM.npz（30 帧窗）不同：这里每个 walk 是一条完整序列，不做窗切分。
输出 data/CARE-PD/processed/PD-GaM_seg.npz：joints(object array, T×17×3), severity, subject, walk, length

用法：python gen_segments.py
"""
import os
import sys
import pickle
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preprocess_carepd as pc  # noqa: E402

COHORT = None
OUT = None


def main():
    cohorts = sys.argv[1:] or ["PD-GaM"]
    use_can = "--canonical" in cohorts
    cohorts = [c for c in cohorts if c != "--canonical"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, reg = pc.build_model(dev)
    for cohort in cohorts:
        suffix = "_canonseg" if use_can else "_seg"
        out_path = os.path.join(pc.OUT_DIR, f"{cohort}{suffix}.npz")
        if use_can:
            src_pkl = os.path.join(pc.DATA, "Canonicalized_SMPL_pickles", f"{cohort}_canonical.pkl")
        else:
            src_pkl = os.path.join(pc.DATA, f"{cohort}.pkl")
        raw = pc.load_pkl(src_pkl)

        joints, sev, subj, walk, length = [], [], [], [], []
        n_skip = 0
        for s in sorted(raw.keys()):
            for w in sorted(raw[s].keys()):
                rec = raw[s][w]
                y = rec.get("UPDRS_GAIT")
                if y is None:
                    n_skip += 1
                    continue
                pose, trans = pc.resample_pose(rec["pose"], rec["trans"], rec["fps"])
                if len(pose) < 10:
                    n_skip += 1
                    continue
                j = pc.joints_to_h36m(model, reg, pose, trans, dev)  # [T,17,3]
                joints.append(j.astype(np.float32))
                sev.append(int(y))
                subj.append(str(s))
                walk.append(f"{s}_{w}")
                length.append(len(j))
            print(f"  [{cohort}] subject {s}: cum walks={len(joints)}", flush=True)

        arr = np.empty(len(joints), dtype=object)
        for i, j in enumerate(joints):
            arr[i] = j
        np.savez_compressed(out_path, joints=arr, severity=np.array(sev, np.int32),
                            subject=np.array(subj), walk=np.array(walk),
                            length=np.array(length, np.int32))
        L = np.array(length)
        print(f"\nsaved {out_path}")
        print(f"  walks={len(arr)} skipped={n_skip} length min/med/p90/max = "
              f"{L.min()}/{int(np.median(L))}/{int(np.percentile(L, 90))}/{L.max()}")
        print("  severity dist", np.bincount(np.array(sev), minlength=4))


if __name__ == "__main__":
    main()
