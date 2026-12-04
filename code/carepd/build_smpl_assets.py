"""从 SMPL 模型 pkl 与 CARE-PD 仓库的 h36m 回归矩阵提取纯 numpy 资产。

只需要这些数组就能把 CARE-PD 的 pose 参数还原为 h36m 17 关节（betas 全零）：
- J: (24,3) SMPL rest joints
- kintree_table: (2,24)
- v_template: (6890,3)
- posedirs: (6890,3,207)
- weights: (6890,24)
- J_regressor_h36m: (17,6890)
"""
import paths as _paths
import os
import sys
import types
import pickle
import builtins
import numpy as np

SMPL_PKL = _paths.SMPL_PKL
REGRESSOR = _paths.J_REGRESSOR_H36M
OUT = str(_paths.HERE / "smpl_assets.npz")


def load_smpl_without_chumpy(path):
    """用最小 stub 替换 chumpy.ch.Ch，避开无法安装的 chumpy 依赖。"""
    chumpy = types.ModuleType("chumpy")
    chch = types.ModuleType("chumpy.ch")

    class Ch:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)
            else:
                self.state = state

    chch.Ch = Ch
    sys.modules.setdefault("chumpy", chumpy)
    sys.modules.setdefault("chumpy.ch", chch)
    sys.modules.setdefault("__builtin__", builtins)
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    d = load_smpl_without_chumpy(SMPL_PKL)
    reg = np.load(REGRESSOR)
    if reg.ndim == 3:
        reg = reg[0]
    reg = np.asarray(reg, dtype=np.float32)
    if reg.shape[-1] != 6890:
        reg = reg.T
    assert reg.shape == (17, 6890), reg.shape

    arrays = dict(
        J=np.asarray(d["J"], dtype=np.float32),
        kintree_table=np.asarray(d["kintree_table"], dtype=np.int64),
        v_template=np.asarray(d["v_template"], dtype=np.float32),
        posedirs=np.asarray(d["posedirs"], dtype=np.float32),
        weights=np.asarray(d["weights"], dtype=np.float32),
        J_regressor_h36m=reg,
    )
    np.savez_compressed(OUT, **arrays)
    print("saved", OUT)
    for k, v in arrays.items():
        print(" ", k, v.shape, v.dtype)

    # 同时导出 smplx 可直接读取的 npz（避开 chumpy 依赖）
    model_dir = os.path.join(os.path.dirname(OUT), "body_models", "smpl")
    os.makedirs(model_dir, exist_ok=True)
    shapedirs = d["shapedirs"]
    shapedirs = shapedirs.x if hasattr(shapedirs, "x") else np.asarray(shapedirs)
    jreg = np.asarray(d["J_regressor"].toarray(), dtype=np.float32)
    smplx_arrays = dict(
        J_regressor=jreg,
        posedirs=np.asarray(d["posedirs"], dtype=np.float32),
        v_template=np.asarray(d["v_template"], dtype=np.float32),
        weights=np.asarray(d["weights"], dtype=np.float32),
        shapedirs=np.asarray(shapedirs, dtype=np.float32),
        kintree_table=np.asarray(d["kintree_table"], dtype=np.float32),
        f=np.asarray(d["f"], dtype=np.int64),
    )
    model_path = os.path.join(model_dir, "SMPL_NEUTRAL.npz")
    np.savez_compressed(model_path, **smplx_arrays)
    print("saved", model_path)
    pkl_path = os.path.join(model_dir, "SMPL_NEUTRAL.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(smplx_arrays, f, protocol=4)
    print("saved", pkl_path)


if __name__ == "__main__":
    main()
