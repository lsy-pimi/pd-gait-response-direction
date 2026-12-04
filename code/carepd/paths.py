"""Central path resolution for the CARE-PD analysis code.

Default layout expected by the scripts::

    <repo>/code/carepd/                 scripts, results, figure code
    <repo>/../data/CARE-PD/            processed features and subject folds

Set the environment variable ``CAREPD_DATA_ROOT`` to the directory that
*contains* the ``CARE-PD`` folder to override the data location, e.g.::

    set CAREPD_DATA_ROOT=<path-to-folder-containing-CARE-PD>
    python preprocess_carepd.py --cohorts BMCLab PD-GaM

Environment overrides for the optional SMPL assets used by
``build_smpl_assets.py``: ``SMPL_MODEL_PKL`` and ``J_REGRESSOR_H36M``.
"""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent          # <repo>/code/carepd
REPO = HERE.parents[1]                          # <repo>


def _default_data_root():
    for cand in (REPO.parent / "data", REPO / "data"):
        if (cand / "CARE-PD").exists():
            return cand
    return REPO.parent / "data"


DATA_ROOT = Path(os.environ.get("CAREPD_DATA_ROOT", _default_data_root())).resolve()
DATA = DATA_ROOT / "CARE-PD"
PROC = DATA / "processed"
FOLD = DATA / "folds" / "UPDRS_Datasets"
RES = HERE / "results"

# Interpreter used by the orchestration scripts to launch sub-runs.
PYTHON = sys.executable

_TMP = Path(tempfile.gettempdir())
SMPL_PKL = os.environ.get("SMPL_MODEL_PKL", str(_TMP / "smpl_models" / "SMPL_NEUTRAL.pkl"))
J_REGRESSOR_H36M = os.environ.get(
    "J_REGRESSOR_H36M",
    str(_TMP / "CARE-PD-repo" / "data" / "preprocessing" / "common" / "J_regressor_h36m_correct.npy"),
)