import numpy as np
def compute_features(j):
    """与 preprocess_carepd.compute_features 一致（内联避免 smplx 依赖）。"""
    pelvis, r_ankle, l_ankle = j[:, 0], j[:, 3], j[:, 6]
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
        step_time = np.diff(peaks) / 30.0
        cadence = 60.0 / max(np.mean(step_time), 1e-3)
        step_len = np.abs(np.diff(l_ankle[peaks, 2] - r_ankle[peaks, 2]))
        step_width = np.abs(l_ankle[peaks, 0] - r_ankle[peaks, 0])
        step_len_m = float(np.mean(step_len)); step_w_m = float(np.mean(step_width))
        speed = float(abs(pelvis[-1, 2] - pelvis[0, 2]) / max((T - 1) / 30.0, 1e-3))
        step_asym = float(np.mean(np.abs(step_len)) / max(step_len_m + 1e-6, 1e-6))
        step_t_m = float(np.mean(step_time))
        step_len_s = float(np.std(step_len)); step_w_s = float(np.std(step_width))
    else:
        cadence = step_len_m = step_len_s = step_w_m = step_w_s = 0.0
        step_t_m = speed = step_asym = 0.0
    foot_lift = float(np.mean([np.ptp(l_ankle[:, 1]), np.ptp(r_ankle[:, 1])]))
    stoop = float(np.mean(pelvis[:, 2] - neck[:, 2]))
    arm_swing = float(np.mean([np.ptp(l_wrist[:, 2] - pelvis[:, 2]),
                               np.ptp(r_wrist[:, 2] - pelvis[:, 2])]))
    leg_len = max(float(np.mean(np.linalg.norm(pelvis - l_ankle, axis=1))), 0.5)
    vel = np.gradient(pelvis, axis=0) * 30.0
    xcom = pelvis + vel / np.sqrt(9.81 / leg_len)
    margin = np.minimum(np.abs(xcom[:, 0] - l_ankle[:, 0]),
                        np.abs(xcom[:, 0] - r_ankle[:, 0])) * -1.0
    return np.array([cadence, step_len_m, step_len_s, step_w_m, step_w_s, step_t_m,
                     speed, foot_lift, stoop, arm_swing, float(np.min(margin)),
                     float(np.std(margin)),
                     float(np.std(np.diff(pelvis[:, 2])) /
                           (np.mean(np.abs(np.diff(pelvis[:, 2]))) + 1e-6)),
                     step_asym, float(np.ptp(head[:, 1]))], dtype=np.float32)


