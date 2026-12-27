import joblib, numpy as np
sx = joblib.load("outputs/k8s_lstm/scaler_x.joblib")
cols = ["cpu_util_percent","mem_util_percent","net_in_bps","net_out_bps",
        "disk_read_bytes_per_sec","disk_write_bytes_per_sec"]
for c, m, s in zip(cols, sx.mean_, sx.scale_):   # use data_min_/data_max_ if MinMaxScaler
    print(f"{c:28s} mean={m:,.1f}  std={s:,.1f}")

import numpy as np
# X_test: (n, 10, 6) scaled inputs; y_true_pct: true next-step CPU in %
last_cpu = X_test[:, -1, 0] * sx.scale_[0] + sx.mean_[0]   # undo scaling, CPU is column 0
pers_mae  = np.mean(np.abs(y_true_pct - last_cpu))
pers_rmse = np.sqrt(np.mean((y_true_pct - last_cpu)**2))
print(pers_mae, pers_rmse)