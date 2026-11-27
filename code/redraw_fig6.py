"""Redraw figures/fig6_metrics_bar.png only (reviewer M2): discrete bending-energy
label + units + ground-truth reference line. Loads saved metrics from
data/metrics.csv (no inversion re-run); rebuilds only the cheap GT model to
compute the GT bending energy on the same 12-node grid. seed = 42."""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figures"); DAT = os.path.join(BASE, "data")
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight"})

# ---- rebuild GT model (identical to tdr_inversion.py, forward-only, cheap)
dz = 1.0
z = np.arange(0.0, 3000.0 + dz, dz)
Vp = np.empty_like(z)
mask_lv = z <= 400.0
Vp[mask_lv] = 1800.0 + 600.0 * (z[mask_lv] / 400.0) ** 0.7
zn_ = z[~mask_lv]
Vp[~mask_lv] = 2400.0 + 2100.0 * np.sqrt((zn_ - 400.0) / 2600.0)
res1 = (z >= 1200.0) & (z <= 1350.0)
Vp_res = 0.91 * (2400.0 + 2100.0 * np.sqrt((z[res1] - 400.0) / 2600.0))
trans = (z[res1] > 1320.0)
Vp_res[trans] = Vp[res1][trans] + (Vp_res[trans] - Vp[res1][trans]) * (1 - (z[res1][trans] - 1320.0) / 30.0)
Vp[res1] = Vp_res
res2 = (z >= 2000.0) & (z <= 2150.0)
Vp[res2] = 1.07 * Vp[res2]
t_z = 2.0 * np.concatenate([[0.0], np.cumsum(dz / Vp[1:])])
dt = 0.002
t_axis = np.arange(0.0, np.floor(t_z[-1] / dt) * dt + dt, dt)
z_gt_t = PchipInterpolator(t_z, z)(t_axis)
N_NODES = 12
t_nodes = np.linspace(0.0, t_axis[-1], N_NODES)
zn_gt = np.interp(t_nodes, t_axis, z_gt_t)
bend_gt = float(np.sum(np.diff(zn_gt, n=2) ** 2))
print(f"GT discrete bending energy = {bend_gt:.3e} m^2")

# ---- load saved metrics
M = []
with open(os.path.join(DAT, "metrics.csv")) as f:
    for row in csv.DictReader(f):
        M.append({"method": row["method"], "RMSD_m": float(row["RMSD_m"]),
                  "reservoir_RMSE_m": float(row["reservoir_RMSE_m"]),
                  "residual_std": float(row["residual_std"]),
                  "bending_energy": float(row["bending_energy"])})
names = [m["method"] for m in M]

# ---- redraw fig6 (style identical to main script, fixed 4th panel)
fig, axs = plt.subplots(1, 4, figsize=(14, 4))
axs[0].bar(names, [m["RMSD_m"] for m in M], color="steelblue"); axs[0].set_title("RMSD (m)")
axs[1].bar(names, [m["reservoir_RMSE_m"] for m in M], color="seagreen"); axs[1].set_title("Reservoir boundary RMSE (m)")
axs[2].bar(names, [m["residual_std"] for m in M], color="indianred"); axs[2].set_title("Trace residual std"); axs[2].set_ylabel("(trace amplitude)")
axs[3].bar(names, [m["bending_energy"] for m in M], color="gray")
axs[3].axhline(bend_gt, color="k", ls="--", lw=1.2, label=f"GT = {bend_gt:.1e} m$^2$")
axs[3].legend(fontsize=7)
axs[3].set_ylabel("Bending energy (m$^2$)")
axs[3].set_title("Discrete bending energy $\\sum(\\Delta^2 z_n)^2$")
for ax in axs: ax.tick_params(axis="x", rotation=20)
fig.suptitle("Quantitative Metrics Comparison")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig6_metrics_bar.png")); plt.close(fig)
print("fig6_metrics_bar.png redrawn.")
