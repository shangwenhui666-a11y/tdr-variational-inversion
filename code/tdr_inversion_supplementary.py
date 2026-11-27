"""
Supplementary experiments for TDR inversion (reviewer requests).
Standalone script reusing the geological model / forward / inversion machinery
from tdr_inversion.py (core segments copied; do not import to avoid re-running
the full main study).

Random seeds used in this script (all fixed for reproducibility):
  - MASTER_SEED = 42      : global seed set at start
  - VSP_SEED    = 1234    : noise on VSP depth picks (8 m std, as main script)
  - OBS_SEED    = 42      : noise on the observed trace (8% of signal std)
  - DE_SEED     = 42      : differential_evolution seed for every inversion
  - Noise robustness realizations: seed = 200 + i, i = 0..9
    (same realization series reused at each noise level 0/5/10/20%)

Experiments:
  1. VSP two-point position sensitivity (fig12)  - method D, alpha=5, beta=1
  2. Noise robustness with error bars (fig13)    - 10 realizations per level
  3. L-curve hyperparameter selection (fig14)    - beta scan at alpha=5

Metrics -> data/metrics_supplementary.json ; figures -> figures/ (300 dpi).
"""
import os, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.optimize import differential_evolution, minimize

MASTER_SEED, VSP_SEED, OBS_SEED, DE_SEED = 42, 1234, 42, 42
np.random.seed(MASTER_SEED)
BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figures"); os.makedirs(FIG, exist_ok=True)
DAT = os.path.join(BASE, "data");    os.makedirs(DAT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight"})

# ============================================================ Geological model (identical to tdr_inversion.py)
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
rho = 310.0 * Vp ** 0.25
AI = rho * Vp
R_z = (AI[1:] - AI[:-1]) / (AI[1:] + AI[:-1])
z_R = 0.5 * (z[1:] + z[:-1])

# ============================================================ Ground-truth TDR
t_z = 2.0 * np.concatenate([[0.0], np.cumsum(dz / Vp[1:])])
dt = 0.002
tmax = np.floor(t_z[-1] / dt) * dt
t_axis = np.arange(0.0, tmax + dt, dt)
z_of_t_gt = PchipInterpolator(t_z, z)
t_of_z_gt = PchipInterpolator(z, t_z)
z_gt_t = z_of_t_gt(t_axis)

# ============================================================ Forward seismic
def ricker(f0, dt, length=0.12):
    tw = np.arange(-length / 2, length / 2 + dt, dt)
    a = (np.pi * f0 * tw) ** 2
    return (1 - 2 * a) * np.exp(-a)

wavelet = ricker(30.0, dt)

def depth_ref_to_time(z_t):
    return np.interp(z_t, z_R, R_z, left=0.0, right=0.0)

R_t_gt = depth_ref_to_time(z_gt_t)
s_clean = np.convolve(R_t_gt, wavelet, mode="same")
sig_std = np.std(s_clean)
rng = np.random.RandomState(OBS_SEED)
s_obs = s_clean + 0.08 * sig_std * rng.randn(len(s_clean))   # same 8% as main script

# ============================================================ VSP picks (noisy, 8 m std as main script)
rng_v = np.random.RandomState(VSP_SEED)
def vsp_noisy(t_list):
    t_list = np.asarray(t_list, float)
    return z_of_t_gt(t_list) + 8.0 * rng_v.randn(len(t_list))

# ============================================================ Inversion machinery (identical parametrization)
N_NODES = 12
t_nodes = np.linspace(0.0, t_axis[-1], N_NODES)
V_init = 3000.0
inc_init = np.diff(0.5 * V_init * t_nodes)
VSP_SCALE = 50.0 ** 2
SMOOTH_SCALE = (0.3 * inc_init[0]) ** 2

def nodes_from_u(u):
    return np.concatenate([[0.0], np.cumsum(u)])

def build_z_of_t(u):
    return PchipInterpolator(t_nodes, nodes_from_u(u), extrapolate=True)

def synth_trace(u):
    zt = np.clip(build_z_of_t(u)(t_axis), 0.0, z_R[-1])
    return np.convolve(depth_ref_to_time(zt), wavelet, mode="same")

def norm_corr(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

def objective(u, s_target, alpha, beta, t_vsp, z_vsp):
    f = build_z_of_t(u)
    zt = np.clip(f(t_axis), 0.0, z_R[-1])
    s = np.convolve(depth_ref_to_time(zt), wavelet, mode="same")
    J = -norm_corr(s, s_target)
    if alpha > 0:
        J += alpha * np.mean((f(t_vsp) - z_vsp) ** 2) / VSP_SCALE
    if beta > 0:
        J += beta * np.sum(np.diff(nodes_from_u(u), n=2) ** 2) / SMOOTH_SCALE
    return J

BOUNDS = [(0.5 * d, 1.6 * d) for d in inc_init]

def _de(x0, s_target, alpha, beta, t_vsp, z_vsp, maxiter, popsize):
    kw = dict(maxiter=maxiter, popsize=popsize, seed=DE_SEED, tol=1e-7, polish=False)
    if x0 is not None:
        kw["x0"] = x0
    res = differential_evolution(objective, BOUNDS,
                                 args=(s_target, alpha, beta, t_vsp, z_vsp), **kw)
    r2 = minimize(objective, res.x, args=(s_target, alpha, beta, t_vsp, z_vsp),
                  method="L-BFGS-B", bounds=BOUNDS)
    return r2.x if r2.fun < res.fun else res.x

def invert_warm(s_target, alpha, beta, t_vsp, z_vsp, tag=""):
    """Warm-start strategy identical in spirit to the main script:
    coarse DE screening run -> full DE warm-started at coarse solution -> L-BFGS-B."""
    t0 = time.time()
    u0 = _de(None, s_target, alpha, beta, t_vsp, z_vsp, maxiter=20, popsize=5)
    u = _de(u0, s_target, alpha, beta, t_vsp, z_vsp, maxiter=45, popsize=6)
    print(f"  [{tag}] done in {time.time()-t0:.1f}s, "
          f"J={objective(u, s_target, alpha, beta, t_vsp, z_vsp):.4f}", flush=True)
    return u

# ============================================================ Metrics helpers
res_bounds_z = [1200.0, 1350.0, 2000.0, 2150.0]
res_t = t_of_z_gt(np.array(res_bounds_z))

def rmsd_of(u):
    return float(np.sqrt(np.mean((build_z_of_t(u)(t_axis) - z_gt_t) ** 2)))

def reservoir_err(u):
    f = build_z_of_t(u)
    return {f"{zb:.0f}m": float(f(tt) - zb) for zb, tt in zip(res_bounds_z, res_t)}

def components(u, s_target, t_vsp, z_vsp):
    """Objective components: waveform mismatch (-corr), VSP residual, bending energy."""
    f = build_z_of_t(u)
    misfit = -norm_corr(synth_trace(u), s_target)
    vsp_res = float(np.mean((f(t_vsp) - z_vsp) ** 2) / VSP_SCALE)
    bend = float(np.sum(np.diff(nodes_from_u(u), n=2) ** 2) / SMOOTH_SCALE)
    return misfit, vsp_res, bend

ALPHA, BETA = 5.0, 1.0   # method-D hyperparameters selected in the main study
t_vsp_full = np.array([0.4, 0.9, 1.3, 1.7])
z_vsp_full = vsp_noisy(t_vsp_full)          # consumes 4 draws from rng_v
metrics = {"seeds": {"master": MASTER_SEED, "vsp": VSP_SEED, "obs": OBS_SEED,
                     "de": DE_SEED, "noise_realizations": "200+i, i=0..9"},
           "alpha": ALPHA, "beta": BETA}

# ============================================================ Experiment 1: VSP position sensitivity
print("Experiment 1: VSP two-point position sensitivity ...", flush=True)
configs = {
    "a_endpoints [0.4,1.7]":  [0.4, 1.7],
    "b_shallow [0.4,0.9]":    [0.4, 0.9],
    "c_deep [1.3,1.7]":       [1.3, 1.7],
    "d_middle [0.9,1.3]":     [0.9, 1.3],
    "e_3pt_uniform":          [0.4, 0.9, 1.7],
}
# fix noisy picks per configuration (independent of rng state: dedicated seeds)
exp1, tdr1 = {}, {}
for i, (name, tv) in enumerate(configs.items()):
    rv = np.random.RandomState(VSP_SEED + i)          # deterministic per config
    zv = z_of_t_gt(np.array(tv)) + 8.0 * rv.randn(len(tv))
    u = invert_warm(s_obs, ALPHA, BETA, np.array(tv), zv, tag=f"exp1-{name}")
    zk = build_z_of_t(u)(t_axis)
    exp1[name] = {"t_vsp": tv, "RMSD_m": rmsd_of(u),
                  "reservoir_err_m": reservoir_err(u),
                  "reservoir_RMSE_m": float(np.sqrt(np.mean(np.array(list(reservoir_err(u).values())) ** 2)))}
    tdr1[name] = zk
    print(f"    {name}: RMSD={exp1[name]['RMSD_m']:.2f} m", flush=True)
metrics["exp1_vsp_position"] = exp1

# ---- fig12
fig = plt.figure(figsize=(13, 8))
gs = fig.add_gridspec(2, 3)
labels = {"a_endpoints [0.4,1.7]": "(a) endpoints 0.4 & 1.7 s",
          "b_shallow [0.4,0.9]": "(b) shallow 0.4 & 0.9 s",
          "c_deep [1.3,1.7]": "(c) deep 1.3 & 1.7 s",
          "d_middle [0.9,1.3]": "(d) middle 0.9 & 1.3 s",
          "e_3pt_uniform": "(e) 3-pt uniform 0.4/0.9/1.7 s"}
for k, (name, zk) in enumerate(tdr1.items()):
    ax = fig.add_subplot(gs[k // 3, k % 3])
    ax.plot(t_axis, z_gt_t, "k", lw=2, label="Ground truth")
    ax.plot(t_axis, zk, "tab:red", lw=1.3, label="Inverted (D)")
    tv = configs[name]
    rv = np.random.RandomState(VSP_SEED + list(configs).index(name))
    ax.plot(tv, z_of_t_gt(np.array(tv)) + 8.0 * rv.randn(len(tv)), "b^", ms=7, label="VSP (noisy)")
    ax.invert_yaxis(); ax.set_xlabel("TWT (s)"); ax.set_ylabel("Depth (m)")
    ax.set_title(f"{labels[name]}\nRMSD={exp1[name]['RMSD_m']:.1f} m", fontsize=8.5)
    if k == 0: ax.legend(fontsize=7, loc="lower left")
axb = fig.add_subplot(gs[1, 2])
names1 = list(exp1.keys())
short = ["(a)", "(b)", "(c)", "(d)", "(e)"]
vals = [exp1[n]["RMSD_m"] for n in names1]
cols = ["tab:green" if n == "a_endpoints [0.4,1.7]" else "steelblue" for n in names1]
axb.bar(short, vals, color=cols)
for x, v in zip(short, vals):
    axb.text(x, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
axb.set_xlabel("Configuration"); axb.set_ylabel("RMSD (m)")
axb.set_title("RMSD by VSP geometry")
fig.suptitle("Experiment 1: VSP Two-Point Position Sensitivity (Method D, $\\alpha$=5, $\\beta$=1)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig12_vsp_position.png")); plt.close(fig)

# ============================================================ Experiment 2: noise robustness with error bars
print("Experiment 2: noise robustness, 10 realizations per level ...", flush=True)
noise_levels = [0, 5, 10, 20]
exp2, tdr2 = {}, {}
for pct in noise_levels:
    rmsds, tdrs = [], []
    for i in range(10):
        rn = np.random.RandomState(200 + i)
        s_n = s_clean + (pct / 100.0) * sig_std * rn.randn(len(s_clean))
        u = invert_warm(s_n, ALPHA, BETA, t_vsp_full, z_vsp_full, tag=f"exp2-{pct}%-r{i}")
        rmsds.append(rmsd_of(u)); tdrs.append(build_z_of_t(u)(t_axis))
    exp2[pct] = {"realizations_RMSD_m": rmsds,
                 "mean_RMSD_m": float(np.mean(rmsds)), "std_RMSD_m": float(np.std(rmsds))}
    tdr2[pct] = tdrs
    print(f"    noise {pct}%: {np.mean(rmsds):.2f} +/- {np.std(rmsds):.2f} m", flush=True)
metrics["exp2_noise_errorbar"] = exp2

# ---- fig13
fig = plt.figure(figsize=(13, 5))
gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1])
ax = fig.add_subplot(gs[0])
means = [exp2[p]["mean_RMSD_m"] for p in noise_levels]
stds = [exp2[p]["std_RMSD_m"] for p in noise_levels]
ax.errorbar(noise_levels, means, yerr=stds, fmt="s-", capsize=5, lw=2,
            color="indianred", ecolor="gray", label="mean $\\pm$ std (n=10)")
for p in noise_levels:
    ax.plot([p] * 10, exp2[p]["realizations_RMSD_m"], "k.", ms=4, alpha=0.5)
ax.set_xlabel("Noise level (% of signal std)"); ax.set_ylabel("RMSD (m)")
ax.set_title("Noise Robustness with Error Bars"); ax.legend(fontsize=8)
for k, pct in enumerate([0, 10]):
    ax2 = fig.add_subplot(gs[k + 1])
    ax2.plot(t_axis, z_gt_t, "k", lw=2.2, label="Ground truth")
    for i, zt in enumerate(tdr2[pct]):
        ax2.plot(t_axis, zt, lw=0.9, alpha=0.75,
                 label="10 realizations" if i == 0 else None)
    ax2.invert_yaxis(); ax2.set_xlabel("TWT (s)"); ax2.set_ylabel("Depth (m)")
    ax2.set_title(f"TDR family, noise={pct}% "
                  f"(RMSD {exp2[pct]['mean_RMSD_m']:.1f}$\\pm${exp2[pct]['std_RMSD_m']:.1f} m)")
    ax2.legend(fontsize=7)
fig.suptitle("Experiment 2: Noise Robustness, 10 Independent Realizations per Level (Method D)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig13_noise_errorbar.png")); plt.close(fig)

# ============================================================ Experiment 3: L-curve (beta scan, alpha=5)
print("Experiment 3: L-curve beta scan ...", flush=True)
betas = [0, 0.1, 0.5, 1, 5, 20, 50]
exp3, tdr3 = {}, {}
for b in betas:
    u = invert_warm(s_obs, ALPHA, float(b), t_vsp_full, z_vsp_full, tag=f"exp3-beta{b}")
    misfit, vsp_res, bend = components(u, s_obs, t_vsp_full, z_vsp_full)
    exp3[b] = {"waveform_misfit_negcorr": misfit, "vsp_residual": vsp_res,
               "bending_energy": bend, "RMSD_m": rmsd_of(u)}
    tdr3[b] = build_z_of_t(u)(t_axis)
    print(f"    beta={b}: -corr={misfit:.4f}, vsp={vsp_res:.4f}, bend={bend:.2f}, "
          f"RMSD={exp3[b]['RMSD_m']:.2f} m", flush=True)
# L-curve corner: max curvature on log-log
# data misfit = (1 - corr) + alpha*vsp_residual  (always >= 0, truth-free)
data_m = np.array([1.0 + exp3[b]["waveform_misfit_negcorr"] + ALPHA * exp3[b]["vsp_residual"] for b in betas])
bend_e = np.array([exp3[b]["bending_energy"] for b in betas])
lx, ly = np.log10(bend_e + 1e-12), np.log10(data_m + 1e-12)
# corner = max curvature of the log-log curve, parameterized by chord length
s_par = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(lx), np.diff(ly)))])
dx, dy = np.gradient(lx, s_par), np.gradient(ly, s_par)
ddx, ddy = np.gradient(dx, s_par), np.gradient(dy, s_par)
curv = np.abs(dx * ddy - dy * ddx) / (dx ** 2 + dy ** 2) ** 1.5
curv[0] = curv[-1] = 0.0
i_corner = int(np.argmax(curv))
beta_lcurve = betas[i_corner]
beta_true_best = min(betas, key=lambda b: exp3[b]["RMSD_m"])
metrics["exp3_lcurve"] = {"per_beta": {str(b): exp3[b] for b in betas},
                          "beta_lcurve_corner": beta_lcurve,
                          "beta_truth_optimal": beta_true_best,
                          "beta_used_in_paper": BETA}
print(f"    L-curve corner beta={beta_lcurve}, truth-optimal beta={beta_true_best}", flush=True)

# ---- fig14
fig = plt.figure(figsize=(14, 8))
gs = fig.add_gridspec(2, 5)
axL = fig.add_subplot(gs[:, :2])
axL.loglog(bend_e, data_m, "o-", color="steelblue", lw=1.5)
for b, x, y in zip(betas, bend_e, data_m):
    axL.annotate(f"$\\beta$={b}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)
axL.loglog(bend_e[i_corner], data_m[i_corner], "r*", ms=16,
           label=f"L-curve corner: $\\beta$={beta_lcurve}")
iu = betas.index(1.0)
axL.loglog(bend_e[iu], data_m[iu], "gs", ms=10, mfc="none", mew=2, label="Adopted $\\beta$=1")
axL.set_xlabel("Solution roughness: bending energy $\\sum(\\Delta^2 z_n)^2$ / scale")
axL.set_ylabel("Data misfit: $(1-\\mathrm{corr}) + \\alpha\\cdot$VSP residual")
axL.set_title("L-curve ($\\alpha$=5, truth-free)"); axL.legend(fontsize=9)
for k, b in enumerate(betas[:6]):
    ax2 = fig.add_subplot(gs[k // 3, 2 + k % 3])
    ax2.plot(t_axis, z_gt_t, "k", lw=1.8, label="GT")
    ax2.plot(t_axis, tdr3[b], "tab:red", lw=1.1, label=f"$\\beta$={b}")
    ax2.invert_yaxis(); ax2.set_title(f"$\\beta$={b}, RMSD={exp3[b]['RMSD_m']:.1f} m", fontsize=8.5)
    ax2.set_xlabel("TWT (s)", fontsize=8); ax2.set_ylabel("Depth (m)", fontsize=8)
    if k == 0: ax2.legend(fontsize=7)
fig.suptitle("Experiment 3: L-curve Hyperparameter Selection (Method D, $\\alpha$=5)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig14_lcurve.png")); plt.close(fig)

# ============================================================ Experiment 4: warm-start ablation (reviewer M4)
# (a) Method C (alpha=1, beta=0, per paper definition) with the SAME warm-start as D
# (b) Method D (alpha=5, beta=1) COLD start: single DE, same total DE budget as the
#     warm-start pipeline (coarse 20x5 + full 45x6 -> cold 65x6), no x0 warm start.
print("Experiment 4: warm-start ablation ...", flush=True)
def invert_cold(s_target, alpha, beta, t_vsp, z_vsp, tag=""):
    t0 = time.time()
    u = _de(None, s_target, alpha, beta, t_vsp, z_vsp, maxiter=65, popsize=6)
    print(f"  [{tag}] cold DE done in {time.time()-t0:.1f}s, "
          f"J={objective(u, s_target, alpha, beta, t_vsp, z_vsp):.4f}", flush=True)
    return u

abl = {}
uD_warm = invert_warm(s_obs, ALPHA, BETA, t_vsp_full, z_vsp_full, tag="abl-D-warm")
abl["D_warmstart"] = uD_warm
uC_warm = invert_warm(s_obs, 1.0, 0.0, t_vsp_full, z_vsp_full, tag="abl-C-warm")
abl["C_warmstart"] = uC_warm
uD_cold = invert_cold(s_obs, ALPHA, BETA, t_vsp_full, z_vsp_full, tag="abl-D-cold")
abl["D_coldstart"] = uD_cold
exp4 = {}
for name, u in abl.items():
    exp4[name] = {"RMSD_m": rmsd_of(u),
                  "neg_corr": -norm_corr(synth_trace(u), s_obs),
                  "corr": norm_corr(synth_trace(u), s_obs)}
    print(f"    {name}: RMSD={exp4[name]['RMSD_m']:.2f} m, "
          f"-corr={exp4[name]['neg_corr']:.4f}", flush=True)
metrics["warmstart_ablation"] = exp4

# ---- fig15
fig, axs = plt.subplots(1, 3, figsize=(13, 5))
axs[0].plot(t_axis, z_gt_t, "k", lw=2.2, label="Ground truth")
style = {"D_warmstart": ("tab:red", "-", "D warm-start ($\\alpha$=5,$\\beta$=1)"),
         "C_warmstart": ("tab:green", "-", "C warm-start ($\\alpha$=1,$\\beta$=0)"),
         "D_coldstart": ("tab:blue", "--", "D cold-start (same DE budget)")}
for name, u in abl.items():
    c, ls, lab = style[name]
    axs[0].plot(t_axis, build_z_of_t(u)(t_axis), color=c, ls=ls, lw=1.3,
                label=f"{lab}, RMSD={exp4[name]['RMSD_m']:.1f} m")
axs[0].plot(t_vsp_full, z_vsp_full, "b^", ms=7, label="VSP (noisy)")
axs[0].invert_yaxis(); axs[0].set_xlabel("TWT (s)"); axs[0].set_ylabel("Depth (m)")
axs[0].legend(fontsize=7); axs[0].set_title("TDR Comparison")
names4 = list(exp4.keys())
cols4 = [style[n][0] for n in names4]
axs[1].bar(names4, [exp4[n]["RMSD_m"] for n in names4], color=cols4)
for x, n in enumerate(names4):
    axs[1].text(x, exp4[n]["RMSD_m"], f"{exp4[n]['RMSD_m']:.1f}", ha="center", va="bottom", fontsize=8)
axs[1].set_ylabel("RMSD (m)"); axs[1].set_title("Depth RMSD")
axs[1].tick_params(axis="x", rotation=15)
axs[2].bar(names4, [exp4[n]["corr"] for n in names4], color=cols4)
for x, n in enumerate(names4):
    axs[2].text(x, exp4[n]["corr"], f"{exp4[n]['corr']:.4f}", ha="center", va="bottom", fontsize=8)
axs[2].set_ylabel("Waveform correlation"); axs[2].set_title("Trace Match (corr)")
axs[2].tick_params(axis="x", rotation=15)
fig.suptitle("Experiment 4: Warm-Start Ablation - Information Content vs Optimization Effect")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig15_warmstart_ablation.png")); plt.close(fig)

# ============================================================ Save metrics
with open(os.path.join(DAT, "metrics_supplementary.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print("All supplementary experiments done. Figures in", FIG, flush=True)
