"""
Deformation analysis: baseline vs mse_w1.0_no_detach

For each time step t in [0,1], loads both deform models and computes:
  1. Per-Gaussian displacement magnitude ||d_xyz||
  2. Local displacement consistency (neighbor displacement variance)
  3. Displacement smoothness across time

Outputs:
  - deform_results/displacement_stats.png   -- per-timestep displacement distribution
  - deform_results/local_consistency.png    -- local smoothness heatmap per frame
  - deform_results/summary_grid.png         -- all key plots in one image
  - deform_results/analysis_report.txt      -- numerical summary
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import struct

# ── Config ────────────────────────────────────────────────────────────────────
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_PATH   = os.path.join(ROOT, "output/baseline_hook")
AIAP_PATH   = os.path.join(ROOT, "output/hook_aiap_mse_w1.0_no_detach")
PLY_BASE    = os.path.join(BASE_PATH, "point_cloud/iteration_40000/point_cloud.ply")
PLY_AIAP    = os.path.join(AIAP_PATH, "point_cloud/iteration_40000/point_cloud.ply")
OUT_DIR     = os.path.join(ROOT, "analysis/deform_results")
N_TIMESTEPS = 20   # sample 20 time steps uniformly in [0, 1]
KNN_K       = 6    # neighbors for local consistency
os.makedirs(OUT_DIR, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def read_ply_xyz(path):
    with open(path, 'rb') as f:
        props, n_verts = [], 0
        while True:
            line = f.readline().decode('utf-8', errors='ignore').strip()
            if line.startswith('element vertex'):
                n_verts = int(line.split()[-1])
            elif line.startswith('property float'):
                props.append(line.split()[-1])
            elif line == 'end_header':
                break
        n_props = len(props)
        data = np.frombuffer(f.read(n_verts * n_props * 4),
                             dtype=np.float32).reshape(n_verts, n_props)
    idx = {p: i for i, p in enumerate(props)}
    xyz = data[:, [idx['x'], idx['y'], idx['z']]]
    return xyz


def load_deform_model(model_path, is_blender=True, is_6dof=False, iteration=40000):
    from scene.deform_model import DeformModel
    deform = DeformModel(is_blender=is_blender, is_6dof=is_6dof)
    weights = os.path.join(model_path, f"deform/iteration_{iteration}/deform.pth")
    deform.deform.load_state_dict(torch.load(weights, map_location='cuda'))
    deform.deform.eval()
    return deform


def compute_knn_indices(xyz_np, k):
    """Return (N, k) indices of k nearest neighbors for each point."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k+1, algorithm='kd_tree').fit(xyz_np)
    _, indices = nn.kneighbors(xyz_np)
    return indices[:, 1:]   # exclude self


def local_consistency(d_xyz_np, knn_idx):
    """
    For each Gaussian, compute std of neighbor displacement magnitudes.
    Low std = neighbors move similarly = locally consistent deformation.
    """
    mags = np.linalg.norm(d_xyz_np, axis=1)          # (N,)
    neighbor_mags = mags[knn_idx]                      # (N, k)
    return neighbor_mags.std(axis=1)                   # (N,)


# ── Load point clouds ─────────────────────────────────────────────────────────
print("Loading point clouds...")
xyz_base_np = read_ply_xyz(PLY_BASE)
xyz_aiap_np = read_ply_xyz(PLY_AIAP)
N_base, N_aiap = len(xyz_base_np), len(xyz_aiap_np)
print(f"  baseline: {N_base}  aiap: {N_aiap}")

xyz_base = torch.tensor(xyz_base_np, dtype=torch.float32, device='cuda')
xyz_aiap = torch.tensor(xyz_aiap_np, dtype=torch.float32, device='cuda')

# ── Load deform models ────────────────────────────────────────────────────────
print("Loading deform models...")
deform_base = load_deform_model(BASE_PATH)
deform_aiap = load_deform_model(AIAP_PATH)
print("  Done.")

# ── Precompute KNN ────────────────────────────────────────────────────────────
print(f"Computing KNN (k={KNN_K})...")
try:
    from sklearn.neighbors import NearestNeighbors
    knn_base = compute_knn_indices(xyz_base_np, KNN_K)
    knn_aiap = compute_knn_indices(xyz_aiap_np, KNN_K)
    has_knn = True
    print("  Done.")
except ImportError:
    has_knn = False
    print("  sklearn not available, skipping local consistency.")

# ── Per-timestep analysis ─────────────────────────────────────────────────────
timesteps = np.linspace(0, 1, N_TIMESTEPS)

stats_base = []   # list of dicts per timestep
stats_aiap = []

print(f"\nRunning deform inference for {N_TIMESTEPS} timesteps...")
with torch.no_grad():
    for t_idx, t in enumerate(timesteps):
        t_tensor = torch.tensor([[t]], dtype=torch.float32, device='cuda')

        # baseline
        t_in_b = t_tensor.expand(N_base, -1)
        d_xyz_b, _, _ = deform_base.step(xyz_base.detach(), t_in_b)
        d_b = d_xyz_b.cpu().numpy()
        mag_b = np.linalg.norm(d_b, axis=1)

        # aiap
        t_in_a = t_tensor.expand(N_aiap, -1)
        d_xyz_a, _, _ = deform_aiap.step(xyz_aiap.detach(), t_in_a)
        d_a = d_xyz_a.cpu().numpy()
        mag_a = np.linalg.norm(d_a, axis=1)

        sb = {'t': t, 'mag_mean': mag_b.mean(), 'mag_std': mag_b.std(),
              'mag_p95': np.percentile(mag_b, 95), 'mag_p99': np.percentile(mag_b, 99),
              'mag_max': mag_b.max(), 'mag': mag_b}
        sa = {'t': t, 'mag_mean': mag_a.mean(), 'mag_std': mag_a.std(),
              'mag_p95': np.percentile(mag_a, 95), 'mag_p99': np.percentile(mag_a, 99),
              'mag_max': mag_a.max(), 'mag': mag_a}

        if has_knn:
            sb['lc'] = local_consistency(d_b, knn_base)
            sa['lc'] = local_consistency(d_a, knn_aiap)

        stats_base.append(sb)
        stats_aiap.append(sa)
        print(f"  t={t:.2f}  base_mean={mag_b.mean():.4f}  aiap_mean={mag_a.mean():.4f}")

# ── Plots ─────────────────────────────────────────────────────────────────────
ts = [s['t'] for s in stats_base]

# --- Plot 1: displacement stats over time ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Deformation Displacement Analysis: Baseline vs AIAP (mse_w1.0_nodet)', fontsize=13)

axes[0,0].plot(ts, [s['mag_mean'] for s in stats_base], 'o-', color='steelblue', label='baseline')
axes[0,0].plot(ts, [s['mag_mean'] for s in stats_aiap], 's-', color='tomato',    label='aiap')
axes[0,0].set_title('Mean Displacement Magnitude over Time')
axes[0,0].set_xlabel('time step t'); axes[0,0].set_ylabel('mean ||d_xyz||')
axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(ts, [s['mag_p95'] for s in stats_base], 'o-', color='steelblue', label='baseline p95')
axes[0,1].plot(ts, [s['mag_p95'] for s in stats_aiap], 's-', color='tomato',    label='aiap p95')
axes[0,1].plot(ts, [s['mag_p99'] for s in stats_base], 'o--', color='steelblue', alpha=0.5, label='baseline p99')
axes[0,1].plot(ts, [s['mag_p99'] for s in stats_aiap], 's--', color='tomato',    alpha=0.5, label='aiap p99')
axes[0,1].set_title('Extreme Displacement (p95/p99) over Time\nlower = fewer runaway Gaussians')
axes[0,1].set_xlabel('time step t'); axes[0,1].set_ylabel('displacement magnitude')
axes[0,1].legend(fontsize=8); axes[0,1].grid(True, alpha=0.3)

axes[1,0].plot(ts, [s['mag_std'] for s in stats_base], 'o-', color='steelblue', label='baseline')
axes[1,0].plot(ts, [s['mag_std'] for s in stats_aiap], 's-', color='tomato',    label='aiap')
axes[1,0].set_title('Displacement Std over Time\nlower = more uniform deformation')
axes[1,0].set_xlabel('time step t'); axes[1,0].set_ylabel('std(||d_xyz||)')
axes[1,0].legend(); axes[1,0].grid(True, alpha=0.3)

if has_knn:
    lc_mean_base = [s['lc'].mean() for s in stats_base]
    lc_mean_aiap = [s['lc'].mean() for s in stats_aiap]
    axes[1,1].plot(ts, lc_mean_base, 'o-', color='steelblue', label='baseline')
    axes[1,1].plot(ts, lc_mean_aiap, 's-', color='tomato',    label='aiap')
    axes[1,1].set_title(f'Local Consistency (neighbor disp std, k={KNN_K})\nlower = neighbors move more similarly')
    axes[1,1].set_xlabel('time step t'); axes[1,1].set_ylabel('mean local disp std')
    axes[1,1].legend(); axes[1,1].grid(True, alpha=0.3)
else:
    axes[1,1].text(0.5, 0.5, 'sklearn not available', ha='center', va='center', transform=axes[1,1].transAxes)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "displacement_stats.png"), dpi=150)
plt.close()
print("\nSaved displacement_stats.png")

# --- Plot 2: displacement histogram at t=0, 0.25, 0.5, 0.75, 1.0 ---
key_tidxs = [0, 5, 10, 15, 19]
fig, axes = plt.subplots(1, len(key_tidxs), figsize=(20, 4))
fig.suptitle('Displacement Magnitude Distribution at Key Timesteps', fontsize=12)
for ax, ti in zip(axes, key_tidxs):
    t = stats_base[ti]['t']
    mb = np.clip(stats_base[ti]['mag'], 0, np.percentile(stats_base[ti]['mag'], 99))
    ma = np.clip(stats_aiap[ti]['mag'], 0, np.percentile(stats_aiap[ti]['mag'], 99))
    ax.hist(mb, bins=60, alpha=0.6, color='steelblue', density=True, label='baseline')
    ax.hist(ma, bins=60, alpha=0.6, color='tomato',    density=True, label='aiap')
    ax.axvline(mb.mean(), color='steelblue', linestyle='--', linewidth=1.5)
    ax.axvline(ma.mean(), color='tomato',    linestyle='--', linewidth=1.5)
    ax.set_title(f't={t:.2f}')
    ax.set_xlabel('||d_xyz||'); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "displacement_histograms.png"), dpi=150)
plt.close()
print("Saved displacement_histograms.png")

# --- Plot 3: local consistency heatmap at t=0.5 (mid-motion) ---
if has_knn:
    mid = N_TIMESTEPS // 2
    lc_b = stats_base[mid]['lc']
    lc_a = stats_aiap[mid]['lc']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f'Local Consistency at t={stats_base[mid]["t"]:.2f} (XY projection)', fontsize=12)

    vmax = np.percentile(np.concatenate([lc_b, lc_a]), 95)
    sc1 = axes[0].scatter(xyz_base_np[:,0], xyz_base_np[:,1], c=lc_b,
                          cmap='hot_r', s=1, vmin=0, vmax=vmax)
    axes[0].set_title(f'Baseline\nmean={lc_b.mean():.4f}')
    plt.colorbar(sc1, ax=axes[0], fraction=0.046)

    sc2 = axes[1].scatter(xyz_aiap_np[:,0], xyz_aiap_np[:,1], c=lc_a,
                          cmap='hot_r', s=1, vmin=0, vmax=vmax)
    axes[1].set_title(f'AIAP\nmean={lc_a.mean():.4f}')
    plt.colorbar(sc2, ax=axes[1], fraction=0.046)

    # difference: positive = baseline worse
    # interpolate to common grid not feasible; show AIAP improvement as histogram
    axes[2].hist(lc_b, bins=80, alpha=0.6, color='steelblue', density=True, label=f'baseline mean={lc_b.mean():.4f}')
    axes[2].hist(lc_a, bins=80, alpha=0.6, color='tomato',    density=True, label=f'aiap mean={lc_a.mean():.4f}')
    axes[2].set_title('Local Consistency Distribution\n(lower = smoother local deformation)')
    axes[2].set_xlabel('neighbor displacement std'); axes[2].legend(); axes[2].grid(True, alpha=0.3)

    for ax in axes[:2]:
        ax.set_aspect('equal'); ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "local_consistency.png"), dpi=150)
    plt.close()
    print("Saved local_consistency.png")

# --- Plot 4: summary grid (all 3 plots tiled) ---
from PIL import Image as PILImage

def load_img(path):
    return np.array(PILImage.open(path))

imgs = []
for fname in ["displacement_stats.png", "displacement_histograms.png"]:
    p = os.path.join(OUT_DIR, fname)
    if os.path.exists(p):
        imgs.append(load_img(p))
if has_knn:
    p = os.path.join(OUT_DIR, "local_consistency.png")
    if os.path.exists(p):
        imgs.append(load_img(p))

if imgs:
    # Resize all to same width
    target_w = max(img.shape[1] for img in imgs)
    resized = []
    for img in imgs:
        h, w = img.shape[:2]
        new_h = int(h * target_w / w)
        resized.append(np.array(PILImage.fromarray(img).resize((target_w, new_h))))
    grid = np.vstack(resized)
    PILImage.fromarray(grid).save(os.path.join(OUT_DIR, "summary_grid.png"))
    print("Saved summary_grid.png")

# ── Text report ───────────────────────────────────────────────────────────────
report_path = os.path.join(OUT_DIR, "analysis_report.txt")
with open(report_path, 'w') as f:
    f.write("=" * 65 + "\n")
    f.write("Deformation Analysis Report: Baseline vs AIAP (mse_w1.0_nodet)\n")
    f.write("=" * 65 + "\n\n")
    f.write(f"Gaussian count:  baseline={N_base}  aiap={N_aiap}\n\n")

    f.write(f"{'t':>5} | {'base_mean':>10} {'base_std':>9} {'base_p95':>9} {'base_p99':>9} |"
            f" {'aiap_mean':>10} {'aiap_std':>9} {'aiap_p95':>9} {'aiap_p99':>9}")
    if has_knn:
        f.write(f" | {'base_lc':>8} {'aiap_lc':>8}")
    f.write("\n" + "-" * 65 + "\n")

    for sb, sa in zip(stats_base, stats_aiap):
        line = (f"{sb['t']:>5.2f} | {sb['mag_mean']:>10.4f} {sb['mag_std']:>9.4f} "
                f"{sb['mag_p95']:>9.4f} {sb['mag_p99']:>9.4f} | "
                f"{sa['mag_mean']:>10.4f} {sa['mag_std']:>9.4f} "
                f"{sa['mag_p95']:>9.4f} {sa['mag_p99']:>9.4f}")
        if has_knn:
            line += f" | {sb['lc'].mean():>8.4f} {sa['lc'].mean():>8.4f}"
        f.write(line + "\n")

    f.write("\n" + "=" * 65 + "\n")
    f.write("AVERAGES ACROSS ALL TIMESTEPS\n")
    f.write(f"  mean displacement:  baseline={np.mean([s['mag_mean'] for s in stats_base]):.4f}"
            f"  aiap={np.mean([s['mag_mean'] for s in stats_aiap]):.4f}\n")
    f.write(f"  disp std:           baseline={np.mean([s['mag_std']  for s in stats_base]):.4f}"
            f"  aiap={np.mean([s['mag_std']  for s in stats_aiap]):.4f}\n")
    f.write(f"  disp p95:           baseline={np.mean([s['mag_p95']  for s in stats_base]):.4f}"
            f"  aiap={np.mean([s['mag_p95']  for s in stats_aiap]):.4f}\n")
    f.write(f"  disp p99:           baseline={np.mean([s['mag_p99']  for s in stats_base]):.4f}"
            f"  aiap={np.mean([s['mag_p99']  for s in stats_aiap]):.4f}\n")
    if has_knn:
        f.write(f"  local consistency:  baseline={np.mean([s['lc'].mean() for s in stats_base]):.4f}"
                f"  aiap={np.mean([s['lc'].mean() for s in stats_aiap]):.4f}\n")

print(f"\nSaved analysis_report.txt")
print(f"\nAll outputs in: {OUT_DIR}")
