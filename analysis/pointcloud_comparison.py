"""
Point cloud analysis: baseline vs mse_w1.0_no_detach
Analyzes floating points (outliers), local stretch, and Gaussian scale distribution.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import struct, os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLY_BASE = os.path.join(BASE_DIR, "output/baseline_hook/point_cloud/iteration_40000/point_cloud.ply")
PLY_AIAP = os.path.join(BASE_DIR, "output/hook_aiap_mse_w1.0_no_detach/point_cloud/iteration_40000/point_cloud.ply")
OUT_DIR  = os.path.join(BASE_DIR, "analysis/pointcloud_results")
os.makedirs(OUT_DIR, exist_ok=True)


def read_ply(path):
    """Read binary PLY, return dict of property arrays."""
    with open(path, 'rb') as f:
        props = []
        n_verts = 0
        while True:
            line = f.readline().decode('utf-8', errors='ignore').strip()
            if line.startswith('element vertex'):
                n_verts = int(line.split()[-1])
            elif line.startswith('property float'):
                props.append(line.split()[-1])
            elif line == 'end_header':
                break
        n_props = len(props)
        fmt = f'<{n_props}f'
        size = struct.calcsize(fmt)
        data = np.frombuffer(f.read(n_verts * size), dtype=np.float32).reshape(n_verts, n_props)
    return {p: data[:, i] for i, p in enumerate(props)}, n_verts


print("Loading point clouds...")
base, n_base = read_ply(PLY_BASE)
aiap, n_aiap = read_ply(PLY_AIAP)
print(f"  baseline: {n_base} Gaussians")
print(f"  aiap:     {n_aiap} Gaussians")

xyz_base = np.stack([base['x'], base['y'], base['z']], axis=1)
xyz_aiap = np.stack([aiap['x'], aiap['y'], aiap['z']], axis=1)

# Gaussian scale: exp(scale_i) gives actual axis lengths
scale_base = np.exp(np.stack([base['scale_0'], base['scale_1'], base['scale_2']], axis=1))
scale_aiap = np.exp(np.stack([aiap['scale_0'], aiap['scale_1'], aiap['scale_2']], axis=1))

# Opacity: sigmoid(opacity)
opacity_base = 1 / (1 + np.exp(-base['opacity']))
opacity_aiap = 1 / (1 + np.exp(-aiap['opacity']))


# ── 1. Outlier / floating point detection ─────────────────────────────────────
def detect_outliers(xyz, k=20, std_ratio=2.0):
    """
    Statistical outlier removal: for each point, compute mean distance
    to k nearest neighbors. Points with distance > mean + std_ratio*std are outliers.
    Uses batched numpy (no open3d needed).
    """
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k+1, algorithm='kd_tree').fit(xyz)
    dists, _ = nn.kneighbors(xyz)
    mean_dists = dists[:, 1:].mean(axis=1)  # exclude self
    threshold = mean_dists.mean() + std_ratio * mean_dists.std()
    outlier_mask = mean_dists > threshold
    return outlier_mask, mean_dists


print("\nDetecting outliers (k=20, std_ratio=2.0)...")
try:
    from sklearn.neighbors import NearestNeighbors
    mask_base, dists_base = detect_outliers(xyz_base)
    mask_aiap, dists_aiap = detect_outliers(xyz_aiap)

    n_out_base = mask_base.sum()
    n_out_aiap = mask_aiap.sum()
    print(f"  baseline outliers: {n_out_base} / {n_base} ({n_out_base/n_base*100:.2f}%)")
    print(f"  aiap     outliers: {n_out_aiap} / {n_aiap} ({n_out_aiap/n_aiap*100:.2f}%)")
    has_sklearn = True
except ImportError:
    print("  sklearn not available, skipping KNN outlier detection")
    has_sklearn = False
    dists_base = dists_aiap = None
    mask_base = mask_aiap = np.zeros(1, dtype=bool)


# ── 2. Local stretch analysis ─────────────────────────────────────────────────
# Stretch = max(scale) / min(scale) per Gaussian -> elongation ratio
# High stretch = locally deformed / pulled Gaussian
stretch_base = scale_base.max(axis=1) / (scale_base.min(axis=1) + 1e-8)
stretch_aiap = scale_aiap.max(axis=1) / (scale_aiap.min(axis=1) + 1e-8)

print(f"\nStretch ratio (max_scale/min_scale):")
print(f"  baseline: mean={stretch_base.mean():.3f}  median={np.median(stretch_base):.3f}  p95={np.percentile(stretch_base,95):.3f}  p99={np.percentile(stretch_base,99):.3f}")
print(f"  aiap:     mean={stretch_aiap.mean():.3f}  median={np.median(stretch_aiap):.3f}  p95={np.percentile(stretch_aiap,95):.3f}  p99={np.percentile(stretch_aiap,99):.3f}")

# ── 3. Volume per Gaussian ────────────────────────────────────────────────────
# Volume ~ scale_0 * scale_1 * scale_2 (ellipsoid volume proportional)
vol_base = scale_base.prod(axis=1)
vol_aiap = scale_aiap.prod(axis=1)

print(f"\nGaussian volume (scale product):")
print(f"  baseline: mean={vol_base.mean():.6f}  p99={np.percentile(vol_base,99):.6f}")
print(f"  aiap:     mean={vol_aiap.mean():.6f}  p99={np.percentile(vol_aiap,99):.6f}")

# ── 4. Opacity distribution ───────────────────────────────────────────────────
print(f"\nOpacity distribution:")
print(f"  baseline: mean={opacity_base.mean():.4f}  low-opacity(<0.1): {(opacity_base<0.1).sum()/n_base*100:.1f}%")
print(f"  aiap:     mean={opacity_aiap.mean():.4f}  low-opacity(<0.1): {(opacity_aiap<0.1).sum()/n_aiap*100:.1f}%")


# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Point Cloud Analysis: Baseline vs AIAP (mse_w1.0_nodet)', fontsize=13)

# Stretch ratio distribution
axes[0,0].hist(np.clip(stretch_base, 0, 20), bins=80, alpha=0.6, label=f'baseline (n={n_base})', color='steelblue', density=True)
axes[0,0].hist(np.clip(stretch_aiap, 0, 20), bins=80, alpha=0.6, label=f'aiap (n={n_aiap})', color='tomato', density=True)
axes[0,0].axvline(stretch_base.mean(), color='steelblue', linestyle='--', linewidth=1.5)
axes[0,0].axvline(stretch_aiap.mean(), color='tomato',    linestyle='--', linewidth=1.5)
axes[0,0].set_title('Stretch Ratio (max/min scale)\nlower = more isotropic Gaussians')
axes[0,0].set_xlabel('stretch ratio'); axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)

# Volume distribution (log scale)
log_vol_base = np.log10(vol_base + 1e-10)
log_vol_aiap = np.log10(vol_aiap + 1e-10)
axes[0,1].hist(log_vol_base, bins=80, alpha=0.6, label='baseline', color='steelblue', density=True)
axes[0,1].hist(log_vol_aiap, bins=80, alpha=0.6, label='aiap',     color='tomato',    density=True)
axes[0,1].set_title('Gaussian Volume Distribution (log10)\nvery large = potential floaters')
axes[0,1].set_xlabel('log10(volume)'); axes[0,1].legend(); axes[0,1].grid(True, alpha=0.3)

# Opacity distribution
axes[0,2].hist(opacity_base, bins=50, alpha=0.6, label='baseline', color='steelblue', density=True)
axes[0,2].hist(opacity_aiap, bins=50, alpha=0.6, label='aiap',     color='tomato',    density=True)
axes[0,2].set_title('Opacity Distribution\nlow opacity = semi-transparent floaters')
axes[0,2].set_xlabel('opacity'); axes[0,2].legend(); axes[0,2].grid(True, alpha=0.3)

# KNN distance distribution (if sklearn available)
if has_sklearn:
    axes[1,0].hist(dists_base, bins=80, alpha=0.6, label='baseline', color='steelblue', density=True)
    axes[1,0].hist(dists_aiap, bins=80, alpha=0.6, label='aiap',     color='tomato',    density=True)
    axes[1,0].set_title('Mean KNN Distance (k=20)\nhigh = isolated / floating points')
    axes[1,0].set_xlabel('mean dist to 20 neighbors'); axes[1,0].legend(); axes[1,0].grid(True, alpha=0.3)
else:
    axes[1,0].text(0.5, 0.5, 'sklearn not available', ha='center', va='center', transform=axes[1,0].transAxes)

# XY scatter of outliers (top-down view)
if has_sklearn:
    sample = np.random.choice(len(xyz_base), min(5000, len(xyz_base)), replace=False)
    axes[1,1].scatter(xyz_base[sample,0], xyz_base[sample,1], s=0.5, c='steelblue', alpha=0.3, label='inlier')
    if mask_base.sum() > 0:
        axes[1,1].scatter(xyz_base[mask_base,0], xyz_base[mask_base,1], s=4, c='red', alpha=0.8, label=f'outlier ({mask_base.sum()})')
    axes[1,1].set_title(f'Baseline: outliers in XY plane\n({n_out_base}/{n_base} = {n_out_base/n_base*100:.1f}%)')
    axes[1,1].legend(markerscale=5); axes[1,1].set_aspect('equal'); axes[1,1].grid(True, alpha=0.3)

    sample2 = np.random.choice(len(xyz_aiap), min(5000, len(xyz_aiap)), replace=False)
    axes[1,2].scatter(xyz_aiap[sample2,0], xyz_aiap[sample2,1], s=0.5, c='tomato', alpha=0.3, label='inlier')
    if mask_aiap.sum() > 0:
        axes[1,2].scatter(xyz_aiap[mask_aiap,0], xyz_aiap[mask_aiap,1], s=4, c='darkred', alpha=0.8, label=f'outlier ({mask_aiap.sum()})')
    axes[1,2].set_title(f'AIAP: outliers in XY plane\n({n_out_aiap}/{n_aiap} = {n_out_aiap/n_aiap*100:.1f}%)')
    axes[1,2].legend(markerscale=5); axes[1,2].set_aspect('equal'); axes[1,2].grid(True, alpha=0.3)
else:
    for ax in [axes[1,1], axes[1,2]]:
        ax.text(0.5, 0.5, 'sklearn not available', ha='center', va='center', transform=ax.transAxes)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pointcloud_analysis.png"), dpi=150)
plt.close()
print(f"\nSaved pointcloud_analysis.png")
print(f"All results in: {OUT_DIR}")
