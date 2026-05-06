"""
Depth map comparison: baseline vs mse_w1.0_no_detach
Generates side-by-side depth maps, difference maps, and floating point heatmaps.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(BASE_DIR, "output/baseline_hook/test/ours_40000")
AIAP     = os.path.join(BASE_DIR, "output/hook_aiap_mse_w1.0_no_detach/test/ours_40000")
OUT_DIR  = os.path.join(BASE_DIR, "analysis/depth_results")
os.makedirs(OUT_DIR, exist_ok=True)

N_FRAMES = 20


def load_depth(path):
    """Load depth PNG (stored as uint8 RGB) -> float32 grayscale [0,1]."""
    img = np.array(Image.open(path).convert('L'), dtype=np.float32) / 255.0
    return img


def load_render(path):
    return np.array(Image.open(path))


def floating_point_score(depth):
    """
    Detect floating points: pixels whose depth deviates strongly from
    their local neighborhood (high local depth variance).
    Returns a heatmap of the same shape.
    """
    from scipy.ndimage import uniform_filter
    local_mean = uniform_filter(depth, size=15)
    local_sq   = uniform_filter(depth**2, size=15)
    local_var  = np.clip(local_sq - local_mean**2, 0, None)
    return local_var


# ── Per-frame analysis ────────────────────────────────────────────────────────
float_scores_base = []
float_scores_aiap = []
depth_range_base  = []
depth_range_aiap  = []

for i in range(N_FRAMES):
    fname = f"{i:05d}.png"
    d_base = load_depth(os.path.join(BASELINE, "depth", fname))
    d_aiap = load_depth(os.path.join(AIAP,     "depth", fname))

    float_scores_base.append(floating_point_score(d_base).mean())
    float_scores_aiap.append(floating_point_score(d_aiap).mean())
    depth_range_base.append(d_base.max() - d_base.min())
    depth_range_aiap.append(d_aiap.max() - d_aiap.min())

# ── Summary plot ──────────────────────────────────────────────────────────────
frames = list(range(N_FRAMES))
fig, axes = plt.subplots(2, 1, figsize=(12, 7))

axes[0].plot(frames, float_scores_base, 'o-', label='baseline', color='steelblue')
axes[0].plot(frames, float_scores_aiap, 's-', label='mse_w1.0_nodet', color='tomato')
axes[0].set_title('Local Depth Variance (floating point indicator) — lower is better')
axes[0].set_xlabel('Frame')
axes[0].set_ylabel('Mean local depth variance')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(frames, depth_range_base, 'o-', label='baseline', color='steelblue')
axes[1].plot(frames, depth_range_aiap, 's-', label='mse_w1.0_nodet', color='tomato')
axes[1].set_title('Depth Range per Frame — large range may indicate outlier Gaussians')
axes[1].set_xlabel('Frame')
axes[1].set_ylabel('max(depth) - min(depth)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "depth_stats.png"), dpi=150)
plt.close()
print(f"Saved depth_stats.png")

# ── Per-frame side-by-side for worst 4 frames (by baseline float score) ───────
worst_frames = sorted(range(N_FRAMES), key=lambda i: float_scores_base[i], reverse=True)[:4]

for i in worst_frames:
    fname = f"{i:05d}.png"
    d_base  = load_depth(os.path.join(BASELINE, "depth", fname))
    d_aiap  = load_depth(os.path.join(AIAP,     "depth", fname))
    r_base  = load_render(os.path.join(BASELINE, "renders", fname))
    r_aiap  = load_render(os.path.join(AIAP,     "renders", fname))
    gt      = load_render(os.path.join(BASELINE, "gt", fname))
    diff    = np.abs(d_base - d_aiap)
    fp_base = floating_point_score(d_base)
    fp_aiap = floating_point_score(d_aiap)

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f'Frame {i:05d}  |  baseline float_score={float_scores_base[i]:.6f}  aiap={float_scores_aiap[i]:.6f}', fontsize=12)

    axes[0,0].imshow(gt);                        axes[0,0].set_title('GT')
    axes[0,1].imshow(r_base);                    axes[0,1].set_title('Baseline render')
    axes[0,2].imshow(r_aiap);                    axes[0,2].set_title('AIAP render')
    axes[0,3].imshow(np.abs(r_base.astype(int)-gt.astype(int)).astype(np.uint8)*4)
    axes[0,3].set_title('Baseline render error (x4)')

    im1 = axes[1,0].imshow(d_base, cmap='plasma'); axes[1,0].set_title('Baseline depth')
    plt.colorbar(im1, ax=axes[1,0], fraction=0.046)
    im2 = axes[1,1].imshow(d_aiap, cmap='plasma'); axes[1,1].set_title('AIAP depth')
    plt.colorbar(im2, ax=axes[1,1], fraction=0.046)
    im3 = axes[1,2].imshow(diff,  cmap='hot');     axes[1,2].set_title('|depth diff|')
    plt.colorbar(im3, ax=axes[1,2], fraction=0.046)
    im4 = axes[1,3].imshow(fp_base - fp_aiap, cmap='RdBu_r', vmin=-fp_base.max(), vmax=fp_base.max())
    axes[1,3].set_title('Float score diff (blue=AIAP better)')
    plt.colorbar(im4, ax=axes[1,3], fraction=0.046)

    for ax in axes.flat:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"frame_{i:05d}_comparison.png"), dpi=120)
    plt.close()
    print(f"Saved frame_{i:05d}_comparison.png")

# ── Print summary stats ───────────────────────────────────────────────────────
print("\n=== Floating Point Score Summary (mean local depth variance) ===")
print(f"{'':>10} {'baseline':>12} {'aiap':>12} {'improvement':>12}")
for i in range(N_FRAMES):
    imp = (float_scores_base[i] - float_scores_aiap[i]) / float_scores_base[i] * 100
    marker = " <-- worst" if i in worst_frames else ""
    print(f"frame {i:02d}:  {float_scores_base[i]:.6f}   {float_scores_aiap[i]:.6f}   {imp:+.1f}%{marker}")

print(f"\nMean float score: baseline={np.mean(float_scores_base):.6f}  aiap={np.mean(float_scores_aiap):.6f}")
print(f"Mean depth range: baseline={np.mean(depth_range_base):.4f}  aiap={np.mean(depth_range_aiap):.4f}")
