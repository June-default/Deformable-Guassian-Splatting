"""
Rendering comparison: baseline_hook vs hook_aiap_mse_w1.0_no_detach

Generates side-by-side panels for all 20 test frames:
  - GT | Baseline render | AIAP render | Baseline error | AIAP error

Also produces:
  - per_frame_psnr.png   : per-frame PSNR comparison
  - worst_frames.png     : 3 worst frames (by baseline PSNR) with detailed analysis
  - best_frames.png      : 3 best frames (by AIAP improvement)
  - summary_strip.png    : all 20 frames as a compact strip
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR  = os.path.join(ROOT, "output/baseline_hook/test/ours_40000")
AIAP_DIR  = os.path.join(ROOT, "output/hook_aiap_mse_w1.0_no_detach/test/ours_40000")
OUT_DIR   = os.path.dirname(os.path.abspath(__file__))
N_FRAMES  = 20


def load_rgb(path):
    return np.array(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0


def psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100.0
    return 20 * np.log10(1.0 / np.sqrt(mse))


# ── Load all frames ────────────────────────────────────────────────────────────
print("Loading frames...")
gts, renders_base, renders_aiap = [], [], []
for i in range(N_FRAMES):
    fname = f"{i:05d}.png"
    gts.append(load_rgb(os.path.join(BASE_DIR, "gt", fname)))
    renders_base.append(load_rgb(os.path.join(BASE_DIR, "renders", fname)))
    renders_aiap.append(load_rgb(os.path.join(AIAP_DIR, "renders", fname)))

psnr_base = [psnr(gts[i], renders_base[i]) for i in range(N_FRAMES)]
psnr_aiap = [psnr(gts[i], renders_aiap[i]) for i in range(N_FRAMES)]
improvement = [psnr_aiap[i] - psnr_base[i] for i in range(N_FRAMES)]

print(f"Mean PSNR  baseline={np.mean(psnr_base):.4f}  aiap={np.mean(psnr_aiap):.4f}")
print(f"Mean improvement: {np.mean(improvement):+.4f} dB")


# ── Plot 1: per-frame PSNR ─────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
fig.suptitle('Per-Frame PSNR: Baseline vs AIAP (mse_w1.0_no_detach)', fontsize=13)

frames = list(range(N_FRAMES))
axes[0].plot(frames, psnr_base, 'o-', color='steelblue', label=f'baseline (mean={np.mean(psnr_base):.2f})')
axes[0].plot(frames, psnr_aiap, 's-', color='tomato',    label=f'aiap     (mean={np.mean(psnr_aiap):.2f})')
axes[0].set_ylabel('PSNR (dB)')
axes[0].set_title('Per-Frame PSNR')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

colors = ['tomato' if d > 0 else 'steelblue' for d in improvement]
axes[1].bar(frames, improvement, color=colors, alpha=0.8)
axes[1].axhline(0, color='black', linewidth=0.8)
axes[1].set_xlabel('Frame')
axes[1].set_ylabel('ΔPSNR (dB)')
axes[1].set_title('PSNR Improvement (AIAP − Baseline)  |  red = AIAP better')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "per_frame_psnr.png"), dpi=150)
plt.close()
print("Saved per_frame_psnr.png")


# ── Plot 2: worst 3 frames by baseline PSNR ───────────────────────────────────
worst3 = sorted(range(N_FRAMES), key=lambda i: psnr_base[i])[:3]

fig, axes = plt.subplots(3, 5, figsize=(25, 15))
fig.suptitle('3 Worst Frames (lowest baseline PSNR) — Detailed Analysis', fontsize=13)

for row, fi in enumerate(worst3):
    gt   = gts[fi]
    rb   = renders_base[fi]
    ra   = renders_aiap[fi]
    err_b = np.abs(rb - gt)
    err_a = np.abs(ra - gt)

    axes[row, 0].imshow(gt)
    axes[row, 0].set_title(f'Frame {fi:02d} — GT')

    axes[row, 1].imshow(rb)
    axes[row, 1].set_title(f'Baseline\nPSNR={psnr_base[fi]:.2f} dB')

    axes[row, 2].imshow(ra)
    axes[row, 2].set_title(f'AIAP\nPSNR={psnr_aiap[fi]:.2f} dB')

    axes[row, 3].imshow(np.clip(err_b * 4, 0, 1))
    axes[row, 3].set_title(f'Baseline Error ×4\nmean={err_b.mean():.4f}')

    axes[row, 4].imshow(np.clip(err_a * 4, 0, 1))
    axes[row, 4].set_title(f'AIAP Error ×4\nmean={err_a.mean():.4f}')

for ax in axes.flat:
    ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "worst_frames.png"), dpi=120)
plt.close()
print("Saved worst_frames.png")


# ── Plot 3: top 3 frames by AIAP improvement ──────────────────────────────────
best3 = sorted(range(N_FRAMES), key=lambda i: improvement[i], reverse=True)[:3]

fig, axes = plt.subplots(3, 5, figsize=(25, 15))
fig.suptitle('3 Frames with Largest AIAP Improvement', fontsize=13)

for row, fi in enumerate(best3):
    gt   = gts[fi]
    rb   = renders_base[fi]
    ra   = renders_aiap[fi]
    err_b = np.abs(rb - gt)
    err_a = np.abs(ra - gt)

    axes[row, 0].imshow(gt)
    axes[row, 0].set_title(f'Frame {fi:02d} — GT')

    axes[row, 1].imshow(rb)
    axes[row, 1].set_title(f'Baseline\nPSNR={psnr_base[fi]:.2f} dB')

    axes[row, 2].imshow(ra)
    axes[row, 2].set_title(f'AIAP\nPSNR={psnr_aiap[fi]:.2f} dB')

    axes[row, 3].imshow(np.clip(err_b * 4, 0, 1))
    axes[row, 3].set_title(f'Baseline Error ×4')

    axes[row, 4].imshow(np.clip(err_a * 4, 0, 1))
    axes[row, 4].set_title(f'AIAP Error ×4\nΔPSNR={improvement[fi]:+.3f} dB')

for ax in axes.flat:
    ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "best_frames.png"), dpi=120)
plt.close()
print("Saved best_frames.png")


# ── Plot 4: compact strip of all 20 frames ────────────────────────────────────
fig, axes = plt.subplots(3, N_FRAMES, figsize=(N_FRAMES * 2, 7))
fig.suptitle('All 20 Test Frames: GT / Baseline / AIAP', fontsize=12)

for i in range(N_FRAMES):
    axes[0, i].imshow(gts[i])
    axes[0, i].set_title(f'{i}', fontsize=7)
    axes[1, i].imshow(renders_base[i])
    axes[1, i].set_title(f'{psnr_base[i]:.1f}', fontsize=7, color='steelblue')
    axes[2, i].imshow(renders_aiap[i])
    axes[2, i].set_title(f'{psnr_aiap[i]:.1f}', fontsize=7, color='tomato')

axes[0, 0].set_ylabel('GT', fontsize=9)
axes[1, 0].set_ylabel('Baseline', fontsize=9)
axes[2, 0].set_ylabel('AIAP', fontsize=9)

for ax in axes.flat:
    ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "summary_strip.png"), dpi=100)
plt.close()
print("Saved summary_strip.png")


# ── Print per-frame table ──────────────────────────────────────────────────────
print("\n=== Per-Frame PSNR Table ===")
print(f"{'Frame':>6} {'Baseline':>10} {'AIAP':>10} {'Delta':>8}")
print("-" * 38)
for i in range(N_FRAMES):
    marker = " <-- worst" if i in worst3 else (" <-- best_imp" if i in best3 else "")
    print(f"{i:>6} {psnr_base[i]:>10.4f} {psnr_aiap[i]:>10.4f} {improvement[i]:>+8.4f}{marker}")
print(f"{'Mean':>6} {np.mean(psnr_base):>10.4f} {np.mean(psnr_aiap):>10.4f} {np.mean(improvement):>+8.4f}")
print(f"\nAll outputs saved to: {OUT_DIR}")
