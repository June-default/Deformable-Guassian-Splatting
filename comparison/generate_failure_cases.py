"""
Generate failure case analysis images.
Shows the worst-performing experiments with error maps and annotations.
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_image(path):
    img = Image.open(path).convert("RGB")
    return np.array(img).astype(np.float32) / 255.0


def compute_error_map(img, gt):
    error = np.abs(img - gt).mean(axis=-1)
    error_norm = np.clip(error / 0.15, 0, 1)
    heatmap = np.zeros((*error_norm.shape, 3), dtype=np.float32)
    heatmap[..., 0] = error_norm
    heatmap[..., 2] = 1.0 - error_norm
    heatmap[..., 1] = 1.0 - 2.0 * np.abs(error_norm - 0.5)
    return (heatmap * 255).astype(np.uint8)


def add_label(img_pil, text, position="top"):
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except (IOError, OSError):
        font = ImageFont.load_default()
    xy = (5, 5) if position == "top" else (5, img_pil.height - 25)
    bbox = draw.textbbox(xy, text, font=font)
    draw.rectangle([bbox[0]-2, bbox[1]-2, bbox[2]+2, bbox[3]+2], fill="black")
    draw.text(xy, text, fill="white", font=font)
    return img_pil


def generate_failure_case(gt_path, baseline_path, fail_path, fail_name, psnr, output_path, reason):
    """Generate a failure case comparison: GT | Baseline | Failed | Error Map."""
    gt = load_image(gt_path)
    baseline = load_image(baseline_path)
    fail = load_image(fail_path)

    H, W, _ = gt.shape
    error_map = compute_error_map(fail, gt)
    bl_error_map = compute_error_map(baseline, gt)

    canvas = Image.new("RGB", (4 * W, H + 30), (30, 30, 30))

    # Images
    gt_pil = add_label(Image.fromarray((gt * 255).astype(np.uint8)), "GT")
    bl_pil = add_label(Image.fromarray((baseline * 255).astype(np.uint8)), "Baseline")
    fail_pil = add_label(Image.fromarray((fail * 255).astype(np.uint8)), f"{fail_name}")
    err_pil = add_label(Image.fromarray(error_map), f"Error (PSNR={psnr:.1f})")

    canvas.paste(gt_pil, (0, 0))
    canvas.paste(bl_pil, (W, 0))
    canvas.paste(fail_pil, (2 * W, 0))
    canvas.paste(err_pil, (3 * W, 0))

    # Add reason text at bottom
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except (IOError, OSError):
        font = ImageFont.load_default()
    draw.text((5, H + 8), f"Failure reason: {reason}", fill="white", font=font)

    canvas.save(output_path, quality=95)
    print(f"  Saved: {output_path}")


def main():
    output_base = "output"
    save_dir = "comparison/failure_cases"
    os.makedirs(save_dir, exist_ok=True)

    gt_dir = os.path.join(output_base, "baseline_hook/test/ours_40000/gt")
    bl_dir = os.path.join(output_base, "baseline_hook/test/ours_40000/renders")

    print("=" * 60)
    print("Generating failure case analysis images")
    print("=" * 60)

    # Failure case 1: hook_arap_w10_rot1 - cuBLAS crash, only 7000 iter
    print("\n[Case 1] hook_arap_w10_rot1: cuBLAS crash at 8000 steps")
    fail1_dir = os.path.join(output_base, "hook_arap_w10_rot1/test/ours_7000/renders")
    fail1_gt_dir = os.path.join(output_base, "hook_arap_w10_rot1/test/ours_7000/gt")
    for frame_idx in [0, 10, 19]:
        frame_name = f"{frame_idx:05d}.png"
        gt_path = os.path.join(fail1_gt_dir, frame_name)
        bl_path = os.path.join(bl_dir, frame_name)
        fail_path = os.path.join(fail1_dir, frame_name)
        if all(os.path.exists(p) for p in [gt_path, bl_path, fail_path]):
            generate_failure_case(
                gt_path, bl_path, fail_path,
                "ARAP w=10 (crashed@8k)",
                29.09,
                os.path.join(save_dir, f"failure1_crash_frame{frame_idx:05d}.png"),
                "Old SVD-on-all-Gaussians ARAP: cuBLAS EXECUTION_FAILED at 8000 steps. "
                "VRAM peaked at 13.5GB. Only 7000 iter checkpoint available."
            )

    # Failure case 2: hook_scgs_w0.001_rot0.5_start20000 - worst completed SC-GS
    print("\n[Case 2] hook_scgs_w0.001_rot0.5_start20000: delayed start hurts convergence")
    fail2_dir = os.path.join(output_base, "hook_scgs_w0.001_rot0.5_start20000/test/ours_40000/renders")
    for frame_idx in [0, 10, 19]:
        frame_name = f"{frame_idx:05d}.png"
        gt_path = os.path.join(gt_dir, frame_name)
        bl_path = os.path.join(bl_dir, frame_name)
        fail_path = os.path.join(fail2_dir, frame_name)
        if all(os.path.exists(p) for p in [gt_path, bl_path, fail_path]):
            generate_failure_case(
                gt_path, bl_path, fail_path,
                "ARAP start@20k",
                30.25,
                os.path.join(save_dir, f"failure2_delayed_frame{frame_idx:05d}.png"),
                "ARAP_START_ITER=20000 causes deform network to overfit without geometric constraint "
                "in early training. By the time ARAP kicks in, motion patterns are already locked in."
            )

    # Failure case 3: hook_scgs_w1_rot1 - too strong ARAP causes stiffness
    print("\n[Case 3] hook_scgs_w1_rot1: over-regularization causes motion stiffness")
    fail3_dir = os.path.join(output_base, "hook_scgs_w1_rot1/test/ours_40000/renders")
    for frame_idx in [0, 10, 19]:
        frame_name = f"{frame_idx:05d}.png"
        gt_path = os.path.join(gt_dir, frame_name)
        bl_path = os.path.join(bl_dir, frame_name)
        fail_path = os.path.join(fail3_dir, frame_name)
        if all(os.path.exists(p) for p in [gt_path, bl_path, fail_path]):
            generate_failure_case(
                gt_path, bl_path, fail_path,
                "ARAP w=1 rot=1",
                30.60,
                os.path.join(save_dir, f"failure3_stiff_frame{frame_idx:05d}.png"),
                "Strong ARAP (lambda=1.0, rot=1.0) over-constrains the deformation field. "
                "Motion becomes too rigid, unable to capture fine non-rigid deformations of the hook."
            )

    print("\nDone!")


if __name__ == "__main__":
    main()
