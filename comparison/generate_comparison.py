"""
Comparison image generator: baseline vs improved methods.
Generates side-by-side comparison images (GT | Baseline | Method) for selected test frames.
Also generates per-pixel error maps for visual analysis.
"""
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import argparse


def load_image(path):
    """Load image as numpy array [H, W, 3] float32 in [0, 1]."""
    img = Image.open(path).convert("RGB")
    return np.array(img).astype(np.float32) / 255.0


def compute_error_map(img, gt):
    """Compute per-pixel L1 error, return as heatmap [H, W, 3] uint8."""
    error = np.abs(img - gt).mean(axis=-1)  # [H, W]
    # Normalize to [0, 1] with a fixed scale for comparability
    error_norm = np.clip(error / 0.15, 0, 1)
    # Apply colormap (blue=low, red=high)
    heatmap = np.zeros((*error_norm.shape, 3), dtype=np.float32)
    heatmap[..., 0] = error_norm  # R channel = high error
    heatmap[..., 2] = 1.0 - error_norm  # B channel = low error
    heatmap[..., 1] = 1.0 - 2.0 * np.abs(error_norm - 0.5)  # G peaks at mid
    return (heatmap * 255).astype(np.uint8)


def add_label(img_pil, text, position="top"):
    """Add text label to a PIL image."""
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except (IOError, OSError):
        font = ImageFont.load_default()

    if position == "top":
        xy = (5, 5)
    else:
        xy = (5, img_pil.height - 25)

    # Draw text with background
    bbox = draw.textbbox(xy, text, font=font)
    draw.rectangle([bbox[0]-2, bbox[1]-2, bbox[2]+2, bbox[3]+2], fill="black")
    draw.text(xy, text, fill="white", font=font)
    return img_pil


def create_comparison(gt_path, baseline_path, method_paths, method_names, output_path, frame_idx):
    """Create a single comparison image: GT | Baseline | Methods... with error maps below."""
    gt = load_image(gt_path)
    baseline = load_image(baseline_path)
    methods = [load_image(p) for p in method_paths]

    H, W, _ = gt.shape
    n_cols = 2 + len(methods)  # GT + baseline + methods

    # Top row: rendered images; Bottom row: error maps
    canvas_w = n_cols * W
    canvas_h = 2 * H
    canvas = Image.new("RGB", (canvas_w, canvas_h), (0, 0, 0))

    # Top row
    images = [gt, baseline] + methods
    labels = ["GT", "Baseline"] + method_names

    for i, (img, label) in enumerate(zip(images, labels)):
        img_pil = Image.fromarray((img * 255).astype(np.uint8))
        img_pil = add_label(img_pil, label)
        canvas.paste(img_pil, (i * W, 0))

    # Bottom row: error maps
    error_labels = ["", "Baseline Error"] + [f"{name} Error" for name in method_names]
    error_images = [np.zeros((H, W, 3), dtype=np.uint8)]  # GT has no error
    error_images.append(compute_error_map(baseline, gt))
    for m in methods:
        error_images.append(compute_error_map(m, gt))

    for i, (err_img, label) in enumerate(zip(error_images, error_labels)):
        err_pil = Image.fromarray(err_img)
        if label:
            err_pil = add_label(err_pil, label)
        canvas.paste(err_pil, (i * W, H))

    canvas.save(output_path, quality=95)
    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate comparison images")
    parser.add_argument("--output_base", type=str, default="output",
                        help="Base output directory containing experiment folders")
    parser.add_argument("--save_dir", type=str, default="comparison/results",
                        help="Directory to save comparison images")
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 5, 10, 15, 19],
                        help="Frame indices to compare")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    # Define experiments to compare
    baseline_dir = os.path.join(args.output_base, "baseline_hook/test/ours_40000")

    # Key experiments for comparison
    experiments = [
        ("hook_scgs_AIAP", "AIAP Only"),
        ("hook_scgs_w0.01_rot0.1", "ARAP(0.01,0.1)"),
        ("hook_huber_arap_w0.01_rot0.1", "ARAP+AIAP"),
        ("hook_scgs_w1_rot1", "ARAP(1.0,1.0)"),
    ]

    print("=" * 60)
    print("Generating comparison images")
    print("=" * 60)

    for frame_idx in args.frames:
        frame_name = f"{frame_idx:05d}.png"
        gt_path = os.path.join(baseline_dir, "gt", frame_name)
        baseline_render = os.path.join(baseline_dir, "renders", frame_name)

        if not os.path.exists(gt_path):
            print(f"  [SKIP] Frame {frame_idx}: GT not found at {gt_path}")
            continue
        if not os.path.exists(baseline_render):
            print(f"  [SKIP] Frame {frame_idx}: Baseline render not found")
            continue

        method_paths = []
        method_names = []
        for exp_name, display_name in experiments:
            render_path = os.path.join(args.output_base, exp_name, "test/ours_40000/renders", frame_name)
            if os.path.exists(render_path):
                method_paths.append(render_path)
                method_names.append(display_name)
            else:
                print(f"  [SKIP] {exp_name} frame {frame_idx} not found")

        if method_paths:
            output_path = os.path.join(args.save_dir, f"comparison_frame_{frame_idx:05d}.png")
            create_comparison(gt_path, baseline_render, method_paths, method_names,
                            output_path, frame_idx)

    # Also generate a summary grid: best method vs baseline for all frames
    print("\n" + "=" * 60)
    print("Generating full test set comparison (Baseline vs Best: AIAP Only)")
    print("=" * 60)

    best_exp = "hook_scgs_AIAP"
    best_dir = os.path.join(args.output_base, best_exp, "test/ours_40000/renders")

    if os.path.isdir(best_dir):
        all_frames = sorted(os.listdir(os.path.join(baseline_dir, "renders")))
        for frame_name in all_frames:
            gt_path = os.path.join(baseline_dir, "gt", frame_name)
            bl_path = os.path.join(baseline_dir, "renders", frame_name)
            best_path = os.path.join(best_dir, frame_name)

            if all(os.path.exists(p) for p in [gt_path, bl_path, best_path]):
                gt = load_image(gt_path)
                bl = load_image(bl_path)
                best = load_image(best_path)

                H, W, _ = gt.shape
                canvas = Image.new("RGB", (3 * W, H))
                canvas.paste(add_label(Image.fromarray((gt*255).astype(np.uint8)), "GT"), (0, 0))
                canvas.paste(add_label(Image.fromarray((bl*255).astype(np.uint8)), "Baseline"), (W, 0))
                canvas.paste(add_label(Image.fromarray((best*255).astype(np.uint8)), "AIAP Only"), (2*W, 0))

                out_path = os.path.join(args.save_dir, f"bl_vs_best_{frame_name}")
                canvas.save(out_path, quality=95)

        print(f"  Saved {len(all_frames)} baseline-vs-best comparisons")

    print("\nDone!")


if __name__ == "__main__":
    main()
