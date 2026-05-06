"""
Generate interpolation comparison: side-by-side GIF/frames for temporal smoothness analysis.
Compares baseline vs key methods on time-interpolated sequences.
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def add_label(img_pil, text):
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except (IOError, OSError):
        font = ImageFont.load_default()
    xy = (5, 5)
    bbox = draw.textbbox(xy, text, font=font)
    draw.rectangle([bbox[0]-2, bbox[1]-2, bbox[2]+2, bbox[3]+2], fill="black")
    draw.text(xy, text, fill="white", font=font)
    return img_pil


def main():
    output_base = "output"
    save_dir = "comparison/interpolation"
    os.makedirs(save_dir, exist_ok=True)

    experiments = [
        ("baseline_hook", "Baseline"),
        ("hook_scgs_AIAP", "AIAP Only"),
        ("hook_scgs_w0.01_rot0.1", "ARAP(0.01,0.1)"),
        ("hook_huber_arap_w0.01_rot0.1", "ARAP+AIAP"),
    ]

    # Sample every 10th frame for comparison strip
    sample_frames = list(range(0, 151, 10))

    print("Generating interpolation comparison strips...")

    for frame_idx in sample_frames:
        frame_name = f"{frame_idx:05d}.png"
        images = []
        labels = []

        for exp_name, display_name in experiments:
            path = os.path.join(output_base, exp_name, "test/interpolate_40000/renders", frame_name)
            if os.path.exists(path):
                img = Image.open(path).convert("RGB")
                images.append(img)
                labels.append(display_name)

        if len(images) < 2:
            continue

        W, H = images[0].size
        canvas = Image.new("RGB", (W * len(images), H))
        for i, (img, label) in enumerate(zip(images, labels)):
            img = add_label(img, label)
            canvas.paste(img, (i * W, 0))

        canvas.save(os.path.join(save_dir, f"interp_frame_{frame_idx:05d}.png"), quality=95)

    print(f"  Saved {len(sample_frames)} interpolation comparison frames")

    # Generate a temporal strip: pick one experiment, show frames over time
    print("\nGenerating temporal strips (frames over time for each method)...")
    strip_frames = [0, 25, 50, 75, 100, 125, 149]

    for exp_name, display_name in experiments:
        strip_images = []
        for f_idx in strip_frames:
            path = os.path.join(output_base, exp_name, "test/interpolate_40000/renders", f"{f_idx:05d}.png")
            if os.path.exists(path):
                strip_images.append(Image.open(path).convert("RGB"))

        if len(strip_images) == len(strip_frames):
            W, H = strip_images[0].size
            canvas = Image.new("RGB", (W * len(strip_images), H))
            for i, img in enumerate(strip_images):
                t_label = f"t={strip_frames[i]/150:.2f}"
                img = add_label(img, t_label)
                canvas.paste(img, (i * W, 0))
            out_name = f"temporal_strip_{exp_name}.png"
            canvas.save(os.path.join(save_dir, out_name), quality=95)
            print(f"  Saved: {out_name}")

    print("\nDone!")


if __name__ == "__main__":
    main()
