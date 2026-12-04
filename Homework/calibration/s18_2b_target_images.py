"""Session 18 - step 2b: one PNG of the Shadnagar target for the report.

Same view as `utils.py -> show_geotiff()` (grey levels + colour bar) of one crop made by
s18_2_geometry.py (data/<level>_target/), with the ground truth marked (red '+').
Saved as output/target_images/target_<level>_<date>_<sat>_<band>.png

Usage (from the repository root, after s18_2_geometry.py):
    Scripts\\python.exe Homework\\calibration\\s18_2b_target_images.py [--date 20240103] [--band red] [--level L2A]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import rasterio

OUT = os.path.join(C.OUT_DIR, "target_images")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default="20240103")
    ap.add_argument("--band", choices=list(C.BANDS), default="red")
    ap.add_argument("--level", choices=["L2A", "L1C"], default="L2A")
    args = ap.parse_args()

    scenes = pd.read_csv(C.SCENES_CSV, dtype={"date": str}).set_index("date")
    sat = scenes.loc[args.date, "satellite"]
    path = C.target_crop_path(args.level, args.date, sat, args.band)
    with rasterio.open(path) as src:
        img, transform, crs = src.read(1), src.transform, src.crs

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(img, cmap="gray")
    plt.colorbar(im, label="DN")
    col, row = ~transform * C.target_xy(crs)
    ax.plot(col - 0.5, row - 0.5, "r+", ms=16, mew=2, label="ground truth")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"Shadnagar target - {args.level} {args.date} {sat} {args.band}")

    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"target_{args.level}_{args.date}_{sat}_{args.band}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.relpath(out, C.HERE)}")


if __name__ == "__main__":
    main()
