import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

OUT = os.path.join(C.OUT_DIR, "part4")


def file_sizes(products):
    rows = []
    for key, p in products.items():
        date, sat, level = key.split("_")
        for band, bid in C.BANDS.items():
            pat = rf"IMG_DATA/R10m/.*_{bid}_10m\.jp2$" if level == "L2A" else rf"IMG_DATA/.*_{bid}\.jp2$"
            size = next(v for k, v in p["files"].items() if re.search(pat, k))
            crop = os.path.getsize(C.crop_path(level, date, sat, band))
            rows.append({"date": date, "satellite": sat, "level": level, "band": band,
                         "full_band_MB": size / 1e6, "crop_kB": crop / 1e3})
        total = sum(p["files"].values())
        rows.append({"date": date, "satellite": sat, "level": level, "band": "whole product",
                     "full_band_MB": total / 1e6, "crop_kB": np.nan})
    return pd.DataFrame(rows)


def subproducts(products):
    """Which kinds of layers each level ships (rasters in IMG_DATA and masks in QI_DATA)."""
    kinds = {}
    for key, p in products.items():
        level = key.split("_")[2]
        for f in p["files"]:
            if not f.endswith(".jp2"):
                continue
            name = os.path.basename(f)
            if name.startswith("MSK_"):  # quality masks, one file per band: MSK_DETFOO_B02.jp2 -> MSK_DETFOO
                kind = re.sub(r"(_B\w\w)?\.jp2$", "", name)
            elif name.endswith("_PVI.jp2"):
                kind = "PVI (preview)"
            else:
                kind = re.search(r"_(B\d\w|TCI|SCL|AOT|WVP)(_\d+m)?\.jp2$", name).group(1)
            res = re.search(r"/(R\d+m)/", f)
            kinds.setdefault(kind, {}).setdefault(level, set()).add(res.group(1) if res else "native")
    rows = []
    for kind, lv in sorted(kinds.items()):
        rows.append({"layer": kind, "L1C": ", ".join(sorted(lv.get("L1C", []))) or "-",
                     "L2A": ", ".join(sorted(lv.get("L2A", []))) or "-"})
    return pd.DataFrame(rows)


def values(scenes):
    ranges, panels = [], []
    for sc in scenes.itertuples():
        for band in C.BANDS:
            for level in ("L1C", "L2A"):
                with rasterio.open(C.crop_path(level, sc.date, sc.satellite, band)) as src:
                    dn, t, crs = src.read(1), src.transform, src.crs
                    dtype = src.dtypes[0]
                refl = C.to_reflectance(dn, level, sc.date, sc.satellite, band)
                bright, dark, bg = C.panel_masks(dn.shape, t, crs)
                ranges.append({"date": sc.date, "satellite": sc.satellite, "band": band, "level": level,
                               "dtype": dtype, "dn_min": int(dn.min()), "dn_max": int(dn.max()),
                               "refl_min": np.nanmin(refl), "refl_max": np.nanmax(refl),
                               "refl_mean": np.nanmean(refl)})
                panels.append({"date": sc.date, "satellite": sc.satellite, "band": band, "level": level,
                               "white_dn": dn[bright].mean(), "black_dn": dn[dark].mean(),
                               "white_refl": np.nanmean(refl[bright]), "black_refl": np.nanmean(refl[dark]),
                               "background_refl": np.nanmean(refl[bg]),
                               "white_std": np.nanstd(refl[bright]), "black_std": np.nanstd(refl[dark])})
    return pd.DataFrame(ranges), pd.DataFrame(panels)


def plot_panels(p):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    for ax, band in zip(axes, C.BANDS):
        for level, ls in (("L1C", "--"), ("L2A", "-")):
            g = p[(p.band == band) & (p.level == level)].assign(when=lambda d: pd.to_datetime(d.date))
            ax.plot(g.when, g.white_refl, ls, marker="o", color="tab:orange", label=f"white {level}")
            ax.plot(g.when, g.black_refl, ls, marker="s", color="k", label=f"black {level}")
        ax.set_title(band)
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("reflectance")
    axes[0].legend(fontsize=7)
    fig.suptitle("Target squares: L1C (top of atmosphere, dashed) vs L2A (surface, solid)")
    fig.savefig(os.path.join(OUT, "panels.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    scenes = pd.read_csv(C.SCENES_CSV, dtype={"date": str})
    with open(os.path.join(C.DATA_DIR, "products.json")) as f:
        products = json.load(f)

    sizes = file_sizes(products)
    sizes.round(3).to_csv(os.path.join(OUT, "file_sizes.csv"), index=False)
    print("Mean file size (MB) of a full band / whole product:")
    print(sizes.groupby(["band", "level"]).full_band_MB.mean().unstack().round(1).to_string(), "\n")

    sub = subproducts(products)
    sub.to_csv(os.path.join(OUT, "subproducts.csv"), index=False)
    print("Layers in each product:")
    print(sub.to_string(index=False), "\n")

    ranges, panels = values(scenes)
    ranges.round(4).to_csv(os.path.join(OUT, "value_ranges.csv"), index=False)
    panels.round(4).to_csv(os.path.join(OUT, "panels.csv"), index=False)
    print("Value ranges in the crops (all dates):")
    print(ranges.groupby(["level", "band"]).agg(dtype=("dtype", "first"), dn_min=("dn_min", "min"),
                                                dn_max=("dn_max", "max"), refl_min=("refl_min", "min"),
                                                refl_max=("refl_max", "max")).round(4).to_string(), "\n")
    print("Mean reflectance of the white and black squares (all dates):")
    print(panels.groupby(["band", "level"])[["white_dn", "black_dn", "white_refl", "black_refl", "background_refl"]]
          .mean().round(4).to_string(), "\n")
    plot_panels(panels)

    geo = []
    for level, folder in (("L2A", "part2"), ("L1C", "part2_l1c")):
        s = pd.read_csv(os.path.join(C.OUT_DIR, folder, "rmse_summary.csv")).set_index("metric").rmse_m
        geo.append(s.rename(level))
    geo = pd.concat(geo, axis=1)
    geo["difference_m"] = geo.L1C - geo.L2A
    geo.round(3).to_csv(os.path.join(OUT, "geometry_l1c_vs_l2a.csv"))
    print("Geometric RMSE (m):")
    print(geo.round(3).to_string())


if __name__ == "__main__":
    main()
