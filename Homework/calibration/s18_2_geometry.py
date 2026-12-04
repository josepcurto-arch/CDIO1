import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))  # repository root, for utils.py
import common as C  # noqa: E402

import matplotlib
import numpy as np
import pandas as pd
import rasterio


def measure(level="L2A", manual=False):
    """Locate the target centre in every crop. Returns one row per (date, band)."""
    scenes = pd.read_csv(C.SCENES_CSV, dtype={"date": str})
    rows = []
    for sc in scenes.itertuples():
        for band in C.BANDS:
            # Crop to the target outline (target.geojson) and measure on that image
            path = C.crop_to_target(C.crop_path(level, sc.date, sc.satellite, band),
                                    C.target_crop_path(level, sc.date, sc.satellite, band))
            with rasterio.open(path) as src:
                arr, transform, crs = src.read(1), src.transform, src.crs
            gx, gy = C.target_xy(crs)
            if manual:
                from utils import show_geotiff
                clicked = show_geotiff(path, title=f"{level} {sc.date} {sc.satellite} {band}: click the target centre")
                if clicked is None:
                    continue
                x, y, quality = clicked[0], clicked[1], np.nan
            else:
                x, y, quality = C.find_target_centre(arr, transform, crs)
            rows.append({"level": level, "date": sc.date, "satellite": sc.satellite, "band": band,
                         "x": x, "y": y, "x_gt": gx, "y_gt": gy, "dx_m": x - gx, "dy_m": y - gy,
                         "error_m": float(np.hypot(x - gx, y - gy)), "fit_r2": quality})
    return pd.DataFrame(rows)


def summary(df):
    """RMSE per band, per satellite and global, with the mean bias (systematic shift)."""
    out = []
    groups = [(f"RMSE_{b}", df[df.band == b]) for b in C.BANDS]
    groups += [(f"RMSE_{s[1:]}", df[df.satellite == s]) for s in C.SATELLITES]
    groups += [("RMSE_global", df)]
    for name, g in groups:
        out.append({"metric": name, "n": len(g), "rmse_m": C.rmse(g.dx_m, g.dy_m),
                    "mean_dx_m": g.dx_m.mean(), "mean_dy_m": g.dy_m.mean(),
                    "std_dx_m": g.dx_m.std(), "std_dy_m": g.dy_m.std()})
    return pd.DataFrame(out).round(3)


def plots(df, out_dir, level):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"S2A": "tab:blue", "S2B": "tab:orange", "S2C": "tab:green"}
    markers = {"blue": "o", "green": "s", "red": "^", "nir": "D"}
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for (sat, band), g in df.groupby(["satellite", "band"]):
        ax.scatter(g.dx_m, g.dy_m, c=colors[sat], marker=markers[band], s=35, alpha=0.8, label=f"{sat} {band}")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.add_patch(matplotlib.patches.Rectangle((-5, -5), 10, 10, fill=False, ls="--", color="grey"))
    ax.set_xlabel("dx = east error (m)")
    ax.set_ylabel("dy = north error (m)")
    ax.set_title(f"{level}: target centre error (dashed = 1 pixel)")
    ax.set_aspect("equal")
    ax.legend(fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.savefig(os.path.join(out_dir, "errors_scatter.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    d = df.assign(when=pd.to_datetime(df.date))
    for band, g in d.groupby("band"):
        ax.plot(g.when, g.error_m, marker=markers[band], label=band)
    top = d.error_m.max() * 1.15
    for k, sc in enumerate(d.drop_duplicates("date").itertuples()):
        ax.annotate(sc.satellite, (sc.when, top * (0.97 if k % 2 else 0.91)), ha="center", fontsize=7,
                    color=colors[sc.satellite])
    ax.set_ylabel("|error| (m)")
    ax.set_ylim(0, top)
    ax.set_title(f"{level}: geometric error per date and band")
    ax.legend()
    fig.savefig(os.path.join(out_dir, "errors_by_date.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", choices=["L2A", "L1C"], default="L2A")
    ap.add_argument("--manual", action="store_true", help="click the centre with utils.show_geotiff()")
    args = ap.parse_args()

    out_dir = os.path.join(C.OUT_DIR, "part2" if args.level == "L2A" else "part2_l1c")
    os.makedirs(out_dir, exist_ok=True)
    tag = "_manual" if args.manual else ""

    df = measure(args.level, args.manual)
    df.round(4).to_csv(os.path.join(out_dir, f"target_centres{tag}.csv"), index=False)
    s = summary(df)
    s.to_csv(os.path.join(out_dir, f"rmse_summary{tag}.csv"), index=False)
    by_date = (df.groupby(["date", "satellite"])
                 .apply(lambda g: pd.Series({"rmse_m": C.rmse(g.dx_m, g.dy_m),
                                             "mean_dx_m": g.dx_m.mean(), "mean_dy_m": g.dy_m.mean()}),
                        include_groups=False)
                 .reset_index().round(3))
    by_date.to_csv(os.path.join(out_dir, f"rmse_by_date{tag}.csv"), index=False)
    if not args.manual:
        plots(df, out_dir, args.level)

    print(s.to_string(index=False))
    print()
    print(by_date.to_string(index=False))
    print(f"\nMean fit R^2: {df.fit_r2.mean():.3f}   Results in {os.path.relpath(out_dir, C.HERE)}")


if __name__ == "__main__":
    main()
