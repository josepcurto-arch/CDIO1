import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

OUT = os.path.join(C.OUT_DIR, "part5")
WAVELENGTH_UM = {"blue": 0.492, "green": 0.560, "red": 0.665, "nir": 0.833}  # Sentinel-2 MSI centres
GROUND_CSV = os.path.join(C.DATA_DIR, "ground_reflectance.csv")


def geometry(date, sat, band):
    """Mean sun zenith/azimuth and view zenith/azimuth (degrees) of the tile, from MTD_TL.xml."""
    root = ET.parse(os.path.join(C.DATA_DIR, "meta", f"{date}_{sat}_L1C_MTD_TL.xml")).getroot()
    sun = next(e for e in root.iter() if e.tag.endswith("Mean_Sun_Angle"))
    view = next(e for e in root.iter() if e.tag.endswith("Mean_Viewing_Incidence_Angle")
                and e.attrib.get("bandId") == str(C.BAND_ID[band]))
    get = lambda el, tag: float(next(e.text for e in el.iter() if e.tag.endswith(tag)))  # noqa: E731
    return get(sun, "ZENITH_ANGLE"), get(sun, "AZIMUTH_ANGLE"), get(view, "ZENITH_ANGLE"), get(view, "AZIMUTH_ANGLE")


def rayleigh_correction(rho_toa, band, sza, saa, vza, vaa):
    lam = WAVELENGTH_UM[band]
    tau = 0.008569 * lam ** -4 * (1 + 0.0113 * lam ** -2 + 0.00013 * lam ** -4)
    mus, muv = np.cos(np.radians(sza)), np.cos(np.radians(vza))
    cos_theta = -mus * muv + np.sin(np.radians(sza)) * np.sin(np.radians(vza)) * np.cos(np.radians(saa - vaa))
    rho_r = tau * 0.75 * (1 + cos_theta ** 2) / (4 * mus * muv)
    trans = np.exp(-tau / 2 * (1 / mus + 1 / muv))
    x = rho_toa - rho_r
    return x / (trans + 0.92 * tau * x)


def load(scenes):
    """Reflectance crops and masks for every (date, band)."""
    data = {}
    for sc in scenes.itertuples():
        for band in C.BANDS:
            arrs = {}
            for level in ("L1C", "L2A"):
                with rasterio.open(C.crop_path(level, sc.date, sc.satellite, band)) as src:
                    arrs[level] = C.to_reflectance(src.read(1), level, sc.date, sc.satellite, band)
                    shape, t, crs = src.shape, src.transform, src.crs
            bright, dark, bg = C.panel_masks(shape, t, crs)
            data[(sc.date, band)] = dict(sat=sc.satellite, toa=arrs["L1C"], l2a=arrs["L2A"],
                                         bright=bright, dark=dark, bg=bg)
    return data


def panel_reference(data, date, band):
    """(white, black) reference reflectance for the empirical line."""
    if os.path.exists(GROUND_CSV):
        g = pd.read_csv(GROUND_CSV).set_index("band")
        return float(g.loc[band, "white"]), float(g.loc[band, "black"]), "ground measurements"
    others = [d for (dt, b), d in data.items() if b == band and dt != date]
    white = np.mean([np.nanmean(d["l2a"][d["bright"]]) for d in others])
    black = np.mean([np.nanmean(d["l2a"][d["dark"]]) for d in others])
    return white, black, "L2A panels of the other dates (proxy)"


def metrics(est, ref):
    ok = ~(np.isnan(est) | np.isnan(ref))
    e, r = est[ok], ref[ok]
    diff = e - r
    return {"bias": diff.mean(), "rmse": np.sqrt(np.mean(diff ** 2)),
            "rel_rmse_pct": 100 * np.sqrt(np.mean(diff ** 2)) / r.mean(),
            "r2": 1 - np.sum(diff ** 2) / np.sum((r - r.mean()) ** 2)}


def main():
    os.makedirs(OUT, exist_ok=True)
    scenes = pd.read_csv(C.SCENES_CSV, dtype={"date": str})
    data = load(scenes)

    rows, samples, source = [], {m: {b: ([], []) for b in C.BANDS} for m in ("toa", "rayleigh", "empirical")}, ""
    for (date, band), d in data.items():
        sza, saa, vza, vaa = geometry(date, d["sat"], band)
        white, black, source = panel_reference(data, date, band)
        tw, tb = np.nanmean(d["toa"][d["bright"]]), np.nanmean(d["toa"][d["dark"]])
        gain = (white - black) / (tw - tb)
        offset = black - gain * tb
        est = {"toa": d["toa"],
               "rayleigh": rayleigh_correction(d["toa"], band, sza, saa, vza, vaa),
               "empirical": gain * d["toa"] + offset}
        for method, e in est.items():
            m = metrics(e[d["bg"]], d["l2a"][d["bg"]])
            rows.append({"date": date, "satellite": d["sat"], "band": band, "method": method,
                         "sun_zenith": sza, "view_zenith": vza, **m,
                         "elm_gain": gain if method == "empirical" else np.nan,
                         "elm_offset": offset if method == "empirical" else np.nan})
            samples[method][band][0].append(d["l2a"][d["bg"]])
            samples[method][band][1].append(e[d["bg"]])

    res = pd.DataFrame(rows)
    res.round(5).to_csv(os.path.join(OUT, "radiometric_by_date.csv"), index=False)
    summary = res.groupby(["band", "method"])[["bias", "rmse", "rel_rmse_pct", "r2"]].mean().round(4)
    summary.to_csv(os.path.join(OUT, "radiometric_summary.csv"))
    print(f"Empirical-line panel reference: {source}\n")
    print("Mean over the 10 dates, background pixels vs official L2A (reflectance units):")
    print(summary.to_string())
    print("\nAll bands:")
    print(res.groupby("method")[["bias", "rmse", "rel_rmse_pct", "r2"]].mean().round(4).to_string())

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for i, method in enumerate(("toa", "rayleigh", "empirical")):
        for j, band in enumerate(C.BANDS):
            ax = axes[i, j]
            ref = np.concatenate(samples[method][band][0])
            est = np.concatenate(samples[method][band][1])
            ax.plot(ref, est, ".", ms=1.5, alpha=0.3)
            lim = [0, max(0.5, np.nanmax(ref))]
            ax.plot(lim, lim, "k--", lw=0.8)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            s = summary.loc[(band, method)]
            ax.set_title(f"{method} - {band}: RMSE {s.rmse:.3f}, R2 {s.r2:.2f}", fontsize=9)
            if i == 2:
                ax.set_xlabel("official L2A reflectance")
            if j == 0:
                ax.set_ylabel("estimated surface reflectance")
    fig.suptitle("Own L1C -> L2A calibration vs official L2A (background pixels, 10 dates)")
    fig.savefig(os.path.join(OUT, "radiometric_scatter.png"), dpi=130, bbox_inches="tight")
    print(f"\nResults in {os.path.relpath(OUT, C.HERE)}")


if __name__ == "__main__":
    main()
