import argparse
import os
import re
import sys

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "8")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window, from_bounds
from pyproj import Transformer
from scipy import ndimage
from shapely.geometry import Point
from skimage.exposure import match_histograms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "Homework", "API", "waterbodies"))
sys.path.insert(0, os.path.join(ROOT, "coastline_estimator"))
from coastline_functions import detect_waterbody, estimate_coastline  # noqa: E402
import shoreline_utils  # noqa: E402

PROJECT = os.path.join(ROOT, "coastline_estimator", "projects", "castelldefels_h1_2025", "input")
DEFAULT_GT_DIR = os.path.join(PROJECT, "ground_truth", "ShorelinesFromOrtofotos_csv")
DEFAULT_POLYGON = os.path.join(PROJECT, "polygon.geojson")
GT_CRS = 32631  # ortophoto shorelines are in UTM 31N
OUT = os.path.join(HERE, "output", "part6")
DATA = os.path.join(HERE, "data", "distorted")
MARGIN_M = 300   # extra margin around the AOI when cropping (covers shifts of tens of metres)
STAC_URL = "https://earth-search.aws.element84.com/v1"
C1_COLLECTION = "sentinel-2-c1-l2a"  # Collection-1 reprocessing (N0500), same as the provided images


def product_of(path):
    """'S2A_MSIL2A_..._20230315T174209_green_distorted.tif' -> 'S2A_MSIL2A_..._20230315T174209'"""
    return re.sub(r"_(green|nir)(_distorted)?\.tif$", "", os.path.basename(path))


def fetch_reference(product, polygon):
    """Download (cropped to the AOI) the non-distorted green and nir bands of the same product."""
    paths = {b: os.path.join(DATA, f"{product}_{b}_reference.tif") for b in ("green", "nir")}
    if all(os.path.exists(p) for p in paths.values()):
        return paths
    import pystac_client
    sat, _, sensing, _, _, tile, _ = product.split("_")
    cat = pystac_client.Client.open(STAC_URL)
    day = f"{sensing[:4]}-{sensing[4:6]}-{sensing[6:8]}"
    items = [i for i in cat.search(collections=[C1_COLLECTION], datetime=day,
                                   query=[f"grid:code=MGRS-{tile[1:]}"]).items()
             if i.properties.get("s2:product_uri", "").startswith(product)]
    if not items:
        raise SystemExit(f"{product} not found in {C1_COLLECTION}; pass --green-ref and --nir-ref")
    for band, path in paths.items():
        with rasterio.open(items[0].assets[band].href) as src:
            win = from_bounds(*aoi_bounds(polygon, src.crs), src.transform).round_offsets().round_lengths()
            arr = src.read(1, window=win)
            profile = dict(src.profile, driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                           transform=src.window_transform(win))
        os.makedirs(DATA, exist_ok=True)
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(arr, 1)
        print(f"Downloaded reference {band}: {os.path.relpath(path, ROOT)}")
    return paths


def aoi_bounds(polygon, crs, margin=MARGIN_M):
    b = gpd.read_file(polygon).to_crs(crs).total_bounds
    return b[0] - margin, b[1] - margin, b[2] + margin, b[3] + margin


def read_band(path, polygon, like=None):
    """Read band 1 (only the window around the AOI) as float; if `like` = (shape, transform, crs)
    is given, resample onto that grid using the file's own georeference."""
    with rasterio.open(path) as src:
        win = from_bounds(*aoi_bounds(polygon, src.crs), src.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, src.width, src.height))
        arr = src.read(1, window=win).astype("float64")
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        grid = (arr.shape, src.window_transform(win), src.crs)
    if like is None or (grid[0] == like[0] and grid[1] == like[1] and grid[2] == like[2]):
        return arr, grid
    out = np.full(like[0], np.nan)
    reproject(arr, out, src_transform=grid[1], src_crs=grid[2], dst_transform=like[1], dst_crs=like[2],
              resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    return out, like


def ndwi(green, nir):
    den = green + nir
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.abs(den) > 1e-6, (green - nir) / den, np.nan)


def coastline_points(green, nir, grid, polygon):
    """Coastline pixel centres inside the AOI, in UTM 31N metres."""
    shape, transform, crs = grid
    coast = estimate_coastline(detect_waterbody(ndwi(green, nir))).astype(bool)
    aoi = gpd.read_file(polygon).to_crs(crs)
    inside = geometry_mask(aoi.geometry, out_shape=shape, transform=transform, invert=True)
    # Drop the frame of the AOI (the mask edge is not a coastline)
    inside = ndimage.binary_erosion(inside, iterations=2)
    rows, cols = np.nonzero(coast & inside)
    xs, ys = rasterio.transform.xy(transform, rows, cols)
    x, y = Transformer.from_crs(crs, GT_CRS, always_xy=True).transform(np.asarray(xs), np.asarray(ys))
    return np.column_stack([x, y])


def load_gt(path, date=None):
    """Ground-truth shoreline points (UTM 31N). `path` may be a CSV or a folder (closest date is used)."""
    if os.path.isdir(path):
        files = [(shoreline_utils.extract_date(f), os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".csv")]
        files = [f for f in files if f[0] is not None]
        ref = date or max(d for d, _ in files)
        path = min(files, key=lambda f: abs(f[0] - ref))[1]
    df = pd.read_csv(path, sep=r"\s+|,", engine="python", comment="%", names=["x", "y"], usecols=[0, 1], header=None)
    return df.dropna().to_numpy(float), os.path.basename(path)


def coastline_rmse(s2_pts, gt_pts):
    """RMSE of the distances from each ground-truth point to the estimated coastline (error_estimator method)."""
    if len(s2_pts) < 2:
        return np.nan, None
    lo, hi = s2_pts[:, 0].min() - 100, s2_pts[:, 0].max() + 100
    gt = gt_pts[(gt_pts[:, 0] >= lo) & (gt_pts[:, 0] <= hi)]
    line = shoreline_utils.build_ordered_linestring(s2_pts, ordered=False)
    d = np.array([Point(p).distance(line) for p in gt])
    return float(np.sqrt(np.mean(d ** 2))), line


def estimate_shift(ref, mov, max_px=10):
    """Translation (rows, cols) that best aligns `mov` onto `ref`: exhaustive integer search of the
    mean squared difference over the valid overlap, refined to sub-pixel with a parabola fit.
    (Phase correlation is unreliable here: the AOI is a thin strip with most pixels NaN.)"""
    base = (~(np.isnan(mov) | np.isnan(ref))).sum()

    def cost(dr, dc):
        m = ndimage.shift(mov, (dr, dc), order=0, mode="constant", cval=np.nan)
        ok = ~(np.isnan(m) | np.isnan(ref))
        # A large shift of a thin strip leaves a tiny overlap with a meaningless low cost
        return np.mean((m[ok] - ref[ok]) ** 2) if ok.sum() >= 0.5 * base else np.inf
    max_r = min(max_px, ref.shape[0] // 4)
    max_c = min(max_px, ref.shape[1] // 4)
    rr, cc = range(-max_r, max_r + 1), range(-max_c, max_c + 1)
    costs = np.array([[cost(dr, dc) for dc in cc] for dr in rr])
    i, j = np.unravel_index(np.argmin(costs), costs.shape)

    def parabola(c_m, c_0, c_p):
        den = c_m - 2 * c_0 + c_p
        return 0.0 if not np.isfinite(den) or den <= 0 else 0.5 * (c_m - c_p) / den
    di = parabola(*costs[i - 1:i + 2, j]) if 0 < i < len(rr) - 1 else 0.0
    dj = parabola(*costs[i, j - 1:j + 2]) if 0 < j < len(cc) - 1 else 0.0
    return np.array([i - max_r + di, j - max_c + dj])


def recalibrate(g_dist, n_dist, g_ref, n_ref):
    """Radiometric (histogram matching to the reference) + geometric (sub-pixel translation) correction."""
    def match(a, ref):
        ok_a, ok_r = ~np.isnan(a), ~np.isnan(ref)
        out = np.full_like(a, np.nan)
        out[ok_a] = match_histograms(a[ok_a], ref[ok_r])
        return out
    g, n = match(g_dist, g_ref), match(n_dist, n_ref)
    # Each band can be shifted differently (band-to-band misregistration), so align them one by one
    shift_g = estimate_shift(g_ref, g)
    shift_n = estimate_shift(n_ref, n)
    g = ndimage.shift(g, shift_g, order=1, mode="nearest")
    n = ndimage.shift(n, shift_n, order=1, mode="nearest")
    return g, n, shift_g, shift_n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--green", required=True, help="distorted green GeoTIFF")
    ap.add_argument("--nir", required=True, help="distorted nir GeoTIFF")
    ap.add_argument("--green-ref", help="non-distorted green (default: downloaded from the same product)")
    ap.add_argument("--nir-ref", help="non-distorted nir (default: downloaded from the same product)")
    ap.add_argument("--gt", default=DEFAULT_GT_DIR, help="ground-truth CSV or folder of CSVs (closest date)")
    ap.add_argument("--polygon", default=DEFAULT_POLYGON)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if not (args.green_ref and args.nir_ref):
        ref = fetch_reference(product_of(args.green), args.polygon)
        args.green_ref, args.nir_ref = ref["green"], ref["nir"]

    g_ref, grid = read_band(args.green_ref, args.polygon)
    n_ref, _ = read_band(args.nir_ref, args.polygon, like=grid)
    g_dist, _ = read_band(args.green, args.polygon, like=grid)
    n_dist, _ = read_band(args.nir, args.polygon, like=grid)
    img_date = shoreline_utils.extract_date(os.path.basename(args.green))
    gt_pts, gt_name = load_gt(args.gt, img_date)
    print(f"Image date {img_date}, ground truth: {gt_name} ({len(gt_pts)} points)")
    radiometry = []
    for name, d, r in (("green", g_dist, g_ref), ("nir", n_dist, n_ref)):
        # From the 1st and 99th percentiles (independent of the geometric misalignment)
        (r1, r99), (d1, d99) = np.nanpercentile(r, [1, 99]), np.nanpercentile(d, [1, 99])
        gain = (d99 - d1) / (r99 - r1)
        off = d1 - gain * r1
        radiometry.append({"band": name, "gain": round(gain, 4), "offset_dn": round(off, 1),
                           "ref_p1": r1, "ref_p99": r99, "distorted_p1": d1, "distorted_p99": d99})
        print(f"  {name}: distorted ~ {gain:.3f} * reference {off:+.0f} DN "
              f"(p1-p99 reference {r1:.0f}-{r99:.0f}, distorted {d1:.0f}-{d99:.0f})")
    pd.DataFrame(radiometry).to_csv(os.path.join(OUT, "radiometric_distortion.csv"), index=False)

    g_cal, n_cal, shift_g, shift_n = recalibrate(g_dist, n_dist, g_ref, n_ref)
    print(f"  estimated shift to undo (rows, cols in px): green {shift_g.round(2)}, nir {shift_n.round(2)}")
    cases = {"non-distorted": (g_ref, n_ref), "distorted": (g_dist, n_dist), "distorted + re-calibrated": (g_cal, n_cal)}
    rows, lines = [], {}
    for name, (g, n) in cases.items():
        pts = coastline_points(g, n, grid, args.polygon)
        r, line = coastline_rmse(pts, gt_pts)
        lines[name] = line
        rows.append({"case": name, "coastline_points": len(pts), "rmse_m": round(r, 2)})
    res = pd.DataFrame(rows)
    res["shift_green_px (row, col)"] = ["", "", f"{shift_g[0]:.2f}, {shift_g[1]:.2f}"]
    res["shift_nir_px (row, col)"] = ["", "", f"{shift_n[0]:.2f}, {shift_n[1]:.2f}"]
    res.to_csv(os.path.join(OUT, "coastline_rmse.csv"), index=False)
    print(res.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(gt_pts[:, 0], gt_pts[:, 1], "k.", ms=1, label=f"ground truth ({gt_name[:40]})")
    for (name, line), c in zip(lines.items(), ["tab:blue", "tab:red", "tab:green"]):
        if line is not None:
            x, y = line.xy
            ax.plot(x, y, "-", color=c, lw=1, label=f"{name} (RMSE {res.set_index('case').rmse_m[name]} m)")
    xs = np.concatenate([np.array(l.xy[0]) for l in lines.values() if l])
    ys = np.concatenate([np.array(l.xy[1]) for l in lines.values() if l])
    ax.set_xlim(xs.min(), xs.max())
    ax.set_ylim(ys.min() - 60, ys.max() + 60)   # vertical exaggeration: the coast is ~5 km long, errors are tens of m
    ax.set_xlabel("UTM 31N X (m)")
    ax.set_ylabel("UTM 31N Y (m) - vertical scale exaggerated")
    ax.legend(fontsize=8)
    ax.set_title("Coastline: distorted vs non-distorted images")
    fig.savefig(os.path.join(OUT, "coastline_comparison.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
