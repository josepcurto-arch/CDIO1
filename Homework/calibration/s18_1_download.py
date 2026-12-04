import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402  (sets the GDAL environment before rasterio is used)

import numpy as np
import pandas as pd
import pystac_client

# The target (lon 78.18) lies in the overlap of tiles 43QHU and 44QKD; use one tile so every crop
# shares the same CRS (EPSG:32643) and pixel grid
TILE_CODE = "MGRS-43QHU"
TILE = "43/Q/HU"
SCL_CLEAR = {4, 5}        # SCL classes: 4 = vegetation, 5 = not vegetated (bare soil)
L2A_EXTRA = {"scl": ("SCL", "R20m"), "aot": ("AOT", "R10m"), "wvp": ("WVP", "R10m")}


def search(start, end, max_cloud):
    cat = pystac_client.Client.open(C.STAC_URL)
    point = {"type": "Point", "coordinates": [C.TARGET_LON, C.TARGET_LAT]}
    rows = []
    l1c = {i.properties["s2:datatake_id"]: i for i in cat.search(
        collections=[C.L1C_COLLECTION], intersects=point, datetime=f"{start}/{end}",
        query=[f"grid:code={TILE_CODE}"]).items()}
    for it in cat.search(collections=[C.L2A_COLLECTION], intersects=point, datetime=f"{start}/{end}",
                         query=[f"eo:cloud_cover<{max_cloud}", f"grid:code={TILE_CODE}"]).items():
        p = it.properties
        pair = l1c.get(p["s2:datatake_id"])
        if pair is None:
            continue
        rows.append({
            "date": it.datetime.strftime("%Y%m%d"),
            "datetime": it.datetime.isoformat(),
            "satellite": C.satellite_of(p["platform"]),
            "tile_cloud_cover": round(p["eo:cloud_cover"], 3),
            "sun_elevation": p.get("view:sun_elevation"),
            "sun_azimuth": p.get("view:sun_azimuth"),
            "relative_orbit": p["s2:product_uri"].split("_")[4],
            "baseline": p["s2:processing_baseline"],
            "l2a_uri": p["s2:product_uri"],
            "l1c_uri": pair.properties["s2:product_uri"],
        })
    df = pd.DataFrame(rows).drop_duplicates("date").sort_values("datetime").reset_index(drop=True)
    return df


def safe_files(level, uri):
    """All objects of one SAFE product in the Google bucket: {relative path: size}."""
    base = ("L2/tiles/" if level == "L2A" else "tiles/") + f"{TILE}/"
    root = f"{base}{uri}/"
    objs, _ = C.gcs_list(root)
    if not objs:
        # Same acquisition, but processed at another time / baseline: match on '<sat>_<level>_<sensing time>'
        _, prefixes = C.gcs_list(base + "_".join(uri.split("_")[:3]), delimiter="/")
        if not prefixes:
            raise FileNotFoundError(f"{uri} not found in the Google bucket")
        root = sorted(prefixes)[-1]
        objs, _ = C.gcs_list(root)
    return root, {k[len(root):]: v for k, v in objs.items()}


def find(files, *parts):
    hits = [f for f in files if all(p in f for p in parts)]
    if not hits:
        raise FileNotFoundError(f"No file with {parts}")
    return hits[0]


def scl_clear_fraction(root, files):
    arr, _ = C.crop_remote(f"{C.GCS_HTTP}/{root}{find(files, 'IMG_DATA/R20m', '_SCL_')}")
    return float(np.isin(arr, list(SCL_CLEAR)).mean())


def download_scene(row, products):
    date, sat = row.date, row.satellite
    jobs = []
    for level, uri in (("L2A", row.l2a_uri), ("L1C", row.l1c_uri)):
        root, files = safe_files(level, uri)
        products[f"{date}_{sat}_{level}"] = {"uri": uri, "files": files}
        for name, bid in C.BANDS.items():
            rel = find(files, "IMG_DATA/R10m", f"_{bid}_") if level == "L2A" else find(files, "IMG_DATA", f"_{bid}.jp2")
            jobs.append((f"{C.GCS_HTTP}/{root}{rel}", C.crop_path(level, date, sat, name)))
        if level == "L2A":
            for name, (bid, res) in L2A_EXTRA.items():
                jobs.append((f"{C.GCS_HTTP}/{root}{find(files, f'IMG_DATA/{res}', f'_{bid}_')}",
                             C.crop_path(level, date, sat, name)))
        meta_dir = os.path.join(C.DATA_DIR, "meta")
        for rel in [f for f in files if f.startswith("MTD_MSI") or f.endswith("MTD_TL.xml")]:
            out = os.path.join(meta_dir, f"{date}_{sat}_{level}_{os.path.basename(rel)}")
            if not os.path.exists(out):
                C.gcs_download(root + rel, out)
    return jobs


def fetch(job):
    href, path = job
    if os.path.exists(path):
        return path
    arr, profile = C.crop_remote(href)
    C.save_geotiff(path, arr, profile)
    return path


def pick_dates(df, n):
    """Spread the dates over time and make sure S2A, S2B and S2C are all present."""
    per_sat = {s: g for s, g in df.groupby("satellite")}
    missing = [s for s in C.SATELLITES if s not in per_sat]
    if missing:
        raise SystemExit(f"No clear scenes for {missing}; widen the date range.")
    quota = {s: n // len(C.SATELLITES) for s in C.SATELLITES}
    for s in C.SATELLITES[: n - sum(quota.values())]:
        quota[s] += 1
    chosen = []
    for s, g in per_sat.items():
        k = min(quota[s], len(g))
        idx = np.unique(np.linspace(0, len(g) - 1, k).round().astype(int))
        chosen.append(g.iloc[idx])
    return pd.concat(chosen).sort_values("datetime").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-dates", type=int, default=10)
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--max-cloud", type=float, default=2.0, help="max tile cloud cover (%%) in the search")
    ap.add_argument("--min-clear", type=float, default=0.98, help="min clear fraction of SCL in the crop")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    C.ensure_dirs()

    df = search(args.start, args.end, args.max_cloud)
    print(f"{len(df)} scenes with < {args.max_cloud}% clouds and an L1C pair:",
          df.satellite.value_counts().to_dict())

    # Check that the crop itself is clear (tile cloud cover is for the whole 110 km tile)
    def clear_of(uri):
        try:
            return scl_clear_fraction(*safe_files("L2A", uri))
        except FileNotFoundError as e:
            print("  skip", e)
            return np.nan

    with ThreadPoolExecutor(args.workers) as ex:
        df["crop_clear_fraction"] = list(ex.map(clear_of, df.l2a_uri))
    df = df[df.crop_clear_fraction >= args.min_clear]
    print(f"{len(df)} scenes are clear over the target:", df.satellite.value_counts().to_dict())

    sel = pick_dates(df, args.n_dates)
    sel.to_csv(C.SCENES_CSV, index=False)
    print(sel[["date", "satellite", "relative_orbit", "tile_cloud_cover", "crop_clear_fraction"]].to_string(index=False))

    products, jobs = {}, []
    for row in sel.itertuples():
        jobs += download_scene(row, products)
    with open(os.path.join(C.DATA_DIR, "products.json"), "w") as f:
        json.dump(products, f, indent=1)

    with ThreadPoolExecutor(args.workers) as ex:
        for i, path in enumerate(ex.map(fetch, jobs), 1):
            print(f"[{i}/{len(jobs)}] {os.path.relpath(path, C.HERE)}")
    print(f"Done. Scenes in {os.path.relpath(C.SCENES_CSV, C.HERE)}")


if __name__ == "__main__":
    main()
