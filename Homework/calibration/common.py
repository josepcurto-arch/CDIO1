import json
import os
import urllib.parse
import urllib.request

# GDAL settings for reading Cloud Optimized GeoTIFFs / JP2 over HTTP (must be set before rasterio is imported)
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF,.jp2,.JP2,.xml")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "8")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("GDAL_HTTP_TIMEOUT", "120")

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
L2A_DIR = os.path.join(DATA_DIR, "L2A")
L1C_DIR = os.path.join(DATA_DIR, "L1C")
OUT_DIR = os.path.join(HERE, "output")
SCENES_CSV = os.path.join(DATA_DIR, "scenes.csv")

# Ground truth: centre of the Shadnagar calibration target (session 18 slides)
TARGET_LAT = 17.034261
TARGET_LON = 78.183078

# Half side of the downloaded crop around the target, in metres (300 m x 300 m = 30 x 30 pixels at 10 m).
# It keeps some background around the target for the radiometric validation (step 5).
CROP_HALF_M = 150
# Outline of the target (~150 m x 150 m): the geometry step crops every image to it
TARGET_GEOJSON = os.path.join(HERE, "target.geojson")

# Band name -> Sentinel-2 band id (all four are 10 m bands)
BANDS = {"blue": "B02", "green": "B03", "red": "B04", "nir": "B08"}
SATELLITES = ["S2A", "S2B", "S2C"]

STAC_URL = "https://earth-search.aws.element84.com/v1"
L2A_COLLECTION = "sentinel-2-l2a"
L1C_COLLECTION = "sentinel-2-l1c"
# L1C on AWS is requester-pays; Google's public bucket serves the same SAFE products over plain HTTP
GCS_BUCKET = "gcp-public-data-sentinel-2"
GCS_API = f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o"
GCS_HTTP = f"https://storage.googleapis.com/{GCS_BUCKET}"


def ensure_dirs():
    for d in (DATA_DIR, L2A_DIR, L1C_DIR, OUT_DIR):
        os.makedirs(d, exist_ok=True)


def satellite_of(platform):
    """STAC platform 'sentinel-2a' -> 'S2A'."""
    return "S2" + platform.strip()[-1].upper()


def target_xy(crs):
    """Ground-truth target centre in the map coordinates (metres for UTM) of `crs`."""
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(TARGET_LON, TARGET_LAT)


def crop_remote(href, half=CROP_HALF_M):
    """Read only the window around the target from a remote raster. Returns (array, profile)."""
    with rasterio.open(href) as src:
        x, y = target_xy(src.crs)
        win = from_bounds(x - half, y - half, x + half, y + half, src.transform)
        win = win.round_offsets().round_lengths()
        arr = src.read(1, window=win)
        profile = {
            "driver": "GTiff", "height": arr.shape[0], "width": arr.shape[1], "count": 1,
            "dtype": arr.dtype.name, "crs": src.crs, "transform": src.window_transform(win),
            "nodata": src.nodata,
        }
    return arr, profile


def save_geotiff(path, arr, profile):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    p = dict(profile, height=arr.shape[0], width=arr.shape[1], dtype=arr.dtype.name, count=1)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr, 1)


def crop_to_target(src_path, dst_path):
    """Crop a downloaded image to the bounding box of target.geojson (snapped outwards to whole pixels)."""
    import geopandas as gpd
    from rasterio.windows import Window
    with rasterio.open(src_path) as src:
        b = gpd.read_file(TARGET_GEOJSON).to_crs(src.crs).total_bounds
        win = from_bounds(*b, src.transform)
        col0, row0 = int(np.floor(win.col_off)), int(np.floor(win.row_off))
        col1, row1 = int(np.ceil(win.col_off + win.width)), int(np.ceil(win.row_off + win.height))
        win = Window(col0, row0, col1 - col0, row1 - row0)
        arr = src.read(1, window=win)
        profile = dict(src.profile, transform=src.window_transform(win))
    save_geotiff(dst_path, arr, profile)
    return dst_path


def crop_path(level, date, sat, band):
    """data/<level>/<date>_<sat>_<band>.tif, e.g. data/L2A/20250102_S2A_red.tif"""
    folder = L2A_DIR if level == "L2A" else L1C_DIR
    return os.path.join(folder, f"{date}_{sat}_{band}.tif")


def target_crop_path(level, date, sat, band):
    """data/<level>_target/<date>_<sat>_<band>.tif: the image cropped to target.geojson"""
    return os.path.join(DATA_DIR, f"{level}_target", f"{date}_{sat}_{band}.tif")


def gcs_list(prefix, delimiter=None):
    """List objects under `prefix` in the public Sentinel-2 bucket.
    Returns ({object name: size in bytes}, [sub-prefixes])."""
    objects, prefixes, token = {}, [], None
    while True:
        url = f"{GCS_API}?prefix={urllib.parse.quote(prefix)}&maxResults=1000"
        if delimiter:
            url += f"&delimiter={delimiter}"
        if token:
            url += f"&pageToken={token}"
        with urllib.request.urlopen(url, timeout=120) as r:
            d = json.load(r)
        objects.update({o["name"]: int(o["size"]) for o in d.get("items", [])
                        if not o["name"].endswith("$folder$")})
        prefixes += d.get("prefixes", [])
        token = d.get("nextPageToken")
        if not token:
            return objects, prefixes


def gcs_download(name, path):
    """Download one (small) object of the bucket, e.g. a metadata XML."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    urllib.request.urlretrieve(f"{GCS_HTTP}/{urllib.parse.quote(name)}", path)


def _checker_model(x0, y0, shape):
    """Pixel-integrated 2x2 checkerboard with its centre at pixel coordinates (x0, y0).
    +1 = dark quadrants (NW, SE), -1 = bright quadrants (NE, SW). Pixel (c, r) spans [c, c+1] x [r, r+1]."""
    cols = np.arange(shape[1])
    rows = np.arange(shape[0])
    fx = np.clip(cols + 1 - x0, 0, 1)          # fraction of each pixel to the right of x0
    fy = np.clip(rows + 1 - y0, 0, 1)          # fraction of each pixel below y0
    return np.outer(2 * fy - 1, 2 * fx - 1)


def find_target_centre(arr, transform, crs, half_px=5):
    """Sub-pixel centre of the Shadnagar checkerboard target in one band.

    Fits  I = a + b * checker(x0, y0)  by least squares in a (2*half_px)^2 window around the
    ground-truth position (squares are ~6 px wide, so the window stays inside the target), and
    returns the centre in map coordinates plus the fit quality (R^2)."""
    from scipy.optimize import minimize

    a = arr.astype("float64")
    gx, gy = ~transform * target_xy(crs)
    r0, c0 = int(round(gy)) - half_px, int(round(gx)) - half_px
    win = a[r0:r0 + 2 * half_px, c0:c0 + 2 * half_px]

    def sse(p):
        m = _checker_model(p[0] - c0, p[1] - r0, win.shape).ravel()
        A = np.column_stack([np.ones_like(m), m])
        coef, res, *_ = np.linalg.lstsq(A, win.ravel(), rcond=None)
        return float(res[0]) if res.size else float(np.sum((A @ coef - win.ravel()) ** 2))

    # The cost has local minima: fine grid search (0.1 px, +-2.5 px), then Nelder-Mead from the
    # 5 best grid points, keeping the overall best
    grid = np.arange(-2.5, 2.501, 0.1)
    cands = sorted(((sse((gx + dx, gy + dy)), (gx + dx, gy + dy)) for dx in grid for dy in grid))[:5]
    fits = [minimize(sse, start, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-6}) for _, start in cands]
    p = min(fits, key=lambda f: f.fun).x
    r2 = 1 - sse(p) / float(np.sum((win - win.mean()) ** 2))
    x, y = transform * (p[0], p[1])
    return x, y, r2


# band_id used in the product metadata XML (0 = B01, 1 = B02, ...)
BAND_ID = {"blue": 1, "green": 2, "red": 3, "nir": 7}


def meta_path(level, date, sat):
    name = "MTD_MSIL1C.xml" if level == "L1C" else "MTD_MSIL2A.xml"
    return os.path.join(DATA_DIR, "meta", f"{date}_{sat}_{level}_{name}")


def scaling(level, date, sat):
    """{band: (add_offset, quantification)} from the product metadata, so that
    reflectance = (DN + add_offset) / quantification  (offset is -1000 since baseline 04.00)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(meta_path(level, date, sat)).getroot()
    q_tag, off_tag = ("QUANTIFICATION_VALUE", "RADIO_ADD_OFFSET") if level == "L1C" else \
                     ("BOA_QUANTIFICATION_VALUE", "BOA_ADD_OFFSET")
    q = float(next(e.text for e in root.iter() if e.tag == q_tag))
    offsets = {int(e.attrib["band_id"]): float(e.text) for e in root.iter() if e.tag == off_tag}
    return {b: (offsets.get(i, 0.0), q) for b, i in BAND_ID.items()}


def to_reflectance(dn, level, date, sat, band):
    off, q = scaling(level, date, sat)[band]
    r = (dn.astype("float64") + off) / q
    r[dn == 0] = np.nan  # 0 = no data
    return r


def panel_masks(shape, transform, crs, inner=(1, 4), outer=8):
    """Boolean masks of the crop: bright squares, dark squares (pixels fully inside, 1-4 px from the
    centre) and background (more than `outer` px from the target centre)."""
    gx, gy = ~transform * target_xy(crs)
    cols = np.arange(shape[1]) + 0.5 - gx        # pixel-centre offsets from the centre, in pixels
    rows = np.arange(shape[0]) + 0.5 - gy
    dx, dy = np.meshgrid(cols, rows)
    inside = (np.abs(dx) >= inner[0]) & (np.abs(dx) <= inner[1]) & (np.abs(dy) >= inner[0]) & (np.abs(dy) <= inner[1])
    bright = inside & (np.sign(dx) != np.sign(dy))   # NE (dx>0, dy<0) and SW
    dark = inside & (np.sign(dx) == np.sign(dy))     # NW and SE
    background = (np.abs(dx) > outer) | (np.abs(dy) > outer)
    return bright, dark, background


def rmse(dx, dy):
    """Planimetric RMSE in metres: sqrt(mean(dx^2 + dy^2))."""
    dx, dy = np.asarray(dx, float), np.asarray(dy, float)
    return float(np.sqrt(np.mean(dx ** 2 + dy ** 2))) if dx.size else float("nan")
