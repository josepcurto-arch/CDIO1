import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

import numpy as np
import pandas as pd
import rasterio
from affine import Affine

MODELS = {"global": [], "per_satellite": ["satellite"], "per_band": ["band"],
          "per_satellite_band": ["satellite", "band"]}


def bias_table(train, keys):
    if not keys:
        return pd.DataFrame({"bx": [train.dx_m.mean()], "by": [train.dy_m.mean()]})
    return train.groupby(keys).agg(bx=("dx_m", "mean"), by=("dy_m", "mean")).reset_index()


def apply_bias(test, table, keys):
    t = test.merge(table, on=keys, how="left") if keys else test.assign(bx=table.bx[0], by=table.by[0])
    return t.assign(dx_cal=t.dx_m - t.bx, dy_cal=t.dy_m - t.by)


def cross_validate(df, keys):
    parts = []
    for date in df.date.unique():
        train, test = df[df.date != date], df[df.date == date]
        parts.append(apply_bias(test, bias_table(train, keys), keys))
    return pd.concat(parts)


def write_corrected(df, table, keys, level):
    """Shift the transform of every crop by -bias and save it to data/<level>_recal/."""
    out_dir = os.path.join(C.DATA_DIR, f"{level}_recal")
    corrected = apply_bias(df, table, keys)
    for r in corrected.itertuples():
        src_path = C.crop_path(level, r.date, r.satellite, r.band)
        with rasterio.open(src_path) as src:
            arr, profile = src.read(1), src.profile
        profile["transform"] = Affine.translation(-r.bx, -r.by) * src.transform
        dst = os.path.join(out_dir, os.path.basename(src_path))
        C.save_geotiff(dst, arr, profile)
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", choices=["L2A", "L1C"], default="L2A")
    ap.add_argument("--model", choices=list(MODELS), default=None,
                    help="model to apply to the GeoTIFFs (default: the one with the lowest cross-validated RMSE)")
    args = ap.parse_args()

    part2 = os.path.join(C.OUT_DIR, "part2" if args.level == "L2A" else "part2_l1c")
    df = pd.read_csv(os.path.join(part2, "target_centres.csv"), dtype={"date": str})
    out_dir = os.path.join(C.OUT_DIR, "part3" if args.level == "L2A" else "part3_l1c")
    os.makedirs(out_dir, exist_ok=True)

    rows = [{"model": "none", "rmse_m": C.rmse(df.dx_m, df.dy_m)}]
    cv = {}
    for name, keys in MODELS.items():
        cv[name] = cross_validate(df, keys)
        r = {"model": name, "rmse_m": C.rmse(cv[name].dx_cal, cv[name].dy_cal)}
        for s in C.SATELLITES:
            g = cv[name][cv[name].satellite == s]
            r[f"rmse_{s}"] = C.rmse(g.dx_cal, g.dy_cal)
        for b in C.BANDS:
            g = cv[name][cv[name].band == b]
            r[f"rmse_{b}"] = C.rmse(g.dx_cal, g.dy_cal)
        rows.append(r)
    for s in C.SATELLITES:
        rows[0][f"rmse_{s}"] = C.rmse(df[df.satellite == s].dx_m, df[df.satellite == s].dy_m)
    for b in C.BANDS:
        rows[0][f"rmse_{b}"] = C.rmse(df[df.band == b].dx_m, df[df.band == b].dy_m)
    res = pd.DataFrame(rows).round(3)
    res.to_csv(os.path.join(out_dir, "recalibration_cv.csv"), index=False)
    print("Leave-one-date-out RMSE (m) after removing the estimated bias:")
    print(res.to_string(index=False))

    model = args.model or res.iloc[1:].sort_values("rmse_m").model.iloc[0]
    table = bias_table(df, MODELS[model])
    table.round(3).to_csv(os.path.join(out_dir, f"bias_{model}.csv"), index=False)
    print(f"\nApplied model: {model}\n{table.round(3).to_string(index=False)}")

    recal_dir = write_corrected(df, table, MODELS[model], args.level)
    # Check: measure the corrected GeoTIFFs again with the same detector
    check = []
    for r in df.itertuples():
        with rasterio.open(os.path.join(recal_dir, os.path.basename(C.crop_path(args.level, r.date, r.satellite, r.band)))) as src:
            x, y, _ = C.find_target_centre(src.read(1), src.transform, src.crs)
        check.append((x - r.x_gt, y - r.y_gt))
    check = np.array(check)
    after = C.rmse(check[:, 0], check[:, 1])
    print(f"Check on corrected GeoTIFFs ({os.path.relpath(recal_dir, C.HERE)}): "
          f"RMSE {res.rmse_m[0]:.2f} m -> {after:.2f} m (in-sample)")
    pd.DataFrame({"date": df.date, "satellite": df.satellite, "band": df.band,
                  "dx_before_m": df.dx_m, "dy_before_m": df.dy_m,
                  "dx_after_m": check[:, 0], "dy_after_m": check[:, 1]}).round(3).to_csv(
        os.path.join(out_dir, "corrected_check.csv"), index=False)


if __name__ == "__main__":
    main()
