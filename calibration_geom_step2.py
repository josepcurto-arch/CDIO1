import rasterio
from affine import Affine

input_tif = "calibration_outputs/eetac_2026-11-27_L2A_SR_1m.tif"
output_tif = "calibration_outputs/eetac_2026-11-27_L2A_SR_1m_geom_cal.tif"

dx = -7.370
dy = -19.179

with rasterio.open(input_tif) as src:
    data = src.read()
    profile = src.profile.copy()
    t = src.transform

    # Restamos el error (dx, dy) en los términos de traslación (c, f)
    calibrated_transform = Affine(
        t.a, t.b, t.c - dx,
        t.d, t.e, t.f - dy
    )
    profile.update(transform=calibrated_transform)

    with rasterio.open(output_tif, "w", **profile) as dst:
        dst.write(data)

print(f"[OK] Imagen calibrada guardada en: {output_tif}")
