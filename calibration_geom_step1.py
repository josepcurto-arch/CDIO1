import os
import pystac_client
import stackstac
import numpy as np
import rioxarray
from rasterio.enums import Resampling

# 1. Cerca en STAC de la imatge L2A del 27/11/2026 sobre la EETAC
catalog = pystac_client.Client.open("https://earth-search.aws.element84.com/v1")

# Coordenades aproximades de la EETAC en Lat/Lon
eetac_bbox_latlon = [1.980, 41.272, 1.990, 41.279]

search = catalog.search(
    collections=["sentinel-2-l2a"],
    datetime="2026-11-25/2026-11-30",
    bbox=eetac_bbox_latlon
)
items = search.item_collection()
print(f"Imágenes encontradas: {len(items)}")
for it in items:
    print(" ->", it.id, it.datetime, "Nubes:", it.properties.get("eo:cloud_cover"))

if len(items) == 0:
    raise RuntimeError("No se encontró ninguna imagen L2A en ese rango de fechas.")

# 2. Carrega les bandes en UTM 31N (EPSG:32631, en metres) retallant al voltant de la EETAC
bands = ["red", "green", "blue", "nir"]
stack = stackstac.stack(
    items,
    assets=bands,
    bounds_latlon=eetac_bbox_latlon,
    epsg=32631,
    resolution=10
)

# Selecciona la captura del 27/11/2026
data_date = stack.isel(time=0).compute()
date_str = str(data_date.time.values)[:10]
print(f"Procesando captura de fecha: {date_str}")

# 3. Retall fi al voltant del campus de la EETAC (en metres UTM 31N)
# Centre EETAC aprox: X = 414958 m, Y = 4569838 m -> finestra de 700x700 m
crop = data_date.sel(
    x=slice(414600, 415300),
    y=slice(4570150, 4569500)
)
crop = crop.rio.write_crs("EPSG:32631")

# Guardo la versió original (10 m/píxel)
os.makedirs("calibration_outputs", exist_ok=True)
raw_tif = f"calibration_outputs/eetac_{date_str}_L2A_10m.tif"
crop.rio.to_raster(raw_tif)

# 4. Super-resolució (Session 8): upsampling bicúbic x10 (de 10 m a 1 m/píxel)
scale_factor = 10
new_width = crop.rio.width * scale_factor
new_height = crop.rio.height * scale_factor

sr_crop = crop.rio.reproject(
    crop.rio.crs,
    shape=(new_height, new_width),
    resampling=Resampling.cubic
)

sr_tif = f"calibration_outputs/eetac_{date_str}_L2A_SR_1m.tif"
sr_crop.rio.to_raster(sr_tif)
print(f"[OK] Guardado recorte 10m: {raw_tif}")
print(f"[OK] Guardado recorte Super-Resolución 1m: {sr_tif}")
