import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
import concurrent.futures
import subprocess
import json

import matplotlib
# Configurar backend no interactiu ABANS d'importar pyplot (crític per multithreading)
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import yaml
import pandas as pd
import geopandas as gpd
import pystac_client
import stackstac
import numpy as np
import xarray as xr
import rioxarray


print("Iniciant programa!")
warnings.filterwarnings('ignore', category=RuntimeWarning)

# ------------------------------------------------------------------------------
# 1. CARREGAR CONFIGURACIÓ, RUTES I MÒDULS LOCALS
# ------------------------------------------------------------------------------
project_root = os.path.dirname(os.path.abspath(__file__))  # Homework/
os.environ["AWS_NO_SIGN_REQUEST"] = "YES"
api_dir = os.path.join(project_root, 'API')
waterbodies_dir = os.path.join(api_dir, 'waterbodies')

# Afegir directoris locals al sys.path per permetre les importacions
for d in [api_dir, waterbodies_dir]:
    if d not in sys.path:
        sys.path.insert(0, d)

# Importació de les funcions des de coastline_functions.py
from coastline_functions import detect_waterbody, estimate_coastline

config_path = os.path.join(project_root, 'config.yaml')

with open(config_path, 'r') as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

geojson_path = os.path.join(project_root, 'API', config['geojson_file'])

try:
    gdf = gpd.read_file(geojson_path).to_crs(epsg=4326)
    geometry = gdf.geometry.iloc[0].__geo_interface__
    bbox = list(gdf.total_bounds)
    print("Arxiu de configuració i GeoJSON carregats correctament.")
except Exception as e:
    print(f"Error en carregar el GeoJSON ({geojson_path}): {e}")
    exit(1)

# ------------------------------------------------------------------------------
# 2. CERCA AL CATÀLEG STAC
# ------------------------------------------------------------------------------
BANDS = config['bands']
MAX_CLOUD_COVER = config['search']['max_cloud_cover']
MAX_WORKERS = config.get('performance', {}).get('max_workers', 4)
CHUNK_SIZE = config.get('performance', {}).get('chunk_size', 2048)

try:
    print("Cercant elements al catàleg que compleixin els filtres...")
    catalog = pystac_client.Client.open(config['search']['catalog_url'])
    search = catalog.search(
        collections=[config['search']['collection']],
        datetime=f"{config['search']['start_date']}/{config['search']['end_date']}",
        intersects=geometry,
        query=[f'eo:cloud_cover<{MAX_CLOUD_COVER}']
    )
    items = search.item_collection()
    print(f'{len(items)} elements trobats amb menys del {MAX_CLOUD_COVER}% de núvols.')
except Exception as e:
    print(f"Error durant la cerca al catàleg STAC: {e}")
    exit(1)

if len(items) == 0:
    print("No s'han trobat imatges per al període especificat.")
    exit(0)

# ------------------------------------------------------------------------------
# 3. PREPARACIÓ DE CARPETES DE SORTIDA
# ------------------------------------------------------------------------------
output_cfg = config.get('outputs', {})

folders = {
    'red': os.path.join(project_root, 'banda_red'),
    'green': os.path.join(project_root, 'banda_green'),
    'blue': os.path.join(project_root, 'banda_blue'),
    'nir': os.path.join(project_root, 'banda_nir'),
    'rgb': os.path.join(project_root, 'rgb'), 
    'plots': os.path.join(project_root,"outputs", output_cfg.get('plots_dir')),#

    #
}

for folder_path in folders.values():
    os.makedirs(folder_path, exist_ok=True)

# ------------------------------------------------------------------------------
# 4. CREACIÓ DE L'STACK
# ------------------------------------------------------------------------------
stack = stackstac.stack(items, assets=BANDS, bounds_latlon=bbox, epsg=4326, chunksize=CHUNK_SIZE)
# ------------------------------------------------------------------------------
# 5. FUNCIÓ MULTITHREAD DE PROCESSAMENT I ANÀLISI
# ------------------------------------------------------------------------------
def process_single_date(t_idx):
    try:
        data_date = stack.isel(time=t_idx)
        # Format de data segur: AAAAMMDD
        date_str = pd.to_datetime(data_date.time.values).strftime('%Y%m%d')

        # 1. Exportar bandes individuals
        for band_name in BANDS:
            band_data = data_date.sel(band=band_name)
            output_path = os.path.join(folders[band_name], f'{band_name}_{date_str}.tif')
            band_data.rio.write_crs("EPSG:4326").rio.to_raster(output_path)

        # 2. Exportar composició RGB
        rgb_stack = data_date.sel(band=['red', 'green', 'blue'])
        rgb_output_path = os.path.join(folders['rgb'], f'rgb_{date_str}.tif')
        rgb_stack.rio.write_crs("EPSG:4326").rio.to_raster(rgb_output_path)

        
        arguments_extractGeotiff = [sys.executable,
                                   os.path.join(config["externalScripts"]["dir"],config["externalScripts"]["NomUtils"]),
                                   output_path]

        proces = subprocess.run(arguments_extractGeotiff,  capture_output=True, text=False)
        print(proces) 
        # Comprovem si hi ha hagut algun error d'execució a utils.py
        if proces.returncode != 0:
            print("Error executant utils.py:")
            print(proces.stderr)
            return None

        # Agafem l'última línia impresa (per si alguna llibreria treu avisos abans)
        linies = proces.stdout.strip().splitlines()
        if not linies:
            return None

        try:
            lon, lat = json.loads(linies[-1])
            print (lon)
            print (lat)
            return (lon, lat)
            
        except json.JSONDecodeError:
            print(f"No s'han pogut llegir les coordenades: {linies[-1]}")
            return None

        print("data descarregada")



        
    except Exception as e:
        print(f"Error processant t_idx {t_idx}: {e}")
        return None



# ------------------------------------------------------------------------------
# 6. EXECUCIÓ PRINCIPAL
# ------------------------------------------------------------------------------
if __name__ == '__main__':
    total_times = len(stack.time)

    print(f"\n--- INICIANT PROCESSAMENT I ANÀLISI AMB MULTITHREADING ({MAX_WORKERS} WORKERS) ---")
    start_multi = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results_multi = list(executor.map(process_single_date, range(total_times)))
        print(results_multi)




    # Posa aquí el teu valor real de referència (Lon, Lat)
    REF_LON = float(config['Calibration']['XCenterPoint'])
    REF_LAT = float(config['Calibration']['YCenterPoint'])

    # 2. Separem les coordenades clicades
    dades = np.array(results_multi)
    lons = dades[:, 0]
    lats = dades[:, 1]

    # 3. Factors de conversió de graus a metres (tenint en compte la latitud)
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * np.cos(np.radians(REF_LAT))

    # 4. Càlcul d'errors en graus
    err_x_deg = lons - REF_LON
    err_y_deg = lats - REF_LAT

    rmse_x_deg = np.sqrt(np.mean(err_x_deg**2))
    rmse_y_deg = np.sqrt(np.mean(err_y_deg**2))
    rmse_total_deg = np.sqrt(np.mean(err_x_deg**2 + err_y_deg**2))

    # 5. Càlcul d'errors en metres
    err_x_m = err_x_deg * m_per_deg_lon
    err_y_m = err_y_deg * m_per_deg_lat

    rmse_x_m = np.sqrt(np.mean(err_x_m**2))
    rmse_y_m = np.sqrt(np.mean(err_y_m**2))
    rmse_total_m = np.sqrt(np.mean(err_x_m**2 + err_y_m**2))

    # 6. Mostrem tots els resultats
    print("\n--- CÀLCUL D'ERROR (RMSE) ---")
    print(f"Punt de referència: ({REF_LON}, {REF_LAT})")
    print(f"RMSE Eix X (Longitud): {rmse_x_deg:.8f}°  |  {rmse_x_m:.2f} m")
    print(f"RMSE Eix Y (Latitud):  {rmse_y_deg:.8f}°  |  {rmse_y_m:.2f} m")
    print(f"RMSE Total 2D:         {rmse_total_deg:.8f}°  |  {rmse_total_m:.2f} m")
            






    end_multi = time.time()
    print(f"\nProcés finalitzat amb èxit en {end_multi - start_multi:.2f} segons!")

