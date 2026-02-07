import pandas as pd
import numpy as np
locations = pd.read_excel("sitesAjoutes.xlsx")
locations = locations.rename(columns={
    "pays": "pays",
    "ville": "ville",
    "latitude": "latitude",
    "longitude": "longitude"
})
locations.drop(columns= ["climat_koeppen"], inplace=True)
locations.head(9)
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import time

# ------------------------------
# CONFIG NASA POWER
# ------------------------------
parameters = "T2M_MAX,T2M_MIN,T2M,ALLSKY_SFC_SW_DWN,PRECTOTCORR,WS2M,RH2M"
community = "AG"
start_date = "19810101"
end_date = "20241231"
format_data = "CSV"

MAX_RETRY = 3
THREADS = 10  # tu peux augmenter si ta connexion est rapide

# ---------------------------------------------------
# 1. Corriger automatiquement les coordonnées
# ---------------------------------------------------
locations["latitude"] = (
    locations["latitude"].astype(str).str.replace(",", ".").astype(float)
)
locations["longitude"] = (
    locations["longitude"].astype(str).str.replace(",", ".").astype(float)
)

# ---------------------------------------------------
# 2. Valider les bornes NASA POWER
# ---------------------------------------------------
valid_locations = locations[
    (locations["latitude"].between(-89, 89)) &
    (locations["longitude"].between(-179, 179))
].copy()

invalid_coords = locations[~locations.index.isin(valid_locations.index)]

if not invalid_coords.empty:
    print("⚠ Coordonnées invalides supprimées :")
    print(invalid_coords[["ville", "latitude", "longitude"]])

# ---------------------------------------------------
# 3. Fonction de récupération avec retry
# ---------------------------------------------------
def fetch_nasa_power(row):
    lat = row["latitude"]
    lon = row["longitude"]
    ville = row["ville"]
    pays = row["pays"]

    url = (
        f"https://power.larc.nasa.gov/api/temporal/daily/point?"
        f"parameters={parameters}&community={community}&longitude={lon}&latitude={lat}"
        f"&start={start_date}&end={end_date}&format={format_data}"
    )

    for attempt in range(1, MAX_RETRY + 1):
        try:
            response = requests.get(url, timeout=20)

            if response.status_code == 422:
                return {"status": "422", "ville": ville, "lat": lat, "lon": lon}

            if response.status_code != 200:
                time.sleep(2 * attempt)
                continue

            lines = response.text.splitlines()
            header_row = next((i for i, line in enumerate(lines) if "DOY" in line), None)

            if header_row is None:
                return {"status": "no_header", "ville": ville}

            df = pd.read_csv(pd.io.common.StringIO(response.text), skiprows=header_row)
            df["localite"] = ville
            df["pays"] = pays
            df["lat"] = lat
            df["long"] = lon

            return {"status": "ok", "data": df}

        except Exception:
            time.sleep(2 * attempt)

    return {"status": "fail", "ville": ville}

# ---------------------------------------------------
# 4. Téléchargement multithread
# ---------------------------------------------------
results = []
dataframes = []

print("\n🚀 Téléchargement NASA POWER en cours...\n")

with ThreadPoolExecutor(max_workers=THREADS) as executor:
    futures = {executor.submit(fetch_nasa_power, row): row for _, row in valid_locations.iterrows()}

    for future in tqdm(as_completed(futures), total=len(futures)):
        result = future.result()
        results.append(result)

# ---------------------------------------------------
# 5. Analyse des résultats
# ---------------------------------------------------
errors_422 = [r for r in results if r["status"] == "422"]
failed = [r for r in results if r["status"] in ["fail", "no_header"]]
success = [r["data"] for r in results if r["status"] == "ok"]

print("\n📊 Résumé du téléchargement")
print(f"✔ Succès : {len(success)} sites")
print(f"⚠ 422 (invalid pixel dans NASA POWER) : {len(errors_422)} sites")
print(f"❌ Erreurs diverses : {len(failed)} sites")

if errors_422:
    print("\nSites en erreur 422 :")
    for e in errors_422:
        print(f"- {e['ville']} ({e['lat']}, {e['lon']})")

# ---------------------------------------------------
# 6. Sauvegarde en Parquet
# ---------------------------------------------------
if success:
    final_df = pd.concat(success, ignore_index=True)
    final_df.to_parquet("newcombined_nasa_power_data.parquet", index=False)
    print("\n🎉 Données sauvegardées dans newcombined_nasa_power_data.parquet")
else:
    print("\n❌ Aucun site n'a pu être téléchargé.")
