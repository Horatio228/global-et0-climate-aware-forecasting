### Apurement des données
combined_df = pd.read_parquet("newcombined_nasa_power_data.parquet")
combined_df.head()
combined_df['DATE'] = pd.to_datetime(combined_df['YEAR'].astype(str) + combined_df['DOY'].astype(str), format='%Y%j')
combined_df.drop(columns=["YEAR", "DOY"], inplace=True)
combined_df = combined_df[(combined_df['DATE'] >= '1984-01-01') & (combined_df['DATE']  < '2024-10-01')]

combined_df.describe()
# ---------------------------------------------------------
# 🚨 1 — Colonnes essentielles pour ET0 & modèles
# ---------------------------------------------------------
colonnes_cles = [
    "T2M", "T2M_MIN", "T2M_MAX",
    "WS2M",
    "ALLSKY_SFC_SW_DWN",
    "RH2M",
    "DATE"
]

# Les colonnes qui contiennent des -999 dans NASA POWER
colonnes_minus_999 = [
    "T2M", "T2M_MIN", "T2M_MAX",
    "WS2M",
    "ALLSKY_SFC_SW_DWN",
    "RH2M"
]

print("\n=== STATISTIQUES VALEURS MANQUANTES ===")
print("---------------------------------------")

# ---------------------------------------------------------
# 🚨 2 — Détection -999 (valeurs manquantes NASA POWER)
# ---------------------------------------------------------
lignes_minus_999 = []
print("\n--- Valeurs = -999 par colonne ---")
for col in colonnes_minus_999:
    count_bad = (combined_df[col] == -999).sum()
    print(f"{col.ljust(22)} : {count_bad}")
    lignes_minus_999.extend(combined_df[combined_df[col] == -999].index)

# ---------------------------------------------------------
# 🚨 3 — Détection des NaN après conversions
# ---------------------------------------------------------
print("\n--- Valeurs NaN par colonne ---")
nan_counts = combined_df[colonnes_cles].isna().sum()
print(nan_counts)

# Récupérer les index des NaN
lignes_nan = combined_df[combined_df[colonnes_cles].isna().any(axis=1)].index

# ---------------------------------------------------------
# 🚨 4 — Lignes uniques impactées
# ---------------------------------------------------------
indices_uniques = set(lignes_minus_999).union(set(lignes_nan))

print("\n--- RÉSUMÉ GLOBAL ---")
print(f"Total lignes = {len(combined_df)}")
print(f"Lignes avec au moins une valeur -999       : {len(set(lignes_minus_999))}")
print(f"Lignes avec au moins un NaN                : {len(set(lignes_nan))}")
print(f"Total lignes affectées (UNION)             : {len(indices_uniques)}")
print(f"Pourcentage impacté                        : {len(indices_uniques) / len(combined_df) * 100:.3f} %")


import numpy as np
import pandas as pd

# --- Colonnes météo NASA POWER à nettoyer ---
colonnes_meteo = [
    "T2M", "T2M_MIN", "T2M_MAX",
    "WS2M",
    "ALLSKY_SFC_SW_DWN",
    "RH2M"
]

# --- Conversion et tri ---
combined_df["DATE"] = pd.to_datetime(combined_df["DATE"])
combined_df = combined_df.sort_values(["localite", "DATE"]).reset_index(drop=True)

print("=== IMPUTATION DES VALEURS MANQUANTES (-999) ===")

for col in colonnes_meteo:
    print(f"\n🔧 Nettoyage de la colonne : {col}")

    # 1. remplacer -999 par NaN
    combined_df[col] = combined_df[col].replace(-999, np.nan)

    # 2. interpolation *par localité* (pas de fuite entre sites)
    combined_df[col] = (
        combined_df.groupby("localite")[col]
        .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
    )

    # 3. Vérification des NaN restants
    remaining = combined_df[col].isna().sum()
    print(f"→ NaN restants après interpolation : {remaining}")

    # 4. Option : supprimer les lignes irrecoverables (rare)
    if remaining > 0:
        print(f"⚠️ Attention : {remaining} NaN restent dans {col}. Suppression des lignes concernées.")
        combined_df = combined_df.dropna(subset=[col])

print("\n✅ Toutes les colonnes météos ont été nettoyées et corrigées.")

combined_df.shape
# Formule de Penman-Monteith (FAO-56)
import numpy as np
import pandas as pd

def compute_et0_fao56(df):
    """
    Calcul ET0 Penman-Monteith FAO-56 (Allen et al., 1998).
    100 % conforme scientifique.
    
    Requiert les colonnes :
        - T2M_MAX : Tmax (°C)
        - T2M_MIN : Tmin (°C)
        - T2M     : Tmean (°C)
        - RH2M    : humidité relative moyenne (%)
        - WS2M    : vent à 2 m (m/s)
        - ALLSKY_SFC_SW_DWN : Rs (MJ/m²/j)
        - lat     : latitude en degrés
        - DATE    : datetime
    Optionnel :
        - alt     : altitude en m (sinon alt = 0)
    """

    # -------------------------------
    # 0. EXTRACTION DES VARIABLES
    # -------------------------------
    Tmax = df["T2M_MAX"].to_numpy()
    Tmin = df["T2M_MIN"].to_numpy()
    Tmean = df["T2M"].to_numpy()
    RH = df["RH2M"].to_numpy()
    u2 = df["WS2M"].to_numpy()
    Rs = df["ALLSKY_SFC_SW_DWN"].to_numpy()
    lat_deg = df["lat"].to_numpy()

    # Altitude optionnelle
    if "alt" in df.columns:
        z = df["alt"].to_numpy()
    else:
        z = np.zeros_like(Tmean)

    J = df["DATE"].dt.dayofyear.to_numpy()

    # -------------------------------
    # 1. PRESSION ATMOSPHÉRIQUE (FAO eq. 7)
    # -------------------------------
    P = 101.3 * ((293 - 0.0065*z) / 293) ** 5.26

    # Psychrometric constant (FAO eq. 8)
    gamma = 0.000665 * P

    # -------------------------------
    # 2. VAPEUR (FAO eq. 11–17)
    # -------------------------------
    es_Tmax = 0.6108 * np.exp(17.27 * Tmax / (Tmax + 237.3))
    es_Tmin = 0.6108 * np.exp(17.27 * Tmin / (Tmin + 237.3))
    es = (es_Tmax + es_Tmin) / 2                         # eq. 12

    ea = es * RH / 100                                   # eq. 17

    delta = 4098 * es / (Tmean + 237.3) ** 2             # eq. 13

    # -------------------------------
    # 3. ASTRONOMIE (FAO eq. 21, 23, 24, 25)
    # -------------------------------
    phi = np.deg2rad(lat_deg)

    dr = 1 + 0.033 * np.cos(2 * np.pi * J / 365)             # eq. 23
    delta_sol = 0.409 * np.sin(2 * np.pi * J / 365 - 1.39)   # eq. 24

    # Argument du arccos avec clip scientifique [-1, 1]
    arg = -np.tan(phi) * np.tan(delta_sol)
    arg = np.clip(arg, -1, 1)

    ws = np.arccos(arg)                                      # eq. 25

    Gsc = 0.0820
    Ra = (24 * 60 / np.pi) * Gsc * dr * (
        ws * np.sin(phi) * np.sin(delta_sol) +
        np.cos(phi) * np.cos(delta_sol) * np.sin(ws)
    )                                                         # eq. 21

    # -------------------------------
    # 4. RSO (Ciel clair) (FAO eq. 37)
    # -------------------------------
    Rso = (0.75 + 2e-5 * z) * Ra

    # -------------------------------
    # 5. RAYONNEMENT NET COURTES ONDES (eq. 38)
    # -------------------------------
    albedo = 0.23
    Rns = (1 - albedo) * Rs

    # -------------------------------
    # 6. RAYONNEMENT NET LONGUES ONDES (eq. 39)
    # -------------------------------
    sigma = 4.903e-9

    Tmax_K4 = (Tmax + 273.16) ** 4
    Tmin_K4 = (Tmin + 273.16) ** 4

    # Ratio Rs/Rso sécurisé
    Rs_Rso = np.divide(Rs, Rso, out=np.zeros_like(Rs), where=Rso != 0)
    Rs_Rso = np.clip(Rs_Rso, 0, 1)

    Rnl = sigma * ((Tmax_K4 + Tmin_K4) / 2) * \
          (0.34 - 0.14 * np.sqrt(ea)) * \
          (1.35 * Rs_Rso - 0.35)

    # -------------------------------
    # 7. RAYONNEMENT NET TOTAL (eq. 40)
    # -------------------------------
    Rn = Rns - Rnl

    # -------------------------------
    # 8. ET0 PENMAN–MONTEITH (FAO eq. 6)
    # -------------------------------
    G = 0  # flux de chaleur du sol (journalier)

    num = 0.408 * delta * (Rn - G) + \
          gamma * (900 / (Tmean + 273)) * u2 * (es - ea)

    den = delta + gamma * (1 + 0.34 * u2)

    den = np.where(den == 0, np.nan, den)

    ET0 = num / den

    # Valeurs négatives à 0 (FAO)
    return np.maximum(ET0, 0)

combined_df["ET0"] = compute_et0_fao56(combined_df)

combined_df.describe()
combined_df.to_parquet("newGendata.parquet", index=False)
### Assignation des types de climats
import pandas as pd
# Charger le DataFrame
df = pd.read_parquet("newGendata.parquet")
df.head()
import rasterio
import numpy as np

r = rasterio.open("../koppen_geiger_tif/1991_2020/koppen_geiger_0p00833333.tif")
data = r.read(1)

# Valeurs uniques du raster
vals = np.unique(data)
print(vals[:200])
print("Nombre de valeurs distinctes :", len(vals))

import pandas as pd
import rasterio
import numpy as np

# --- Configuration ---
raster_path = "../koppen_geiger_tif/1991_2020/koppen_geiger_0p00833333.tif"

# Dictionnaire complet des descriptions
koppen_descriptions = {
    0: "Non classé",

    # Climat tropical (A)
    1: "Af - Tropical rainforest",  # Forêt tropicale humide
    2: "Am - Tropical monsoon",  # Mousson tropicale
    3: "Aw - Tropical savannah",  # Savane tropicale

    # Climat aride (B)
    4: "BWh - Arid desert hot",  # Désert chaud
    5: "BWk - Arid desert cold",  # Désert froid
    6: "BSh - Arid steppe hot",  # Steppe chaude
    7: "BSk - Arid steppe cold",  # Steppe froide

    # Climat tempéré (C)
    8: "Csa - Temperate dry summer hot summer",  # Méditerranéen été chaud
    9: "Csb - Temperate dry summer warm summer",  # Méditerranéen été tempéré
    10: "Csc - Temperate dry summer cold summer",  # Méditerranéen été froid
    11: "Cwa - Temperate dry winter hot summer",  # Subtropical hiver sec et été chaud
    12: "Cwb - Temperate dry winter warm summer",  # Subtropical hiver sec et été tempéré
    13: "Cwc - Temperate dry winter cold summer",  # Subtropical hiver sec et été froid
    14: "Cfa - Temperate no dry season hot summer",  # Subtropical humide été chaud
    15: "Cfb - Temperate no dry season warm summer",  # Océanique tempéré
    16: "Cfc - Temperate no dry season cold summer",  # Océanique subpolaire

    # Climat continental (D)
    17: "Dsa - Cold dry summer hot summer",  # Continental été chaud, été sec
    18: "Dsb - Cold dry summer warm summer",  # Continental été tempéré, été sec
    19: "Dsc - Cold dry summer cold summer",  # Continental été froid, été sec
    20: "Dsd - Cold dry summer very cold winter",  # Continental hiver très froid, été sec
    21: "Dwa - Cold dry winter hot summer",  # Continental hiver sec et été chaud
    22: "Dwb - Cold dry winter warm summer",  # Continental hiver sec et été tempéré
    23: "Dwc - Cold dry winter cold summer",  # Continental hiver sec et été froid
    24: "Dwd - Cold dry winter very cold winter",  # Continental hiver sec et très froid
    25: "Dfa - Cold no dry season hot summer",  # Continental sans saison sèche et été chaud
    26: "Dfb - Cold no dry season warm summer",  # Continental sans saison sèche et été tempéré
    27: "Dfc - Cold no dry season cold summer",  # Continental sans saison sèche et été froid
    28: "Dfd - Cold no dry season very cold winter",  # Continental sans saison sèche et hiver très froid

    # Climat polaire (E)
    29: "ET - Polar tundra",  # Toundra
    30: "EF - Polar frost"  # Calotte glaciaire
}

# --- Traitement ---

# 1. Préparation des coordonnées uniques
print("Extraction des coordonnées uniques...")
# On s'assure d'avoir des listes de tuples (x, y) donc (long, lat) pour rasterio
unique_coords = df[['lat', 'long']].drop_duplicates().copy()
coords_list = [(x, y) for x, y in zip(unique_coords['long'], unique_coords['lat'])]

print(f"Extraction des valeurs pour {len(coords_list)} points uniques...")

# 2. Extraction optimisée via rasterio.sample()
# Cette méthode est beaucoup plus rapide que de faire une boucle ligne par ligne
try:
    with rasterio.open(raster_path) as src:
        # sample attend un itérable de coordonnées (lon, lat)
        # Il retourne un générateur, on le convertit en liste
        sampled_values = list(src.sample(coords_list))
        
        # sampled_values est une liste de tableaux (un par bande), ici on prend la bande 1 (index 0)
        unique_coords['T_climat'] = [val[0] for val in sampled_values]

except Exception as e:
    print(f"Erreur lors de la lecture du raster : {e}")
    # Fallback ou arrêt du script selon vos besoins
    unique_coords['T_climat'] = np.nan

# 3. Nettoyage et Mapping
# Convertir en entier pour le mapping, gérer les NaN éventuels
unique_coords['T_climat'] = unique_coords['T_climat'].fillna(0).astype(int)

# Mapping des descriptions
unique_coords['Desc_climat'] = unique_coords['T_climat'].map(koppen_descriptions)

# Si une valeur n'est pas dans le dictionnaire (ex: océan = 0 ou autre code), mettre une valeur par défaut
unique_coords['Desc_climat'] = unique_coords['Desc_climat'].fillna("Inconnu/Océan")

# 4. Fusion avec le DataFrame original
print("Mapping sur le dataset original...")
df = df.merge(unique_coords, on=['lat', 'long'], how='left')

# Vérification
print(df[['lat', 'long', 'Desc_climat',"T_climat"]].head())
print("Terminé !")
# Vérification et mise à jour types manquant
# 1. Sélectionner les deux colonnes
# 2. Compter les occurrences de chaque combinaison unique
# 3. Réinitialiser l'index pour transformer le résultat en DataFrame
# 4. Trier le DataFrame résultant par T_climat (colonne de tri)

df_climat_counts = (
    df[["T_climat", "Desc_climat"]]
    .value_counts()
    .rename('Count') # Renommer la colonne des comptes
    .reset_index()   # Convertir l'index (la combinaison) en colonnes
    .sort_values(by='T_climat')
)

print(df_climat_counts)
non_classes = unique_coords[unique_coords['T_climat'] == 0]
non_classes
# Supprimer les sites dont T_climat = 0
df = df[df["T_climat"] != 0].reset_index(drop=True)

df.to_parquet('newTypeGendata.parquet', index=False)
df.describe()