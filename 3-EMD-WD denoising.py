# Importation des données
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_parquet("newTypeGendata.parquet")
df.head()
# -- 1. Colonnes sélectionnées --
selected_columns = [
    "T2M",        # Température moyenne quotidienne
    #"T2M_MIN",   # Température minimale des 24 températures horaires
    #"T2M_MAX",   # Température maximale des 24 températures horaires
    "WS2M",  # Vent (moyenne quotidienne) m/s et dixièmes
    "ALLSKY_SFC_SW_DWN",  # Rayonnement solaire (cumul quotidien) J/cm2
    "RH2M",  # Humidité relative (moyenne quotidienne) %
    "T_climat",
    "Desc_climat",
    "localite",
    "lat",
    "long",
    "DATE",
    "ET0"  # Evapotranspiration potentielle (formule de Penman-Monteith) mm et dixièmes
]

# -- 2. Sélection des colonnes --
df = df[selected_columns].copy()

# -- 3. Conversion de DATE en datetime --
df["DATE"] = pd.to_datetime(df["DATE"], format="%Y-%m-%d", errors="coerce")

# Vérifier si des dates non converties existent
if df["DATE"].isna().sum() > 0:
    print("⚠️ ATTENTION : certaines dates n'ont pas pu être converties !")
    print(df[df["DATE"].isna()].head())

# -- 4. Encodage cyclique jour de l'année --
dayofyear = df["DATE"].dt.dayofyear

df['sin_day'] = np.sin(2 * np.pi * dayofyear / 365)
df['cos_day'] = np.cos(2 * np.pi * dayofyear / 365)

# -- 5. Vérification --
df.head()
#df.describe()
import pandas as pd
import numpy as np
import pywt
from PyEMD import EMD
from joblib import Parallel, delayed
from tqdm import tqdm

# ============================================================
# 🟦 1 — FONCTIONS DE SUPPORT (SÉCURITÉ ET LONGUEUR)
# ============================================================

def _fix_length(arr, N):
    """Garantit que le signal débruité a exactement la même taille que l'original."""
    if len(arr) > N: 
        return arr[:N]
    if len(arr) < N: 
        return np.pad(arr, (0, N - len(arr)), mode='edge')
    return arr

def DENOISE_FUNCTION_SAFE(signal_data, func):
    """Wrapper sécurisé pour gérer les erreurs et les valeurs manquantes."""
    N = len(signal_data)
    if N < 20: 
        return signal_data.copy()
    try:
        out = func(signal_data)
        out = _fix_length(out, N)
        # Remplace les éventuels NaN par la moyenne du signal original
        return np.nan_to_num(out, nan=np.nanmean(signal_data))
    except Exception as e:
        # En cas d'erreur critique, on renvoie le signal original (pass-through)
        return signal_data.copy()

# ============================================================
# 🟦 2 — MÉTHODE ADAPTATIVE EMD-WD (CORRIGÉE : SANS BIAIS)
# ============================================================

def adaptative_emd_wavelet_denoising_lstm(signal_data, wavelet='sym8'):
    """
    Débruitage EMD + Ondelettes adaptatif.
    - Pas de poids (Poids=1) pour conserver la masse (Biais ~ 0%).
    - Filtrage ciblé sur IMF1 et IMF2 (Haute fréquence).
    """
    emd = EMD()
    imfs = emd.emd(signal_data)
    if imfs is None or len(imfs) == 0:
        return signal_data.copy()

    num_imfs = imfs.shape[0]
    
    # --- Calcul du ratio de bruit (Noise Ratio) ---
    if num_imfs >= 2:
        noise_energy = np.var(imfs[0]) + np.var(imfs[1])
        total_energy = np.sum(np.var(imfs, axis=1)) + 1e-9
        noise_ratio = np.clip(noise_energy / total_energy, 0, 1)
    else:
        noise_ratio = 0.2

    # --- Filtrage par ondelettes sur les premières composantes ---
    for i in range(min(2, num_imfs)):
        # Niveau maximum autorisé par la longueur du signal
        max_lvl = pywt.dwt_max_level(len(imfs[i]), wavelet)
        level = min(3, max_lvl)
        
        coeffs = pywt.wavedec(imfs[i], wavelet, level=level)
        
        # Seuil universel (Universal Threshold) ajusté par le bruit local
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(len(imfs[i]))) * noise_ratio

        # Seuillage doux (Soft thresholding) pour la continuité du signal
        coeffs = [pywt.threshold(c, threshold, mode='soft') for c in coeffs]
        imfs[i] = pywt.waverec(coeffs, wavelet, mode='symmetric')

    # ⭐ RECONSTRUCTION EXACTE (Sans poids pour éviter le biais de -20%)
    return np.sum(imfs, axis=0)

# ============================================================
# 🟦 3 — PIPELINE DE TRAITEMENT PAR SITE (PARALLÈLE)
# ============================================================

def process_single_site(sid, sig_array):
    """Fonction de traitement isolée par site."""
    denoised = DENOISE_FUNCTION_SAFE(sig_array, adaptative_emd_wavelet_denoising_lstm)
    return sid, denoised

def run_denoising_pipeline(df, target_col="ET0", output_col="ET0_Denoised"):
    """
    Pipeline principal :
    - Groupement par site_id géographique
    - Parallélisation (8 jobs)
    - Fusion sécurisée par masque (évite les erreurs d'index)
    """
    # 1. Création de l'ID unique si absent
    if "site_id" not in df.columns:
        print("🆔 Création des Site IDs uniques...")
        df["site_id"] = df.groupby(["localite", "lat", "long"]).ngroup()
    
    # 2. Préparation des données par site
    groups = df.groupby("site_id")[target_col]
    tasks = [(sid, sig.to_numpy()) for sid, sig in groups]
    
    print(f"⚙️ Débruitage adaptatif sur {len(tasks)} sites...")
    
    # 3. Exécution parallèle
    results = Parallel(n_jobs=8, backend="loky")(
        delayed(process_single_site)(sid, sig) for sid, sig in tqdm(tasks)
    )

    # 4. Fusion robuste des résultats (Mapping direct)
    print("🔗 Fusion des données...")
    res_dict = dict(results)
    
    # Initialisation
    df[output_col] = np.nan
    
    # Assignation par masque (plus sûr que le tri ou map sur arrays)
    for sid, denoised_array in tqdm(res_dict.items(), desc="Assignation finale"):
        mask = df["site_id"] == sid
        # Double vérification de la longueur
        if len(denoised_array) == mask.sum():
            df.loc[mask, output_col] = denoised_array
        else:
            df.loc[mask, output_col] = _fix_length(denoised_array, mask.sum())

    return df

# ============================================================
# 🟩 4 — APPLICATION
# ============================================================

if __name__ == "__main__":
    # Vérification que df est chargé
    if 'df' in locals() and 'ET0' in df.columns:
        df = run_denoising_pipeline(df)
        print("🎉 Débruitage terminé. Biais corrigé, alignement 1:1 restauré.")
    else:
        print("⚠️ Erreur : DataFrame 'df' non trouvé ou colonne 'ET0' manquante.")
### Sauvegarde du dataset après débruitage
df.to_parquet("newTypeGendataDenoised.parquet", index=False)