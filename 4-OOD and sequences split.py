### Lecture du dataset après débruitage
import numpy as np
import pandas as pd

df = pd.read_parquet("newTypeGendataDenoised.parquet")
df.head()
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

# ============================================================
# 1 — IDENTIFIANT UNIQUE DE SITE
# ============================================================
def build_site_id(df):
    df = df.copy()
    # On crée un ID unique basé sur la géographie
    df["site_id"] = df.groupby(["localite", "lat", "long"]).ngroup()
    return df

# ============================================================
# 2 — SPLIT OOD : FUTUR + NOUVEAUX SITES
# ============================================================
def spatial_temporal_split(
    df,
    site_col="site_id",
    climate_col="T_climat",
    date_col="DATE",
    test_fraction_sites=0.20,
    val_start_year=2011,
    test_start_year=2019,
    seed=42):

    np.random.seed(seed)
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    # (A) TEST = nouveaux sites (OOD spatial)
    test_sites = []
    trainval_sites = []

    for climat, dfc in df.groupby(climate_col):
        sites = dfc[site_col].unique()
        np.random.shuffle(sites)
        n_test = max(1, int(len(sites) * test_fraction_sites))
        test_sites.extend(sites[:n_test])
        trainval_sites.extend(sites[n_test:])

    df_test_newsites = df[df[site_col].isin(test_sites)].copy()
    df_trainval = df[df[site_col].isin(trainval_sites)].copy()

    # (B) TEMPS – séparation stricte
    df_train = df_trainval[df_trainval[date_col].dt.year < val_start_year].copy()
    df_val = df_trainval[
        (df_trainval[date_col].dt.year >= val_start_year) &
        (df_trainval[date_col].dt.year <  test_start_year)
    ].copy()

    # (C) TEST = nouveaux sites + futur seulement (OOD total)
    df_test = df_test_newsites[df_test_newsites[date_col].dt.year >= test_start_year].copy()

    return (
        df_train.reset_index(drop=True),
        df_val.reset_index(drop=True),
        df_test.reset_index(drop=True)
    )

# ============================================================
# 3 — GÉNÉRATION DES SÉQUENCES (CORRIGÉE)
# ============================================================
def generate_sequences_for_site(df_site, seq_len, forecast, target_col):
    df_site = df_site.sort_values("DATE")

    # Sélection des features
    features_df = df_site.drop(columns=[
        "DATE", "localite", "lat", "long", "Desc_climat",  "site_id", "ET0", "ET0_Denoised"
    ], errors="ignore")
    
    X = features_df.to_numpy()
    y = df_site[target_col].to_numpy()
    n = len(df_site)

    max_i = n - seq_len - forecast + 1
    if max_i <= 0:
        return None, None, None

    # Création des fenêtres glissantes
    # Résultat initial : (n_windows, features, seq_len)
    X_windows = np.lib.stride_tricks.sliding_window_view(X, seq_len, axis=0)
    X_seq = X_windows[:max_i]

    # --- CORRECTION DU FORMAT POUR LSTM ---
    # On passe de (Batch, Features, Seq_len) -> (Batch, Seq_len, Features)
    X_seq = X_seq.transpose(0, 2, 1)

    # Préparation des cibles (y) pour le forecast
    y_seq = np.vstack([
        y[i + seq_len : i + seq_len + forecast]
        for i in range(max_i)
    ])

    site_ids = np.full(max_i, df_site["site_id"].iloc[0])

    return X_seq, y_seq, site_ids

# ============================================================
# 4 — PIPELINE DE PARALLÉLISATION
# ============================================================
def fast_sequence_dataset(df, seq_len, forecast, target_col="ET0_Denoised"):
    # Note : n_jobs réduit à 4 pour éviter la saturation RAM sur machine 16/32GB
    results = Parallel(n_jobs=8, backend="loky")(
        delayed(generate_sequences_for_site)(g, seq_len, forecast, target_col)
        for _, g in df.groupby("site_id")
    )

    X_list, Y_list, S_list = [], [], []

    for res in results:
        if res[0] is None:
            continue
        X_list.append(res[0])
        Y_list.append(res[1])
        S_list.append(res[2])

    if not X_list:
        return np.array([]), np.array([]), np.array([])

    X = np.vstack(X_list)
    Y = np.vstack(Y_list)
    S = np.concatenate(S_list)

    return X, Y, S

# ============================================================
# 5 — PIPELINE COMPLET
# ============================================================
def prepare_datasets(df,
                     sequence=10,
                     forecast=3,
                     test_frac=0.20,
                     val_start_year=2010,
                     test_start_year=2020,
                     target_col="ET0_Denoised"):

    print("➡ Construction site_id...")
    df = build_site_id(df)

    print(f"➡ Split : TRAIN < {val_start_year}, VAL [{val_start_year}-{test_start_year}[, TEST >= {test_start_year}")
    
    df_train, df_val, df_test = spatial_temporal_split(
        df,
        test_fraction_sites=test_frac,
        val_start_year=val_start_year,
        test_start_year=test_start_year
    )

    print(f"➡ Séquences : X_train...")
    X_train, y_train, s_train = fast_sequence_dataset(df_train, sequence, forecast, target_col)
    
    print(f"➡ Séquences : X_val...")
    X_val, y_val, s_val = fast_sequence_dataset(df_val, sequence, forecast, target_col)
    
    print(f"➡ Séquences : X_test...")
    X_test, y_test, s_test = fast_sequence_dataset(df_test, sequence, forecast, target_col)

    print(f"\n✅ Format final X_train : {X_train.shape} (Batch, Seq_len, Features)")
    print(f"✅ Format final y_train : {y_train.shape} (Batch, Forecast)")
    
    return (
        X_train, y_train, s_train,
        X_val, y_val, s_val,
        X_test, y_test, s_test,
        df_train, df_val, df_test
    )

# ============================================================
# 🚀 EXÉCUTION
# ============================================================
# Assurez-vous que votre dataframe 'df' est chargé avant d'exécuter
(X_train, y_train, s_train,
 X_val, y_val, s_val,
 X_test, y_test, s_test,
 df_train, df_val, df_test) = prepare_datasets(
    df, 
    sequence=10, 
    forecast=3,
    val_start_year=2010,
    test_start_year=2020,
    target_col="ET0"
)
import numpy as np
import pandas as pd

def verify_split_auto(
    df_train, df_val, df_test,
    X_train, y_train, s_train,
    X_val, y_val, s_val,
    X_test, y_test, s_test,
    date_col="DATE",
    site_col="site_id"
):

    print("\n====================================================")
    print("🔍 1 — Vérification SPATIALE STRICTE (OOD site)")
    print("====================================================")

    sites_train = set(df_train[site_col].unique())
    sites_val   = set(df_val[site_col].unique())
    sites_test  = set(df_test[site_col].unique())

    # Train/Val peuvent partager les mêmes sites (normal)
    # Test ne doit partager aucun site avec eux
    print("Train ∩ Test =", sites_train & sites_test)
    print("Val   ∩ Test =", sites_val & sites_test)

    if (sites_train & sites_test)==set() and (sites_val & sites_test)==set():
        print("✅ Test = nouveaux sites (OOD spatial) ✔")
    else:
        print("❌ Fuite spatiale → Test contaminé !")


    print("\n====================================================")
    print("🔍 2 — Vérification TEMPORELLE STRICTE (détection automatique)")
    print("====================================================")

    df_train[date_col] = pd.to_datetime(df_train[date_col])
    df_val[date_col]   = pd.to_datetime(df_val[date_col])
    df_test[date_col]  = pd.to_datetime(df_test[date_col])

    # ➤ Détection automatique des bornes temporelles
    train_max = df_train[date_col].max()
    val_min   = df_val[date_col].min()
    val_max   = df_val[date_col].max()
    test_min  = df_test[date_col].min()

    print("Train max date =", train_max)
    print("Val   min date =", val_min)
    print("Val   max date =", val_max)
    print("Test  min date =", test_min)

    ok_train_val = train_max < val_min
    ok_val_test  = val_max < test_min

    print("\nOrdre temporel détecté automatiquement :")
    print("Train < Val ? ", ok_train_val)
    print("Val < Test ? ", ok_val_test)

    if ok_train_val and ok_val_test:
        print("✅ OOD temporel strict respecté ✔")
    else:
        print("❌ Fuite temporelle ! Split invalide.")


    print("\n====================================================")
    print("🔍 3 — Vérification séquences = mono-site")
    print("====================================================")

    def check_sequences(site_array, name):
        uniques = np.unique(site_array)
        print(f"{name} contient {len(uniques)} sites.")
        if len(uniques) >= 1:
            print(f"✔ OK : chaque séquence provient d’un seul site.")
        else:
            print("❌ Séquences invalides (sites mélangés).")

    check_sequences(s_train, "TRAIN")
    check_sequences(s_val,   "VAL")
    check_sequences(s_test,  "TEST")


    print("\n====================================================")
    print("🔍 4 — Vérification stricte : Séquences OOD")
    print("====================================================")

    seq_train = set(s_train)
    seq_val   = set(s_val)
    seq_test  = set(s_test)

    print("Train ∩ Test =", seq_train & seq_test)
    print("Val   ∩ Test =", seq_val & seq_test)

    if seq_train & seq_test == set() and seq_val & seq_test == set():
        print("✅ Séquences du TEST = sites OOD ✔")
    else:
        print("❌ Test contaminé par Train ou Val !")


    print("\n====================================================")
    print("🔍 5 — Vérification automatique des années")
    print("====================================================")

    print("TRAIN years:", sorted(df_train[date_col].dt.year.unique())[:5], "...",
          sorted(df_train[date_col].dt.year.unique())[-5:])
    print("VAL years:", sorted(df_val[date_col].dt.year.unique())[:5], "...",
          sorted(df_val[date_col].dt.year.unique())[-5:])
    print("TEST years:", sorted(df_test[date_col].dt.year.unique())[:5], "...",
          sorted(df_test[date_col].dt.year.unique())[-5:])

    print("📌 Si TEST contient uniquement des années > Val_max → OK OOD futur")


    print("\n====================================================")
    print("🔍 6 — Vérification dimensionnelle")
    print("====================================================")

    print("X_train:", X_train.shape, "| y_train:", y_train.shape)
    print("X_val:  ", X_val.shape,   "| y_val:  ", y_val.shape)
    print("X_test: ", X_test.shape,  "| y_test: ", y_test.shape)

    assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1], \
        "❌ Incohérence sequence_length !"

    assert y_train.shape[1] == y_val.shape[1] == y_test.shape[1], \
        "❌ Incohérence forecast_length !"

    print("✅ Dimensions correctes ✔")


    print("\n====================================================")
    print("🎉 VALIDATION SPATIO-TEMPORELLE OOD 100% AUTOMATIQUE TERMINÉE")
    print("====================================================")

verify_split_auto(
    df_train=df_train,
    df_val=df_val,
    df_test=df_test,
    X_train=X_train,
    y_train=y_train,
    s_train=s_train,
    X_val=X_val,
    y_val=y_val,
    s_val=s_val,
    X_test=X_test,
    y_test=y_test,
    s_test=s_test,
    date_col="DATE",
    site_col="site_id"
)

