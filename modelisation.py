# Modélisation
## Procédure d'évaluation
import h5py
import numpy as np

def load_hdf5(filepath):
    """
    Charge un fichier HDF5 et retourne un dict {dataset_name: numpy_array}
    """
    datasets = {}

    with h5py.File(filepath, "r") as h5:
        for name in h5.keys():
            data = h5[name][()]

            # Conversion auto si bytes → string (cas dtype object encodé)
            if data.dtype.kind == 'S':  
                data = data.astype(str)

            datasets[name] = data

    print(f"📂 Fichier chargé : {filepath}")
    return datasets

### Chargement 
data = load_hdf5("newTypedataGenDenoised.h5")

X_train = data["X_train"]
y_train = data["y_train"]
X_val   = data["X_val"]
y_val   = data["y_val"]
X_test  = data["X_test"]
y_test  = data["y_test"]

s_train = data["s_train"]
s_val   = data["s_val"]
s_test  = data["s_test"]

print(X_train.shape, y_train.shape)

import tensorflow as tf
train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train)).batch(128).prefetch(tf.data.experimental.AUTOTUNE)
val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(128).prefetch(tf.data.experimental.AUTOTUNE)
models = []
tcv="TCV-"
deb = "EMD-WD-"
#deb = ""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
from tensorflow.keras.models import load_model
from tcn import TCN

# ==========================================================
# 1 — FONCTIONS DE PERTE ET MÉTRIQUES SÉRIALISABLES
# ==========================================================

@keras.utils.register_keras_serializable(package="Custom")
def smape_tf(y_true, y_pred):
    epsilon = tf.keras.backend.epsilon()
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    numerator = tf.abs(y_true - y_pred)
    denominator = (tf.abs(y_true) + tf.abs(y_pred)) + epsilon
    return 200 * tf.reduce_mean(numerator / denominator)

@keras.utils.register_keras_serializable(package="Custom")
def rmse_tf(y_true, y_pred):
    return tf.sqrt(tf.reduce_mean(tf.square(tf.cast(y_true, tf.float32) - tf.cast(y_pred, tf.float32))))

@keras.utils.register_keras_serializable(package="Custom")
def huber_loss(y_true, y_pred):
    delta = 1.0
    error = tf.cast(y_true, tf.float32) - tf.cast(y_pred, tf.float32)
    is_small_error = tf.abs(error) <= delta
    return tf.reduce_mean(tf.where(is_small_error, 0.5 * tf.square(error), delta * (tf.abs(error) - 0.5 * delta)))

@keras.utils.register_keras_serializable(package="Custom")
def horizon_weighted_mse(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    # Poids : plus d'importance au Jour 1 (0.9) qu'aux jours suivants
    weights = tf.constant([0.9, 0.05, 0.05], dtype=tf.float32)
    sq_errors = tf.square(y_true - y_pred) # [Batch, 3]
    weighted_errors = sq_errors * weights # Broadcasting sur le batch
    return tf.reduce_mean(weighted_errors)

@keras.utils.register_keras_serializable(package="Custom")
def mse_day1(y_true, y_pred):
    return tf.reduce_mean(tf.square(tf.cast(y_true, tf.float32)[:, 0] - tf.cast(y_pred, tf.float32)[:, 0]))

@keras.utils.register_keras_serializable(package="Custom")
def mse_day2(y_true, y_pred):
    return tf.reduce_mean(tf.square(tf.cast(y_true, tf.float32)[:, 1] - tf.cast(y_pred, tf.float32)[:, 1]))

@keras.utils.register_keras_serializable(package="Custom")
def mse_day3(y_true, y_pred):
    return tf.reduce_mean(tf.square(tf.cast(y_true, tf.float32)[:, 2] - tf.cast(y_pred, tf.float32)[:, 2]))

# ==========================================================
# 2 — WRAPPER TCN SÉRIALISABLE (Keras 3)
# ==========================================================

@keras.utils.register_keras_serializable(package="Custom")
class TCNLayer(TCN):
    """Wrapper complet pour le TCN avec gestion de la configuration"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def get_config(self):
        # Récupère la config de la classe parente TCN
        config = super().get_config()
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)

# ==========================================================
# 3 — FONCTION D'ENTRAÎNEMENT ET ÉVALUATION
# ==========================================================

def evaluation(model, nom, train_dataset=train_dataset, val_dataset=val_dataset):
    """Lance l'entraînement avec sauvegarde automatique"""
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=f'Gen/{nom}_best_model.keras', 
        save_best_only=True, 
        monitor='val_loss', 
        mode='min'
    )
    
    log_dir = f"logs/fit/Gen/{nom}_" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
    
    history = model.fit(
        train_dataset, 
        epochs=15, 
        validation_data=val_dataset, 
        verbose=1, 
        callbacks=[tensorboard_callback, checkpoint_callback]
    )
    return history

def load_custom_model(path):
    """Charge le modèle en injectant les objets personnalisés"""
    return load_model(path, custom_objects={
        "smape_tf": smape_tf,
        "rmse_tf": rmse_tf,
        "huber_loss": huber_loss,
        "horizon_weighted_mse": horizon_weighted_mse,
        "mse_day1": mse_day1,
        "mse_day2": mse_day2,
        "mse_day3": mse_day3,
        "TCNLayer": TCNLayer
    })

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Lambda, Normalization
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.optimizers import AdamW
import numpy as np
import datetime

# ==========================================================
# 1 — CLASSE DE PRÉTRAITEMENT (SÉRIALISABLE)
# ==========================================================
@keras.utils.register_keras_serializable(package="Custom")
class PreprocessingLayer(tf.keras.layers.Layer):
    def __init__(self, mean, variance, one_hot_depth, **kwargs):
        super().__init__(**kwargs)
        self.one_hot_depth = one_hot_depth
        # On stocke les stats sous forme de constantes TensorFlow
        self.mean = tf.constant(mean, dtype=tf.float32)
        self.variance = tf.constant(variance, dtype=tf.float32)
        # On calcule l'écart-type une seule fois (avec epsilon pour éviter div par zero)
        self.std = tf.sqrt(self.variance + tf.keras.backend.epsilon())

    def call(self, x):
        # 1. Normalisation manuelle (0 à 3) : (x - mean) / std
        # On slice les 4 premières colonnes
        numeric_part = x[:, :, :4]
        normalized_numeric = (numeric_part - self.mean) / self.std
        
        # 2. One-hot sur la colonne 4
        categorical = tf.cast(x[:, :, 4], tf.int32)
        categorical_one_hot = tf.one_hot(categorical, depth=self.one_hot_depth)
        
        # 3. Colonnes 5+ intactes
        temporal_part = x[:, :, 5:]
        
        # 4. Fusion
        return tf.concat([normalized_numeric, categorical_one_hot, temporal_part], axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update({
            "mean": self.mean.numpy().tolist(),
            "variance": self.variance.numpy().tolist(),
            "one_hot_depth": self.one_hot_depth,
        })
        return config
    
# ==========================================================
# 2 — PRÉPARATION DES STATS
# ==========================================================
ONE_HOT_DEPTH = int(np.max(X_train[:, :, 4])) + 1
print("One-hot depth:", ONE_HOT_DEPTH)

normalizer = Normalization()
normalizer.adapt(X_train[:, :, :4])
# On extrait les valeurs pour les figer dans le modèle
mean_vals = normalizer.mean.numpy()
var_vals = normalizer.variance.numpy()

def train_and_append(model_instance, base_name):
    # 1 — COMPILATION (selon tes paramètres)
    model_instance.compile(
        optimizer=AdamW(learning_rate=0.0001, weight_decay=1e-3),
        loss=tf.keras.losses.LogCosh(),
        metrics=["mean_squared_error", "mean_absolute_error", smape_tf]
    )

    # 2 — GÉNÉRATION DU NOM
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    nom = tcv + deb + base_name + "-" + timestamp

    # 3 — ÉVALUATION (Appel de ta fonction existante)
    evaluation(model_instance, nom)

    # 5 — CHARGEMENT ET AJOUT À LA LISTE
    # Utilise le chemin 'Gen/' comme dans ton script
    loaded = load_model(
        f'Gen/{nom}_best_model.keras',
        custom_objects={
            'smape_tf': smape_tf, 
            'PreprocessingLayer': PreprocessingLayer,
            'TCN': TCN
        }
    )
    
    models.append((nom, loaded))
    print(f"✅ Modèle {nom} entraîné, sauvegardé et ajouté à la liste 'models'.")
#### MLP + LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, LSTM, Dropout

# On définit l'architecture dans une variable ou une fonction
m1 = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),
    
    # Ta couche personnalisée pour le prétraitement
    PreprocessingLayer(mean=mean_vals, variance=var_vals, one_hot_depth=ONE_HOT_DEPTH),
    
    Dense(128, activation="gelu"),
    LSTM(50, return_sequences=False),
    Dropout(0.15),
    Dense(50, activation="gelu"),
    Dense(y_train.shape[1]) # Sortie de dimension 3 (J+1, J+2, J+3)
])

# Appel de la fonction définie précédemment
# Elle va compiler, entraîner (LogCosh), évaluer et ajouter à ta liste 'models'
train_and_append(m1, "MLP-LSTM")
#### MLP + BiLSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Bidirectional, LSTM, Dropout

# 1. Définition de l'architecture
# On utilise une nouvelle variable pour ne pas écraser le modèle précédent
m2 = Sequential([
    # Entrée
    Input(shape=(X_train.shape[1], X_train.shape[2])),
    
    # Prétraitement (Couche personnalisée)
    PreprocessingLayer(mean=mean_vals, variance=var_vals, one_hot_depth=ONE_HOT_DEPTH),
    
    # Corps du modèle hybride
    Dense(128, activation="gelu"),
    Bidirectional(LSTM(50, return_sequences=False)),
    Dropout(0.15),
    Dense(50, activation="gelu"),
    
    # Sortie (Horizon 3 jours)
    Dense(y_train.shape[1])
])

# 2. Appel de la fonction pour compilation, entraînement et sauvegarde
# Le nom de base sera nettoyé automatiquement lors de l'affichage plus tard
train_and_append(m2, "MLP-BiLSTM")
#### CNN-BiLSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv1D, Bidirectional, LSTM, Dropout, Dense

# 1. Définition de l'architecture hybride
m3 = Sequential([
    # Entrée
    Input(shape=(X_train.shape[1], X_train.shape[2])),
    
    # Prétraitement (Couche personnalisée sérialisable)
    PreprocessingLayer(mean=mean_vals, variance=var_vals, one_hot_depth=ONE_HOT_DEPTH),
    
    # Extraction de motifs locaux via CNN
    Conv1D(filters=128, kernel_size=3, activation='gelu', padding='same'),
    
    # Analyse des dépendances long-terme via BiLSTM
    Bidirectional(LSTM(50, return_sequences=False)),
    
    Dropout(0.15),
    Dense(50, activation="gelu"),
    
    # Sortie finale (Horizon J+1, J+2, J+3)
    Dense(y_train.shape[1])
])

# 2. Appel de la fonction standardisée
# Cette ligne gère la compilation (LogCosh), l'entraînement, l'évaluation et l'ajout à 'models'
train_and_append(m3, "CNN-BiLSTM")
#### MLP-TCN
from tcn import TCN as TCNLayer # Import spécifique pour éviter les conflits
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# 1. Définition du modèle via l'API Fonctionnelle
inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))

# Prétraitement fixe
x = PreprocessingLayer(mean=mean_vals, variance=var_vals, one_hot_depth=ONE_HOT_DEPTH)(inputs)

# MLP Initial
x = Dense(128, activation="gelu")(x)

# Bloc TCN 
# Note : padding='causal' est crucial pour ne pas "tricher" sur le futur
x = TCNLayer(
    nb_filters=64,
    kernel_size=3,
    dilations=[1, 2, 4],
    dropout_rate=0.05,
    padding='causal',
    activation='gelu',
    return_sequences=False
)(x)

# MLP Final avec régularisation L2 pour éviter le surapprentissage
x = Dense(64, activation="gelu", kernel_regularizer=tf.keras.regularizers.l2(0.05))(x)

# Sortie (Horizon J+1, J+2, J+3)
outputs = Dense(y_train.shape[1])(x)

# Création de l'instance
m4 = Model(inputs=inputs, outputs=outputs)

# 2. Appel de la fonction standardisée
train_and_append(m4, "MLP-TCN")
### TCN-BiLSTM
from tcn import TCN as TCNLayer
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Bidirectional, LSTM, Dropout

# 1. Définition du modèle (Functional API)
inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))

# Prétraitement fixe
x = PreprocessingLayer(mean=mean_vals, variance=var_vals, one_hot_depth=ONE_HOT_DEPTH)(inputs)

# MLP initial
x = Dense(128, activation="gelu")(x)

# TCN (return_sequences=True pour alimenter le BiLSTM)
x = TCNLayer(
    nb_filters=64,
    kernel_size=3,
    dilations=[1, 2, 4],
    dropout_rate=0.05,
    padding='causal',
    activation='gelu',
    return_sequences=True  
)(x)

# Bidirectional LSTM (interprétation de la séquence raffinée par le TCN)
x = Bidirectional(LSTM(64, return_sequences=False))(x)

# MLP final avec régularisation L2
x = Dense(64, activation="gelu", kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)

# Sortie (Horizon J+1, J+2, J+3)
outputs = Dense(y_train.shape[1])(x)

# Création de l'instance
m5 = Model(inputs=inputs, outputs=outputs)

# 2. Appel de la fonction standardisée (Compile, Train, Save, Append)
# J'ajoute 'TCNLayer' aux objets personnalisés dans ta fonction train_and_append 
# si ce n'est pas déjà fait.
train_and_append(m5, "TCN-BiLSTM")

#### Résultats
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import string
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import re

def modelResult(model_list):
    results = []

    for nom, model in model_list:
        # 1. Utilisation d'un gros batch pour la vitesse (VRAM RTX)
        pred = model.predict(X_test, batch_size=4096)

        # 2. Flatten une seule fois pour économiser les calculs
        y_true_flat = y_test.flatten()
        y_pred_flat = pred.flatten()

        # 📏 Calcul des métriques
        r2 = r2_score(y_true=y_true_flat, y_pred=y_pred_flat)
        rmse = np.sqrt(mean_squared_error(y_true=y_true_flat, y_pred=y_pred_flat))
        smape = smape_tf(y_true=y_true_flat, y_pred=y_pred_flat)
        mae = mean_absolute_error(y_true_flat, y_pred_flat)
        mse = mean_squared_error(y_true_flat, y_pred_flat)

        results.append({
            "Modèle": nom,
            "R²": round(float(r2), 4),
            "RMSE": round(float(rmse), 4),
            "SMAPE": round(float(smape.numpy() if hasattr(smape, 'numpy') else smape), 2),
            "MAE": round(float(mae), 4),
            "MSE": round(float(mse), 4)
        })

    df_results = pd.DataFrame(results)
    display(df_results)
    return df_results

import matplotlib.gridspec as gridspec

def showPerfScatter(model_list):
    n_models = len(model_list)
    fig = plt.figure(figsize=(18, 11)) 
    
    # Grille de 2 lignes et 6 colonnes pour le centrage
    gs = gridspec.GridSpec(2, 6, figure=fig)
    
    y_true = y_test.flatten()
    limit = y_true.max()

    for i, (full_name, model) in enumerate(model_list):
        # --- NETTOYAGE DU NOM ---
        # On cherche le premier chiffre qui ressemble à une année (2025) 
        # ou on coupe simplement avant le premier tiret suivi d'un chiffre.
        clean_name = re.split(r'-\d{4}', full_name)[0]
        # On enlève aussi les éventuels tirets traînants
        clean_name = clean_name.rstrip('-')
        
        # Positionnement des subplots
        if i < 3:
            ax = fig.add_subplot(gs[0, i*2 : (i*2)+2])
        else:
            start_col = 1 if i == 3 else 3
            ax = fig.add_subplot(gs[1, start_col : start_col+2])
        
        # Prédiction
        y_pred = model.predict(X_test, batch_size=4096).flatten()
        
        # Hexbin
        hb = ax.hexbin(y_true, y_pred, gridsize=60, cmap='viridis', mincnt=1, bins='log')
        
        # Diagonale
        ax.plot([0, limit], [0, limit], linestyle="--", color="red", alpha=0.6, label="Idéal")
        
        # Mise en forme avec le nom propre
        ax.set_title(clean_name, fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel("Réel ET0 (mm/day)")
        ax.set_ylabel("Prédit ET0 (mm/day)")
        
        cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label('log10(count)', fontsize=9)
        ax.grid(True, alpha=0.15)

    plt.tight_layout(pad=3.0)
    plt.show()

def showPerfPlot(models, n_samples=1000):
    # 5. On ne trace qu'un échantillon (ex: les 100 derniers jours)
    # sinon le graphique sera illisible (trop de lignes bleues/rouges)
    n_models = len(models)
    n_steps = y_test.shape[1]
    letters = list(string.ascii_lowercase)
    
    fig, axes = plt.subplots(n_models, n_steps, figsize=(15, 4 * n_models))
    axes = np.atleast_2d(axes)
    
    # On prend une tranche de données (les 100 derniers points du set de test)
    X_slice = X_test[-n_samples:]
    y_slice = y_test[-n_samples:]

    for i, (name, model) in enumerate(models):
        y_pred = model.predict(X_slice, batch_size=n_samples)
    
        for j in range(n_steps):
            ax = axes[i, j]
            ax.plot(y_slice[:, j], label="Réel", color='blue', alpha=0.7)
            ax.plot(y_pred[:, j], label="Prédit", color='red', linestyle="--", alpha=0.8)
    
            if i == n_models - 1: ax.set_xlabel("Échantillons (Temps)")
            if j == 0: ax.set_ylabel("ET0 (mm/day)")
            ax.set_title(f"Horizon J+{j+1}", fontsize=10)
            ax.grid(True, alpha=0.2)
    
    for i in range(n_models):
        axes[i, 1].set_title(f"({letters[i]}) {models[i][0]}", fontweight='bold')
    
    plt.tight_layout()
    plt.show()
import glob
import os
from tensorflow.keras.models import load_model

# 1. Définir les préfixes de tes modèles
prefixes = [
    tcv + deb + "MLP-LSTM",
    tcv + deb + "MLP-BiLSTM",
    tcv + deb + "CNN-BiLSTM",
    tcv + deb + "MLP-TCN",
    tcv + deb + "TCN-BiLSTM"
]

global_models = []

for prefix in prefixes:
    # Chercher tous les fichiers correspondants au préfixe dans le dossier Gen/
    files = glob.glob(f"Gen/{prefix}*_best_model.keras")
    
    if not files:
        print(f"⚠️ Aucun fichier trouvé pour {prefix}")
        continue

    # 2. Trier par date de modification et prendre le plus récent
    latest_file = max(files, key=os.path.getmtime)
    nom = latest_file.split("/")[-1].replace("_best_model.keras", "")
    
    print(f"🔄 Chargement du plus récent : {latest_file}")

    # 3. Chargement avec les custom_objects
    model = load_model(
        latest_file,
        custom_objects={
            "smape_tf": smape_tf,
            "TCN": TCN,
            "TCNLayer": TCNLayer,
            "PreprocessingLayer": PreprocessingLayer
        }
    )

    global_models.append((nom, model))

# 4. Lancer les diagnostics
if global_models:
    df_global = modelResult(model_list=global_models)
showPerfScatter(global_models)
showPerfPlot(global_models)