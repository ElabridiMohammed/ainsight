# SAQIA.AI — Backend API v2.0

## Guide d'installation rapide

### 1. Prérequis
- Python 3.10+
- pip

### 2. Installation

```bash
cd saqia_backend
pip install -r requirements.txt
```

### 3. Lancement

```bash
python api.py
```

Le serveur démarre sur `http://0.0.0.0:5000`.

---

## Structure du dossier

```
saqia_backend/
├── api.py                  ← API Flask (fichier unique, tout inclus)
├── requirements.txt        ← Dépendances Python
├── README.md               ← Ce fichier
├── models/
│   ├── rf_final_v2.joblib      ← Random Forest (500 arbres, 11 features)
│   ├── gb_final_v2.joblib      ← Gradient Boosting (backup)
│   └── feature_cols_v2.joblib  ← Liste des 11 features
└── data/
    └── dataset_saqia_v2.csv    ← 300 points de référence (interpolation)
```

---

## Endpoints API

### `POST /predict`

**URL** : `http://<IP>:5000/predict`

**Request body** (JSON) :
```json
{
  "latitude": 31.43,
  "longitude": -8.07,
  "profondeur": 30,
  "culture": "olivier"
}
```

| Champ | Type | Requis | Description |
|-------|------|--------|-------------|
| `latitude` | float | ✅ | Latitude GPS (30.5 à 32.5) |
| `longitude` | float | ✅ | Longitude GPS (-10.0 à -7.0) |
| `profondeur` | float | ❌ | Profondeur du puits en mètres (défaut: 30) |
| `culture` | string | ❌ | Culture choisie (défaut: "olivier") |

**Cultures disponibles** : `olivier`, `tomate`, `agrumes`, `pasteque`, `ble`, `luzerne`, `palmier`, `mais`

**Response** (JSON) :
```json
{
  "ce": 2.45,
  "ce_krigeage": 2.30,
  "ce_rf": 2.55,
  "poids_krigeage": 35.2,
  "poids_rf": 64.8,
  "ci_lower": 1.82,
  "ci_upper": 3.08,
  "color": "#FF9800",
  "level": "moderate",
  "verdict_fr": "Salinité modérée — attention",
  "verdict_ar": "لما متوسطة ⚠️",
  "culture_selected": {
    "key": "olivier",
    "nom_fr": "Olivier",
    "nom_ar": "زيتون",
    "seuil": 3.1,
    "compatible": true
  },
  "cultures": [
    {
      "key": "ble",
      "nom_fr": "Blé",
      "nom_ar": "القمح",
      "icon": "🌾",
      "seuil": 4.0,
      "compatible": true
    }
  ],
  "factors": [
    {
      "nom_fr": "Proximité sebkha",
      "nom_ar": "السبخة",
      "shap": 0.823,
      "direction": "up",
      "value": 5.20
    }
  ],
  "darija_text": "⚠️ لما ديال البير متوسطة. CE = 2.5\nعلاش؟\n  1. ⬆ السبخة كتزيد الملح\n...",
  "features": {
    "altitude": 450.0,
    "dist_sebkha": 8.0,
    "pluvio": 230.0,
    "ndvi": 0.200,
    "grace": -6.0
  },
  "elapsed_ms": 150.0,
  "latitude": 31.43,
  "longitude": -8.07
}
```

---

### `GET /health`

```json
{
  "status": "ok",
  "model": "SAQIA.AI v2.0",
  "n_features": 11,
  "n_reference_points": 300,
  "best_model": "Random Forest (R²=0.304, MAE=0.696)"
}
```

---

### `GET /cultures`

Retourne la liste des 8 cultures avec seuils CE.

---

## Connexion depuis l'app Android

| Contexte | Base URL |
|----------|----------|
| Émulateur Android Studio | `http://10.0.2.2:5000` |
| Téléphone même WiFi | `http://<IP_PC>:5000` |
| Téléphone USB (adb reverse) | `http://127.0.0.1:5000` |

Pour `adb reverse` :
```bash
adb reverse tcp:5000 tcp:5000
```

---

## Modèle

- **Algorithme** : Random Forest (500 arbres, max_depth=10) + Krigeage Ordinaire
- **Fusion** : Variance inverse (pondération automatique)
- **11 features** : altitude, pluviométrie, température, ETP, distances (sebkha/côte/Marrakech), profondeur, lithologie, NDVI, GRACE-FO
- **Entraîné sur** : 300 points région Marrakech-Safi (23 réels ABHT + 277 augmentés)
- **Performance** : MAE = 0.696 dS/m, R² = 0.304 (Spatial CV, 8km buffer)
- **Explicabilité** : SHAP TreeExplainer (top 3 facteurs dans chaque réponse)

---

## Équipe CI2A — RamadanIA 2026
