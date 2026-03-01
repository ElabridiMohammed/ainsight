# SAQIA.AI — Guide d'intégration Backend ↔ App Android

## Le dossier backend

```
saqia_backend/
├── api.py                  ← Tout le backend en 1 seul fichier Python
├── requirements.txt        ← Dépendances
├── README.md               ← Doc complète
├── models/
│   ├── rf_final_v2.joblib      ← Modèle Random Forest (500 arbres)
│   ├── gb_final_v2.joblib      ← Gradient Boosting (backup)
│   └── feature_cols_v2.joblib
└── data/
    └── dataset_saqia_v2.csv    ← 300 points de référence
```

## Installation (2 commandes)

```bash
cd saqia_backend
pip install -r requirements.txt
python api.py
```

Le serveur démarre sur `http://0.0.0.0:5000`. Tu verras un message avec l'IP locale.

## Connexion avec l'app Android

Le contrat API est **100% compatible** avec ce qui est dans `ApiClient.kt` / `Models.kt`. Rien à modifier côté Kotlin.

| Situation | BASE_URL dans ApiClient.kt |
|-----------|---------------------------|
| Émulateur Android Studio | `http://10.0.2.2:5000/` (déjà configuré) |
| Téléphone physique même WiFi | `http://<IP_DU_PC>:5000/` (lance `ipconfig` pour trouver l'IP) |
| Téléphone USB | Fais `adb reverse tcp:5000 tcp:5000` puis utilise `http://127.0.0.1:5000/` |

## Le endpoint principal : POST /predict

**Request** (ce que l'app envoie déjà) :

```json
{
  "latitude": 31.43,
  "longitude": -8.07,
  "profondeur": 30,
  "culture": "olivier"
}
```

**Response** (ce que le serveur retourne) :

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
      "value": 5.2
    }
  ],
  "darija_text": "⚠️ لما ديال البير متوسطة...",
  "features": {
    "altitude": 450,
    "dist_sebkha": 8.0,
    "pluvio": 230,
    "ndvi": 0.200,
    "grace": -6.0
  },
  "elapsed_ms": 150,
  "latitude": 31.43,
  "longitude": -8.07
}
```

**Tous les champs JSON matchent exactement les `@SerializedName` dans `Models.kt`** — `PredictionResponse`, `CultureResult`, `CropResult`, `Factor`, `Features`. Aucune modification nécessaire côté data classes.

## Autres endpoints

- `GET /health` → `{ "status": "ok", "model": "SAQIA.AI v2.0", ... }` (pour vérifier que ça tourne)
- `GET /cultures` → liste des 8 cultures avec seuils

## Test rapide avant de lancer l'app

Une fois `python api.py` lancé, teste dans un terminal :

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"latitude\": 31.5, \"longitude\": -8.2, \"profondeur\": 25, \"culture\": \"olivier\"}"
```

Si tu reçois un JSON avec `"ce": ...`, le backend fonctionne.

## Zone couverte

Le modèle couvre la région **Marrakech-Safi** (lat 30.5–32.5, lon -10.0 à -7.0). Tout point hors de cette zone retourne une erreur 400.

## En résumé

1. `pip install -r requirements.txt`
2. `python api.py`
3. Lance l'app Android → ça marche directement, pas de modif côté Kotlin
