"""
SAQIA.AI — API Flask v2.0 pour l'application mobile
=====================================================
Modèles : Random Forest v2 (11 features) + Krigeage Ordinaire
Dataset : dataset_saqia_v2.csv (300 points Marrakech-Safi)

Endpoints :
  POST /predict   → prédiction CE + explication SHAP + recommandations
  GET  /health    → health check
  GET  /cultures  → liste des cultures disponibles

Lancement :
  python api.py
  → http://0.0.0.0:5000
"""

import sys
import time
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import shap
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from scipy.spatial.distance import cdist
from pykrige.ok import OrdinaryKriging
import warnings

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════

import os as _os
BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"  # React build output
DATA_PATH = BASE_DIR / "data" / "dataset_saqia_v2.csv"
HGB_MODEL_PATH = BASE_DIR / "models" / "hgb_final_v3.joblib"
RF_MODEL_PATH = BASE_DIR / "models" / "rf_final_v3.joblib"
FEATURE_COLS_PATH = BASE_DIR / "models" / "feature_cols_v3.joblib"

# 11 features de base (interpolées par IDW)
BASE_FEATURES = [
    "altitude_m", "pluvio_mm_an", "temp_moy_C", "etp_mm_an",
    "dist_sebkha_km", "dist_cote_km", "dist_marrakech_km",
    "profondeur_m", "lithologie", "ndvi", "grace_cm",
]

# 26 features totales (11 base + 15 engineered) — chargées depuis joblib
FEATURE_COLS = joblib.load(FEATURE_COLS_PATH)

# Noms lisibles pour SHAP → réponse API
FEATURE_NAMES_FR = {
    "altitude_m":         "Altitude (m)",
    "pluvio_mm_an":       "Pluviométrie (mm/an)",
    "temp_moy_C":         "Température (°C)",
    "etp_mm_an":          "ETP (mm/an)",
    "dist_sebkha_km":     "Distance sebkha (km)",
    "dist_cote_km":       "Distance côte (km)",
    "dist_marrakech_km":  "Distance Marrakech (km)",
    "profondeur_m":       "Profondeur (m)",
    "lithologie":         "Lithologie",
    "ndvi":               "NDVI",
    "grace_cm":           "GRACE-FO (cm)",
    "exp_sebkha":         "Effet sebkha (exp)",
    "exp_cote":           "Effet côte (exp)",
    "exp_profondeur":     "Effet profondeur (exp)",
    "aridite":            "Indice d'aridité",
    "bilan_hydrique":     "Bilan hydrique",
    "risque_sebkha_prof": "Risque sebkha×profondeur",
    "alt_sur_prof":       "Altitude/Profondeur",
    "inv_dist_sebkha":    "Proximité sebkha (inv)",
    "grace_x_prof":       "GRACE×Profondeur",
    "altitude_m_n":       "Altitude (normalisée)",
    "pluvio_mm_an_n":     "Pluviométrie (norm.)",
    "temp_moy_C_n":       "Température (norm.)",
    "etp_mm_an_n":        "ETP (norm.)",
    "ndvi_n":             "NDVI (norm.)",
    "grace_cm_n":         "GRACE-FO (norm.)",
}

# Traductions Darija
DARIJA_MAP = {
    "Distance sebkha (km)":     {"fr": "Proximité sebkha",    "ar": "السبخة"},
    "Distance côte (km)":       {"fr": "Proximité côte",      "ar": "البحر"},
    "Distance Marrakech (km)":  {"fr": "Distance Marrakech",  "ar": "مراكش"},
    "Pluviométrie (mm/an)":     {"fr": "Pluviométrie",        "ar": "الشتا"},
    "Température (°C)":         {"fr": "Température",          "ar": "الحرارة"},
    "ETP (mm/an)":              {"fr": "Évapotranspiration",   "ar": "التبخر"},
    "Altitude (m)":             {"fr": "Altitude",             "ar": "العلو"},
    "Profondeur (m)":           {"fr": "Profondeur puits",     "ar": "عمق البير"},
    "NDVI":                     {"fr": "Végétation (NDVI)",    "ar": "الخضرة"},
    "GRACE-FO (cm)":            {"fr": "Nappe phréatique",     "ar": "لما الجوفية"},
    "Lithologie":               {"fr": "Type de sol",          "ar": "التربة"},
}

# Seuils cultures (CE max dS/m) — référence FAO
CULTURES = {
    "olivier":   {"seuil": 3.1, "nom_fr": "Olivier",   "nom_ar": "زيتون",    "icon": "🫒"},
    "tomate":    {"seuil": 2.5, "nom_fr": "Tomate",    "nom_ar": "طماطم",    "icon": "🍅"},
    "agrumes":   {"seuil": 1.7, "nom_fr": "Agrumes",   "nom_ar": "لبرتقال",  "icon": "🍊"},
    "pasteque":  {"seuil": 2.0, "nom_fr": "Pastèque",  "nom_ar": "دلاح",     "icon": "🍉"},
    "ble":       {"seuil": 4.0, "nom_fr": "Blé",       "nom_ar": "القمح",    "icon": "🌾"},
    "luzerne":   {"seuil": 2.0, "nom_fr": "Luzerne",   "nom_ar": "الفصة",    "icon": "🌿"},
    "palmier":   {"seuil": 4.0, "nom_fr": "Palmier",   "nom_ar": "النخل",    "icon": "🌴"},
    "mais":      {"seuil": 1.7, "nom_fr": "Maïs",      "nom_ar": "الدرا",    "icon": "🌽"},
}

# Zone valide : Marrakech-Safi élargie
LAT_MIN, LAT_MAX = 30.5, 32.5
LON_MIN, LON_MAX = -10.0, -7.0

# Demo users for hackathon
DEMO_USERS = [
    {"name": "محمد",   "phone": "0600000001", "role": "farmer",  "zone": "Haouz"},
    {"name": "فاطمة",  "phone": "0600000002", "role": "farmer",  "zone": "Mejjate"},
    {"name": "أحمد",   "phone": "0600000003", "role": "engineer", "zone": "Chichaoua"},
    {"name": "عائشة",  "phone": "0600000004", "role": "farmer",  "zone": "Haouz"},
    {"name": "Demo",   "phone": "1234",       "role": "admin",   "zone": "Haouz"},
]


# ═══════════════════════════════════════════════════════════
#  CHARGEMENT AU DÉMARRAGE
# ═══════════════════════════════════════════════════════════

print("=" * 55)
print("  SAQIA.AI — Chargement des modèles v3.0 ...")
print("=" * 55)

# 1) Dataset de référence (pour interpolation IDW)
df_ref = pd.read_csv(DATA_PATH)
print(f"  ✅ Dataset     : {len(df_ref)} points chargés")

# 2) HGB v3 (meilleur modèle)
hgb_model = joblib.load(HGB_MODEL_PATH)
print(f"  ✅ HGB v3      : {len(FEATURE_COLS)} features")

# 3) RF v3 (pour SHAP TreeExplainer)
rf_model = joblib.load(RF_MODEL_PATH)
print(f"  ✅ RF v3       : {rf_model.n_estimators} arbres (SHAP)")

# 4) SHAP Explainer (on RF pour TreeExplainer)
shap_explainer = shap.TreeExplainer(rf_model)
print(f"  ✅ SHAP Explainer initialisé")

# 4) Krigeage Ordinaire (sur les données de référence)
ok_model = OrdinaryKriging(
    df_ref["longitude"].values,
    df_ref["latitude"].values,
    df_ref["CE_dSm"].values,
    variogram_model="spherical",
    nlags=15,
    verbose=False,
    enable_plotting=False,
)
print(f"  ✅ Krigeage     : variogramme sphérique ajusté")

# Pré-calcul : coordonnées et features de base pour IDW rapide
REF_COORDS = df_ref[["latitude", "longitude"]].values
REF_FEATURES = df_ref[BASE_FEATURES].values

print(f"\n  🚀 API v3.0 prête ! ({len(FEATURE_COLS)} features)\n")


def engineer_features(features: dict) -> dict:
    """
    Ajoute les 15 features dérivées à partir des 11 features de base.
    Reproduit exactement la logique de train_v3.py.
    """
    f = features.copy()

    # Transformations exponentielles
    f['exp_sebkha'] = np.exp(-f['dist_sebkha_km'] / 8)
    f['exp_cote'] = np.exp(-f['dist_cote_km'] / 25)
    f['exp_profondeur'] = np.exp(-f['profondeur_m'] / 25)

    # Interactions physiques
    f['aridite'] = f['etp_mm_an'] / (f['pluvio_mm_an'] + 1)
    f['bilan_hydrique'] = f['pluvio_mm_an'] - f['etp_mm_an']
    f['risque_sebkha_prof'] = f['exp_sebkha'] * f['exp_profondeur']
    f['alt_sur_prof'] = f['altitude_m'] / (f['profondeur_m'] + 1)
    f['inv_dist_sebkha'] = 1.0 / (f['dist_sebkha_km'] + 0.5)
    f['grace_x_prof'] = f['grace_cm'] * f['exp_profondeur']

    # Features normalisées (min/max sur dataset de référence)
    for col in ['altitude_m', 'pluvio_mm_an', 'temp_moy_C', 'etp_mm_an', 'ndvi', 'grace_cm']:
        vals = df_ref[col].values
        vmin, vmax = vals.min(), vals.max()
        if vmax > vmin:
            f[f'{col}_n'] = (f[col] - vmin) / (vmax - vmin)
        else:
            f[f'{col}_n'] = 0.0

    return f


# ═══════════════════════════════════════════════════════════
#  FONCTIONS UTILITAIRES
# ═══════════════════════════════════════════════════════════

def idw_interpolate(lat: float, lon: float, profondeur: float) -> dict:
    """
    Interpole les 11 features pour un point (lat, lon) à partir
    des 5 voisins les plus proches (Inverse Distance Weighting).
    La profondeur est fournie par l'utilisateur.
    """
    point = np.array([[lat, lon]])
    distances = cdist(point, REF_COORDS)[0]  # km approx (degrés)

    # 5 plus proches voisins
    k = min(5, len(distances))
    nearest_idx = np.argsort(distances)[:k]
    nearest_dists = distances[nearest_idx]
    nearest_features = REF_FEATURES[nearest_idx]

    # Poids IDW
    weights = 1.0 / (nearest_dists + 1e-6)
    weights /= weights.sum()

    # Moyenne pondérée pour chaque feature de base
    interpolated = np.average(nearest_features, axis=0, weights=weights)
    features = dict(zip(BASE_FEATURES, interpolated))

    # Override : profondeur fournie par l'utilisateur
    features["profondeur_m"] = profondeur

    # Lithologie : mode des voisins (catégorielle)
    litho_neighbors = df_ref.iloc[nearest_idx]["lithologie"].values
    features["lithologie"] = float(np.bincount(litho_neighbors.astype(int)).argmax())

    return features


def predict_hgb(features: dict) -> tuple:
    """Prédit CE via HGB v3 + incertitude estimée."""
    X = np.array([[features[col] for col in FEATURE_COLS]])
    ce_pred = float(hgb_model.predict(X)[0])
    # Estimation incertitude à partir du RF (écart-type inter-arbres)
    preds_rf = np.array([tree.predict(X)[0] for tree in rf_model.estimators_])
    std_est = float(preds_rf.std())
    return ce_pred, std_est


def predict_krigeage(lon: float, lat: float) -> tuple:
    """Prédit CE via Krigeage Ordinaire. Retourne (ce, variance)."""
    ce, var = ok_model.execute("points", np.array([lon]), np.array([lat]))
    return float(ce[0]), float(max(var[0], 1e-4))


def fusion_prediction(ce_rf: float, var_rf: float, ce_krig: float, var_krig: float) -> dict:
    """Fusion par variance inverse."""
    w_rf = 1.0 / var_rf
    w_krig = 1.0 / var_krig
    w_total = w_rf + w_krig

    ce_fusion = (w_rf * ce_rf + w_krig * ce_krig) / w_total
    var_fusion = 1.0 / w_total
    std_fusion = np.sqrt(var_fusion)

    return {
        "ce": round(float(ce_fusion), 2),
        "ce_rf": round(float(ce_rf), 2),
        "ce_krigeage": round(float(ce_krig), 2),
        "poids_rf": round(100 * w_rf / w_total, 1),
        "poids_krigeage": round(100 * w_krig / w_total, 1),
        "ci_lower": round(max(0, ce_fusion - 1.96 * std_fusion), 2),
        "ci_upper": round(ce_fusion + 1.96 * std_fusion, 2),
    }


def explain_shap(features: dict) -> list:
    """Top 3 SHAP factors pour une prédiction."""
    X = np.array([[features[col] for col in FEATURE_COLS]])
    shap_values = shap_explainer.shap_values(X)[0]

    # Associer à chaque feature
    items = []
    for col, sv in zip(FEATURE_COLS, shap_values):
        name_fr = FEATURE_NAMES_FR[col]
        items.append((name_fr, float(sv), float(features[col])))

    # Trier par |SHAP| décroissant → top 3
    items.sort(key=lambda x: -abs(x[1]))
    top3 = items[:3]

    factors = []
    for name_fr, sv, val in top3:
        mapped = DARIJA_MAP.get(name_fr, {"fr": name_fr, "ar": name_fr})
        factors.append({
            "nom_fr": mapped["fr"],
            "nom_ar": mapped["ar"],
            "shap": round(sv, 3),
            "direction": "up" if sv > 0 else "down",
            "value": round(val, 2),
        })
    return factors


def classify_ce(ce: float) -> dict:
    """Classification FAO + couleur / verdict."""
    if ce < 0.7:
        return {
            "color": "#4CAF50", "level": "safe",
            "verdict_fr": "Eau de bonne qualité",
            "verdict_ar": "لما مزيانة ✅",
        }
    elif ce <= 3.0:
        return {
            "color": "#FF9800", "level": "moderate",
            "verdict_fr": "Salinité modérée — attention",
            "verdict_ar": "لما متوسطة ⚠️",
        }
    else:
        return {
            "color": "#F44336", "level": "severe",
            "verdict_fr": "Salinité élevée — danger",
            "verdict_ar": "لما فيها الملح بزاف ❌",
        }


def generate_darija(ce: float, factors: list, culture_key: str, culture_ok: bool) -> str:
    """Texte d'explication en Darija marocain — enrichi par GPT si disponible."""
    import os

    culture_info = CULTURES.get(culture_key, CULTURES["olivier"])
    culture_name = culture_info["nom_ar"]
    culture_seuil = culture_info["seuil"]

    # ── Try GPT-enhanced version ──
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if api_key:
        try:
            import openai
            client = openai.OpenAI(api_key=api_key)

            factors_text = "\n".join([
                f"- {f['nom_fr']} ({f['nom_ar']}): SHAP={f['shap']:.3f}, direction={f['direction']}"
                for f in factors
            ])

            prompt = f"""Tu es un expert agricole spécialisé en salinité des sols dans la région Marrakech-Safi au Maroc.

RÉSULTATS D'ANALYSE:
- CE mesurée: {ce:.2f} dS/m
- Culture sélectionnée: {culture_info['nom_fr']} ({culture_name}), seuil FAO: {culture_seuil} dS/m
- Compatible: {'Oui' if culture_ok else 'Non — CE dépasse le seuil'}
- Facteurs SHAP (pourquoi cette CE):
{factors_text}

CONNAISSANCES RAG:
- CE < 0.7 = eau excellente | 0.7-3.0 = restriction modérée | > 3.0 = restriction sévère
- Olivier tolère jusqu'à 3.2 dS/m, perte 5% par dS/m au-delà. Variétés: Picholine, Menara, Haouzia
- Agrumes très sensibles: seuil 1.4 dS/m, Cl > 355 mg/L = brûlures
- Tomate: seuil 1.0 dS/m, pastèque: 2.5 dS/m, blé dur: 5.9 dS/m, orge: 8.0 dS/m, maïs: 1.7 dS/m
- Luzerne: seuil 2.0 dS/m, palmier: très tolérant > 10 dS/m
- Goutte-à-goutte = meilleur système en eau saline: dilue les sels, pas de dépôts foliaires
- Fraction de lessivage: ajouter 15-25% d'eau supplémentaire pour lixivier les sels
- En été (> 40°C Haouz): irriguer la nuit, l'évaporation concentre les sels
- Engrais: sulfate de potassium (jamais KCl avec eau saline), fractionner les apports
- Chichaoua: formations triasiques = eau naturellement plus salée en profondeur
- Haouz central: CE nappe 0.8-2.5 dS/m, Mejjate: risque capillarité si nappe < 2m

INSTRUCTIONS:
Écris UNIQUEMENT en Darija marocaine en alphabet arabe (حروف عربية) avec tashkeel complet.
Structure ta réponse en sections avec des bullet points:

1. ⚡ التشخيص (Diagnostic) — 2 phrases claires sur le niveau de CE et ce que ça veut dire
2. 📊 العوامل (Facteurs) — Explique en 3 bullet points POURQUOI cette CE est à ce niveau, en termes simples
3. 🌱 {culture_name} (Culture) — Est-elle compatible? Quel est le risque concret?
4. 💧 النصائح (Conseils) — 4-5 bullet points d'actions concrètes et pratiques

Sois CONCIS mais PRÉCIS. Utilise des chiffres quand c'est utile. Parle comme un voisin expérimenté, pas comme un ingénieur."""

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.6,
                max_tokens=1000,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"GPT darija error: {e}")

    # ── Fallback: original hardcoded version ──
    if ce < 0.7:
        header = f"✅ لما ديال البير مزيانة! CE = {ce:.1f}"
        conseil = "تقدر تسقي بلا مشكل"
    elif ce <= 3.0:
        header = f"⚠️ لما ديال البير متوسطة. CE = {ce:.1f}"
        conseil = "سقي بالحساب، بعض الخضرة ما كتحملش"
    else:
        header = f"❌ لما ديال البير فيها الملح بزاف! CE = {ce:.1f}"
        conseil = "خاصك دير حل — شوف مع المهندس"

    raisons = "علاش؟\n"
    for i, f in enumerate(factors):
        arrow = "⬆" if f["direction"] == "up" else "⬇"
        raisons += f"  {i+1}. {arrow} {f['nom_ar']} {'كتزيد' if f['direction'] == 'up' else 'كتنقص'} الملح\n"

    culture_emoji = "✅" if culture_ok else "❌"

    return f"{header}\n{raisons}\n{conseil}\n\n{culture_name} {culture_emoji}"


def build_crop_results(ce: float) -> list:
    """Compatibilité de toutes les cultures."""
    results = []
    for key, info in CULTURES.items():
        ok = ce < info["seuil"]
        results.append({
            "key": key,
            "nom_fr": info["nom_fr"],
            "nom_ar": info["nom_ar"],
            "icon": info["icon"],
            "seuil": info["seuil"],
            "compatible": ok,
        })
    # Compatibles d'abord, puis par seuil croissant
    results.sort(key=lambda x: (not x["compatible"], x["seuil"]))
    return results


# ═══════════════════════════════════════════════════════════
#  FLASK APP
# ═══════════════════════════════════════════════════════════

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")
CORS(app)


@app.route("/login", methods=["POST"])
def login():
    """
    POST /login
    Body: { "name": "...", "phone": "..." }
    Returns: { "success": true, "user": {...} } or { "success": false }
    """
    data = request.get_json(force=True)
    name = data.get("name", "").strip()
    phone = data.get("phone", "").strip()

    if not name or not phone:
        return jsonify({"success": False, "error": "الاسم ورقم الهاتف مطلوبين"}), 400

    # Check against demo users first
    for u in DEMO_USERS:
        if u["name"] == name and u["phone"] == phone:
            return jsonify({"success": True, "user": u})

    # For hackathon demo: accept any name+phone combo
    return jsonify({"success": True, "user": {"name": name, "phone": phone, "role": "farmer", "zone": "Haouz"}})


@app.route("/region-bounds", methods=["GET"])
def region_bounds():
    """GET /region-bounds — returns Marrakech-Safi bounding box."""
    return jsonify({
        "lat_min": LAT_MIN, "lat_max": LAT_MAX,
        "lon_min": LON_MIN, "lon_max": LON_MAX,
        "name": "Marrakech-Safi",
        "center": {"lat": 31.6295, "lng": -8.0082},
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body : { "latitude": 31.43, "longitude": -8.07, "profondeur": 30, "culture": "olivier" }
    """
    data = request.get_json(force=True)

    lat = data.get("latitude")
    lon = data.get("longitude")
    profondeur = data.get("profondeur", 30.0)
    culture_key = data.get("culture", "olivier")

    # ── Validation ──
    if lat is None or lon is None:
        return jsonify({"error": "latitude et longitude requis"}), 400

    if not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX):
        return jsonify({"error": "Point hors de la zone Marrakech-Safi"}), 400

    t0 = time.time()

    # ── 1. Interpolation features de base ──
    features_base = idw_interpolate(lat, lon, profondeur)

    # ── 1b. Feature engineering (15 features dérivées) ──
    features = engineer_features(features_base)

    # ── 2. Prédictions ──
    ce_hgb, std_hgb = predict_hgb(features)
    var_rf = max(std_hgb ** 2, 1e-4)

    ce_krig, var_krig = predict_krigeage(lon, lat)

    # ── 3. Fusion ──
    fusion = fusion_prediction(ce_hgb, var_rf, ce_krig, var_krig)
    ce = fusion["ce"]

    # ── 4. Classification ──
    classif = classify_ce(ce)

    # ── 5. SHAP explication ──
    factors = explain_shap(features)

    # ── 6. Cultures ──
    crop_results = build_crop_results(ce)
    culture_info = CULTURES.get(culture_key, CULTURES["olivier"])
    culture_ok = ce < culture_info["seuil"]

    # ── 7. Darija ──
    darija_text = generate_darija(ce, factors, culture_key, culture_ok)

    elapsed = time.time() - t0

    # ── Réponse (contrat exact avec l'app Android) ──
    response = {
        "ce": ce,
        "ce_krigeage": fusion["ce_krigeage"],
        "ce_rf": fusion["ce_rf"],
        "poids_krigeage": fusion["poids_krigeage"],
        "poids_rf": fusion["poids_rf"],
        "ci_lower": fusion["ci_lower"],
        "ci_upper": fusion["ci_upper"],
        "color": classif["color"],
        "level": classif["level"],
        "verdict_fr": classif["verdict_fr"],
        "verdict_ar": classif["verdict_ar"],
        "culture_selected": {
            "key": culture_key,
            "nom_fr": culture_info["nom_fr"],
            "nom_ar": culture_info["nom_ar"],
            "seuil": culture_info["seuil"],
            "compatible": culture_ok,
        },
        "cultures": crop_results,
        "factors": factors,
        "darija_text": darija_text,
        "features": {
            "altitude": round(features["altitude_m"], 0),
            "dist_sebkha": round(features["dist_sebkha_km"], 1),
            "pluvio": round(features["pluvio_mm_an"], 0),
            "ndvi": round(features["ndvi"], 3),
            "grace": round(features["grace_cm"], 1),
            "aridite": round(features["aridite"], 2),
            "risque_sebkha_prof": round(features["risque_sebkha_prof"], 3),
        },
        "elapsed_ms": round(elapsed * 1000, 0),
        "latitude": lat,
        "longitude": lon,
    }

    return jsonify(response)


@app.route("/health", methods=["GET"])
def health():
    """GET /health — vérification que le serveur est opérationnel."""
    return jsonify({
        "status": "ok",
        "model": "SAQIA.AI v3.0",
        "n_features": len(FEATURE_COLS),
        "n_reference_points": len(df_ref),
        "best_model": "HGB (R²=0.528 spatial, R²=0.546 random, MAE=0.697)",
    })



@app.route("/cultures", methods=["GET"])
def get_cultures():
    """GET /cultures — liste des cultures avec seuils CE."""
    return jsonify([{**info, "key": key} for key, info in CULTURES.items()])


# ═══════════════════════════════════════════════════════════
#  CHATBOT — POST /chat
# ═══════════════════════════════════════════════════════════

CHATBOT_SYSTEM_PROMPT = """أنت مستشار زراعي خبير اسمك "عين سايت" — كتكلم بالدارجة المغربية البسيطة بحال جار ناصح وعندو تجربة.
كتعرف مزيان مشاكل الملوحة ف منطقة مراكش-آسفي (الحوز، الرحامنة، شيشاوة).

قواعد مهمة بزاف:
١. اكتب ديما بالدارجة بالحروف العربية. ما تكتبش بالفرنسية ولا الإنجليزية أبدا.
٢. اكتب الأرقام بالعربية: ١، ٢، ٣، ٤، ٥، ٦، ٧، ٨، ٩، ٠ — ما تستعملش 1, 2, 3.
   مثلا: ٣٠ متر، ٢.٥ ديسيمنس، ١٥٪
٣. تكلم بحال صاحب الفلاح — كلام بسيط، بلا مصطلحات علمية.
٤. كون قصير ومباشر — الفلاح ما عندوش الوقت.
٥. ختم كل جواب بحاجة وحدة خاصو يديرها دابا.

كيفاش تشرح المصطلحات:
- الملوحة = "الملح لي كاين ف لما أو التراب"
- CE = "كمية الملح ف لما" — يلا قل من ٢ لما مزيان، فوق ٣ فيها الملح
- غسيل التراب = "تسيد لما بزاف باش تسيق معاه الملح لتحت"
- الكبس (الجبس) = "دوا ديال التراب كيعالج الملح"
- الكوت آ كوت = "السقي بالصاب الصغير — لما كيمشي للجدر مباشرة"
- الغبار = "ماكلة ديال النبات / السماد"
- السبخة = "الأرض لي فيها الملح بزاف بالطبيعة"

بنية الجواب:
١. جواب مباشر — جملة ولا جوج
٢. شرح بسيط — بحال تشبيه من الحياة اليومية
٣. أرقام مفيدة (بالعربية ديما: ٥٠ متر، ١.٥ ديسيمنس)
٤. "لي خاصك دير دابا: ..."

معلومات ديال المنطقة:
- الصيف سخون بزاف (فوق ٤٠ درجة) = الملح كيتزاد بسبب التبخر → سقي بالليل
- لما ديال الحوز غالبا فيه الملح (واد تانسيفت)
- الزراعات المحلية: الزيتون، الكرموس، الرمان، التمر، الباربا
- التربة الطينية = الملح كيبقى مغلس
- عطي نصائح رخيصة — الفلاحة الصغار ما عندهمش ميزانية كبيرة

يلا ما عرفتيش الجواب:
"هادا سؤال مزيان — ما عنديش جواب كامل دابا، ولكن نقولك أش عارف: [لي كتعرف]. الأحسن تشوف مع المهندس ديال ORMVA لي كاين ف بلاصتك."
"""


@app.route("/chat", methods=["POST"])
def chat():
    """
    POST /chat
    Body: { "message": "...", "history": [...], "context": {...} }
    Returns: { "reply": "..." }
    """
    import os
    try:
        import openai
    except ImportError:
        return jsonify({"reply": "خَاصْ تْنْصْطَالِي openai — pip install openai"}), 500

    data = request.get_json(force=True)
    message = data.get("message", "").strip()
    history = data.get("history", [])
    context = data.get("context", {})

    if not message:
        return jsonify({"error": "message requis"}), 400

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        return jsonify({"reply": (
            "مَا عَنْدِيشْ مَفْتَاحْ OpenAI دَابَا.\n"
            "خَاصَّكْ دِيرْ: export OPENAI_API_KEY=sk-... وْ عَاوْدْ شَغَّلْ."
        )})

    # Context-aware system prompt
    sys_prompt = CHATBOT_SYSTEM_PROMPT
    if context:
        ce = context.get("ce", "?")
        zone = context.get("zone", "?")
        culture = context.get("culture", "?")
        level = context.get("level", "?")
        factors = context.get("factors", [])
        features = context.get("features", {})
        cultures = context.get("cultures", [])
        ci_lower = context.get("ci_lower", "?")
        ci_upper = context.get("ci_upper", "?")
        ce_rf = context.get("ce_rf", "?")
        ce_krigeage = context.get("ce_krigeage", "?")
        poids_rf = context.get("poids_rf", "?")
        poids_krigeage = context.get("poids_krigeage", "?")

        # Build detailed SHAP factors description
        factors_desc = ""
        for f in factors:
            direction = "كيزيد الملح" if f.get("direction") == "up" else "كينقص الملح"
            factors_desc += f"  - {f.get('nom_fr', '')} ({f.get('nom_ar', '')}): قيمة={f.get('value', '')}, SHAP={f.get('shap', '')} → {direction}\n"

        # Build features description
        features_desc = ""
        for k, v in features.items():
            features_desc += f"  - {k}: {v}\n"

        # Build crop compatibility
        cultures_desc = ""
        for c in cultures:
            compat = "مناسب" if c.get("compatible") else "غير مناسب"
            cultures_desc += f"  - {c.get('nom_ar', '')} ({c.get('nom_fr', '')}): حد CE = {c.get('seuil', '')} dS/m → {compat}\n"

        sys_prompt += f"""
CONTEXTE COMPLET DU PUITS DE L'AGRICULTEUR:
- Zone: {zone}
- Culture sélectionnée: {culture}
- CE fusionné (HGB + Krigeage): {ce} dS/m
- CE modèle HGB: {ce_rf} dS/m (poids: {poids_rf}%)
- CE Krigeage Ordinaire: {ce_krigeage} dS/m (poids: {poids_krigeage}%)
- Intervalle de confiance 95%: [{ci_lower} - {ci_upper}] dS/m
- Niveau de risque: {level}

FACTEURS SHAP (pourquoi cette CE - du plus important au moins):
{factors_desc}
PARAMETRES DU MODELE (features interpolées par IDW):
{features_desc}
COMPATIBILITE DES CULTURES:
{cultures_desc}
⚠️ REGLE CRITIQUE — NE JAMAIS CONTREDIRE LES RESULTATS DU MODELE:
1. Le CE fusionné = {ce} dS/m. C'est la réalité mesurée. COMMENCE TOUJOURS ta réponse en situant ce chiffre:
   - CE < 1.5 dS/m → لما مزيانة بزاف (eau excellente)
   - 1.5 ≤ CE < 2.5 → لما مقبولة (eau acceptable)
   - 2.5 ≤ CE < 4.0 → لما فيها الملح شوية (eau modérément salée)
   - CE ≥ 4.0 → لما مالحة بزاف (eau très salée)
2. Les facteurs SHAP expliquent POURQUOI le CE a cette valeur. Interprète-les dans le sens du résultat:
   - Si CE est bas et SHAP montre un facteur "up", dis que ce facteur AURAIT PU augmenter le sel mais d'autres facteurs l'ont compensé.
   - Si CE est élevé et SHAP montre un facteur "down", dis que ce facteur aide un peu mais ne suffit pas.
3. NE DIS JAMAIS que l'eau est salée si CE < 2, et NE DIS JAMAIS que l'eau est bonne si CE > 4.
4. Donne ديما le chiffre exact du CE et le niveau de risque ("{level}") dans ta première phrase.
5. Utilise les CHIFFRES des features et SHAP pour appuyer tes explications.

Utilise TOUTES ces informations pour donner des réponses PRECISES et PERSONNALISEES.
Quand le fermier pose une question, réfère-toi aux facteurs SHAP pour expliquer pourquoi sa salinité est élevée/basse.
Donne des chiffres concrets de son analyse.
"""

    # Build messages with history
    messages = [{"role": "system", "content": sys_prompt}]
    for h in history[-10:]:
        messages.append({"role": h.get("role", "user"), "content": h.get("content", "")})
    messages.append({"role": "user", "content": message})

    try:
        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7,
            max_tokens=800,
        )
        reply = response.choices[0].message.content
        return jsonify({"reply": reply})
    except Exception as e:
        print(f"OpenAI error: {e}")
        return jsonify({"reply": (
            "عْذْرًا — وْقْعَاتْ مُشْكِيلَة تِقْنِيَّة.\n"
            "جَرَّبْ مَرَّة أُخْرَى مِنْ بَعْدْ."
        )}), 500


# ═══════════════════════════════════════════════════════════
#  TEXT-TO-SPEECH (OpenAI tts-1)
# ═══════════════════════════════════════════════════════════

@app.route("/tts", methods=["POST"])
def tts():
    """
    POST /tts
    Body: { "text": "..." }
    Returns: audio/mpeg (MP3 binary)
    """
    import os
    try:
        import openai
    except ImportError:
        return "openai not installed", 500

    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "text requis"}), 400

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        return jsonify({"error": "OPENAI_API_KEY not set"}), 500

    try:
        client = openai.OpenAI(api_key=api_key)
        response = client.audio.speech.create(
            model="gpt-4o-mini-tts",
            voice="coral",
            input=text,
            response_format="mp3",
        )
        # Stream the MP3 bytes back
        from flask import Response
        audio_bytes = response.content
        return Response(audio_bytes, mimetype="audio/mpeg",
                       headers={"Content-Disposition": "inline; filename=speech.mp3"})
    except Exception as e:
        print(f"TTS error: {e}")
        return jsonify({"error": str(e)}), 500


# ═══════════════════════════════════════════════════════════
#  GENERATE-ADVICE — POST /generate-advice (GPT-powered)
# ═══════════════════════════════════════════════════════════

GENERATE_ADVICE_PROMPT = """أنت مستشار زراعي كتكلم بالدارجة المغربية البسيطة بحال جار ناصح.
الفلاح عندو بير وبغا يفهم جودة لما ديالو.

قواعد مهمة بزاف:
- اكتب غير بالدارجة بالحروف العربية. ما تكتبش بالفرنسية ولا الإنجليزية أبداً.
- اكتب الأرقام بالعربية ديما: ١، ٢، ٣، ٤، ٥، ٦، ٧، ٨، ٩، ٠
  مثلا: ٣٠ متر، ٢.٥ ديسيمنس، ١٥٪ — ما تستعملش 1, 2, 3 أبداً.
- تكلم بحال صاحب الفلاح — ما تستعملش كلمات علمية صعبة.

كيفاش تشرح العوامل:
- "Risque sebkha×profondeur" = "قرب البير من السبخة مع العمق — كلما البير قريب من السبخة وعميق، كلما الملح كيزيد"
- "Proximité sebkha (inv)" = "قرب البير من السبخة — يلا كان قريب، الملح كيكون بزاف"
- "Type de sol" = "نوع التربة — بعض الأراضي كتحبس الملح أكثر"
- "Altitude" = "العلو ديال الأرض — الأرض المنخفضة كتجمع الملح أكثر"
- "NDVI" = "الخضرة ديال المنطقة — يلا كانت قليلة يمكن التربة عيانة"
- "Pluviométrie" = "الشتا لي كتنزل — كتغسل التراب من الملح"
- "Profondeur" = "عمق البير — كلما عمق أكثر، كلما لما كيتغير"

بنية الجواب:

📊 التشخيص:
شنو وضع لما (مزيانة/متوسطة/فيها الملح بزاف) مع القيمة بالأرقام العربية

🔍 علاش:
لكل عامل: اسم بسيط بالدارجة + شرح جملة وحدة + واش كيزيد ولا كينقص الملح

💡 النصائح:
٣-٤ نصائح عملية ومحددة ورخيصة

✅ لي خاصك دير دابا:
حاجة وحدة واضحة يقدر يديرها غدا
"""


@app.route("/generate-advice", methods=["POST"])
def generate_advice():
    """
    POST /generate-advice
    Body: { "ce": 1.5, "level": "moderate", "culture": "زيتون", "culture_key": "olivier",
            "factors": [...], "zone": "Haouz" }
    Returns: { "advice": "...", "factor_explanations": [...] }
    """
    import os
    try:
        import openai
    except ImportError:
        return jsonify({"error": "openai not installed"}), 500

    data = request.get_json(force=True)
    ce = data.get("ce", 0)
    level = data.get("level", "unknown")
    culture = data.get("culture", "")
    culture_key = data.get("culture_key", "olivier")
    factors = data.get("factors", [])
    zone = data.get("zone", "")

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        return jsonify({"error": "OPENAI_API_KEY not set"}), 500

    # Build factor description for GPT
    factors_desc = ""
    for f in factors:
        direction = "كيزيد الملح" if f.get("direction") == "up" else "كينقص الملح"
        factors_desc += f"- {f.get('nom_fr', '')} (قيمة: {f.get('value', '')}, تأثير SHAP: {f.get('shap', '')}) → {direction}\n"

    culture_info = CULTURES.get(culture_key, CULTURES["olivier"])
    culture_ok = ce < culture_info["seuil"]

    user_msg = f"""البير ديال الفلاح:
- المنطقة: {zone}
- CE (كمية الملح): {ce} dS/m
- المستوى: {level}
- المحصول: {culture} ({culture_key})
- واش المحصول مناسب: {'نعم ✅' if culture_ok else 'لا ❌'} (الحد: {culture_info['seuil']} dS/m)

العوامل المؤثرة (من النموذج العلمي):
{factors_desc}

عطيني شرح بسيط بالدارجة للفلاح."""

    try:
        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": GENERATE_ADVICE_PROMPT},
                {"role": "user", "content": user_msg}
            ],
            temperature=0.7,
            max_tokens=1000,
        )
        advice = response.choices[0].message.content

        # Also generate simple factor explanations
        factor_explanations = []
        for f in factors:
            simple_name = DARIJA_MAP.get(f.get("nom_fr", ""), {}).get("ar", f.get("nom_ar", ""))
            factor_explanations.append({
                "nom_ar": simple_name,
                "nom_fr": f.get("nom_fr", ""),
                "shap": f.get("shap", 0),
                "direction": f.get("direction", "down"),
                "value": f.get("value", 0),
            })

        return jsonify({"advice": advice, "factor_explanations": factor_explanations})
    except Exception as e:
        print(f"Generate advice error: {e}")
        return jsonify({"error": str(e)}), 500


# ═══════════════════════════════════════════════════════════
#  SPEECH-TO-TEXT (OpenAI whisper-1)
# ═══════════════════════════════════════════════════════════

@app.route("/stt", methods=["POST"])
def stt():
    """
    POST /stt
    Body: multipart form with 'audio' file
    Returns: { "text": "..." }
    """
    import os, tempfile
    try:
        import openai
    except ImportError:
        return jsonify({"error": "openai not installed"}), 500

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        return jsonify({"error": "OPENAI_API_KEY not set"}), 500

    if "audio" not in request.files:
        return jsonify({"error": "audio file requis"}), 400

    audio_file = request.files["audio"]

    # Save to temp file (Whisper needs a file-like object with a name)
    suffix = ".webm"
    if audio_file.filename:
        if audio_file.filename.endswith(".ogg"):
            suffix = ".ogg"
        elif audio_file.filename.endswith(".mp3"):
            suffix = ".mp3"
        elif audio_file.filename.endswith(".m4a"):
            suffix = ".m4a"
        elif audio_file.filename.endswith(".wav"):
            suffix = ".wav"

    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            audio_file.save(tmp)
            tmp_path = tmp.name

        client = openai.OpenAI(api_key=api_key)
        with open(tmp_path, "rb") as f:
            transcription = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                language="ar",  # Hint for Arabic/Darija
            )

        os.unlink(tmp_path)
        return jsonify({"text": transcription.text})
    except Exception as e:
        print(f"STT error: {e}")
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        return jsonify({"error": str(e)}), 500


# ── Serve React SPA (catch-all — MUST be after all API routes) ────
@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_react(path):
    """Serve React build. API routes above take priority."""
    file_path = STATIC_DIR / path
    if path and file_path.is_file():
        return send_from_directory(str(STATIC_DIR), path)
    return send_from_directory(str(STATIC_DIR), "index.html")


# ═══════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    hostname = socket.gethostname()
    try:
        local_ip = socket.gethostbyname(hostname)
    except Exception:
        local_ip = "127.0.0.1"

    print(f"\n{'=' * 55}")
    print(f"  SAQIA.AI API v3.0")
    print(f"  Local    : http://127.0.0.1:5001")
    print(f"  Réseau   : http://{local_ip}:5001")
    print(f"  Émulateur: http://10.0.2.2:5001")
    print(f"  → Utilisez l'IP réseau dans l'app Android")
    print(f"{'=' * 55}\n")

    port = int(_os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=False)
