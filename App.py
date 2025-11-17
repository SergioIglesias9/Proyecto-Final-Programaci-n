

import streamlit as st
import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="⚽ Premier League Predictor", layout="wide")

#Modelo y Metadata
@st.cache_resource
def load_model():
    try:
        meta = joblib.load("pl_predictor_pro_optuna.pkl")
        if "model" not in meta or "features" not in meta:
            st.error("Model file is invalid. It must contain keys: 'model' and 'features'.")
            return None, None
        return meta["model"], meta["features"]
    except FileNotFoundError:
        st.error("❌ Model file 'pl_predictor_pro_optuna.pkl' not found.")
        return None, None

# Aquí se carga el archivo del elo
@st.cache_data
def load_elo():
    try:
        df = pd.read_csv("current_elo.csv")
        df = df.rename(columns={col: col.lower() for col in df.columns})
        if "team" not in df.columns or "elo" not in df.columns:
            st.error("current_elo.csv must contain: team, elo")
            return pd.DataFrame(columns=["team","elo"])
        return df
    except FileNotFoundError:
        st.error("❌ File 'current_elo.csv' not found.")
        return pd.DataFrame(columns=["team","elo"])

#Aquí se carga el historial
@st.cache_data
def load_history():
    try:
        df = pd.read_csv("premier_league_results.csv")
        return df
    except FileNotFoundError:
        st.error("❌ premier_league_results.csv not found.")
        return pd.DataFrame()

# Crear las features
def build_feature_row(home, away, elo_df, features):
    home_elo = elo_df.loc[elo_df.team == home, "elo"].values[0]
    away_elo = elo_df.loc[elo_df.team == away, "elo"].values[0]

    base = {
        "elo_home_before": home_elo,
        "elo_away_before": away_elo,
        "elo_diff": home_elo - away_elo,

        # pre-match stats safely set to 0 (they exist only for historical matches)
        "home_avg_gf5": 0,
        "home_avg_ga5": 0,
        "home_winrate10": 0,
        "away_avg_gf5": 0,
        "away_avg_ga5": 0,
        "away_winrate10": 0,
        "h2h_goal_diff_prev5": 0,
        "xg_diff": 0,

        "home_adv": 1
    }

    # ensure correct order
    return pd.DataFrame([[base[f] for f in features]], columns=features)

#Cargar el modelo
model, feature_list = load_model()
elo_df = load_elo()
df_history = load_history()

if model is None or elo_df.empty:
    st.stop()

# UI
st.title("⚽ Predictor de partidos de la Premier League ")

teams = sorted(elo_df["team"].unique())

home_team = st.selectbox("Equipo de Casa", teams)
away_team = st.selectbox("Visitante", [t for t in teams if t != home_team])

# Predictor
if st.button("Predecir salida"):

    try:
        X = build_feature_row(home_team, away_team, elo_df, feature_list)

        proba = model.predict_proba(X)[0]
        pred_class = np.argmax(proba)
        labels = ["Casa", "Empate", "Visistante"]

        st.subheader(f"✅ Prediction: **{labels[pred_class]}**")

        st.write({
            "Casa": f"{round(100 * float(proba[0]), 2)}%",
            "Empate": f"{round(100 * float(proba[1]), 2)}%",
            "Visitante": f"{round(100 * float(proba[2]), 2)}%"
        })

    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()

    # Explicación de los parametros
    st.divider()
    st.subheader("🔍 Explicación de parametros")

    try:
        
        background = pd.DataFrame({
            "elo_home_before": np.linspace(1300, 1700, 100),
            "elo_away_before": np.linspace(1300, 1700, 100),
            "elo_diff": np.linspace(-400, 400, 100),
            "home_avg_gf5": np.linspace(0, 3, 100),
            "home_avg_ga5": np.linspace(0, 3, 100),
            "home_winrate10": np.linspace(0, 1, 100),
            "away_avg_gf5": np.linspace(0, 3, 100),
            "away_avg_ga5": np.linspace(0, 3, 100),
            "away_winrate10": np.linspace(0, 1, 100),
            "h2h_goal_diff_prev5": np.linspace(-2, 2, 100),
            "xg_diff": np.linspace(-2, 2, 100),
            "home_adv": np.ones(100)
        })

        background = background[feature_list]

        explainer = shap.Explainer(model, background)
        shap_values = explainer(X)

        
        sv = shap_values.values
        if sv.ndim == 3:  # shape: [samples, features, classes]
            pred_class = np.argmax(proba)
            sv = sv[:, :, pred_class]

        sv = sv.flatten()  # reduce to 1D

        
        df_local = pd.DataFrame({
            "feature": feature_list,
            "shap_value": sv
        }).sort_values("shap_value", key=np.abs, ascending=False)

        st.write("### ✅ Impacto local de las caracteristicas del dataset")
        st.dataframe(df_local)
        st.bar_chart(df_local.set_index("feature")["shap_value"])

        
        st.write("### Resumen Parametros")

        bg_shap = explainer(background)
        bg_sv = bg_shap.values
        if bg_sv.ndim == 3:
            bg_sv = bg_sv[:, :, pred_class]

        fig, ax = plt.subplots(figsize=(8,4))
        shap.summary_plot(bg_sv, background, feature_names=feature_list, show=False)
        st.pyplot(fig)

    except Exception as e:
        st.error(f"SHAP Error: {e}")
