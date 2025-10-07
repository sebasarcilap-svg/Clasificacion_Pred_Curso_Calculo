import streamlit as st
import pandas as pd
import numpy as np
import joblib

@st.cache_resource
def load_artifacts():
    enc = joblib.load("onehot_encoder.joblib")
    scaler = joblib.load("minmax_scaler.joblib")
    feature_cols = joblib.load("feature_columns.joblib")
    model = joblib.load("best_neural_network_model.joblib")
    tgt = joblib.load("target_label_encoder.joblib")
    return enc, scaler, feature_cols, model, tgt

enc, scaler, feature_cols, model, tgt = load_artifacts()

st.title("Predicción de Aprobación en Cálculo")
st.caption("Aprobo_Calculo: SI / NO")

# Entradas (leídas del encoder y con el nombre EXACTO usado en entrenamiento)
felder = st.selectbox("Felder", list(enc.categories_[0]))
examen = st.number_input("Examen_admisión_Universidad", value=0.0, step=0.1, format="%.2f")

if st.button("Predecir"):
    # OHE(Felder)
    felder_ohe = enc.transform([[felder]])
    ohe_array = felder_ohe.toarray() if hasattr(felder_ohe, "toarray") else felder_ohe
    ohe_df = pd.DataFrame(ohe_array, columns=enc.get_feature_names_out(["Felder"]))


    # MinMaxScaler(Examen)
    examen_scaled = scaler.transform(np.array([[examen]]))
    examen_df = pd.DataFrame(examen_scaled, columns=["Examen_admisión_Universidad"])

    # Ensamble y orden exacto que espera el modelo
    X = pd.concat([ohe_df, examen_df], axis=1).reindex(columns=feature_cols, fill_value=0)

    # Predicción 0/1 → SI/NO
    y_pred = model.predict(X)
    etiqueta = tgt.inverse_transform(y_pred)[0]
    st.success(f"Predicción: **{etiqueta}**")

    # (Opcional) Probabilidad si el modelo la expone
    if hasattr(model, "predict_proba"):
        prob_si = float(model.predict_proba(X)[0, 1])  # asumimos columna 1 = clase '1'
        st.write(f"Probabilidad de **aprobar (SI)**: {prob_si:.2%}")
