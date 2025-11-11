"""Streamlit app para interactuar con el modelo de irradiancia solar.

Permite elegir coordenadas, fecha/hora y variables meteorológicas para obtener
predicciones horarias y ver efectos de condiciones optimizadas.
"""
import datetime

import pandas as pd
import streamlit as st

import model


st.set_page_config(page_title="ProMet - Predicción Irradiancia", layout="wide")

st.title("ProMet — Modelo predictivo de irradiancia solar")

@st.cache_data
def load_and_train(n_stations=8, days=7):
    df = model.generate_synthetic_data(n_stations=n_stations, days=days, seed=1)
    pipeline = model.train_regression_model(df)
    return df, pipeline


df, pipeline = load_and_train()

col1, col2 = st.columns([1, 2])

with col1:
    st.header("Entradas")
    lat = st.number_input("Latitud", min_value=-90.0, max_value=90.0, value=float(df["lat"].mean()))
    lon = st.number_input("Longitud", min_value=-180.0, max_value=180.0, value=float(df["lon"].mean()))
    date = st.date_input("Fecha", value=df["datetime"].dt.date.min())
    hour = st.slider("Hora (0-23)", min_value=0, max_value=23, value=12)
    temp = st.slider("Temperatura (°C)", min_value=-20.0, max_value=50.0, value=20.0)
    humidity = st.slider("Humedad (0-1)", min_value=0.0, max_value=1.0, value=0.4)
    cloud = st.slider("Cobertura nubosa (0-1)", min_value=0.0, max_value=1.0, value=0.2)
    optimize = st.checkbox("Usar condiciones optimizadas (nubes=0, temp óptima)", value=False)
    if optimize:
        cloud = 0.0
        temp = 25.0

    if st.button("Predecir ahora"):
        dt = pd.to_datetime(datetime.datetime.combine(date, datetime.time(hour=hour)))
        # snapshot de estaciones para la misma fecha/hora (si no existe, se toma la más cercana en tiempo)
        snapshot = df[df["datetime"] == dt]
        if snapshot.empty:
            # buscar datetime más cercano
            nearest_dt = df["datetime"].iloc[(df["datetime"] - dt).abs().argsort()[:1]].iloc[0]
            snapshot = df[df["datetime"] == nearest_dt]
        point = {"lat": lat, "lon": lon, "datetime": dt, "temp": temp, "humidity": humidity, "cloud_cover": cloud}
        pred = model.predict_irradiance(pipeline, point, snapshot)
        st.metric(label="Irradiancia estimada (W/m²)", value=f"{pred:.1f}")

with col2:
    st.header("Visualizaciones")
    st.subheader("Estaciones y punto objetivo")
    station_map = df[["lat", "lon"]].drop_duplicates().rename(columns={"lat": "latitude", "lon": "longitude"})
    point_df = pd.DataFrame({"latitude": [lat], "longitude": [lon]})
    st.map(pd.concat([station_map, point_df], ignore_index=True))

    st.subheader("Curva horaria estimada para el día")
    dt0 = pd.to_datetime(datetime.datetime.combine(date, datetime.time(hour=0)))
    hours = list(range(24))
    vals = []
    # for hourly prediction use snapshot per hour
    for h in hours:
        dt = dt0 + pd.Timedelta(hours=h)
        snapshot = df[df["datetime"] == dt]
        if snapshot.empty:
            nearest_dt = df["datetime"].iloc[(df["datetime"] - dt).abs().argsort()[:1]].iloc[0]
            snapshot = df[df["datetime"] == nearest_dt]
        point = {"lat": lat, "lon": lon, "datetime": dt, "temp": temp, "humidity": humidity, "cloud_cover": cloud}
        vals.append(model.predict_irradiance(pipeline, point, snapshot))

    chart_df = pd.DataFrame({"hour": hours, "irradiance": vals}).set_index("hour")
    st.line_chart(chart_df)

st.markdown("---")
st.write("Este prototipo combina interpolación espacial (IDW), interpolación temporal y regresión lineal múltiple.")
