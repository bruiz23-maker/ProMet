"""Módulo para generación de datos sintéticos, interpolación y regresión.

Contiene:
- generate_synthetic_data: crea estaciones y series horarias sintéticas
- idw_interpolate: interpolación espacial por IDW
- temporal_interpolate: resample e interpolación temporal
- train_regression_model: entrena un LinearRegression sobre las features
- predict_irradiance: función consolidada para predecir en un punto/hora
"""
import math
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def _deg2rad(d):
    return d * math.pi / 180.0


def solar_elevation_deg(lat_deg: float, hour: int, day_of_year: int) -> float:
    """Estimación simple del ángulo de elevación solar (grados).

    Fórmula simplificada usando declinación solar y ángulo horario.
    No busca extrema precisión, suficiente para generar características.
    """
    lat = _deg2rad(lat_deg)
    decl = _deg2rad(23.45 * math.sin(_deg2rad((360.0 / 365.0) * (284 + day_of_year))))
    hour_angle = _deg2rad((hour - 12.0) * 15.0)
    sin_elev = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(hour_angle)
    elev = math.asin(max(-1.0, min(1.0, sin_elev)))
    return float(elev * 180.0 / math.pi)


def generate_synthetic_data(n_stations: int = 8, days: int = 7, seed: int = 0) -> pd.DataFrame:
    """Genera datos sintéticos horarios de `days` días para `n_stations` estaciones.

    Devuelve un DataFrame con columnas: station_id, lat, lon, datetime, hour, dayofyear,
    temp, humidity, cloud_cover (0-1), irradiance (W/m2).
    """
    rng = np.random.RandomState(seed)
    stations = []
    for i in range(n_stations):
        # distribuir lat/lon en una región pequeña
        lat = -20.0 + rng.rand() * 40.0
        lon = -70.0 + rng.rand() * 40.0
        stations.append((f"S{i+1}", lat, lon))

    rows = []
    start = pd.to_datetime("2025-01-01")
    periods = days * 24
    for sid, lat, lon in stations:
        for h in range(periods):
            dt = start + pd.Timedelta(hours=h)
            hour = dt.hour
            dayofyear = dt.dayofyear
            # variables meteorológicas sintéticas
            temp = 15 + 10 * math.cos((hour - 14) / 24.0 * 2 * math.pi) + rng.randn() * 1.5
            humidity = max(0.05, min(0.95, 0.6 + 0.2 * rng.randn()))
            cloud = min(1.0, max(0.0, rng.beta(2.0, 5.0)))
            elev = solar_elevation_deg(lat, hour, dayofyear)
            clearness = max(0.0, math.sin(_deg2rad(elev)))
            # irradiancia sintética: modelo muy simplificado
            irr = 1000.0 * clearness * (1 - 0.75 * cloud) + rng.randn() * 30.0
            irr = max(0.0, irr)
            rows.append({
                "station_id": sid,
                "lat": lat,
                "lon": lon,
                "datetime": dt,
                "hour": hour,
                "dayofyear": dayofyear,
                "temp": round(temp, 2),
                "humidity": round(humidity, 3),
                "cloud_cover": round(cloud, 3),
                "irradiance": round(irr, 2),
            })

    df = pd.DataFrame(rows)
    return df


def haversine_km(lat1, lon1, lat2, lon2):
    # distancia aproximada en km
    R = 6371.0
    dlat = _deg2rad(lat2 - lat1)
    dlon = _deg2rad(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(_deg2rad(lat1)) * math.cos(_deg2rad(lat2)) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1 - a))) )
    return R * c


def idw_interpolate(target_lat: float, target_lon: float, stations_df: pd.DataFrame, values_col: str = "irradiance", power: float = 2.0, k: int = 6) -> float:
    """Interpolación IDW simple usando las estaciones provistas.

    stations_df debe tener columnas `lat`, `lon` y `values_col`.
    """
    coords = stations_df[["lat", "lon", values_col]].dropna()
    if coords.empty:
        return 0.0
    # calcular distancias
    dists = []
    for _, r in coords.iterrows():
        # usar haversine
        d = haversine_km(target_lat, target_lon, float(r["lat"]), float(r["lon"]))
        dists.append(d)
    coords = coords.copy()
    coords["dist_km"] = dists
    coords = coords.sort_values("dist_km")
    if k is not None:
        coords = coords.head(k)
    coords["w"] = coords["dist_km"].apply(lambda x: 1.0 / (x ** power) if x > 0 else 1e6)
    # si una estación coincide exactamente, devolvemos su valor
    if (coords["dist_km"] == 0).any():
        return float(coords.loc[coords["dist_km"] == 0, values_col].iloc[0])
    wsum = coords["w"].sum()
    if wsum == 0:
        return float(coords[values_col].mean())
    val = (coords[values_col] * coords["w"]).sum() / wsum
    return float(val)


def temporal_interpolate(df: pd.DataFrame) -> pd.DataFrame:
    """Asegura una serie horaria por `station_id`, interpolando valores faltantes.

    Usa resample por hora e interpolación lineal.
    """
    out = []
    for sid, g in df.groupby("station_id"):
        tmp = g.set_index("datetime").sort_index()
        # reindex horario
        idx = pd.date_range(tmp.index.min(), tmp.index.max(), freq="H")
        tmp = tmp.reindex(idx)
        # rellenar lat/lon/station_id
        tmp["station_id"] = sid
        tmp["lat"] = tmp["lat"].ffill().bfill()
        tmp["lon"] = tmp["lon"].ffill().bfill()
        # interpolar numéricos
        tmp[["temp", "humidity", "cloud_cover", "irradiance"]] = tmp[["temp", "humidity", "cloud_cover", "irradiance"]].interpolate(limit_direction="both")
        tmp["hour"] = tmp.index.hour
        tmp["dayofyear"] = tmp.index.dayofyear
        tmp = tmp.reset_index().rename(columns={"index": "datetime"})
        out.append(tmp)
    return pd.concat(out, ignore_index=True)


def _build_features(df: pd.DataFrame, stations_snapshot: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
    """Construye la matriz de features y devuelve (X, df_features).

    stations_snapshot es un DataFrame con lat/lon/irradiance de estaciones para la fecha/hora.
    Para nuestros datos sintéticos usaremos la media IDW como feature espacial.
    """
    X_rows = []
    df_out = df.copy()
    spatial_vals = []
    # para eficiencia simple: para cada fila, interpolar con snapshot
    for _, r in df.iterrows():
        s = idw_interpolate(r["lat"], r["lon"], stations_snapshot, values_col="irradiance", power=2.0, k=6)
        spatial_vals.append(s)
    df_out["spatial_irradiance"] = spatial_vals
    # features: hour (sin/cos), dayofyear (sin/cos), lat, lon, temp, humidity, cloud_cover, spatial
    X = pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * df_out["hour"] / 24.0),
        "hour_cos": np.cos(2 * np.pi * df_out["hour"] / 24.0),
        "doy_sin": np.sin(2 * np.pi * df_out["dayofyear"] / 365.0),
        "doy_cos": np.cos(2 * np.pi * df_out["dayofyear"] / 365.0),
        "lat": df_out["lat"],
        "lon": df_out["lon"],
        "temp": df_out["temp"],
        "humidity": df_out["humidity"],
        "cloud_cover": df_out["cloud_cover"],
        "spatial_irradiance": df_out["spatial_irradiance"],
    })
    return X.values, df_out


def train_regression_model(df: pd.DataFrame) -> object:
    """Entrena un LinearRegression sobre el DataFrame completo.

    Devuelve `pipeline` (StandardScaler + LinearRegression) listo para predecir.
    """
    X_list = []
    y_list = []
    # iterar por datetimes para evitar mezclar tiempos
    for dt, sub in df.groupby("datetime"):
        # snapshot de estaciones en ese dt
        snapshot = sub[["lat", "lon", "irradiance"]].copy()
        # crear features para cada punto (usamos exactamente las mismas filas)
        X_sub, df_feats = _build_features(sub, snapshot)
        X_list.append(X_sub)
        y_list.append(df_feats["irradiance"].values)
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    # pipeline
    pipeline = make_pipeline(StandardScaler(), LinearRegression())
    pipeline.fit(X, y)
    return pipeline


def predict_irradiance(pipeline, point: dict, stations_snapshot: pd.DataFrame) -> float:
    """Predice irradiancia para un punto usando el pipeline entrenado.

    `point` debe tener keys: lat, lon, datetime (pd.Timestamp), temp, humidity, cloud_cover
    `stations_snapshot` es DataFrame con lat/lon/irradiance correspondiente a la datetime del punto.
    """
    dt = pd.to_datetime(point["datetime"]) if not isinstance(point["datetime"], pd.Timestamp) else point["datetime"]
    hour = int(dt.hour)
    dayofyear = int(dt.dayofyear)
    spatial = idw_interpolate(point["lat"], point["lon"], stations_snapshot, values_col="irradiance", power=2.0, k=6)
    feat = np.array([
        math.sin(2 * math.pi * hour / 24.0),
        math.cos(2 * math.pi * hour / 24.0),
        math.sin(2 * math.pi * dayofyear / 365.0),
        math.cos(2 * math.pi * dayofyear / 365.0),
        point["lat"],
        point["lon"],
        point["temp"],
        point["humidity"],
        point["cloud_cover"],
        spatial,
    ]).reshape(1, -1)
    pred = pipeline.predict(feat)[0]
    return float(max(0.0, pred))
