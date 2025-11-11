# ProMet — Modelo predictivo de irradiancia solar

Este proyecto es un prototipo que combina interpolación espacial y temporal con regresión lineal múltiple para estimar la irradiancia solar en lugares sin medición directa, y provee una interfaz interactiva (Streamlit) para "jugar" con variables y ver cómo cambian las predicciones.

## Qué incluye

- `src/model.py`: generación de datos sintéticos, interpolación espacial (IDW), interpolación temporal y pipeline de regresión lineal.
- `src/app.py`: aplicación Streamlit para interactuar con el modelo.
- `requirements.txt`: dependencias Python.

## Requisitos

- Python 3.9+ (se recomienda crear un virtualenv)
- Windows PowerShell (las instrucciones de ejecución están adaptadas a PowerShell)

## Instalación (PowerShell)

1. Crear y activar un entorno virtual (opcional pero recomendado):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Instalar dependencias:

```powershell
pip install -r requirements.txt
```

## Ejecutar la aplicación

Desde la raíz del repositorio (donde está este README), ejecutar en PowerShell:

```powershell
streamlit run src/app.py
```

La aplicación abrirá una página local donde podrás:

- Ajustar latitud/longitud, fecha y hora.
- Modificar variables meteorológicas (temperatura, humedad, cobertura nubosa).
- Activar "condiciones optimizadas" (nubosidad = 0, temp óptima) para ver el potencial máximo.
- Obtener una predicción puntual y la curva horaria estimada para el día.

## Cómo funciona (resumen técnico)

- Generación de datos sintéticos: `generate_synthetic_data` crea estaciones distribuidas en una región y series horarias con variables meteorológicas sintéticas y una irradiancia simulada.
- Interpolación espacial: `idw_interpolate` usa inverse-distance weighting (IDW) para estimar un valor de referencia a partir de estaciones circundantes.
- Interpolación temporal: `temporal_interpolate` asegura series horarias completas por estación (resample + interpolate).
- Modelo: se construyen features que incluyen representación cíclica de hora y día del año, variables meteorológicas y una feature espacial (IDW). Se entrena una regresión lineal múltiple (con escalado) para predecir irradiancia.

## Notas y próximos pasos sugeridos

- El prototipo usa datos sintéticos; para un despliegue real deberías conectar datos reales (CSV de estaciones) y ajustar/validar el modelo.
- Opciones de mejora: usar Kriging u otro método geostadístico, modelos no lineales (RandomForest, XGBoost), y añadir cálculo de ángulo solar más preciso.

Si quieres, integro carga de CSV real, guardado/recuperación del modelo (pickle) y más visualizaciones (mapa con folium, exportar resultados).
