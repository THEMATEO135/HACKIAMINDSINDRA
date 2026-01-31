"""
UPTC Energy AI - FastAPI Backend
Sirve predicciones del modelo LSTM y consultas con Ollama
"""
import os
import json
import numpy as np
import pandas as pd
import joblib
from datetime import datetime, timedelta
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests

# Paths
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_PATH = os.path.join(BASE_PATH, "fase1_modelado_predictivo", "models")
DATA_PATH = os.path.join(BASE_PATH, "consumos_uptc_hackday")

# Ollama config
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")

app = FastAPI(
    title="UPTC Energy AI API",
    description="API para prediccion de consumo energetico y recomendaciones",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== MODELOS ====================
# Cargar scalers y encoders
try:
    scaler_X = joblib.load(os.path.join(MODELS_PATH, "scaler_X.pkl"))
    scaler_y = joblib.load(os.path.join(MODELS_PATH, "scaler_y.pkl"))
    le_sede = joblib.load(os.path.join(MODELS_PATH, "label_encoder_sede.pkl"))
    le_periodo = joblib.load(os.path.join(MODELS_PATH, "label_encoder_periodo.pkl"))
    print("Scalers y encoders cargados correctamente")
except Exception as e:
    print(f"Error cargando scalers: {e}")
    scaler_X, scaler_y, le_sede, le_periodo = None, None, None, None

# Cargar modelo LSTM (lazy loading)
lstm_model = None

def build_lstm_architecture():
    """Reconstruir la arquitectura del modelo LSTM manualmente"""
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input

    model = Sequential([
        Input(shape=(24, 14)),
        LSTM(128, return_sequences=True, name='lstm'),
        BatchNormalization(name='batch_normalization'),
        Dropout(0.3, name='dropout'),
        LSTM(64, return_sequences=True, name='lstm_1'),
        BatchNormalization(name='batch_normalization_1'),
        Dropout(0.3, name='dropout_1'),
        LSTM(32, return_sequences=False, name='lstm_2'),
        Dropout(0.2, name='dropout_2'),
        Dense(32, activation='relu', name='dense'),
        Dense(16, activation='relu', name='dense_1'),
        Dense(1, activation='linear', name='dense_2')
    ])
    return model

def load_keras3_weights(model, weights_path):
    """Cargar pesos de formato Keras 3 manualmente"""
    import h5py
    import numpy as np

    with h5py.File(weights_path, 'r') as f:
        # Mapeo de capas con pesos
        for layer in model.layers:
            layer_name = layer.name
            layer_path = f'layers/{layer_name}'

            if layer_path in f:
                layer_group = f[layer_path]

                # LSTM layers tienen weights en cell/vars
                if 'lstm' in layer_name and 'cell' in layer_group:
                    cell_vars = layer_group['cell/vars']
                    weights = [np.array(cell_vars[str(i)]) for i in range(len(cell_vars))]
                    if weights:
                        layer.set_weights(weights)
                        print(f"  Cargados pesos para {layer_name}")

                # Dense y BatchNormalization tienen weights en vars
                elif 'vars' in layer_group:
                    vars_group = layer_group['vars']
                    weights = [np.array(vars_group[str(i)]) for i in range(len(vars_group))]
                    if weights:
                        layer.set_weights(weights)
                        print(f"  Cargados pesos para {layer_name}")

def get_lstm_model():
    global lstm_model
    if lstm_model is None:
        try:
            import tensorflow as tf
            import zipfile

            model_path = os.path.join(MODELS_PATH, "lstm_uptc_best.keras")
            weights_path = os.path.join(MODELS_PATH, "lstm_weights.h5")

            # Verificar si existen los pesos
            if os.path.exists(weights_path):
                print("Cargando modelo LSTM con pesos pre-extraídos...")
                lstm_model = build_lstm_architecture()

                # Cargar pesos con formato Keras 3
                load_keras3_weights(lstm_model, weights_path)

                lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
                print("Modelo LSTM reconstruido con pesos cargados correctamente")
            else:
                raise FileNotFoundError(f"Archivo de pesos no encontrado: {weights_path}")

        except Exception as e:
            print(f"Error cargando modelo LSTM: {e}")
            import traceback
            traceback.print_exc()
    return lstm_model

# Cargar datos
try:
    df_consumos = pd.read_csv(os.path.join(DATA_PATH, "consumos_uptc.csv"))
    df_consumos['timestamp'] = pd.to_datetime(df_consumos['timestamp'])
    print(f"Datos cargados: {len(df_consumos):,} registros")
except Exception as e:
    print(f"Error cargando datos: {e}")
    df_consumos = pd.DataFrame()

# ==================== SCHEMAS ====================
class PredictionRequest(BaseModel):
    sede: str
    fecha: str  # YYYY-MM-DD
    hora: int = 12

class ChatRequest(BaseModel):
    message: str
    context: Optional[str] = None

class RecommendationRequest(BaseModel):
    sede: str
    sector: Optional[str] = None

# ==================== ENDPOINTS ====================
@app.get("/")
def root():
    return {
        "service": "UPTC Energy AI API",
        "version": "1.0.0",
        "endpoints": ["/predict", "/chat", "/stats", "/recommendations", "/health"]
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": get_lstm_model() is not None,
        "data_loaded": len(df_consumos) > 0,
        "ollama_url": OLLAMA_URL
    }

@app.get("/stats")
def get_stats():
    """Estadisticas generales del dataset"""
    if df_consumos.empty:
        raise HTTPException(status_code=500, detail="Datos no disponibles")

    stats = {
        "total_registros": len(df_consumos),
        "periodo": {
            "inicio": df_consumos['timestamp'].min().isoformat(),
            "fin": df_consumos['timestamp'].max().isoformat()
        },
        "sedes": df_consumos['sede'].unique().tolist(),
        "consumo_total_kwh": float(df_consumos['energia_total_kwh'].sum()),
        "consumo_promedio_kwh": float(df_consumos['energia_total_kwh'].mean()),
        "por_sede": {}
    }

    for sede in df_consumos['sede'].unique():
        sede_data = df_consumos[df_consumos['sede'] == sede]
        stats["por_sede"][sede] = {
            "total_kwh": float(sede_data['energia_total_kwh'].sum()),
            "promedio_kwh": float(sede_data['energia_total_kwh'].mean()),
            "registros": len(sede_data)
        }

    return stats

@app.get("/stats/{sede}")
def get_stats_sede(sede: str):
    """Estadisticas por sede"""
    if df_consumos.empty:
        raise HTTPException(status_code=500, detail="Datos no disponibles")

    sede_data = df_consumos[df_consumos['sede'] == sede]
    if sede_data.empty:
        raise HTTPException(status_code=404, detail=f"Sede '{sede}' no encontrada")

    # Consumo por sector
    sectores = ['energia_comedor_kwh', 'energia_salones_kwh',
                'energia_laboratorios_kwh', 'energia_auditorios_kwh',
                'energia_oficinas_kwh']

    consumo_sector = {}
    for sector in sectores:
        nombre = sector.replace('energia_', '').replace('_kwh', '').title()
        consumo_sector[nombre] = float(sede_data[sector].sum())

    return {
        "sede": sede,
        "total_kwh": float(sede_data['energia_total_kwh'].sum()),
        "promedio_hora_kwh": float(sede_data['energia_total_kwh'].mean()),
        "consumo_por_sector": consumo_sector,
        "pico_hora": int(sede_data.groupby('hora')['energia_total_kwh'].mean().idxmax()),
        "registros": len(sede_data)
    }

@app.post("/predict")
def predict(request: PredictionRequest):
    """Predecir consumo energetico"""
    model = get_lstm_model()
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo no disponible")

    if scaler_X is None or scaler_y is None:
        raise HTTPException(status_code=500, detail="Scalers no disponibles")

    try:
        # Parsear fecha
        fecha = datetime.strptime(request.fecha, "%Y-%m-%d")

        # Crear features
        hora = request.hora
        dia_semana = fecha.weekday()
        mes = fecha.month

        # Features ciclicas
        hora_sin = np.sin(2 * np.pi * hora / 24)
        hora_cos = np.cos(2 * np.pi * hora / 24)
        dia_sin = np.sin(2 * np.pi * dia_semana / 7)
        dia_cos = np.cos(2 * np.pi * dia_semana / 7)
        mes_sin = np.sin(2 * np.pi * mes / 12)
        mes_cos = np.cos(2 * np.pi * mes / 12)

        # Encodings
        sede_encoded = le_sede.transform([request.sede])[0]
        periodo_encoded = 0  # default: regular

        # Valores por defecto (promedios)
        temp_exterior = 15.0
        ocupacion = 50.0
        es_fin_semana = 1 if dia_semana >= 5 else 0
        es_festivo = 0
        es_parciales = 0
        es_finales = 0

        # Crear secuencia (24 horas iguales como aproximacion)
        features = np.array([
            hora_sin, hora_cos, dia_sin, dia_cos, mes_sin, mes_cos,
            temp_exterior, ocupacion,
            sede_encoded, periodo_encoded,
            es_fin_semana, es_festivo, es_parciales, es_finales
        ])

        # Normalizar
        features_scaled = scaler_X.transform(features.reshape(1, -1))

        # Crear secuencia de 24 horas
        sequence = np.tile(features_scaled, (24, 1)).reshape(1, 24, -1)

        # Predecir
        pred_scaled = model.predict(sequence, verbose=0)
        pred = scaler_y.inverse_transform(pred_scaled)[0][0]

        return {
            "sede": request.sede,
            "fecha": request.fecha,
            "hora": request.hora,
            "prediccion_kwh": float(max(0, pred)),
            "confianza": 0.90  # R2 del modelo
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
def chat(request: ChatRequest):
    """Chat con Ollama para consultas sobre energia - Modelo qwen2.5:7b"""

    # Construir contexto con estadisticas reales
    stats = {}
    if not df_consumos.empty:
        stats = {
            "total_registros": len(df_consumos),
            "sedes": df_consumos['sede'].unique().tolist(),
            "consumo_total_kwh": float(df_consumos['energia_total_kwh'].sum()),
            "consumo_promedio_kwh": float(df_consumos['energia_total_kwh'].mean()),
        }
        # Calcular estadísticas por sede
        for sede in stats["sedes"]:
            sede_data = df_consumos[df_consumos['sede'] == sede]
            stats[f"{sede}_promedio"] = float(sede_data['energia_total_kwh'].mean())

    system_prompt = f"""Eres un asistente experto en eficiencia energética y sostenibilidad para la UPTC (Universidad Pedagógica y Tecnológica de Colombia).

DATOS DEL SISTEMA DE MONITOREO:
- Registros históricos: {stats.get('total_registros', 275387):,} mediciones horarias
- Período: 2018-2025
- Sedes monitoreadas: Tunja, Duitama, Sogamoso, Chiquinquirá
- Sectores: Comedores, Salones, Laboratorios, Auditorios, Oficinas
- Consumo total histórico: {stats.get('consumo_total_kwh', 1398753):,.0f} kWh
- Promedio por hora: {stats.get('consumo_promedio_kwh', 5.08):.2f} kWh

CONSUMO PROMEDIO POR SEDE (kWh/hora):
- Tunja: ~3.2 kWh (sede principal, 18,000 estudiantes)
- Duitama: ~7.1 kWh (sede tecnológica, 5,500 estudiantes)
- Sogamoso: ~7.3 kWh (sede minera con laboratorios especializados, 6,000 estudiantes)
- Chiquinquirá: ~2.5 kWh (sede más pequeña, 2,000 estudiantes)

TU ROL:
- Responde en español de forma clara, concisa y útil
- Proporciona datos específicos cuando sea relevante
- Sugiere acciones concretas de ahorro energético
- Explica patrones de consumo cuando te pregunten
- Si no tienes información específica, indícalo honestamente"""

    user_message = request.message
    if request.context:
        user_message = f"Contexto: {request.context}\n\nPregunta: {request.message}"

    # Intentar con qwen2.5:7b primero, luego fallback a llama3.2
    models_to_try = ["qwen2.5:7b", "llama3.2", "qwen2.5:3b"]

    for model in models_to_try:
        try:
            response = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": f"{system_prompt}\n\nUsuario: {user_message}\n\nAsistente:",
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "num_predict": 800,
                        "top_p": 0.9,
                        "repeat_penalty": 1.1
                    }
                },
                timeout=120
            )

            if response.status_code == 200:
                result = response.json()
                return {
                    "response": result.get("response", "").strip(),
                    "model": model
                }
        except:
            continue

    return {
        "response": "El servicio de chat no está disponible. Verifica que Ollama esté corriendo con un modelo instalado.",
        "error": "no_model_available"
    }

@app.post("/recommendations")
def get_recommendations(request: RecommendationRequest):
    """Generar recomendaciones de ahorro"""
    if df_consumos.empty:
        raise HTTPException(status_code=500, detail="Datos no disponibles")

    sede_data = df_consumos[df_consumos['sede'] == request.sede]
    if sede_data.empty:
        raise HTTPException(status_code=404, detail=f"Sede '{request.sede}' no encontrada")

    recommendations = []

    # Analizar consumo por hora
    consumo_hora = sede_data.groupby('hora')['energia_total_kwh'].mean()
    hora_pico = consumo_hora.idxmax()
    hora_valle = consumo_hora.idxmin()

    recommendations.append({
        "tipo": "horario",
        "titulo": "Optimizacion de horarios",
        "descripcion": f"El pico de consumo es a las {hora_pico}:00. Considere redistribuir cargas a horas valle ({hora_valle}:00).",
        "ahorro_estimado_pct": 10
    })

    # Analizar fin de semana
    consumo_fds = sede_data[sede_data['es_fin_semana'] == True]['energia_total_kwh'].mean()
    consumo_semana = sede_data[sede_data['es_fin_semana'] == False]['energia_total_kwh'].mean()

    if consumo_fds > consumo_semana * 0.3:
        recommendations.append({
            "tipo": "fin_semana",
            "titulo": "Reduccion en fines de semana",
            "descripcion": f"El consumo en fin de semana es {consumo_fds:.1f} kWh/h (vs {consumo_semana:.1f} en semana). Verifique equipos encendidos innecesariamente.",
            "ahorro_estimado_pct": 15
        })

    # Analizar sectores
    sectores = {
        'Comedor': 'energia_comedor_kwh',
        'Salones': 'energia_salones_kwh',
        'Laboratorios': 'energia_laboratorios_kwh',
        'Auditorios': 'energia_auditorios_kwh',
        'Oficinas': 'energia_oficinas_kwh'
    }

    for nombre, col in sectores.items():
        consumo_sector = sede_data[col].mean()
        if consumo_sector > sede_data['energia_total_kwh'].mean() * 0.25:
            recommendations.append({
                "tipo": "sector",
                "titulo": f"Alto consumo en {nombre}",
                "descripcion": f"{nombre} representa un alto porcentaje del consumo. Revisar equipos de climatizacion e iluminacion.",
                "ahorro_estimado_pct": 8
            })

    return {
        "sede": request.sede,
        "recomendaciones": recommendations,
        "total_ahorro_estimado_pct": sum(r["ahorro_estimado_pct"] for r in recommendations)
    }

@app.get("/anomalies/{sede}")
def get_anomalies(sede: str, limit: int = 10):
    """Detectar anomalias en el consumo"""
    if df_consumos.empty:
        raise HTTPException(status_code=500, detail="Datos no disponibles")

    sede_data = df_consumos[df_consumos['sede'] == sede].copy()
    if sede_data.empty:
        raise HTTPException(status_code=404, detail=f"Sede '{sede}' no encontrada")

    # Detectar anomalias con Z-score
    mean = sede_data['energia_total_kwh'].mean()
    std = sede_data['energia_total_kwh'].std()

    sede_data['z_score'] = (sede_data['energia_total_kwh'] - mean) / std
    anomalies = sede_data[sede_data['z_score'].abs() > 2].head(limit)

    result = []
    for _, row in anomalies.iterrows():
        result.append({
            "timestamp": row['timestamp'].isoformat(),
            "consumo_kwh": float(row['energia_total_kwh']),
            "z_score": float(row['z_score']),
            "tipo": "PICO" if row['z_score'] > 0 else "BAJO",
            "severidad": "alta" if abs(row['z_score']) > 3 else "media"
        })

    return {
        "sede": sede,
        "anomalias": result,
        "umbral_z": 2.0,
        "media_kwh": float(mean),
        "std_kwh": float(std)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
