"""
Entrenamiento con Datos Reales UPTC - IAMinds 2026
Usa: consumos_uptc_hackday/consumos_uptc.csv
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from datetime import datetime
import joblib

# TensorFlow
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (LSTM, Dense, Dropout, Bidirectional,
                                      Conv1D, MaxPooling1D, Flatten, Input,
                                      BatchNormalization, GRU)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# Sklearn
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Paths
BASE_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_PATH, "consumos_uptc_hackday")
MODELS_PATH = os.path.join(BASE_PATH, "fase1_modelado_predictivo", "models")

os.makedirs(MODELS_PATH, exist_ok=True)

print("=" * 60)
print("UPTC Energy AI - Entrenamiento con Datos Reales")
print("IAMinds 2026 Hackathon")
print("=" * 60)

# ==================== CARGA DE DATOS ====================
print("\n[1/6] Cargando datos reales...")

df = pd.read_csv(os.path.join(DATA_PATH, "consumos_uptc.csv"))
sedes_info = pd.read_csv(os.path.join(DATA_PATH, "sedes_uptc.csv"))

print(f"Registros cargados: {len(df):,}")
print(f"Columnas: {df.columns.tolist()}")
print(f"Periodo: {df['timestamp'].min()} a {df['timestamp'].max()}")

# ==================== LIMPIEZA DE DATOS ====================
print("\n[2/6] Limpiando datos...")

# Convertir timestamp
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Columnas de energia
energy_cols = [
    'energia_total_kwh', 'energia_comedor_kwh', 'energia_salones_kwh',
    'energia_laboratorios_kwh', 'energia_auditorios_kwh', 'energia_oficinas_kwh'
]

# Columnas numericas a limpiar
numeric_cols = energy_cols + ['temperatura_exterior_c', 'ocupacion_pct',
                              'agua_litros', 'potencia_total_kw', 'co2_kg']

# Contar missing values antes
missing_before = df[numeric_cols].isnull().sum()
print(f"Missing values antes: {missing_before.sum()}")

# Imputar missing values con la mediana por sede y hora
for col in numeric_cols:
    df[col] = df.groupby(['sede', 'hora'])[col].transform(
        lambda x: x.fillna(x.median())
    )

# Si aun quedan NaN, usar mediana global
for col in numeric_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

# Manejar outliers con IQR
def remove_outliers_iqr(series, factor=3.0):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - factor * IQR
    upper = Q3 + factor * IQR
    return series.clip(lower, upper)

for col in energy_cols:
    df[col] = df.groupby('sede')[col].transform(remove_outliers_iqr)

missing_after = df[numeric_cols].isnull().sum()
print(f"Missing values despues: {missing_after.sum()}")

# ==================== FEATURE ENGINEERING ====================
print("\n[3/6] Creando features...")

# Features ciclicas para hora
df['hora_sin'] = np.sin(2 * np.pi * df['hora'] / 24)
df['hora_cos'] = np.cos(2 * np.pi * df['hora'] / 24)

# Features ciclicas para dia de semana
df['dia_sin'] = np.sin(2 * np.pi * df['dia_semana'] / 7)
df['dia_cos'] = np.cos(2 * np.pi * df['dia_semana'] / 7)

# Features ciclicas para mes
df['mes_sin'] = np.sin(2 * np.pi * df['mes'] / 12)
df['mes_cos'] = np.cos(2 * np.pi * df['mes'] / 12)

# Encoding de sede
le_sede = LabelEncoder()
df['sede_encoded'] = le_sede.fit_transform(df['sede'])

# Encoding de periodo academico
le_periodo = LabelEncoder()
df['periodo_encoded'] = le_periodo.fit_transform(df['periodo_academico'].fillna('regular'))

# Variables binarias
df['es_fin_semana'] = df['es_fin_semana'].astype(int)
df['es_festivo'] = df['es_festivo'].astype(int)
df['es_semana_parciales'] = df['es_semana_parciales'].astype(int)
df['es_semana_finales'] = df['es_semana_finales'].astype(int)

# Guardar encoders
joblib.dump(le_sede, os.path.join(MODELS_PATH, 'label_encoder_sede.pkl'))
joblib.dump(le_periodo, os.path.join(MODELS_PATH, 'label_encoder_periodo.pkl'))

print(f"Features creados: {len(df.columns)} columnas")

# ==================== PREPARACION PARA LSTM ====================
print("\n[4/6] Preparando datos para LSTM...")

# Features para el modelo
feature_cols = [
    'hora_sin', 'hora_cos', 'dia_sin', 'dia_cos', 'mes_sin', 'mes_cos',
    'temperatura_exterior_c', 'ocupacion_pct',
    'sede_encoded', 'periodo_encoded',
    'es_fin_semana', 'es_festivo', 'es_semana_parciales', 'es_semana_finales'
]

# Target: energia total
target_col = 'energia_total_kwh'

# Ordenar por timestamp y sede
df = df.sort_values(['sede', 'timestamp']).reset_index(drop=True)

# Escalar features
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(df[feature_cols])
y_scaled = scaler_y.fit_transform(df[[target_col]])

# Guardar scalers
joblib.dump(scaler_X, os.path.join(MODELS_PATH, 'scaler_X.pkl'))
joblib.dump(scaler_y, os.path.join(MODELS_PATH, 'scaler_y.pkl'))

# Crear secuencias para LSTM
def create_sequences(X, y, seq_length=24):
    """Crea secuencias de seq_length horas para predecir la siguiente"""
    Xs, ys = [], []
    for i in range(len(X) - seq_length):
        Xs.append(X[i:(i + seq_length)])
        ys.append(y[i + seq_length])
    return np.array(Xs), np.array(ys)

SEQ_LENGTH = 24  # 24 horas de historia
X_seq, y_seq = create_sequences(X_scaled, y_scaled, SEQ_LENGTH)

print(f"Secuencias creadas: {X_seq.shape}")

# Split train/val/test
X_train, X_temp, y_train, y_temp = train_test_split(X_seq, y_seq, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# ==================== MODELO LSTM ====================
print("\n[5/6] Entrenando modelo LSTM...")

def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        BatchNormalization(),
        Dropout(0.3),

        LSTM(64, return_sequences=True),
        BatchNormalization(),
        Dropout(0.3),

        LSTM(32, return_sequences=False),
        Dropout(0.2),

        Dense(32, activation='relu'),
        Dense(16, activation='relu'),
        Dense(1)
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    return model

model = build_lstm_model((SEQ_LENGTH, len(feature_cols)))
model.summary()

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6),
    ModelCheckpoint(
        os.path.join(MODELS_PATH, 'lstm_uptc_best.keras'),
        monitor='val_loss',
        save_best_only=True
    )
]

# Entrenar
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

# Guardar modelo final
model.save(os.path.join(MODELS_PATH, 'lstm_uptc_final.keras'))
print(f"Modelo guardado en: {MODELS_PATH}")

# ==================== EVALUACION ====================
print("\n[6/6] Evaluando modelo...")

# Predicciones en test
y_pred_scaled = model.predict(X_test)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_true = scaler_y.inverse_transform(y_test)

# Metricas
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)
mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

print("\n" + "=" * 60)
print("RESULTADOS DEL MODELO")
print("=" * 60)
print(f"MAE:  {mae:.4f} kWh")
print(f"RMSE: {rmse:.4f} kWh")
print(f"R2:   {r2:.4f}")
print(f"MAPE: {mape:.2f}%")

# Guardar metricas
metrics = {
    'mae': mae,
    'rmse': rmse,
    'r2': r2,
    'mape': mape,
    'train_samples': len(X_train),
    'val_samples': len(X_val),
    'test_samples': len(X_test),
    'seq_length': SEQ_LENGTH,
    'features': feature_cols,
    'timestamp': datetime.now().isoformat()
}

import json
with open(os.path.join(MODELS_PATH, 'model_metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

# ==================== RESUMEN POR SEDE ====================
print("\n" + "=" * 60)
print("ESTADISTICAS POR SEDE")
print("=" * 60)

for sede in df['sede'].unique():
    sede_data = df[df['sede'] == sede]
    total_kwh = sede_data['energia_total_kwh'].sum()
    avg_kwh = sede_data['energia_total_kwh'].mean()
    print(f"\n{sede}:")
    print(f"  Total: {total_kwh:,.0f} kWh")
    print(f"  Promedio horario: {avg_kwh:.2f} kWh")
    print(f"  Registros: {len(sede_data):,}")

print("\n" + "=" * 60)
print("Entrenamiento completado!")
print("=" * 60)
