# Fase 1 - Modelado Predictivo

## Objetivo
Predecir consumo electrico, de agua y emisiones de CO2 para los proximos dias/semanas, desglosado por sede y sector.

## Estructura
```
fase1_modelado_predictivo/
|-- data/                    # Datos generados y procesados
|-- models/                  # Modelos entrenados
|-- notebooks/               # Jupyter notebooks de analisis
|-- src/
    |-- generate_data.py     # Generador de datos sinteticos
    |-- train_tensorflow.py  # Entrenamiento con TensorFlow
    |-- EnergyPrediction.cs  # Modelo ML.NET (C#)
```

## Variables del Dataset

| Variable | Descripcion |
|----------|-------------|
| timestamp | Fecha y hora del registro |
| sede | Tunja, Duitama, Sogamoso, Chiquinquira |
| sector | Comedores, Salones, Laboratorios, Auditorios, Oficinas |
| consumo_kwh | Consumo energetico en kWh |
| temperatura_exterior | Temperatura en grados Celsius |
| ocupacion_estimada | Porcentaje de ocupacion (0-100) |
| periodo_academico | semestre, parciales, finales, vacaciones |
| es_fin_semana | Indicador booleano |
| hora_sin, hora_cos | Features ciclicos para hora |
| dia_sin, dia_cos | Features ciclicos para dia |

## Modelos Implementados

### TensorFlow/Keras
1. **LSTM Basico**: Red LSTM de 3 capas para secuencias temporales
2. **BiLSTM**: LSTM bidireccional para capturar dependencias pasadas y futuras
3. **CNN-LSTM Hibrido**: Combinacion de convolucion 1D con LSTM

### ML.NET (C#)
1. **FastTree**: Gradient Boosting Decision Trees
2. **LightGBM**: Optimizado para grandes datasets
3. **SDCA**: Stochastic Dual Coordinate Ascent

## Uso

### Generar datos sinteticos
```bash
python src/generate_data.py
```

### Entrenar modelos TensorFlow
```bash
python src/train_tensorflow.py
```

### Entrenar modelos ML.NET
```bash
cd src
dotnet run
```

## Metricas de Evaluacion

- **MAE** (Mean Absolute Error): Error promedio absoluto
- **RMSE** (Root Mean Squared Error): Raiz del error cuadratico medio
- **R2**: Coeficiente de determinacion
- **MAPE**: Error porcentual absoluto medio

## Resultados Esperados

| Modelo | MAE (kWh) | RMSE (kWh) | R2 |
|--------|-----------|------------|-----|
| LSTM | ~2.5 | ~3.8 | >0.85 |
| BiLSTM | ~2.3 | ~3.5 | >0.87 |
| FastTree | ~2.8 | ~4.0 | >0.82 |
