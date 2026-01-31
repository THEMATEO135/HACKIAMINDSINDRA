# Fase 2 - Deteccion de Anomalias y Patrones de Ineficiencia

## Objetivo
Identificar automaticamente situaciones de desperdicio o uso ineficiente energetico.

## Estructura
```
fase2_deteccion_anomalias/
|-- src/
|   |-- anomaly_detector.py  # Detectores de anomalias
|-- models/                   # Modelos entrenados
```

## Tipos de Anomalias Detectadas

### 1. Consumo Fuera de Horario
- Consumo alto en horas donde deberia ser minimo
- Ejemplo: Comedores consumiendo energia a las 3am

### 2. Consumo en Fin de Semana
- Consumo excesivo en dias no laborales
- Umbral: >50% del consumo de dia laboral

### 3. Picos Anomalos
- Consumo que excede 2.5 desviaciones estandar
- Indica posible falla o desperdicio

### 4. Consumo sin Ocupacion
- Alto consumo cuando la ocupacion es <20%
- Equipos encendidos sin necesidad

## Algoritmos Implementados

### Machine Learning
1. **Isolation Forest**: Detecta outliers aislando observaciones
2. **Local Outlier Factor (LOF)**: Detecta anomalias basadas en densidad local
3. **Autoencoder**: Red neuronal que aprende representacion normal

### Basado en Reglas
- Reglas de negocio especificas por sector
- Umbrales configurables por periodo academico

## Uso

```bash
python src/anomaly_detector.py
```

## Salidas

| Archivo | Descripcion |
|---------|-------------|
| anomalies_detected.csv | Anomalias detectadas por ML |
| rule_based_anomalies.csv | Anomalias por reglas de negocio |
| inefficient_sectors.csv | Sectores con patron ineficiente |

## Metricas

- **Precision**: % de anomalias correctamente identificadas
- **Recall**: % de anomalias reales detectadas
- **F1-Score**: Balance precision-recall
