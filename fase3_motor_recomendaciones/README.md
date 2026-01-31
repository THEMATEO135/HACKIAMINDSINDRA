# Fase 3 - Motor de Recomendaciones Inteligentes

## Objetivo
Traducir predicciones y anomalias detectadas en acciones concretas y personalizadas por sector.

## Estructura
```
fase3_motor_recomendaciones/
|-- src/
|   |-- recommendation_engine.py  # Motor de recomendaciones
|-- rules/                         # Reglas de negocio
```

## Arquitectura

```
+-------------------+     +------------------+     +-------------------+
| Anomalias         | --> | Motor de Reglas  | --> | Recomendaciones   |
| Detectadas        |     | + LlamaIndex     |     | Personalizadas    |
+-------------------+     +------------------+     +-------------------+
                                 |
                                 v
                         +------------------+
                         | Base de          |
                         | Conocimiento     |
                         +------------------+
```

## Componentes

### 1. Motor Basado en Reglas
- Mapea tipos de anomalias a acciones especificas
- Calcula ahorro potencial basado en exceso detectado
- Asigna prioridad segun severidad

### 2. LlamaIndex + LLM
- RAG (Retrieval Augmented Generation) con conocimiento de eficiencia energetica
- Genera explicaciones en lenguaje natural
- Contextualiza recomendaciones segun sede/sector

## Tipos de Recomendaciones

| Tipo Anomalia | Acciones Ejemplo |
|---------------|------------------|
| CONSUMO_FUERA_HORARIO | Verificar termostatos, instalar temporizadores |
| CONSUMO_FIN_SEMANA | Programar apagado HVAC, desconectar equipos |
| PICO_ANOMALO | Inspeccion electrica, revision de motores |
| CONSUMO_SIN_OCUPACION | Sensores de presencia, zonas independientes |

## Formato de Recomendacion

```
============================================================
COMEDORES - Sede Tunja
============================================================

Optimizar refrigeracion nocturna

DESCRIPCION:
El consumo de refrigeracion entre 2-5am es 35% superior al baseline

ACCIONES RECOMENDADAS:
  1. Verificar termostatos y estado de empaques
  2. Programar ciclos de desescarche optimos
  3. Instalar cortinas en camaras frias

IMPACTO ESTIMADO (mensual):
  - Ahorro energia: 3,600 kWh
  - Reduccion CO2: 453.6 kg
  - Ahorro economico: $3,060,000 COP

PRIORIDAD: ALTA
```

## Uso

```bash
python src/recommendation_engine.py
```

## Integracion con LLM

```python
# Configurar API key
export OPENAI_API_KEY="tu-api-key"

# El motor usara automaticamente el LLM para enriquecer recomendaciones
```
