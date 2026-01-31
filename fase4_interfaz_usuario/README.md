# Fase 4 - Interfaz y Experiencia de Usuario

## Objetivo
Presentar resultados de forma atractiva, funcional y accionable mediante API REST y Dashboard interactivo.

## Estructura
```
fase4_interfaz_usuario/
|-- api/
|   |-- main.py           # FastAPI backend
|-- frontend/
|   |-- streamlit_app.py  # Dashboard Streamlit
|-- chatbot/              # Asistente IA
```

## API FastAPI

### Endpoints Disponibles

| Metodo | Endpoint | Descripcion |
|--------|----------|-------------|
| GET | / | Informacion del API |
| GET | /health | Estado del servicio |
| POST | /api/v1/predict | Prediccion de consumo |
| GET | /api/v1/predict/quick | Prediccion rapida |
| GET | /api/v1/anomalies | Listar anomalias |
| GET | /api/v1/anomalies/summary | Resumen de anomalias |
| GET | /api/v1/recommendations | Obtener recomendaciones |
| GET | /api/v1/stats | Estadisticas de consumo |
| GET | /api/v1/stats/hourly | Patron horario |
| POST | /api/v1/chat | Chatbot IA |

### Ejemplo de Uso

```python
import requests

# Prediccion
response = requests.post(
    "http://localhost:8000/api/v1/predict",
    json={
        "sede": "Tunja",
        "sector": "Comedores",
        "fecha_inicio": "2025-01-30T00:00:00",
        "dias_prediccion": 7
    }
)
print(response.json())

# Anomalias
response = requests.get(
    "http://localhost:8000/api/v1/anomalies",
    params={"sede": "Tunja", "dias": 7}
)
print(response.json())
```

### Documentacion Interactiva
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Dashboard Streamlit

### Caracteristicas
- **Dashboard**: Metricas principales y visualizaciones
- **Predicciones**: Generador de predicciones interactivo
- **Anomalias**: Visualizacion de anomalias detectadas
- **Recomendaciones**: Lista de acciones sugeridas
- **Chatbot**: Asistente IA para consultas

### Ejecucion

```bash
streamlit run frontend/streamlit_app.py
```

Acceder en: http://localhost:8501

## Chatbot IA

### Preguntas Soportadas

1. **Reduccion de consumo**
   - "¿Que acciones puedo tomar para reducir el consumo?"
   - "¿Como puedo ahorrar energia?"

2. **Patrones de consumo**
   - "¿Cual es el patron de consumo de los comedores?"
   - "Muestrame el consumo por hora"

3. **Comparacion de sedes**
   - "¿Cual sede consume mas?"
   - "Ranking de consumo por sede"

4. **Anomalias**
   - "¿Que anomalias hay esta semana?"
   - "Muestra alertas recientes"

## Ejecucion con Docker

```bash
# Solo API
docker-compose up api

# API + Dashboard
docker-compose up

# Desarrollo con Jupyter
docker-compose --profile dev up
```
