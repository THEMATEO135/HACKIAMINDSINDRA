"""
UPTC Energy AI - Dashboard Streamlit
Frontend para visualizacion y chat con IA
"""
import os
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime, timedelta

# Configuracion
API_URL = os.getenv("API_URL", "http://localhost:8000")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

st.set_page_config(
    page_title="UPTC Energy AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
    .stMetric > div {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">⚡ UPTC Energy AI</p>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: gray;">Sistema Inteligente de Gestion Energetica - Universidad Pedagogica y Tecnologica de Colombia</p>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navegacion")
page = st.sidebar.radio("Seleccionar seccion:", [
    "Dashboard",
    "Predicciones",
    "Anomalias",
    "Recomendaciones",
    "Chat IA"
])

# Cargar datos localmente
@st.cache_data(ttl=300)
def load_data():
    try:
        data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                  "consumos_uptc_hackday", "consumos_uptc.csv")
        if os.path.exists(data_path):
            df = pd.read_csv(data_path)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            return df
    except Exception as e:
        st.error(f"Error cargando datos: {e}")
    return pd.DataFrame()

@st.cache_data(ttl=60)
def get_api_stats():
    try:
        response = requests.get(f"{API_URL}/stats", timeout=5)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return None

df = load_data()

# ==================== DASHBOARD ====================
if page == "Dashboard":
    st.header("Dashboard General")

    if df.empty:
        st.warning("No se pudieron cargar los datos")
    else:
        # Metricas principales
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Total Registros",
                f"{len(df):,}",
                help="Registros horarios desde 2018"
            )

        with col2:
            total_kwh = df['energia_total_kwh'].sum()
            st.metric(
                "Consumo Total",
                f"{total_kwh/1e6:.2f} GWh",
                help="Consumo acumulado historico"
            )

        with col3:
            avg_kwh = df['energia_total_kwh'].mean()
            st.metric(
                "Promedio/Hora",
                f"{avg_kwh:.2f} kWh",
                help="Consumo promedio por hora"
            )

        with col4:
            sedes = df['sede'].nunique()
            st.metric(
                "Sedes",
                sedes,
                help="Campus monitoreados"
            )

        st.divider()

        # Graficos
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Consumo por Sede")
            consumo_sede = df.groupby('sede')['energia_total_kwh'].sum().reset_index()
            fig = px.pie(consumo_sede, values='energia_total_kwh', names='sede',
                        color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Consumo Promedio por Hora del Dia")
            consumo_hora = df.groupby('hora')['energia_total_kwh'].mean().reset_index()
            fig = px.bar(consumo_hora, x='hora', y='energia_total_kwh',
                        color='energia_total_kwh',
                        color_continuous_scale='Viridis')
            fig.update_layout(height=350, xaxis_title="Hora", yaxis_title="kWh")
            st.plotly_chart(fig, use_container_width=True)

        # Serie temporal
        st.subheader("Tendencia de Consumo Mensual")
        df_monthly = df.groupby([df['timestamp'].dt.to_period('M'), 'sede'])['energia_total_kwh'].sum().reset_index()
        df_monthly['timestamp'] = df_monthly['timestamp'].astype(str)
        fig = px.line(df_monthly, x='timestamp', y='energia_total_kwh', color='sede',
                     color_discrete_sequence=px.colors.qualitative.Set1)
        fig.update_layout(height=400, xaxis_title="Mes", yaxis_title="kWh Total")
        st.plotly_chart(fig, use_container_width=True)

        # Consumo por sector
        st.subheader("Distribucion por Sector")
        sectores = {
            'Comedor': df['energia_comedor_kwh'].sum(),
            'Salones': df['energia_salones_kwh'].sum(),
            'Laboratorios': df['energia_laboratorios_kwh'].sum(),
            'Auditorios': df['energia_auditorios_kwh'].sum(),
            'Oficinas': df['energia_oficinas_kwh'].sum()
        }
        df_sectores = pd.DataFrame(list(sectores.items()), columns=['Sector', 'Consumo_kWh'])
        fig = px.bar(df_sectores, x='Sector', y='Consumo_kWh',
                    color='Consumo_kWh', color_continuous_scale='RdYlGn_r')
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

# ==================== PREDICCIONES ====================
elif page == "Predicciones":
    st.header("Prediccion de Consumo")

    col1, col2, col3 = st.columns(3)

    with col1:
        sede = st.selectbox("Sede", df['sede'].unique() if not df.empty else ["Tunja"])

    with col2:
        fecha = st.date_input("Fecha", datetime.now() + timedelta(days=1))

    with col3:
        hora = st.slider("Hora", 0, 23, 12)

    if st.button("Predecir Consumo", type="primary"):
        with st.spinner("Calculando prediccion..."):
            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    json={"sede": sede, "fecha": str(fecha), "hora": hora},
                    timeout=30
                )
                if response.status_code == 200:
                    result = response.json()
                    col1, col2 = st.columns(2)
                    with col1:
                        st.success(f"**Prediccion:** {result['prediccion_kwh']:.2f} kWh")
                    with col2:
                        st.info(f"**Confianza:** {result['confianza']*100:.0f}%")
                else:
                    st.error(f"Error en la API: {response.text}")
            except requests.exceptions.ConnectionError:
                st.error("No se puede conectar con la API. Verifica que el servicio este corriendo.")
            except Exception as e:
                st.error(f"Error: {e}")

    # Mostrar grafico historico de la sede
    if not df.empty:
        st.subheader(f"Historial de {sede}")
        sede_data = df[df['sede'] == sede].copy()
        sede_data = sede_data.groupby(sede_data['timestamp'].dt.date)['energia_total_kwh'].sum().reset_index()
        sede_data.columns = ['Fecha', 'Consumo_kWh']
        fig = px.line(sede_data.tail(90), x='Fecha', y='Consumo_kWh')
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

# ==================== ANOMALIAS ====================
elif page == "Anomalias":
    st.header("Deteccion de Anomalias")

    sede = st.selectbox("Seleccionar Sede", df['sede'].unique() if not df.empty else ["Tunja"])

    if st.button("Detectar Anomalias", type="primary"):
        with st.spinner("Analizando patrones..."):
            try:
                response = requests.get(f"{API_URL}/anomalies/{sede}?limit=20", timeout=10)
                if response.status_code == 200:
                    result = response.json()

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Media", f"{result['media_kwh']:.2f} kWh")
                    with col2:
                        st.metric("Desv. Estandar", f"{result['std_kwh']:.2f} kWh")
                    with col3:
                        st.metric("Anomalias", len(result['anomalias']))

                    if result['anomalias']:
                        st.subheader("Anomalias Detectadas")
                        df_anom = pd.DataFrame(result['anomalias'])
                        st.dataframe(df_anom, use_container_width=True)
                    else:
                        st.success("No se detectaron anomalias significativas")
                else:
                    st.error(f"Error: {response.text}")
            except requests.exceptions.ConnectionError:
                st.error("No se puede conectar con la API")
            except Exception as e:
                st.error(f"Error: {e}")

# ==================== RECOMENDACIONES ====================
elif page == "Recomendaciones":
    st.header("Recomendaciones de Ahorro")

    sede = st.selectbox("Seleccionar Sede", df['sede'].unique() if not df.empty else ["Tunja"])

    if st.button("Generar Recomendaciones", type="primary"):
        with st.spinner("Analizando oportunidades de ahorro..."):
            try:
                response = requests.post(
                    f"{API_URL}/recommendations",
                    json={"sede": sede},
                    timeout=10
                )
                if response.status_code == 200:
                    result = response.json()

                    st.success(f"**Ahorro potencial total:** {result['total_ahorro_estimado_pct']}%")

                    for rec in result['recomendaciones']:
                        with st.expander(f"💡 {rec['titulo']}", expanded=True):
                            st.write(rec['descripcion'])
                            st.caption(f"Ahorro estimado: {rec['ahorro_estimado_pct']}%")
                else:
                    st.error(f"Error: {response.text}")
            except requests.exceptions.ConnectionError:
                st.error("No se puede conectar con la API")
            except Exception as e:
                st.error(f"Error: {e}")

# ==================== CHAT IA ====================
elif page == "Chat IA":
    st.header("Chat con IA - Asistente Energetico")

    # Historial de chat
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Mostrar historial
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Input del usuario
    if prompt := st.chat_input("Pregunta sobre consumo energetico..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Pensando..."):
                try:
                    response = requests.post(
                        f"{API_URL}/chat",
                        json={"message": prompt},
                        timeout=60
                    )
                    if response.status_code == 200:
                        result = response.json()
                        answer = result.get("response", "No pude procesar tu consulta.")
                    else:
                        answer = "Error al comunicarse con el asistente."
                except requests.exceptions.ConnectionError:
                    answer = "El servicio de chat no esta disponible. Verifica que Ollama este corriendo."
                except Exception as e:
                    answer = f"Error: {str(e)}"

                st.write(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

    # Boton para limpiar chat
    if st.button("Limpiar conversacion"):
        st.session_state.messages = []
        st.rerun()

# Footer
st.sidebar.divider()
st.sidebar.caption("UPTC Energy AI v1.0")
st.sidebar.caption("IAMinds 2026 Hackathon")
