"""
Sistema de Análisis de Tráfico Vehicular - Mar del Plata
Esquina Sanz y Ordoqui
Aplicación Web con Streamlit
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import time
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Configuración de página
st.set_page_config(
    page_title="Análisis de Tráfico - Sanz y Ordoqui",
    page_icon="🚗",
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
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
    }
    .metric-label {
        font-size: 1rem;
        opacity: 0.9;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1E88E5;
    }
    .stButton>button {
        width: 100%;
        background-color: #1E88E5;
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 8px;
    }
    .stButton>button:hover {
        background-color: #1565C0;
    }
</style>
""", unsafe_allow_html=True)

# Inicialización de variables de sesión
if 'detecciones' not in st.session_state:
    st.session_state.detecciones = []
if 'procesando' not in st.session_state:
    st.session_state.procesando = False
if 'config' not in st.session_state:
    st.session_state.config = {
        'linea_inicio': [(100, 300), (500, 300)],
        'linea_fin': [(100, 400), (500, 400)],
        'distancia_metros': 10.0,
        'umbral_confianza': 0.5,
        'clases_detectar': ['car', 'truck', 'bus', 'motorcycle'],
        'velocidad_maxima': 60
    }

# Funciones de utilidad
@st.cache_resource
def cargar_modelo():
    """Carga el modelo YOLO para detección de vehículos"""
    try:
        from ultralytics import YOLO
        # Usar modelo nano para velocidad (cambiar a 'yolov8s.pt' para mejor precisión)
        modelo = YOLO('yolov8n.pt')
        return modelo
    except Exception as e:
        st.error(f"Error cargando modelo: {e}")
        return None

def calcular_velocidad(tiempo_segundos, distancia_metros):
    """Calcula velocidad en km/h"""
    if tiempo_segundos <= 0:
        return 0
    velocidad_ms = distancia_metros / tiempo_segundos
    velocidad_kmh = velocidad_ms * 3.6
    return round(velocidad_kmh, 1)

def punto_a_linea_distancia(punto, linea_inicio, linea_fin):
    """Calcula la distancia de un punto a una línea"""
    x, y = punto
    x1, y1 = linea_inicio
    x2, y2 = linea_fin
    
    numerador = abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1)
    denominador = np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
    
    if denominador == 0:
        return float('inf')
    return numerador / denominador

def cruzo_linea(centro_anterior, centro_actual, linea):
    """Verifica si un punto cruzó una línea"""
    x1, y1 = linea[0]
    x2, y2 = linea[1]
    
    # Ecuación de la línea: ax + by + c = 0
    a = y2 - y1
    b = x1 - x2
    c = x2 * y1 - x1 * y2
    
    # Valores de la línea en los puntos
    val_anterior = a * centro_anterior[0] + b * centro_anterior[1] + c
    val_actual = a * centro_actual[0] + b * centro_actual[1] + c
    
    # Si cambió de signo, cruzó la línea
    return val_anterior * val_actual < 0

class RastreadorVehiculo:
    """Rastrea vehículos entre frames"""
    
    def __init__(self, distancia_max=50):
        self.vehiculos = {}
        self.contador_id = 0
        self.distancia_max = distancia_max
        
    def actualizar(self, detecciones):
        """Actualiza el rastreo con nuevas detecciones"""
        nuevos_vehiculos = {}
        
        for det in detecciones:
            x1, y1, x2, y2, conf, clase = det
            centro = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            # Buscar vehículo existente más cercano
            mejor_id = None
            mejor_dist = float('inf')
            
            for vid, vdata in self.vehiculos.items():
                dist = np.sqrt((centro[0] - vdata['centro'][0])**2 + 
                              (centro[1] - vdata['centro'][1])**2)
                if dist < self.distancia_max and dist < mejor_dist:
                    mejor_dist = dist
                    mejor_id = vid
            
            if mejor_id is not None:
                nuevos_vehiculos[mejor_id] = {
                    'centro': centro,
                    'bbox': (x1, y1, x2, y2),
                    'conf': conf,
                    'clase': clase,
                    'historial': self.vehiculos[mejor_id]['historial'] + [centro],
                    'tiempo_inicio': self.vehiculos[mejor_id]['tiempo_inicio'],
                    'cruzo_inicio': self.vehiculos[mejor_id]['cruzo_inicio'],
                    'cruzo_fin': self.vehiculos[mejor_id]['cruzo_fin']
                }
            else:
                self.contador_id += 1
                nuevos_vehiculos[self.contador_id] = {
                    'centro': centro,
                    'bbox': (x1, y1, x2, y2),
                    'conf': conf,
                    'clase': clase,
                    'historial': [centro],
                    'tiempo_inicio': time.time(),
                    'cruzo_inicio': False,
                    'cruzo_fin': False
                }
        
        self.vehiculos = nuevos_vehiculos
        return self.vehiculos

def procesar_video_stream(video_source, config, progress_bar, status_text):
    """Procesa video y retorna detecciones"""
    
    # Cargar modelo
    modelo = cargar_modelo()
    if modelo is None:
        return []
    
    # Abrir video
    if isinstance(video_source, str) and video_source.startswith('http'):
        cap = cv2.VideoCapture(video_source)
    else:
        cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        st.error("No se pudo abrir la fuente de video")
        return []
    
    # Obtener propiedades del video
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    rastreador = RastreadorVehiculo()
    detecciones_completas = []
    frame_count = 0
    
    # Zona de visualización
    frame_placeholder = st.empty()
    
    while cap.isOpened() and st.session_state.procesando:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Actualizar progreso
        if total_frames > 0:
            progreso = min(frame_count / total_frames, 1.0)
            progress_bar.progress(progreso)
            status_text.text(f"Procesando frame {frame_count}/{total_frames}")
        
        # Procesar solo cada N frames para velocidad
        if frame_count % 2 != 0:
            continue
        
        # Detección con YOLO
        resultados = modelo(frame, verbose=False)
        
        # Extraer detecciones
        detecciones_frame = []
        for r in resultados:
            for box in r.boxes:
                conf = float(box.conf[0])
                clase_idx = int(box.cls[0])
                clase = modelo.names[clase_idx]
                
                if conf >= config['umbral_confianza'] and clase in config['clases_detectar']:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detecciones_frame.append((x1, y1, x2, y2, conf, clase))
        
        # Actualizar rastreador
        vehiculos = rastreador.actualizar(detecciones_frame)
        
        # Verificar cruces de línea
        for vid, vdata in vehiculos.items():
            if len(vdata['historial']) >= 2:
                centro_ant = vdata['historial'][-2]
                centro_act = vdata['centro']
                
                # Verificar cruce de línea de inicio
                if not vdata['cruzo_inicio'] and cruzo_linea(centro_ant, centro_act, config['linea_inicio']):
                    vdata['cruzo_inicio'] = True
                    vdata['tiempo_inicio'] = time.time()
                
                # Verificar cruce de línea de fin
                if vdata['cruzo_inicio'] and not vdata['cruzo_fin'] and cruzo_linea(centro_ant, centro_act, config['linea_fin']):
                    vdata['cruzo_fin'] = True
                    tiempo_fin = time.time()
                    tiempo_total = tiempo_fin - vdata['tiempo_inicio']
                    velocidad = calcular_velocidad(tiempo_total, config['distancia_metros'])
                    
                    # Guardar detección completa
                    deteccion = {
                        'id': vid,
                        'timestamp': datetime.now(),
                        'clase': vdata['clase'],
                        'confianza': round(vdata['conf'], 3),
                        'velocidad_kmh': velocidad,
                        'tiempo_segundos': round(tiempo_total, 2),
                        'direccion': 'Norte-Sur' if centro_act[1] > centro_ant[1] else 'Sur-Norte'
                    }
                    detecciones_completas.append(deteccion)
                    st.session_state.detecciones.append(deteccion)
        
        # Visualizar frame
        frame_vis = frame.copy()
        
        # Dibujar líneas
        cv2.line(frame_vis, config['linea_inicio'][0], config['linea_inicio'][1], (0, 255, 0), 2)
        cv2.line(frame_vis, config['linea_fin'][0], config['linea_fin'][1], (0, 0, 255), 2)
        
        # Dibujar vehículos
        for vid, vdata in vehiculos.items():
            x1, y1, x2, y2 = vdata['bbox']
            color = (255, 255, 0) if vdata['cruzo_inicio'] else (255, 0, 0)
            cv2.rectangle(frame_vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame_vis, f"ID:{vid} {vdata['clase']}", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Convertir BGR a RGB para Streamlit
        frame_rgb = cv2.cvtColor(frame_vis, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
    
    cap.release()
    st.session_state.procesando = False
    
    return detecciones_completas

# ==================== INTERFAZ PRINCIPAL ====================

def main():
    # Header
    st.markdown('<div class="main-header">🚗 Sistema de Análisis de Tráfico Vehicular</div>', 
                unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Esquina Sanz y Ordoqui - Mar del Plata, Argentina</div>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuración")
        
        # Fuente de video
        st.subheader("Fuente de Video")
        tipo_fuente = st.radio("Seleccionar fuente:", 
                              ["📁 Archivo de video", "📷 Cámara en vivo", "🎥 Demo simulado"])
        
        video_file = None
        if tipo_fuente == "📁 Archivo de video":
            video_file = st.file_uploader("Subir video", type=['mp4', 'avi', 'mov'])
        elif tipo_fuente == "📷 Cámara en vivo":
            st.info("Ingrese URL de la cámara IP:")
            camara_url = st.text_input("URL de cámara", "http://192.168.1.100:8080/video")
        
        # Configuración de detección
        st.subheader("Parámetros de Detección")
        
        config = st.session_state.config
        config['umbral_confianza'] = st.slider("Confianza mínima", 0.1, 1.0, 0.5, 0.05)
        config['distancia_metros'] = st.number_input("Distancia entre líneas (m)", 
                                                      1.0, 100.0, 10.0, 0.5)
        config['velocidad_maxima'] = st.number_input("Velocidad máxima esperada (km/h)", 
                                                      10, 200, 60)
        
        # Clases a detectar
        st.subheader("Tipos de Vehículos")
        col1, col2 = st.columns(2)
        with col1:
            detectar_autos = st.checkbox("🚗 Autos", True)
            detectar_camionetas = st.checkbox("🚙 Camionetas", True)
        with col2:
            detectar_motos = st.checkbox("🏍️ Motos", True)
            detectar_camiones = st.checkbox("🚚 Camiones", True)
        
        clases = []
        if detectar_autos: clases.extend(['car'])
        if detectar_camionetas: clases.extend(['truck'])
        if detectar_motos: clases.extend(['motorcycle'])
        if detectar_camiones: clases.extend(['bus', 'truck'])
        config['clases_detectar'] = clases
        
        # Botones de control
        st.subheader("Control")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("▶️ Iniciar", type="primary"):
                if tipo_fuente == "📁 Archivo de video" and video_file is None:
                    st.warning("Por favor suba un video primero")
                else:
                    st.session_state.procesando = True
                    st.rerun()
        
        with col2:
            if st.button("⏹️ Detener"):
                st.session_state.procesando = False
                st.rerun()
        
        # Exportar datos
        if st.session_state.detecciones:
            st.subheader("📥 Exportar Datos")
            
            df = pd.DataFrame(st.session_state.detecciones)
            
            col1, col2 = st.columns(2)
            with col1:
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📄 CSV",
                    data=csv,
                    file_name=f"trafico_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
            with col2:
                # Excel
                import io
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    df.to_excel(writer, sheet_name='Detecciones', index=False)
                    
                    # Hoja de resumen
                    resumen = pd.DataFrame({
                        'Métrica': ['Total Vehículos', 'Velocidad Promedio', 'Velocidad Máxima', 
                                   'Autos', 'Camionetas', 'Motos', 'Camiones'],
                        'Valor': [
                            len(df),
                            f"{df['velocidad_kmh'].mean():.1f} km/h" if len(df) > 0 else "N/A",
                            f"{df['velocidad_kmh'].max():.1f} km/h" if len(df) > 0 else "N/A",
                            len(df[df['clase'] == 'car']),
                            len(df[df['clase'] == 'truck']),
                            len(df[df['clase'] == 'motorcycle']),
                            len(df[df['clase'].isin(['bus', 'truck'])])
                        ]
                    })
                    resumen.to_excel(writer, sheet_name='Resumen', index=False)
                
                st.download_button(
                    label="📊 Excel",
                    data=output.getvalue(),
                    file_name=f"trafico_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
        
        # Limpiar datos
        if st.button("🗑️ Limpiar Datos"):
            st.session_state.detecciones = []
            st.rerun()
    
    # Área principal
    tab1, tab2, tab3 = st.tabs(["📹 Video en Vivo", "📊 Dashboard", "📋 Datos Crudos"])
    
    with tab1:
        if st.session_state.procesando:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            if tipo_fuente == "🎥 Demo simulado":
                # Demo con datos simulados
                st.info("Modo Demo: Generando datos simulados de tráfico...")
                
                progress_bar = st.progress(0)
                for i in range(100):
                    if not st.session_state.procesando:
                        break
                    time.sleep(0.05)
                    progress_bar.progress(i + 1)
                    
                    # Generar detección simulada cada 10 frames
                    if i % 10 == 0:
                        import random
                        clases = ['car', 'truck', 'motorcycle']
                        deteccion = {
                            'id': len(st.session_state.detecciones) + 1,
                            'timestamp': datetime.now(),
                            'clase': random.choice(clases),
                            'confianza': round(random.uniform(0.7, 0.95), 3),
                            'velocidad_kmh': round(random.uniform(30, 80), 1),
                            'tiempo_segundos': round(random.uniform(1.5, 3.0), 2),
                            'direccion': random.choice(['Norte-Sur', 'Sur-Norte'])
                        }
                        st.session_state.detecciones.append(deteccion)
                
                st.session_state.procesando = False
                st.rerun()
            
            elif tipo_fuente == "📁 Archivo de video" and video_file:
                # Guardar archivo temporal
                tfile = Path(f"/tmp/{video_file.name}")
                tfile.write_bytes(video_file.read())
                
                procesar_video_stream(str(tfile), config, progress_bar, status_text)
                st.rerun()
        
        else:
            # Estado inactivo
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.info("""
                ### 🚗 Bienvenido al Sistema de Análisis de Tráfico
                
                **Ubicación:** Esquina Sanz y Ordoqui, Mar del Plata
                
                **Funcionalidades:**
                - 🔍 Detección automática de vehículos
                - 📏 Cálculo de velocidades en tiempo real
                - 📊 Generación de reportes CSV/Excel
                - 📈 Dashboard con estadísticas
                
                **Instrucciones:**
                1. Seleccione la fuente de video en el panel lateral
                2. Configure los parámetros de detección
                3. Haga clic en "▶️ Iniciar"
                4. Exporte los datos cuando termine
                
                **Nota:** Para usar con video propio, suba un archivo MP4, AVI o MOV.
                """)
    
    with tab2:
        if st.session_state.detecciones:
            df = pd.DataFrame(st.session_state.detecciones)
            
            # KPIs
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("🚗 Total Vehículos", len(df))
            
            with col2:
                vel_prom = df['velocidad_kmh'].mean() if len(df) > 0 else 0
                st.metric("📊 Vel. Promedio", f"{vel_prom:.1f} km/h")
            
            with col3:
                vel_max = df['velocidad_kmh'].max() if len(df) > 0 else 0
                st.metric("🚀 Vel. Máxima", f"{vel_max:.1f} km/h")
            
            with col4:
                excesos = len(df[df['velocidad_kmh'] > config['velocidad_maxima']])
                st.metric("⚠️ Excesos de Vel.", excesos)
            
            st.divider()
            
            # Gráficos
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📈 Distribución de Velocidades")
                fig_vel = px.histogram(df, x='velocidad_kmh', nbins=20,
                                       labels={'velocidad_kmh': 'Velocidad (km/h)', 'count': 'Cantidad'},
                                       color_discrete_sequence=['#1E88E5'])
                fig_vel.add_vline(x=config['velocidad_maxima'], line_dash="dash", 
                                  line_color="red", annotation_text="Límite")
                st.plotly_chart(fig_vel, use_container_width=True)
            
            with col2:
                st.subheader("🚗 Tipos de Vehículos")
                tipo_counts = df['clase'].value_counts().reset_index()
                tipo_counts.columns = ['Tipo', 'Cantidad']
                
                # Traducir nombres
                traduccion = {'car': 'Auto', 'truck': 'Camioneta/Camión', 
                             'motorcycle': 'Moto', 'bus': 'Colectivo'}
                tipo_counts['Tipo'] = tipo_counts['Tipo'].map(traduccion).fillna(tipo_counts['Tipo'])
                
                fig_tipo = px.pie(tipo_counts, values='Cantidad', names='Tipo',
                                  color_discrete_sequence=px.colors.sequential.Blues_r)
                st.plotly_chart(fig_tipo, use_container_width=True)
            
            # Gráfico temporal
            st.subheader("📊 Vehículos por Minuto")
            df['minuto'] = df['timestamp'].dt.floor('min')
            vehiculos_por_minuto = df.groupby('minuto').size().reset_index(name='cantidad')
            
            fig_tiempo = px.line(vehiculos_por_minuto, x='minuto', y='cantidad',
                                 labels={'minuto': 'Tiempo', 'cantidad': 'Vehículos'},
                                 markers=True)
            st.plotly_chart(fig_tiempo, use_container_width=True)
            
            # Tabla de excesos
            excesos_df = df[df['velocidad_kmh'] > config['velocidad_maxima']]
            if len(excesos_df) > 0:
                st.subheader(f"⚠️ Vehículos con Exceso de Velocidad ({len(excesos_df)})")
                st.dataframe(excesos_df[['timestamp', 'clase', 'velocidad_kmh', 'direccion']]
                            .sort_values('velocidad_kmh', ascending=False),
                            use_container_width=True)
        
        else:
            st.info("No hay datos disponibles. Inicie el análisis para ver estadísticas.")
    
    with tab3:
        if st.session_state.detecciones:
            df = pd.DataFrame(st.session_state.detecciones)
            
            # Filtros
            col1, col2 = st.columns(2)
            with col1:
                filtro_clase = st.multiselect("Filtrar por tipo:", 
                                              df['clase'].unique().tolist(),
                                              default=df['clase'].unique().tolist())
            with col2:
                vel_min, vel_max = st.slider("Rango de velocidad:", 
                                             0, int(df['velocidad_kmh'].max()) + 10,
                                             (0, int(df['velocidad_kmh'].max()) + 10))
            
            df_filtrado = df[(df['clase'].isin(filtro_clase)) & 
                            (df['velocidad_kmh'] >= vel_min) & 
                            (df['velocidad_kmh'] <= vel_max)]
            
            st.dataframe(df_filtrado, use_container_width=True)
            st.caption(f"Mostrando {len(df_filtrado)} de {len(df)} registros")
        else:
            st.info("No hay datos disponibles.")

if __name__ == "__main__":
    main()
