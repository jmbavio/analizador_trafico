# 🚗 Sistema de Análisis de Tráfico Vehicular

**Ubicación:** Esquina Sanz y Ordoqui, Mar del Plata, Argentina  
**Versión:** 1.0.0  
**Autor:** Sistema de Monitoreo de Tráfico

---

## 📋 Descripción

Sistema completo para el análisis de tráfico vehicular en tiempo real utilizando inteligencia artificial. Detecta vehículos, calcula velocidades y genera reportes detallados.

### ✨ Características Principales

- 🔍 **Detección en tiempo real** de autos, camionetas, motos y colectivos
- 📏 **Cálculo automático de velocidades** usando líneas de referencia
- 📊 **Dashboard interactivo** con estadísticas y gráficos
- 📥 **Exportación de datos** en CSV, Excel y JSON
- 🎥 **Procesamiento por lotes** de múltiples videos
- 🌐 **Interfaz web** con Streamlit
- 🎯 **Configuración flexible** para diferentes escenarios

---

## 🚀 Instalación Rápida

### 1. Clonar o descargar el sistema

```bash
cd sistema_trafico_mardel
```

### 2. Crear entorno virtual (recomendado)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Descargar modelo YOLO (automático)

El sistema descargará automáticamente el modelo `yolov8n.pt` en la primera ejecución.

---

## 📖 Uso

### 🌐 Modo 1: Interfaz Web (Streamlit)

La forma más fácil de usar el sistema con visualización en tiempo real:

```bash
streamlit run app_trafico.py
```

Se abrirá automáticamente en el navegador: `http://localhost:8501`

#### Funcionalidades de la Web:
- 📁 Subir videos propios
- 📷 Conectar cámara IP
- 🎥 Demo simulada sin video
- 📊 Dashboard con estadísticas en tiempo real
- 📥 Exportar a CSV/Excel

---

### ⚡ Modo 2: Procesamiento por Lotes

Para procesar múltiples videos o análisis masivos:

#### Video individual:
```bash
python analizador_trafico.py --video video.mp4 --salida ./resultados/
```

#### Directorio completo:
```bash
python analizador_trafico.py --directorio ./videos/ --salida ./reportes/
```

#### Con preview en tiempo real:
```bash
python analizador_trafico.py --video video.mp4 --preview
```

#### Con configuración personalizada:
```bash
python analizador_trafico.py --video video.mp4 --config mi_config.json
```

---

### 🎲 Modo 3: Demo Rápida

Para probar el sistema sin video real:

```bash
# Demo básica (100 vehículos)
python demo_rapida.py

# Demo con 200 vehículos
python demo_rapida.py --vehiculos 200

# Demo con gráficos
python demo_rapida.py --graficos
```

---

## ⚙️ Configuración

Crea un archivo `configuracion.json`:

```json
{
  "linea_inicio": [[100, 300], [500, 300]],
  "linea_fin": [[100, 400], [500, 400]],
  "distancia_metros": 10.0,
  "umbral_confianza": 0.5,
  "clases_detectar": ["car", "truck", "bus", "motorcycle"],
  "velocidad_maxima": 60,
  "modelo_yolo": "yolov8n.pt",
  "skip_frames": 2,
  "guardar_video": true,
  "mostrar_preview": false
}
```

### Parámetros:

| Parámetro | Descripción | Default |
|-----------|-------------|---------|
| `linea_inicio` | Coordenadas línea de inicio (px) | [[100,300],[500,300]] |
| `linea_fin` | Coordenadas línea de fin (px) | [[100,400],[500,400]] |
| `distancia_metros` | Distancia real entre líneas | 10.0 |
| `umbral_confianza` | Confianza mínima detección (0-1) | 0.5 |
| `velocidad_maxima` | Límite de velocidad (km/h) | 60 |
| `modelo_yolo` | Modelo YOLO (n/s/m/l/x) | yolov8n.pt |

---

## 📊 Reportes Generados

### Estructura de salida:

```
resultados/
├── detecciones_20240115_143022.csv      # Datos crudos
├── reporte_completo_20240115_143022.xlsx # Excel multi-hoja
│   ├── Detecciones
│   ├── Resumen
│   ├── Por_Hora
│   └── Velocidad_por_Tipo
├── datos_20240115_143022.json           # Datos en JSON
└── video_procesado.mp4                  # Video con anotaciones
```

### Métricas incluidas:

- 🚗 Total de vehículos detectados
- 📊 Velocidad promedio, mínima y máxima
- ⚠️ Excesos de velocidad
- 📋 Distribución por tipo de vehículo
- 🧭 Distribución por dirección
- 📈 Vehículos por hora

---

## 🎯 Calibración para Sanz y Ordoqui

Para obtener mediciones precisas en la esquina Sanz y Ordoqui:

### 1. Medir distancia real

```
Línea INICIO ───────────────────
         | 10 metros (medir en terreno)
         |
Línea FIN ──────────────────────
```

### 2. Ajustar coordenadas de líneas

Edita `configuracion.json` con las coordenadas de tu video:

```python
# Usar el calibration_frame.png para determinar coordenadas
# Las líneas deben ser perpendiculares al flujo de tráfico
```

### 3. Verificar precisión

- Comparar velocidades con radar/laser
- Ajustar `distancia_metros` si es necesario
- Tip: ±5% de error es aceptable

---

## 🖥️ Requisitos del Sistema

### Mínimos:
- Python 3.8+
- 4 GB RAM
- 2 GB espacio libre
- CPU con soporte AVX

### Recomendados:
- Python 3.10+
- 8 GB RAM
- GPU NVIDIA con CUDA (para procesamiento en tiempo real)
- 5 GB espacio libre

---

## 🐛 Solución de Problemas

### Error: "No module named 'ultralytics'"
```bash
pip install ultralytics
```

### Error: "CUDA out of memory"
- Usar modelo más pequeño: `yolov8n.pt`
- Aumentar `skip_frames` en configuración
- Procesar en CPU: `modelo = YOLO('yolov8n.pt', device='cpu')`

### Video no se abre
- Verificar formato (MP4, AVI, MOV soportados)
- Instalar codecs: `pip install opencv-python-headless`

### Velocidades incorrectas
- Verificar `distancia_metros` en configuración
- Ajustar posición de líneas en video
- Calibrar con vehículo de velocidad conocida

---

## 📁 Estructura del Proyecto

```
sistema_trafico_mardel/
├── app_trafico.py              # Interfaz web Streamlit
├── analizador_trafico.py       # Script de procesamiento batch
├── demo_rapida.py              # Generador de datos de demo
├── requirements.txt            # Dependencias
├── README.md                   # Este archivo
├── configuracion_ejemplo.json  # Ejemplo de configuración
├── ejemplo_deteccion.png       # Ejemplo de detección
├── calibration_frame.png       # Frame para calibración
└── resultados/                 # Directorio de salida
```

---

## 🔧 Desarrollo

### Ejecutar tests:
```bash
pytest tests/
```

### Formatear código:
```bash
black *.py
```

---

## 📞 Soporte

Para reportar problemas o sugerencias:

1. Revisar sección [Solución de Problemas](#-solución-de-problemas)
2. Verificar logs de error
3. Contactar al equipo de soporte

---

## 📄 Licencia

Este sistema fue desarrollado para el monitoreo de tráfico en Mar del Plata.

---

## 🙏 Créditos

- **YOLOv8** by Ultralytics - Detección de objetos
- **OpenCV** - Procesamiento de video
- **Streamlit** - Interfaz web
- **Plotly** - Visualizaciones interactivas

---

## 🗺️ Ubicación del Proyecto

**Esquina Sanz y Ordoqui**  
Mar del Plata, Buenos Aires, Argentina  
Coordenadas aproximadas: -38.0175, -57.6000

---

*Última actualización: Febrero 2025*
