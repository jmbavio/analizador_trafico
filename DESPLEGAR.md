# 🚀 Guía de Despliegue - Sistema de Tráfico

## Opción 1: Streamlit Cloud (Recomendada - Gratuita)

Streamlit Cloud permite desplegar la app web gratuitamente.

### Paso 1: Preparar el repositorio

1. Crear una cuenta en [GitHub](https://github.com)
2. Crear un nuevo repositorio (ej: `sistema-trafico-mardel`)
3. Subir estos archivos al repositorio:
   - `app_trafico.py`
   - `requirements.txt`
   - `configuracion_ejemplo.json`
   - `ejemplo_deteccion.png`
   - `calibration_frame.png`

### Paso 2: Desplegar en Streamlit Cloud

1. Ir a [Streamlit Cloud](https://streamlit.io/cloud)
2. Iniciar sesión con GitHub
3. Click en "New app"
4. Seleccionar el repositorio
5. Configurar:
   - **Main file path:** `app_trafico.py`
   - **Python version:** 3.9+
6. Click en "Deploy"

### Paso 3: Esperar la instalación

- La primera vez tardará ~5 minutos (instala dependencias)
- El modelo YOLO se descarga automáticamente
- La app estará disponible en: `https://tu-app.streamlit.app`

---

## Opción 2: Railway (Alternativa)

[Railway](https://railway.app) también permite desplegar Streamlit.

1. Crear cuenta en Railway
2. Conectar con GitHub
3. New Project → Deploy from GitHub repo
4. Railway detectará automáticamente el proyecto

---

## Opción 3: Servidor Propio (VPS)

Si tienes un servidor VPS:

```bash
# 1. Clonar repositorio
git clone https://github.com/tu-usuario/sistema-trafico-mardel.git
cd sistema-trafico-mardel

# 2. Crear entorno virtual
python3 -m venv venv
source venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar con tmux/screen
tmux new -s trafico
streamlit run app_trafico.py --server.port 8501 --server.address 0.0.0.0
```

---

## ⚠️ Consideraciones Importantes

### Límite de Recursos (Streamlit Cloud gratuito)

- **RAM:** 1 GB
- **CPU:** 1 vCPU
- **Almacenamiento:** 1 GB
- **Tiempo de ejecución:** App se duerme después de inactividad

### Optimización para Cloud

El sistema está configurado para usar:
- Modelo YOLO nano (`yolov8n.pt`) - más rápido y liviano
- Skip frames cada 2 frames
- Procesamiento optimizado de memoria

### Para videos grandes

En la versión cloud, se recomienda:
- Usar la **Demo Simulada** para pruebas
- Subir videos de menos de 50 MB
- Para procesamiento masivo, usar `analizador_trafico.py` localmente

---

## 🔧 Configuración Adicional

### Variables de entorno (opcional)

Crear archivo `.streamlit/secrets.toml`:

```toml
[general]
velocidad_maxima = 60
distancia_metros = 10.0
```

### Personalización

Editar `app_trafico.py` para cambiar:
- Título y branding
- Colores del tema
- Líneas de referencia por defecto

---

## 📞 Soporte

Si tienes problemas con el despliegue:

1. Revisar logs en Streamlit Cloud Dashboard
2. Verificar que `requirements.txt` esté completo
3. Asegurar que `app_trafico.py` esté en la raíz del repo

---

## 🎉 ¡Listo!

Tu sistema de análisis de tráfico estará online en minutos.

URL típica: `https://sistema-trafico-mardel-xxx.streamlit.app`
