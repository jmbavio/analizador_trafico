"""
Sistema de Análisis de Tráfico Vehicular - Procesamiento por Lotes
Mar del Plata - Esquina Sanz y Ordoqui

Este script procesa videos de tráfico de forma batch,
generando reportes completos de velocidades y conteos.

Uso:
    python analizador_trafico.py --video ruta/al/video.mp4 --config config.json
    python analizador_trafico.py --directorio ./videos/ --salida ./reportes/
"""

import cv2
import numpy as np
import pandas as pd
import json
import argparse
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict
import time
from tqdm import tqdm

# Intentar importar YOLO
try:
    from ultralytics import YOLO
except ImportError:
    print("❌ Error: ultralytics no está instalado.")
    print("   Instale con: pip install ultralytics")
    sys.exit(1)


class RastreadorVehiculo:
    """Rastrea vehículos entre frames usando IOU y distancia"""
    
    def __init__(self, distancia_max=80, frames_perdidos_max=5):
        self.vehiculos = {}
        self.contador_id = 0
        self.distancia_max = distancia_max
        self.frames_perdidos_max = frames_perdidos_max
        
    def calcular_iou(self, bbox1, bbox2):
        """Calcula Intersection Over Union entre dos bounding boxes"""
        x1, y1, x2, y2 = bbox1
        x3, y3, x4, y4 = bbox2
        
        xi1 = max(x1, x3)
        yi1 = max(y1, y3)
        xi2 = min(x2, x4)
        yi2 = min(y2, y4)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        box1_area = (x2 - x1) * (y2 - y1)
        box2_area = (x4 - x3) * (y4 - y3)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    def calcular_distancia_centros(self, bbox1, bbox2):
        """Calcula distancia entre centros de dos bboxes"""
        cx1 = (bbox1[0] + bbox1[2]) // 2
        cy1 = (bbox1[1] + bbox1[3]) // 2
        cx2 = (bbox2[0] + bbox2[2]) // 2
        cy2 = (bbox2[1] + bbox2[3]) // 2
        return np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
    
    def actualizar(self, detecciones):
        """
        Actualiza el rastreo con nuevas detecciones
        
        Args:
            detecciones: Lista de tuplas (x1, y1, x2, y2, conf, clase)
        
        Returns:
            Dict con vehículos rastreados
        """
        # Incrementar contador de frames perdidos
        for vid in list(self.vehiculos.keys()):
            self.vehiculos[vid]['frames_perdidos'] += 1
        
        # Eliminar vehículos no vistos por mucho tiempo
        for vid in list(self.vehiculos.keys()):
            if self.vehiculos[vid]['frames_perdidos'] > self.frames_perdidos_max:
                del self.vehiculos[vid]
        
        # Asociar detecciones con vehículos existentes
        asignaciones = {}
        detecciones_usadas = set()
        
        for vid, vdata in self.vehiculos.items():
            mejor_det = None
            mejor_score = -1
            
            for i, det in enumerate(detecciones):
                if i in detecciones_usadas:
                    continue
                
                x1, y1, x2, y2, conf, clase = det
                
                # Verificar que sea la misma clase
                if clase != vdata['clase']:
                    continue
                
                # Calcular score de matching (combinación de IOU y distancia)
                iou = self.calcular_iou(vdata['bbox'], (x1, y1, x2, y2))
                dist = self.calcular_distancia_centros(vdata['bbox'], (x1, y1, x2, y2))
                
                if dist < self.distancia_max:
                    score = iou + (1 - dist / self.distancia_max) * 0.5
                    if score > mejor_score:
                        mejor_score = score
                        mejor_det = i
            
            if mejor_det is not None and mejor_score > 0.3:
                asignaciones[vid] = mejor_det
                detecciones_usadas.add(mejor_det)
        
        # Crear nuevos vehículos para detecciones no asignadas
        nuevos_vehiculos = {}
        for i, det in enumerate(detecciones):
            if i in detecciones_usadas:
                continue
            
            x1, y1, x2, y2, conf, clase = det
            self.contador_id += 1
            
            nuevos_vehiculos[self.contador_id] = {
                'bbox': (x1, y1, x2, y2),
                'centro': ((x1 + x2) // 2, (y1 + y2) // 2),
                'conf': conf,
                'clase': clase,
                'historial': [((x1 + x2) // 2, (y1 + y2) // 2)],
                'frames_perdidos': 0,
                'tiempo_creacion': time.time(),
                'cruzo_linea_inicio': False,
                'cruzo_linea_fin': False,
                'tiempo_linea_inicio': None,
                'tiempo_linea_fin': None,
                'velocidad_calculada': None
            }
        
        # Actualizar vehículos existentes
        for vid, det_idx in asignaciones.items():
            det = detecciones[det_idx]
            x1, y1, x2, y2, conf, clase = det
            
            centro = ((x1 + x2) // 2, (y1 + y2) // 2)
            self.vehiculos[vid]['bbox'] = (x1, y1, x2, y2)
            self.vehiculos[vid]['centro'] = centro
            self.vehiculos[vid]['conf'] = conf
            self.vehiculos[vid]['frames_perdidos'] = 0
            self.vehiculos[vid]['historial'].append(centro)
            nuevos_vehiculos[vid] = self.vehiculos[vid]
        
        self.vehiculos = nuevos_vehiculos
        return self.vehiculos


class AnalizadorTrafico:
    """Analizador principal de tráfico vehicular"""
    
    def __init__(self, config_path=None):
        """
        Inicializa el analizador
        
        Args:
            config_path: Ruta al archivo de configuración JSON
        """
        self.config = self.cargar_configuracion(config_path)
        self.modelo = None
        self.rastreador = RastreadorVehiculo()
        self.detecciones_completas = []
        self.frame_count = 0
        
    def cargar_configuracion(self, config_path):
        """Carga configuración desde archivo o usa defaults"""
        config_default = {
            'linea_inicio': [[100, 300], [500, 300]],
            'linea_fin': [[100, 400], [500, 400]],
            'distancia_metros': 10.0,
            'umbral_confianza': 0.5,
            'clases_detectar': ['car', 'truck', 'bus', 'motorcycle'],
            'velocidad_maxima': 60,
            'modelo_yolo': 'yolov8n.pt',
            'skip_frames': 2,
            'guardar_video': True,
            'mostrar_preview': False
        }
        
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config_cargada = json.load(f)
                config_default.update(config_cargada)
                print(f"✅ Configuración cargada desde: {config_path}")
        else:
            print("ℹ️ Usando configuración por defecto")
        
        return config_default
    
    def cargar_modelo(self):
        """Carga el modelo YOLO"""
        print(f"📦 Cargando modelo YOLO: {self.config['modelo_yolo']}")
        self.modelo = YOLO(self.config['modelo_yolo'])
        print("✅ Modelo cargado correctamente")
    
    def punto_cruza_linea(self, punto_anterior, punto_actual, linea):
        """
        Determina si un punto cruzó una línea
        
        Returns:
            1 si cruzó de arriba hacia abajo, -1 si cruzó de abajo hacia arriba, 0 si no cruzó
        """
        x, y = linea[0]
        x2, y2 = linea[1]
        
        # Ecuación de la línea: ax + by + c = 0
        a = y2 - y
        b = x - x2
        c = x2 * y - x * y2
        
        val_anterior = a * punto_anterior[0] + b * punto_anterior[1] + c
        val_actual = a * punto_actual[0] + b * punto_actual[1] + c
        
        if val_anterior * val_actual < 0:  # Cambió de signo
            # Determinar dirección
            if val_anterior > 0:
                return 1  # Arriba -> Abajo
            else:
                return -1  # Abajo -> Arriba
        return 0
    
    def calcular_velocidad(self, tiempo_segundos):
        """Calcula velocidad en km/h"""
        if tiempo_segundos <= 0:
            return 0
        velocidad_ms = self.config['distancia_metros'] / tiempo_segundos
        return round(velocidad_ms * 3.6, 1)
    
    def procesar_frame(self, frame):
        """Procesa un frame individual"""
        detecciones_frame = []
        
        # Ejecutar detección
        resultados = self.modelo(frame, verbose=False)
        
        for r in resultados:
            for box in r.boxes:
                conf = float(box.conf[0])
                clase_idx = int(box.cls[0])
                clase = self.modelo.names[clase_idx]
                
                if conf >= self.config['umbral_confianza'] and clase in self.config['clases_detectar']:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detecciones_frame.append((x1, y1, x2, y2, conf, clase))
        
        # Actualizar rastreador
        vehiculos = self.rastreador.actualizar(detecciones_frame)
        
        # Verificar cruces de línea
        for vid, vdata in vehiculos.items():
            historial = vdata['historial']
            if len(historial) >= 2:
                punto_ant = historial[-2]
                punto_act = historial[-1]
                
                # Verificar línea de inicio
                if not vdata['cruzo_linea_inicio']:
                    cruce = self.punto_cruza_linea(punto_ant, punto_act, self.config['linea_inicio'])
                    if cruce != 0:
                        vdata['cruzo_linea_inicio'] = True
                        vdata['tiempo_linea_inicio'] = time.time()
                        vdata['direccion'] = 'Norte-Sur' if cruce == 1 else 'Sur-Norte'
                
                # Verificar línea de fin
                if vdata['cruzo_linea_inicio'] and not vdata['cruzo_linea_fin']:
                    cruce = self.punto_cruza_linea(punto_ant, punto_act, self.config['linea_fin'])
                    if cruce != 0:
                        vdata['cruzo_linea_fin'] = True
                        vdata['tiempo_linea_fin'] = time.time()
                        
                        # Calcular velocidad
                        tiempo_total = vdata['tiempo_linea_fin'] - vdata['tiempo_linea_inicio']
                        velocidad = self.calcular_velocidad(tiempo_total)
                        vdata['velocidad_calculada'] = velocidad
                        
                        # Guardar detección completa
                        deteccion = {
                            'id_vehiculo': vid,
                            'timestamp': datetime.now(),
                            'clase': vdata['clase'],
                            'confianza': round(vdata['conf'], 3),
                            'velocidad_kmh': velocidad,
                            'tiempo_entre_lineas_s': round(tiempo_total, 2),
                            'distancia_m': self.config['distancia_metros'],
                            'direccion': vdata.get('direccion', 'Desconocida'),
                            'exceso_velocidad': velocidad > self.config['velocidad_maxima']
                        }
                        self.detecciones_completas.append(deteccion)
        
        return vehiculos
    
    def visualizar_frame(self, frame, vehiculos):
        """Dibuja información visual en el frame"""
        frame_vis = frame.copy()
        h, w = frame_vis.shape[:2]
        
        # Dibujar líneas de referencia
        linea_inicio = tuple(map(tuple, self.config['linea_inicio']))
        linea_fin = tuple(map(tuple, self.config['linea_fin']))
        
        cv2.line(frame_vis, linea_inicio[0], linea_inicio[1], (0, 255, 0), 2)
        cv2.putText(frame_vis, "INICIO", linea_inicio[0], 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.line(frame_vis, linea_fin[0], linea_fin[1], (0, 0, 255), 2)
        cv2.putText(frame_vis, "FIN", linea_fin[0], 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Dibujar vehículos
        for vid, vdata in vehiculos.items():
            x1, y1, x2, y2 = vdata['bbox']
            
            # Color según estado
            if vdata['velocidad_calculada']:
                color = (0, 255, 255)  # Amarillo - completado
            elif vdata['cruzo_linea_inicio']:
                color = (255, 255, 0)  # Cyan - en progreso
            else:
                color = (255, 0, 0)    # Azul - detectado
            
            cv2.rectangle(frame_vis, (x1, y1), (x2, y2), color, 2)
            
            # Etiqueta
            etiqueta = f"ID:{vid} {vdata['clase']}"
            if vdata['velocidad_calculada']:
                etiqueta += f" {vdata['velocidad_calculada']}km/h"
            
            cv2.putText(frame_vis, etiqueta, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Información general
        info_y = 30
        cv2.putText(frame_vis, f"Frame: {self.frame_count}", (10, info_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame_vis, f"Vehiculos activos: {len(vehiculos)}", (10, info_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame_vis, f"Total detectados: {len(self.detecciones_completas)}", (10, info_y + 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame_vis
    
    def procesar_video(self, video_path, salida_path=None):
        """
        Procesa un video completo
        
        Args:
            video_path: Ruta al video de entrada
            salida_path: Ruta para guardar video procesado (opcional)
        
        Returns:
            DataFrame con detecciones
        """
        print(f"\n{'='*60}")
        print(f"🎬 Procesando video: {video_path}")
        print(f"{'='*60}\n")
        
        # Abrir video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Error: No se pudo abrir el video: {video_path}")
            return pd.DataFrame()
        
        # Propiedades del video
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"📊 Propiedades del video:")
        print(f"   - Resolución: {width}x{height}")
        print(f"   - FPS: {fps}")
        print(f"   - Frames totales: {total_frames}")
        print(f"   - Duración: {timedelta(seconds=int(total_frames/fps))}")
        print()
        
        # Configurar video de salida
        writer = None
        if salida_path and self.config['guardar_video']:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(salida_path, fourcc, fps, (width, height))
            print(f"💾 Video de salida: {salida_path}\n")
        
        # Reiniciar estado
        self.rastreador = RastreadorVehiculo()
        self.detecciones_completas = []
        self.frame_count = 0
        
        # Procesar frames
        pbar = tqdm(total=total_frames, desc="Procesando", unit="frames")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            
            # Skip frames para velocidad
            if self.frame_count % self.config['skip_frames'] != 0:
                pbar.update(1)
                continue
            
            # Procesar frame
            vehiculos = self.procesar_frame(frame)
            
            # Visualizar
            frame_vis = self.visualizar_frame(frame, vehiculos)
            
            # Guardar frame
            if writer:
                writer.write(frame_vis)
            
            # Mostrar preview
            if self.config['mostrar_preview']:
                cv2.imshow('Analisis de Trafico', frame_vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⚠️ Procesamiento interrumpido por usuario")
                    break
            
            pbar.update(1)
        
        pbar.close()
        cap.release()
        if writer:
            writer.release()
        if self.config['mostrar_preview']:
            cv2.destroyAllWindows()
        
        print(f"\n✅ Procesamiento completado")
        print(f"   - Frames procesados: {self.frame_count}")
        print(f"   - Vehículos detectados: {len(self.detecciones_completas)}")
        
        return pd.DataFrame(self.detecciones_completas)
    
    def generar_reporte(self, df, output_dir):
        """Genera reportes en múltiples formatos"""
        
        if len(df) == 0:
            print("⚠️ No hay datos para generar reporte")
            return
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n📊 Generando reportes en: {output_dir}")
        
        # 1. CSV
        csv_path = output_dir / f"detecciones_{timestamp}.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"   ✅ CSV: {csv_path}")
        
        # 2. Excel con múltiples hojas
        excel_path = output_dir / f"reporte_completo_{timestamp}.xlsx"
        
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # Hoja de detecciones
            df.to_excel(writer, sheet_name='Detecciones', index=False)
            
            # Hoja de resumen
            resumen = {
                'Métrica': [
                    'Total Vehículos',
                    'Velocidad Promedio (km/h)',
                    'Velocidad Mínima (km/h)',
                    'Velocidad Máxima (km/h)',
                    'Desviación Estándar (km/h)',
                    'Vehículos con Exceso de Velocidad',
                    'Porcentaje de Excesos',
                    'Autos',
                    'Camionetas/Camiones',
                    'Motos',
                    'Dirección Norte-Sur',
                    'Dirección Sur-Norte'
                ],
                'Valor': [
                    len(df),
                    round(df['velocidad_kmh'].mean(), 2),
                    round(df['velocidad_kmh'].min(), 2),
                    round(df['velocidad_kmh'].max(), 2),
                    round(df['velocidad_kmh'].std(), 2),
                    len(df[df['exceso_velocidad'] == True]),
                    f"{len(df[df['exceso_velocidad'] == True]) / len(df) * 100:.1f}%",
                    len(df[df['clase'] == 'car']),
                    len(df[df['clase'].isin(['truck', 'bus'])]),
                    len(df[df['clase'] == 'motorcycle']),
                    len(df[df['direccion'] == 'Norte-Sur']),
                    len(df[df['direccion'] == 'Sur-Norte'])
                ]
            }
            pd.DataFrame(resumen).to_excel(writer, sheet_name='Resumen', index=False)
            
            # Hoja de distribución por horas
            df['hora'] = pd.to_datetime(df['timestamp']).dt.hour
            por_hora = df.groupby('hora').size().reset_index(name='cantidad')
            por_hora.to_excel(writer, sheet_name='Por_Hora', index=False)
            
            # Hoja de velocidades por tipo
            vel_por_tipo = df.groupby('clase')['velocidad_kmh'].agg(['count', 'mean', 'min', 'max']).reset_index()
            vel_por_tipo.columns = ['Tipo', 'Cantidad', 'Promedio', 'Mínima', 'Máxima']
            vel_por_tipo.to_excel(writer, sheet_name='Velocidad_por_Tipo', index=False)
        
        print(f"   ✅ Excel: {excel_path}")
        
        # 3. JSON
        json_path = output_dir / f"datos_{timestamp}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({
                'metadata': {
                    'fecha_generacion': datetime.now().isoformat(),
                    'ubicacion': 'Sanz y Ordoqui, Mar del Plata',
                    'total_vehiculos': len(df),
                    'configuracion': self.config
                },
                'detecciones': df.to_dict('records')
            }, f, indent=2, default=str)
        print(f"   ✅ JSON: {json_path}")
        
        return {
            'csv': csv_path,
            'excel': excel_path,
            'json': json_path
        }


def procesar_directorio(analizador, dir_entrada, dir_salida):
    """Procesa todos los videos en un directorio"""
    
    dir_entrada = Path(dir_entrada)
    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)
    
    # Buscar videos
    extensiones = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.webm']
    videos = []
    for ext in extensiones:
        videos.extend(dir_entrada.glob(ext))
        videos.extend(dir_entrada.glob(ext.upper()))
    
    videos = list(set(videos))
    videos.sort()
    
    if not videos:
        print(f"⚠️ No se encontraron videos en: {dir_entrada}")
        return
    
    print(f"\n📁 Encontrados {len(videos)} videos para procesar\n")
    
    resultados_totales = []
    
    for i, video_path in enumerate(videos, 1):
        print(f"\n{'='*60}")
        print(f"📹 Video {i}/{len(videos)}: {video_path.name}")
        print(f"{'='*60}")
        
        # Crear subdirectorio para resultados
        video_salida_dir = dir_salida / video_path.stem
        video_salida_dir.mkdir(exist_ok=True)
        
        # Procesar
        video_salida = video_salida_dir / f"{video_path.stem}_procesado.mp4"
        df = analizador.procesar_video(str(video_path), str(video_salida))
        
        if len(df) > 0:
            reportes = analizador.generar_reporte(df, video_salida_dir)
            resultados_totales.append({
                'video': video_path.name,
                'vehiculos': len(df),
                'vel_promedio': df['velocidad_kmh'].mean(),
                'vel_maxima': df['velocidad_kmh'].max()
            })
    
    # Reporte consolidado
    if resultados_totales:
        print(f"\n{'='*60}")
        print("📊 RESUMEN CONSOLIDADO")
        print(f"{'='*60}\n")
        
        df_consolidado = pd.DataFrame(resultados_totales)
        print(df_consolidado.to_string(index=False))
        
        # Guardar consolidado
        consolidado_path = dir_salida / f"consolidado_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        df_consolidado.to_excel(consolidado_path, index=False)
        print(f"\n💾 Reporte consolidado guardado en: {consolidado_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Analizador de Tráfico Vehicular - Mar del Plata',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  # Procesar un solo video
  python analizador_trafico.py --video video.mp4 --salida ./resultados/
  
  # Procesar con configuración personalizada
  python analizador_trafico.py --video video.mp4 --config mi_config.json
  
  # Procesar todos los videos de un directorio
  python analizador_trafico.py --directorio ./videos/ --salida ./reportes/
  
  # Mostrar preview en tiempo real
  python analizador_trafico.py --video video.mp4 --preview
        """
    )
    
    parser.add_argument('--video', type=str, help='Ruta al video a procesar')
    parser.add_argument('--directorio', type=str, help='Directorio con videos a procesar')
    parser.add_argument('--config', type=str, help='Ruta al archivo de configuración JSON')
    parser.add_argument('--salida', type=str, default='./resultados/', 
                       help='Directorio de salida para resultados')
    parser.add_argument('--preview', action='store_true',
                       help='Mostrar ventana de preview')
    parser.add_argument('--modelo', type=str, default='yolov8n.pt',
                       help='Modelo YOLO a usar (yolov8n.pt, yolov8s.pt, yolov8m.pt)')
    
    args = parser.parse_args()
    
    # Validar argumentos
    if not args.video and not args.directorio:
        parser.print_help()
        print("\n❌ Error: Debe especificar --video o --directorio")
        sys.exit(1)
    
    # Crear analizador
    analizador = AnalizadorTrafico(args.config)
    
    # Sobrescribir configuración con argumentos
    if args.modelo:
        analizador.config['modelo_yolo'] = args.modelo
    if args.preview:
        analizador.config['mostrar_preview'] = True
    
    # Cargar modelo
    analizador.cargar_modelo()
    
    # Procesar
    if args.video:
        # Video individual
        salida_dir = Path(args.salida)
        salida_dir.mkdir(parents=True, exist_ok=True)
        
        video_salida = salida_dir / f"{Path(args.video).stem}_procesado.mp4"
        df = analizador.procesar_video(args.video, str(video_salida))
        
        if len(df) > 0:
            analizador.generar_reporte(df, salida_dir)
    
    elif args.directorio:
        # Directorio completo
        procesar_directorio(analizador, args.directorio, args.salida)
    
    print("\n✅ Proceso completado exitosamente\n")


if __name__ == "__main__":
    main()
