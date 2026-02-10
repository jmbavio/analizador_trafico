"""
Demo Rápida del Sistema de Análisis de Tráfico
Mar del Plata - Esquina Sanz y Ordoqui

Este script genera una simulación rápida de datos de tráfico
para probar el sistema sin necesidad de video real.

Uso:
    python demo_rapida.py
    python demo_rapida.py --vehiculos 50 --duracion 10
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import argparse
import os
from pathlib import Path


def generar_deteccion_simulada(contador, config):
    """Genera una detección de vehículo simulada"""
    
    # Tipos de vehículos con distribución realista
    tipos_vehiculo = [
        ('car', 0.65),      # 65% autos
        ('truck', 0.15),    # 15% camiones/camionetas
        ('bus', 0.05),      # 5% colectivos
        ('motorcycle', 0.15) # 15% motos
    ]
    
    clases = [t[0] for t in tipos_vehiculo]
    pesos = [t[1] for t in tipos_vehiculo]
    clase = random.choices(clases, weights=pesos)[0]
    
    # Velocidades según tipo de vehículo (distribución normal)
    velocidad_base = {
        'car': 45,
        'truck': 40,
        'bus': 35,
        'motorcycle': 50
    }
    
    # Agregar variabilidad
    vel_base = velocidad_base[clase]
    velocidad = np.random.normal(vel_base, 10)
    velocidad = max(15, min(velocidad, 90))  # Limitar entre 15 y 90 km/h
    
    # Confianza de detección (normalmente alta)
    confianza = round(random.uniform(0.72, 0.98), 3)
    
    # Tiempo entre líneas (basado en velocidad y distancia)
    distancia = config['distancia_metros']
    tiempo = distancia / (velocidad / 3.6)
    
    # Dirección (distribución más o menos equilibrada)
    direccion = random.choices(['Norte-Sur', 'Sur-Norte'], weights=[0.55, 0.45])[0]
    
    # Timestamp con variación temporal realista
    timestamp = config['tiempo_inicio'] + timedelta(
        seconds=random.uniform(0, config['duracion_total'])
    )
    
    return {
        'id': contador,
        'timestamp': timestamp,
        'clase': clase,
        'confianza': confianza,
        'velocidad_kmh': round(velocidad, 1),
        'tiempo_entre_lineas_s': round(tiempo, 2),
        'distancia_m': distancia,
        'direccion': direccion,
        'exceso_velocidad': velocidad > config['velocidad_maxima']
    }


def generar_dataset_simulado(n_vehiculos=100, duracion_minutos=60, config=None):
    """
    Genera un dataset completo de detecciones simuladas
    
    Args:
        n_vehiculos: Cantidad de vehículos a simular
        duracion_minutos: Duración total de la simulación en minutos
        config: Configuración adicional
    
    Returns:
        DataFrame con detecciones simuladas
    """
    if config is None:
        config = {}
    
    config_default = {
        'distancia_metros': 10.0,
        'velocidad_maxima': 60,
        'tiempo_inicio': datetime.now() - timedelta(minutes=duracion_minutos),
        'duracion_total': duracion_minutos * 60
    }
    config_default.update(config)
    config = config_default
    
    print(f"🎲 Generando {n_vehiculos} detecciones simuladas...")
    print(f"   Duración simulada: {duracion_minutos} minutos")
    print(f"   Distancia entre líneas: {config['distancia_metros']} m")
    print(f"   Velocidad máxima permitida: {config['velocidad_maxima']} km/h")
    print()
    
    detecciones = []
    for i in range(1, n_vehiculos + 1):
        det = generar_deteccion_simulada(i, config)
        detecciones.append(det)
    
    # Ordenar por timestamp
    detecciones.sort(key=lambda x: x['timestamp'])
    
    # Reasignar IDs secuenciales
    for i, det in enumerate(detecciones, 1):
        det['id'] = i
    
    df = pd.DataFrame(detecciones)
    
    print(f"✅ Dataset generado: {len(df)} detecciones")
    
    return df


def generar_reporte_demo(df, output_dir='./demo_resultados/'):
    """Genera reportes de la demo simulada"""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    print(f"\n📊 Generando reportes en: {output_dir}")
    
    # 1. CSV
    csv_path = output_dir / f"demo_detecciones_{timestamp}.csv"
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"   ✅ CSV: {csv_path}")
    
    # 2. Excel con múltiples hojas
    excel_path = output_dir / f"demo_reporte_{timestamp}.xlsx"
    
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        # Detecciones
        df.to_excel(writer, sheet_name='Detecciones', index=False)
        
        # Resumen
        excesos = len(df[df['exceso_velocidad'] == True])
        resumen_data = {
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
                'Colectivos',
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
                excesos,
                f"{excesos / len(df) * 100:.1f}%",
                len(df[df['clase'] == 'car']),
                len(df[df['clase'] == 'truck']),
                len(df[df['clase'] == 'bus']),
                len(df[df['clase'] == 'motorcycle']),
                len(df[df['direccion'] == 'Norte-Sur']),
                len(df[df['direccion'] == 'Sur-Norte'])
            ]
        }
        pd.DataFrame(resumen_data).to_excel(writer, sheet_name='Resumen', index=False)
        
        # Por hora
        df['hora'] = pd.to_datetime(df['timestamp']).dt.hour
        por_hora = df.groupby('hora').size().reset_index(name='cantidad')
        por_hora.to_excel(writer, sheet_name='Por_Hora', index=False)
        
        # Por tipo de vehículo
        por_tipo = df.groupby('clase').agg({
            'velocidad_kmh': ['count', 'mean', 'min', 'max']
        }).reset_index()
        por_tipo.columns = ['Tipo', 'Cantidad', 'Vel_Promedio', 'Vel_Min', 'Vel_Max']
        por_tipo.to_excel(writer, sheet_name='Por_Tipo', index=False)
        
        # Excesos de velocidad
        excesos_df = df[df['exceso_velocidad'] == True][['id', 'timestamp', 'clase', 'velocidad_kmh', 'direccion']]
        if len(excesos_df) > 0:
            excesos_df.to_excel(writer, sheet_name='Excesos_Velocidad', index=False)
    
    print(f"   ✅ Excel: {excel_path}")
    
    # 3. Estadísticas en consola
    print("\n" + "="*60)
    print("📈 ESTADÍSTICAS DE LA DEMO")
    print("="*60)
    
    print(f"\n🚗 Total de vehículos: {len(df)}")
    print(f"📊 Velocidad promedio: {df['velocidad_kmh'].mean():.1f} km/h")
    print(f"🚀 Velocidad máxima: {df['velocidad_kmh'].max():.1f} km/h")
    print(f"🐌 Velocidad mínima: {df['velocidad_kmh'].min():.1f} km/h")
    print(f"⚠️  Excesos de velocidad: {excesos} ({excesos/len(df)*100:.1f}%)")
    
    print("\n📋 Distribución por tipo:")
    for clase, cantidad in df['clase'].value_counts().items():
        porcentaje = cantidad / len(df) * 100
        emoji = {'car': '🚗', 'truck': '🚚', 'bus': '🚌', 'motorcycle': '🏍️'}.get(clase, '🚗')
        nombre = {'car': 'Autos', 'truck': 'Camionetas', 'bus': 'Colectivos', 'motorcycle': 'Motos'}.get(clase, clase)
        print(f"   {emoji} {nombre}: {cantidad} ({porcentaje:.1f}%)")
    
    print("\n🧭 Distribución por dirección:")
    for direccion, cantidad in df['direccion'].value_counts().items():
        porcentaje = cantidad / len(df) * 100
        print(f"   {direccion}: {cantidad} ({porcentaje:.1f}%)")
    
    return {
        'csv': csv_path,
        'excel': excel_path
    }


def crear_graficos_demo(df, output_dir='./demo_resultados/'):
    """Crea gráficos de visualización para la demo"""
    
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        print(f"\n📈 Generando gráficos...")
        
        # Configurar estilo
        plt.style.use('seaborn-v0_8-darkgrid')
        
        # 1. Histograma de velocidades
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(df['velocidad_kmh'], bins=20, color='steelblue', edgecolor='black', alpha=0.7)
        ax.axvline(x=60, color='red', linestyle='--', linewidth=2, label='Límite 60 km/h')
        ax.axvline(x=df['velocidad_kmh'].mean(), color='green', linestyle='--', linewidth=2, 
                  label=f'Promedio: {df["velocidad_kmh"].mean():.1f} km/h')
        ax.set_xlabel('Velocidad (km/h)')
        ax.set_ylabel('Cantidad de vehículos')
        ax.set_title('Distribución de Velocidades')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        hist_path = output_dir / f"demo_histograma_{timestamp}.png"
        plt.savefig(hist_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   ✅ Histograma: {hist_path}")
        
        # 2. Gráfico de torta por tipo
        fig, ax = plt.subplots(figsize=(8, 8))
        tipo_counts = df['clase'].value_counts()
        colores = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
        
        traduccion = {'car': 'Autos', 'truck': 'Camionetas', 'bus': 'Colectivos', 'motorcycle': 'Motos'}
        etiquetas = [traduccion.get(t, t) for t in tipo_counts.index]
        
        ax.pie(tipo_counts.values, labels=etiquetas, autopct='%1.1f%%', 
               colors=colores, startangle=90)
        ax.set_title('Distribución por Tipo de Vehículo')
        plt.tight_layout()
        
        pie_path = output_dir / f"demo_tipos_{timestamp}.png"
        plt.savefig(pie_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   ✅ Gráfico de tipos: {pie_path}")
        
        # 3. Vehículos por hora
        df['hora'] = pd.to_datetime(df['timestamp']).dt.hour
        por_hora = df.groupby('hora').size()
        
        fig, ax = plt.subplots(figsize=(12, 6))
        por_hora.plot(kind='bar', ax=ax, color='coral', edgecolor='black')
        ax.set_xlabel('Hora del día')
        ax.set_ylabel('Cantidad de vehículos')
        ax.set_title('Vehículos por Hora')
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        hora_path = output_dir / f"demo_por_hora_{timestamp}.png"
        plt.savefig(hora_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   ✅ Vehículos por hora: {hora_path}")
        
        # 4. Velocidad por tipo de vehículo
        fig, ax = plt.subplots(figsize=(10, 6))
        df.boxplot(column='velocidad_kmh', by='clase', ax=ax)
        ax.set_xlabel('Tipo de vehículo')
        ax.set_ylabel('Velocidad (km/h)')
        ax.set_title('Distribución de Velocidades por Tipo')
        plt.suptitle('')  # Remover título automático
        plt.tight_layout()
        
        box_path = output_dir / f"demo_velocidad_tipo_{timestamp}.png"
        plt.savefig(box_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   ✅ Boxplot por tipo: {box_path}")
        
    except ImportError:
        print("⚠️  matplotlib no instalado. Omitiendo gráficos.")
        print("   Instale con: pip install matplotlib")


def main():
    parser = argparse.ArgumentParser(
        description='Demo Rápida - Sistema de Análisis de Tráfico',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Demo básica (100 vehículos, 60 minutos)
  python demo_rapida.py
  
  # Demo con 200 vehículos
  python demo_rapida.py --vehiculos 200
  
  # Demo corta (10 minutos, 50 vehículos)
  python demo_rapida.py --vehiculos 50 --duracion 10
  
  # Demo con gráficos
  python demo_rapida.py --graficos
        """
    )
    
    parser.add_argument('--vehiculos', type=int, default=100,
                       help='Cantidad de vehículos a simular (default: 100)')
    parser.add_argument('--duracion', type=int, default=60,
                       help='Duración en minutos (default: 60)')
    parser.add_argument('--salida', type=str, default='./demo_resultados/',
                       help='Directorio de salida')
    parser.add_argument('--graficos', action='store_true',
                       help='Generar gráficos (requiere matplotlib)')
    parser.add_argument('--velocidad-max', type=int, default=60,
                       help='Velocidad máxima permitida (default: 60)')
    
    args = parser.parse_args()
    
    print("="*60)
    print("🚗 SISTEMA DE ANÁLISIS DE TRÁFICO VEHICULAR")
    print("   Demo Rápida - Esquina Sanz y Ordoqui, Mar del Plata")
    print("="*60)
    print()
    
    # Configuración
    config = {
        'velocidad_maxima': args.velocidad_max
    }
    
    # Generar datos
    df = generar_dataset_simulado(
        n_vehiculos=args.vehiculos,
        duracion_minutos=args.duracion,
        config=config
    )
    
    # Generar reportes
    reportes = generar_reporte_demo(df, args.salida)
    
    # Generar gráficos si se solicita
    if args.graficos:
        crear_graficos_demo(df, args.salida)
    
    print("\n" + "="*60)
    print("✅ DEMO COMPLETADA EXITOSAMENTE")
    print("="*60)
    print(f"\n📁 Resultados guardados en: {Path(args.salida).absolute()}")
    print("\nArchivos generados:")
    for tipo, path in reportes.items():
        print(f"   📄 {tipo.upper()}: {path.name}")
    
    print("\n💡 Próximos pasos:")
    print("   1. Abra el archivo Excel para ver el reporte completo")
    print("   2. Use estos datos para probar la app web: streamlit run app_trafico.py")
    print("   3. Para análisis real, use: python analizador_trafico.py --video su_video.mp4")
    print()


if __name__ == "__main__":
    main()
