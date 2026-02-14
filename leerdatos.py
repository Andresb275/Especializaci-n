import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Configurar estilo
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

# Leer datos
df = pd.read_csv('datos_sinteticos.csv')

print("="*80)
print("ANÁLISIS COMPLETO DE CAMPAÑAS PUBLICITARIAS")
print("="*80)

# 1. INFORMACIÓN GENERAL
print("\n[1] INFORMACIÓN GENERAL DEL DATASET")
print("-" * 80)
print(f"Registros: {len(df)}")
print(f"Columnas: {len(df.columns)}")
print(f"Período: {df['fecha_campana'].min()} a {df['fecha_campana'].max()}")
print(f"Memoria utilizada: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")

# 2. ESTRUCTURA DE DATOS
print("\n[2] TIPOS DE DATOS Y VALORES FALTANTES")
print("-" * 80)
info_df = pd.DataFrame({
    'Columna': df.columns,
    'Tipo': df.dtypes.values,
    'No Nulos': df.count().values,
    'Nulos': df.isnull().sum().values
})
print(info_df.to_string(index=False))

# 3. ESTADÍSTICAS DESCRIPTIVAS
print("\n[3] ESTADÍSTICAS DESCRIPTIVAS")
print("-" * 80)
print(df.describe().round(2).T)

# 4. ANÁLISIS POR PLATAFORMA
print("\n[4] ANÁLISIS DETALLADO POR PLATAFORMA")
print("-" * 80)
plataformas = df.groupby('plataforma').agg({
    'campana_id': 'count',
    'presupuesto_diario': ['mean', 'sum'],
    'costo_total': ['mean', 'sum'],
    'revenue_generado': ['mean', 'sum'],
    'clicks': ['mean', 'sum'],
    'conversiones': ['mean', 'sum'],
    'ctr': 'mean',
    'conversion_rate': 'mean',
    'roas': 'mean',
    'engagement_rate': 'mean'
}).round(2)
print(plataformas)

# 5. ANÁLISIS POR TIPO DE CAMPAÑA
print("\n[5] ANÁLISIS POR TIPO DE CAMPAÑA")
print("-" * 80)
tipos = df.groupby('tipo_campana').agg({
    'campana_id': 'count',
    'costo_total': ['mean', 'sum'],
    'revenue_generado': ['mean', 'sum'],
    'conversiones': 'mean',
    'conversion_rate': 'mean',
    'roas': 'mean',
    'cpc': 'mean',
    'cpa': 'mean'
}).round(2)
print(tipos)

# 6. ANÁLISIS POR GRUPO DE EDAD
print("\n[6] ANÁLISIS POR GRUPO DE EDAD (AUDIENCIA)")
print("-" * 80)
edades = df.groupby('audiencia_objetivo').agg({
    'campana_id': 'count',
    'presupuesto_diario': 'mean',
    'costo_total': 'mean',
    'conversiones': ['mean', 'sum'],
    'conversion_rate': 'mean',
    'engagement_rate': 'mean',
    'roas': 'mean',
    'ctr': 'mean'
}).round(2)
print(edades)

# 7. ANÁLISIS DE EFICIENCIA
print("\n[7] MÉTRICAS DE EFICIENCIA Y RENDIMIENTO")
print("-" * 80)
print(f"CTR Promedio:                {df['ctr'].mean():.2f}%")
print(f"CTR Máximo:                  {df['ctr'].max():.2f}%")
print(f"CTR Mínimo:                  {df['ctr'].min():.2f}%")
print(f"\nTasa de Conversión Promedio: {df['conversion_rate'].mean():.2f}%")
print(f"Tasa de Conversión Máxima:   {df['conversion_rate'].max():.2f}%")
print(f"Tasa de Conversión Mínima:   {df['conversion_rate'].min():.2f}%")
print(f"\nROAS Promedio:               {df['roas'].mean():.2f}")
print(f"ROAS Máximo:                 {df['roas'].max():.2f}")
print(f"ROAS Mínimo:                 {df['roas'].min():.2f}")
print(f"\nCPC Promedio:                ${df['cpc'].mean():.2f}")
print(f"CPA Promedio:                ${df['cpa'].mean():.2f}")
print(f"\nEngagement Rate Promedio:    {df['engagement_rate'].mean():.2f}%")
print(f"Engagement Rate Máximo:      {df['engagement_rate'].max():.2f}%")

# 8. CAMPAÑAS MEJORES Y PEORES
print("\n[8] CAMPAÑAS CON MEJOR DESEMPEÑO (Por ROAS)")
print("-" * 80)
mejores = df.nlargest(5, 'roas')[['campana_id', 'plataforma', 'tipo_campana', 
                                    'audiencia_objetivo', 'costo_total', 
                                    'revenue_generado', 'roas']]
print(mejores.to_string(index=False))

print("\n[9] CAMPAÑAS CON PEOR DESEMPEÑO (Por ROAS)")
print("-" * 80)
peores = df.nsmallest(5, 'roas')[['campana_id', 'plataforma', 'tipo_campana',
                                    'audiencia_objetivo', 'costo_total',
                                    'revenue_generado', 'roas']]
print(peores.to_string(index=False))

# 10. ANÁLISIS DE ALCANCE Y IMPRESIONES
print("\n[10] ANÁLISIS DE ALCANCE E IMPRESIONES")
print("-" * 80)
print(f"Total de Impresiones:   {df['impresiones'].sum():,.0f}")
print(f"Impresiones Promedio:   {df['impresiones'].mean():,.0f}")
print(f"Total de Alcance:       {df['alcance'].sum():,.0f}")
print(f"Alcance Promedio:       {df['alcance'].mean():,.0f}")
print(f"Total de Clicks:        {df['clicks'].sum():,}")
print(f"Total de Conversiones:  {df['conversiones'].sum():,}")
print(f"Ratio Alcance/Impresiones: {(df['alcance'].sum()/df['impresiones'].sum())*100:.2f}%")

# 11. ANÁLISIS TEMPORAL
print("\n[11] ANÁLISIS TEMPORAL")
print("-" * 80)
df['fecha_campana'] = pd.to_datetime(df['fecha_campana'])
df['mes'] = df['fecha_campana'].dt.to_period('M')
temporal = df.groupby('mes').agg({
    'campana_id': 'count',
    'costo_total': 'sum',
    'revenue_generado': 'sum',
    'conversiones': 'sum',
    'roas': 'mean'
}).round(2)
print(temporal)

# 12. CORRELACIONES
print("\n[12] MATRIZ DE CORRELACIONES (Variables Numéricas)")
print("-" * 80)
numeric_cols = df.select_dtypes(include=[np.number]).columns
correlaciones = df[numeric_cols].corr()
print("Correlaciones más significativas con ROAS:")
print(df[numeric_cols].corr()['roas'].sort_values(ascending=False))

# 13. RESUMEN Y RECOMENDACIONES
print("\n[13] RESUMEN EJECUTIVO Y RECOMENDACIONES")
print("-" * 80)

# Plataforma más rentable
plat_roas = df.groupby('plataforma')['roas'].mean().idxmax()
print(f"✓ Plataforma más rentable: {plat_roas} (ROAS: {df.groupby('plataforma')['roas'].mean().max():.2f})")

# Tipo de campaña mejor
tipo_roas = df.groupby('tipo_campana')['roas'].mean().idxmax()
print(f"✓ Tipo de campaña mejor: {tipo_roas} (ROAS: {df.groupby('tipo_campana')['roas'].mean().max():.2f})")

# Grupo de edad más rentable
edad_roas = df.groupby('audiencia_objetivo')['roas'].mean().idxmax()
print(f"✓ Grupo de edad más rentable: {edad_roas} (ROAS: {df.groupby('audiencia_objetivo')['roas'].mean().max():.2f})")

# Campañas críticas (ROAS < 3)
criticas = df[df['roas'] < 3]
if len(criticas) > 0:
    print(f"\n⚠ ALERTA: {len(criticas)} campaña(s) con ROAS bajo (< 3):")
    for idx, row in criticas.iterrows():
        print(f"  - {row['campana_id']}: {row['plataforma']} ({row['roas']:.2f})")

# Inversión y retorno
print(f"\n📊 INVERSIÓN Y RETORNO TOTAL:")
print(f"   Costo Total Invertido:      ${df['costo_total'].sum():,.2f}")
print(f"   Revenue Total Generado:     ${df['revenue_generado'].sum():,.2f}")
print(f"   Ganancia Neta:              ${(df['revenue_generado'].sum() - df['costo_total'].sum()):,.2f}")
print(f"   ROAS General:               {(df['revenue_generado'].sum() / df['costo_total'].sum()):.2f}")

print("\n" + "="*80)
print("FIN DEL ANÁLISIS")
print("="*80)

# VISUALIZACIONES
print("\n[Generando visualizaciones...]")

# Crear figura con múltiples gráficos
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Dashboard de Análisis de Campañas Publicitarias', fontsize=16, fontweight='bold')

# 1. ROAS por Plataforma
ax1 = axes[0, 0]
df.groupby('plataforma')['roas'].mean().plot(kind='bar', ax=ax1, color='steelblue')
ax1.set_title('ROAS Promedio por Plataforma')
ax1.set_ylabel('ROAS')
ax1.set_xlabel('Plataforma')
ax1.tick_params(axis='x', rotation=45)

# 2. ROAS por Tipo de Campaña
ax2 = axes[0, 1]
df.groupby('tipo_campana')['roas'].mean().plot(kind='bar', ax=ax2, color='coral')
ax2.set_title('ROAS Promedio por Tipo de Campaña')
ax2.set_ylabel('ROAS')
ax2.set_xlabel('Tipo')
ax2.tick_params(axis='x', rotation=45)

# 3. Costo vs Revenue
ax3 = axes[0, 2]
scatter = ax3.scatter(df['costo_total'], df['revenue_generado'], 
                     s=df['conversiones']*2, alpha=0.6, c=df['roas'], cmap='RdYlGn')
ax3.set_title('Costo vs Revenue (tamaño = conversiones)')
ax3.set_xlabel('Costo Total')
ax3.set_ylabel('Revenue Generado')
plt.colorbar(scatter, ax=ax3, label='ROAS')

# 4. Conversiones por Grupo de Edad
ax4 = axes[1, 0]
df.groupby('audiencia_objetivo')['conversiones'].sum().plot(kind='barh', ax=ax4, color='mediumseagreen')
ax4.set_title('Total de Conversiones por Grupo de Edad')
ax4.set_xlabel('Conversiones')

# 5. CTR vs Conversion Rate
ax5 = axes[1, 1]
ax5.scatter(df['ctr'], df['conversion_rate'], s=100, alpha=0.6, color='purple')
ax5.set_title('CTR vs Tasa de Conversión')
ax5.set_xlabel('CTR (%)')
ax5.set_ylabel('Tasa de Conversión (%)')

# 6. Engagement Rate por Plataforma
ax6 = axes[1, 2]
df.boxplot(column='engagement_rate', by='plataforma', ax=ax6)
ax6.set_title('Distribución de Engagement Rate por Plataforma')
ax6.set_xlabel('Plataforma')
ax6.set_ylabel('Engagement Rate')
plt.sca(ax6)
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('analisis_campanas.png', dpi=300, bbox_inches='tight')
print("✓ Gráficos guardados en 'analisis_campanas.png'")
plt.show()

# Exportar resumen a CSV
resumen = pd.DataFrame({
    'Plataforma': df['plataforma'].unique(),
    'Campañas': [len(df[df['plataforma']==p]) for p in df['plataforma'].unique()],
    'ROAS Promedio': [df[df['plataforma']==p]['roas'].mean() for p in df['plataforma'].unique()],
    'Costo Total': [df[df['plataforma']==p]['costo_total'].sum() for p in df['plataforma'].unique()],
    'Revenue Total': [df[df['plataforma']==p]['revenue_generado'].sum() for p in df['plataforma'].unique()]
})

resumen.to_csv('resumen_analisis.csv', index=False)
print("✓ Resumen exportado a 'resumen_analisis.csv'")

print("\n¡Análisis completado!")
