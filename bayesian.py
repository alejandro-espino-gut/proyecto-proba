import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination

columnas = [
    'crs_dep_time', 'dep_delay', 'arr_delay',
    'cancelled', 'diverted',
    'carrier_delay', 'weather_delay', 'nas_delay', 'late_aircraft_delay'
]

df = pd.read_csv('flight_data_2024.csv', usecols=columnas)

# filtrar solo vuelos completados, sin cancelaciones ni desvíos y sin nulos
df = df[(df['cancelled'] == 0) & (df['diverted'] == 0)].dropna(subset=['dep_delay', 'arr_delay'])

datos_red = pd.DataFrame()

# franja horaria a partir de crs_dep_time (HHMM)
datos_red['Franja_Horaria'] = pd.cut(
    df['crs_dep_time'],
    bins=[-1, 1159, 1759, 2400],
    labels=['Mañana', 'Tarde', 'Noche']
)

# causas binarias (sí si los minutos de retraso por esa causa son > 0)
datos_red['Clima'] = (df['weather_delay'] > 0).map({False: 'No', True: 'Si'})
datos_red['Falla_Aerolinea'] = (df['carrier_delay'] > 0).map({False: 'No', True: 'Si'})
datos_red['Avion_Tardio'] = (df['late_aircraft_delay'] > 0).map({False: 'No', True: 'Si'})
datos_red['Trafico_Aereo'] = (df['nas_delay'] > 0).map({False: 'No', True: 'Si'})

# discretización de retrasos en salida y llegada (<=15 min es a tiempo)
bins_retraso = [-float('inf'), 15, 60, float('inf')]
etiquetas_retraso = ['A_tiempo', 'Leve', 'Grave']

datos_red['Retraso_Salida'] = pd.cut(df['dep_delay'], bins=bins_retraso, labels=etiquetas_retraso)
datos_red['Retraso_Llegada'] = pd.cut(df['arr_delay'], bins=bins_retraso, labels=etiquetas_retraso)

# convertir todo a string para evitar problemas con categorías en pgmpy
datos_red = datos_red.astype(str)

# definición de DAG
modelo = DiscreteBayesianNetwork([
    ('Franja_Horaria', 'Avion_Tardio'),
    ('Franja_Horaria', 'Trafico_Aereo'),
    ('Clima', 'Trafico_Aereo'),
    ('Clima', 'Retraso_Salida'),
    ('Falla_Aerolinea', 'Retraso_Salida'),
    ('Avion_Tardio', 'Retraso_Salida'),
    ('Retraso_Salida', 'Retraso_Llegada'),
    ('Trafico_Aereo', 'Retraso_Llegada')
])

# entrenamiento (generación de probabilidades)
# usamos BayesianEstimator para evitar probabilidades exactas de 0
modelo.fit(datos_red, estimator=BayesianEstimator, prior_type='BDeu', equivalent_sample_size=10)

# checar que todas las tablas sumen 1 y el modelo sea válido
assert modelo.check_model(), "Error en la estructura o en las tablas de probabilidad"
print("Modelo entrenado correctamente con", len(datos_red), "vuelos.\n")

for cpd in modelo.get_cpds():
    print(f"--- Tabla de probabilidad (CPT): {cpd.variable} ---")
    print(cpd)
    print()

# inferencia probabilistica
inferencia = VariableElimination(modelo)

# consulta A (predictiva): vuelo de noche con mal clima, probabilidad de retraso en llegada?
q_predictiva = inferencia.query(
    variables=['Retraso_Llegada'],
    evidence={'Franja_Horaria': 'Noche', 'Clima': 'Si'}
)
print("--- Consulta A: Predicción (si es de noche con mal clima, probabilidad de retraso en llegada?) ---")
print(q_predictiva, "\n")

# consulta B (diagnóstica): vuelo llegó con retraso grave, qué tan probable es que haya sido falla de aerolínea?
q_diagnostica = inferencia.query(
    variables=['Falla_Aerolinea'],
    evidence={'Retraso_Llegada': 'Grave'}
)
print("--- Consulta B: Diagnóstico (si tenemos retraso grave, fue falla de aerolínea?) ---")
print(q_diagnostica, "\n")

# consulta C (explicación alternativa):
# si además sabemos que hubo mal clima, cómo baja la probabilidad de falla de aerolínea?
q_explaining_away = inferencia.query(
    variables=['Falla_Aerolinea'],
    evidence={'Retraso_Llegada': 'Grave', 'Clima': 'Si'}
)
print("--- Consulta C: Explicación alternativa (si tenemos retraso grave y mal clima, fue falla de aerolínea?) ---")
print(q_explaining_away)

# ejemplo en tiempo real

# evidencia conocida al momento del despegue (BOS -> ATL)
evidencia_bos_atl = {
    'Franja_Horaria': 'Tarde',   
    'Retraso_Salida': 'Leve',     # 53 minutos de retraso (16 a 60 min)
    'Clima': 'Si',
    'Trafico_Aereo': 'Si'
}

# cómo estima la red que llegará a Atlanta?
prediccion_llegada = inferencia.query(
    variables=['Retraso_Llegada'],
    evidence=evidencia_bos_atl
)
print("--- Predicción de llegada (BOS -> ATL) ---")
print(prediccion_llegada, "\n")
