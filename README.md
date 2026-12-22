# Bajo peso al nacer en Colombia 2005-2024 — análisis en Python

Análisis de bajo peso al nacer (BPN) con microdatos de nacimientos de las
Estadísticas Vitales del DANE. Los scripts producen las salidas del análisis
(xlsx por objetivo, gráficos G1–G15 y logs), leyendo los datos con `dane-data`.

## Requisitos

- Python 3.14 (probado con 3.14.10) y las versiones exactas de
  `requirements.txt`, incluida `dane-data` v0.6.1. Desde la raíz del
  repositorio:

  ```
  python3.14 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  ```

- Los microdatos de nacimientos 2005-2024 y de defunciones fetales,
  descargados una vez con `dane-data` (unos 1,6 GB de ZIP; quedan en
  `~/dane_data_datos`, y `dd.eevv.available()` los lista):

  ```
  .venv/bin/python -c "import dane_data as dd; dd.eevv.download(range(2005, 2025), tipos=['nacimientos', 'fetales'])"
  ```

  2025 no se usa: la base del DANE está incompleta.
- Insumos en `datos/` (altitud por municipio e IPM departamental; fuentes en
  `datos/README.md`).

## Ejecución

```
.venv/bin/python test_bpn.py      # pruebas de la lógica central
.venv/bin/python correr.py        # los 4 objetivos y los complementos
.venv/bin/python correr.py 2 4    # solo los objetivos 2 y 4
```

`correr.py` carga las celdas una vez y, por objetivo, escribe el log, el xlsx
y los png. Cada log empieza con la versión y la ruta de `dane-data` que se usó:
las cifras publicadas se sacan con `.venv`, que tiene la versión fijada. La notebook `sintesis.ipynb` recalcula los 4 objetivos y los
complementos con los mismos módulos y muestra tablas y gráficos junto al
texto del análisis.

## Diseño modular

Cada módulo `objN_*.py` expone tres funciones:

- `calcular(celdas) -> dict`: las tablas del objetivo. Cada clave es una hoja
  del xlsx; las claves que empiezan con `_` son intermedias (para gráficos o
  el log) y no se exportan.
- `imprimir(r)`: el resumen que va a la consola y al log.
- `graficos(r) -> dict`: las figuras de matplotlib, sin guardarlas; la clave
  es el nombre del png.

Ningún módulo escribe archivos por su cuenta: eso lo hace `correr.py`.

## Scripts

| Script | Contenido |
|---|---|
| `correr.py` | corre los objetivos y guarda log, xlsx y png |
| `sintesis.ipynb` | síntesis del análisis: recalcula y muestra tablas y gráficos |
| `comun_bpn.py` | rutas, etiquetas, carga con `dd.eevv`, celdas de conteos, imputación de altitud, caché, helpers (Wilson, APC Poisson, Excel, gráficos, log) |
| `obj1_evolucion.py` | prevalencia nacional (cruda y estandarizada), APC (nacional y por subconjunto de registros: con residencia conocida, sin Chocó, La Guajira y Cesar), departamentos, calidad del registro del peso, flujo de registros según la fuente del certificado (hojas `Flujo_registros` y `RNEC_por_ocurrencia`) y origen del faltante (hoja `Faltante_peso_origen`), sexo, distribución del peso, descomposición de la tendencia por semanas de gestación (Kitagawa), corrimiento hacia 28-37 semanas (pretérmino y semana 37 por separado, por tipo de parto, paridad, educación, régimen y departamento, prueba con el peso y defunciones fetales), migración (madres nacidas en Venezuela, 2024: cota de su aporte al BPN, RP cruda y ajustada, departamentos, madres no aseguradas 2018-2024 y alza antes y después de 2015), G1 y G12–G15 |
| `obj2_desigualdades.py` | Theil/MLD, RP/DP frente al promedio nacional y RP/DP/PAF frente a una referencia fija (grupo de seis departamentos de baja prevalencia, hojas `_fija`; las principales son las ajustadas por altitud y edad, `_aj_fija`), por quinquenio y año, con IC 95 %; la referencia móvil (mínimo elegible de cada periodo) queda como sensibilidad; sensibilidad del PAF a la referencia, del Theil y el PAF a cómo se mide la altitud y a qué departamentos estiman su efecto, y validación del grupo (hojas `PAF_referencias`, `Sensibilidad_altitud`, `Altitud_sin_departamento` y `Referencia_fija`); G7/G8 |
| `obj3_educacion.py` | prevalencias por educación y régimen, Poisson M0–M5 con errores cluster dpto (principal: M4, con altitud y efectos fijos de departamento; M5 = M4 con BPN a término), RII/SII con el ajuste de M4 (incluido el régimen, así que 2008-2024) por quinquenio y cotas extremas por educación faltante; sensibilidad del gradiente (sin régimen, educación faltante como categoría, paridad, etnia y área), tendencia del RII con el mismo ajuste y bootstrap wild por departamento y controles con la semana 37, % sin dato por año, G9/G10 |
| `obj4_concentracion.py` | estandarización indirecta por altitud y edad, índices C/W/E por regresión conveniente (Kakwani), 11 variantes (una sin Chocó, La Guajira y Cesar), bootstrap por departamento, trienios 2008-2010 vs 2022-2024 y vs 2019-2021 (antes del quiebre de registro de 2022) con bootstrap pareado, curvas G3–G6/G11, G2 |
| `complementos.py` | análisis pedidos en la revisión por pares (objetivo `5` de `correr.py`): reparto del efecto de composición de Kitagawa por semanas con tres convenciones, distribución del peso dentro de cada grupo de semanas, tendencia estandarizada por edad, paridad y educación, composición de las madres, APC por tramos, registro y atención del parto en los departamentos de referencia, controles prenatales por año, cambio entre trienios de W y E, influencia de cada departamento en C, madres por nivel educativo, gradiente educativo en una misma muestra y sensibilidad del efecto de la altitud (área de residencia, altitud continua y predicción con un desplazamiento de 102 g por 1.000 m); salida `Complementos_revision_BPN.xlsx` y `log_05_complementos` |

## Datos y caché

- La lectura de microdatos usa `dd.eevv.load(anio, tipo="nacimientos",
  columnas=["PESO_NAC"])` (el default `core` no trae el peso).
- Todo se trabaja sobre **celdas** por (anio, dpto_res, cod_mpio, educ4,
  regimen, edad6, paridad3, etnia3, area2) con altitud del municipio: los
  conteos (nacidos, con peso, BPN, BPN a término, semana 37, régimen,
  educación) replican exactamente las
  regresiones con datos individuales (nota técnica del objetivo 3) y
  aceleran los Poisson ~10 millones de registros.
- La caché de celdas está en `resultados/procesados/celdas/`
  (un parquet + un JSON por año). La huella incluye el stat del archivo del
  DANE, la versión y el código de `dane-data`, `comun_bpn.py` y el CSV de
  altitud: si cambia alguno, se recalculan todas las celdas. El registro de cargas queda en
  `procesados/control_carga.csv`. Para forzar el recálculo, borrar
  esa carpeta.
- La imputación de altitud (media del departamento ponderada por nacimientos)
  usa la serie completa 2005-2024, después de unir los años.

## Salidas

`resultados/` (no se versiona):

- `Objetivo1_Evolucion_BPN.xlsx`, `Objetivo2_Desigualdades_RT_DT.xlsx`,
  `Objetivo3_Educacion_Regimen_BPN.xlsx`,
  `Objetivo4_Indice_Concentracion_BPN.xlsx`, `Complementos_revision_BPN.xlsx`
- `G1`…`G15` (PNG, 300 dpi) y `log_01…log_05` (log de cada corrida,
  mismo contenido que la consola).

## Notas metodológicas

- Las semillas del bootstrap (anual `20241+anio+100·v`, trienios
  `20241+1000·v+p`, diferencias `20241+5000+v`) hacen que los resultados sean
  reproducibles entre corridas de Python. La variante estandarizada usa en
  todos los periodos las muestras de `replicas_altitud` (semilla `20241`), con el
  modelo de altitud y edad reestimado en cada una.
- La estandarización indirecta por altitud y edad del objetivo 4 usa un Poisson
  con altitud, edad,
  año y efectos fijos de departamento (O'Donnell et al. 2008, cap. 5) y predice
  los casos esperados solo con altitud y edad. Los coeficientes van en la hoja
  `Efecto_altitud_edad`.
- Los intervalos de confianza y los valores p del bootstrap (objetivo 4) son
  **percentil**: las réplicas son bimodales (C ≈ 0,03 cuando Bogotá no sale en la muestra y
  0,08–0,12 cuando sale), así que estimación ± 1,96·EE no las describe.
- Intervalos del objetivo 2. En las medidas **crudas** los 33 departamentos son
  el país completo y solo varía el azar de los conteos: IC binomial. En las
  **ajustadas** por altitud y edad (hojas `_aj`) hay que estimar además el efecto
  de la altitud, que se apoya en pocos departamentos: el IC sale de 1.000 muestras
  de departamentos con reemplazo; en cada una se reestima el modelo
  (`replicas_altitud`), se aplica a los 33 y se sortean los casos. Por eso los IC
  ajustados son mucho más anchos y asimétricos que los crudos. La hoja
  `Cambio_quinquenios` da el IC pareado del cambio entre 2005-2009 y 2020-2024.
- `Diferencia_trienios` usa solo los `N` departamentos presentes en los dos
  periodos. En "Sin departamentos con >5 % sin peso" son menos que en
  `C_trienios`, y por eso los índices de esa variante no coinciden entre las
  dos hojas.
- Referencia fija del objetivo 2 (`DPTOS_REF`): Caquetá, Putumayo, Casanare,
  Tolima, Huila y Meta, los seis departamentos elegibles en los cuatro
  quinquenios con menor prevalencia ajustada 2005-2024. El grupo sale de los
  mismos datos que se analizan y se revisó después de ver los resultados: eran
  cinco, sin Tolima, y al corregir la altitud de Medellín los puestos 4 a 6
  quedaron casi empatados (7,25 a 7,33 %). Con solo 2015-2024 salen los mismos
  seis; con solo 2005-2014, cuatro (Caldas y Norte de Santander en lugar de
  Caquetá y Meta). No se elige con los primeros años porque los departamentos
  bajos al inicio tienden a subir y el PAF bajaría por construcción. El PAF es
  lo "mejor alcanzable" entre departamentos, no una meta causal.
- El régimen de afiliación solo es comparable desde 2008 (objetivos 3 y 4).
- "A término" significa siempre 38 semanas y más en partos únicos, con
  `T_GES` (los 20 años). Los resultados que usan la semana 37 son controles
  con los años de `T_GES_AGRU_CIE` y no se mezclan con la serie principal.
- Tendencia del RII (hoja `RII_tendencia`): valores p por bootstrap wild de
  los puntajes por departamento con la nula impuesta (Kline y Santos 2012,
  9.999 réplicas, semilla 20241); IC 95 % con t de 32 grados de libertad.
- Etnia: "Sin información" y Rom quedan sin dato; falta en 2005-2007, 2012 y
  2013. Área: centro poblado y rural disperso van juntos.
- Fuente del certificado (`TIPOFORMULARIO`, desde 2021): 1 = certificado
  médico (RUAF-ND), 2 = Formato de Notificación Étnica, 3 = recuperado en el
  cruce con la Registraduría. Los de tipo 3 (2.083 en 2022, 4.086 en 2023 y
  8.303 en 2024) no traen peso, semanas, educación ni residencia, solo dónde
  ocurrieron. La base analítica es el total menos esos registros, y
  `pct_sin_peso_base` es la serie principal del faltante de peso. Con los
  microdatos públicos no se puede comprobar si duplican certificados médicos.
- Migración: `CODPAISNACMAD` (país de nacimiento de la madre, códigos M49;
  862 = Venezuela) existe desde 2024. Es país de nacimiento, no nacionalidad.
  La base de 2025 está incompleta y no se usa. Las limitaciones están en la
  hoja `Migracion_notas`.
- Semanas de gestación: `T_GES` agrupa 28-37 semanas. La semana 37 se separa
  del pretérmino (28-36) cruzándola con `T_GES_AGRU_CIE` (`prematuro` en
  `dane-data`), que falta en 2005-2007, 2012, 2013 y 2020.
- La validación del ordenamiento (hoja `Validacion_proxy`) compara el % de madres
  no afiliadas al contributivo y el % subsidiado de 2018 con la pobreza
  multidimensional (IPM) de 2018, de `datos/nbi_ipm_departamentos.csv`.
- La variante anual "Sin Bogotá" no tiene bootstrap en el gráfico G2; el
  bootstrap completo está en los trienios y la
  diferencia pareada.
