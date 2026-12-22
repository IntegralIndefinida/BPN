# Insumos

Los microdatos de nacimientos del DANE no están aquí: `dane-data` los
descarga del Catálogo Central de Microdatos (ver `README.md`). Estos son
los otros dos insumos del análisis.

| Archivo | Contenido | Fuente | Lo usa |
|---|---|---|---|
| `altitud_municipios.csv` | Altitud (m s. n. m.) de 1.122 municipios, por código DIVIPOLA | GeoNames (CC BY 4.0) emparejado con DIVIPOLA del DANE | `comun_bpn.py` (ajuste por altitud, objetivos 1 a 4) |
| `nbi_ipm_departamentos.csv` | Incidencia de pobreza multidimensional 2018 (%), 33 departamentos | DANE, Incidencia de Pobreza Multidimensional, Departamentos 2018-2025 (columna 2018) | `obj4_concentracion.py` (hoja `Validacion_proxy`) |

## `altitud_municipios.csv`

Columnas: `cod_mpio` (DIVIPOLA, 5 dígitos), `municipio`, `departamento`,
`altitud_m`, `lugar_geonames` (lugar de GeoNames asignado), `distancia_km` y
`tipo_empate`: `nombre` (1.061), `cercano` (33), `lejano` (26), `asignado`
(1) y `oficial` (1). La mediana de `distancia_km` es 0,21 km y el máximo, 270 km.

Medellín (`oficial`) no lleva la altitud de GeoNames (1.500 m) sino la de la
[Alcaldía](https://www.medellin.gov.co/es/conoce-algunos-datos-generales-de-la-ciudad/)
(1.479 m): con 1.500 quedaba justo en el límite de un grupo de altitud (van de
500 en 500 m) y tiene el 4 % de los nacimientos. El Anuario Estadístico de
Antioquia, que redondea, da 1.550 m. Se revisaron los municipios con al menos
0,5 % de los nacimientos a 60 m o menos de un límite: Cali se dejó en 967 m,
porque la Alcaldía publica entre 950 y 1.070 m según el punto, y a
Bucaramanga, Villavicencio, Neiva, Bello, Pasto y Palmira las otras fuentes
encontradas (no todas oficiales) los dejan en el mismo grupo.

Los municipios que no están en el archivo reciben la media de su departamento
ponderada por nacimientos (`_imputar_altitud` en `comun_bpn.py`).

Pendiente: el procedimiento con el que se emparejaron GeoNames y DIVIPOLA
(qué mide `distancia_km` y cómo se decide cada `tipo_empate`) no está en este
repositorio.

Atribución: datos de altitud de GeoNames (https://www.geonames.org),
licencia CC BY 4.0.
