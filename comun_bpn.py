#  Fuente: DANE, Estadísticas Vitales (EEVV) - microdatos de nacimientos
#
#  comun_bpn.py  (módulo común de los 4 scripts de Python)
#
#  - Rutas y constantes del proyecto.
#  - Etiquetas de las variables armonizadas.
#  - Lectura de los microdatos con dane-data y agregación a "celdas" por
#    (anio, dpto_res, cod_mpio, educ4, regimen, edad6, paridad3, etnia3,
#    area2) con las cuentas (nacidos, con peso, BPN, BPN a término, semana
#    37, régimen, educación, altitud).
#    Los 4 objetivos se calculan a partir de estas celdas.
#  - Altitud por municipio: merge con el CSV e imputación con la media del
#    departamento ponderada por nacimientos.
#  - Caché en parquet por año para no releer los archivos del DANE.

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import dane_data as dd

# 0. RUTAS Y AÑOS

REPO = Path(__file__).resolve().parent             # raíz del repositorio
DATOS = REPO / "datos"                            # insumos versionados
SALIDAS = REPO / "resultados"                     # gráficos, xlsx y logs
PROCESADOS = SALIDAS / "procesados"               # celdas intermedias (parquet)
ALTITUD_CSV = DATOS / "altitud_municipios.csv"    # insumo de altitud

ANIO_INI, ANIO_FIN = 2005, 2024

# 1. ETIQUETAS
# Departamento de residencia (DIVIPOLA); 0 = sin información / exterior.
# Los códigos válidos son los 33 de dane_data.referencias.DEPARTAMENTOS
# (5..99); 1-4 y 75 son códigos crudos fuera de la tabla y se hacen 0.

DPTO_NOM = {
    0: "Sin información / exterior",
    5: "Antioquia",            8: "Atlántico",          11: "Bogotá D.C.",
    13: "Bolívar",             15: "Boyacá",            17: "Caldas",
    18: "Caquetá",             19: "Cauca",             20: "Cesar",
    23: "Córdoba",             25: "Cundinamarca",      27: "Chocó",
    41: "Huila",               44: "La Guajira",        47: "Magdalena",
    50: "Meta",                52: "Nariño",            54: "Norte de Santander",
    63: "Quindío",             66: "Risaralda",         68: "Santander",
    70: "Sucre",               73: "Tolima",            76: "Valle del Cauca",
    81: "Arauca",              85: "Casanare",          86: "Putumayo",
    88: "San Andrés",          91: "Amazonas",          94: "Guainía",
    95: "Guaviare",            97: "Vaupés",            99: "Vichada",
}
DPTOS_VALIDOS = [c for c in DPTO_NOM if c != 0]
# Cesar, Chocó y La Guajira: los de mayor faltante de peso en 2018-2021
DPTOS_FALTANTE_PESO = [20, 27, 44]

PESO_GRUPO_ETQ = {
    1: "<1.000 g", 2: "1.000-1.499", 3: "1.500-1.999", 4: "2.000-2.499",
    5: "2.500-2.999", 6: "3.000-3.499", 7: "3.500-3.999", 8: "4.000 y más",
}
EDAD6_ETQ = {1: "Menos de 20", 2: "20-24", 3: "25-29", 4: "30-34",
             5: "35-39", 6: "40 y más"}
EDUC4_ETQ = {1: "Ninguno o preescolar", 2: "Primaria",
             3: "Secundaria o media", 4: "Superior",
             9: "Sin información"}
REGIMEN_ETQ = {1: "Contributivo, excepción o especial", 2: "Subsidiado",
               3: "No asegurado", 9: "Sin información"}
PARIDAD3_ETQ = {1: "Primer hijo", 2: "Segundo hijo", 3: "Tercero o más",
                9: "Sin información"}
ETNIA3_ETQ = {1: "Indígena", 2: "Negra, mulata, afro, raizal o palenquera",
              3: "Ninguna", 9: "Sin información"}
AREA2_ETQ = {1: "Cabecera", 2: "Centro poblado o rural disperso",
             9: "Sin información"}

# 2. LOG: imita el log del análisis (consola + archivo en SALIDAS)

class _Tee:
    """Reenvía lo que se imprime a la consola y a un archivo de log."""

    def __init__(self, archivo: Path, consola):
        self.archivo = open(archivo, "w", encoding="utf-8")
        self.consola = consola

    def write(self, texto):
        self.consola.write(texto)
        self.archivo.write(texto)

    def flush(self):
        self.consola.flush()
        self.archivo.flush()

    def close(self):
        self.archivo.close()


class log_salida:
    """Context manager: `with log_salida("log_01_..."):` duplica stdout al log."""

    def __init__(self, nombre: str):
        SALIDAS.mkdir(parents=True, exist_ok=True)
        self.ruta = SALIDAS / f"{nombre}.log"
        self._tee = None

    def __enter__(self):
        self._tee = _Tee(self.ruta, sys.stdout)
        sys.stdout = self._tee
        print("=" * 78)
        print(f"Log: {self.ruta}")
        # la ruta dice si es la versión instalada o un checkout con más cambios
        print(f"dane-data {importlib.metadata.version('dane-data')}: {dd.__file__}")
        return None

    def __exit__(self, *exc):
        if self._tee is not None:
            sys.stdout = self._tee.consola   # desactiva antes de cerrar
            self._tee.close()


# 3. ARMONIZACIÓN DE UN AÑO -> celdas (Parte A/B del 01 análisis, por año)

def _peso_grupo(peso: pd.Series) -> pd.Series:
    """PESO_NAC -> grupos 1..8 (el DANE lo publica en grupos en 2005-2024).

    Si algún año trajera gramos, se reparte con los cortes 999, 1499, ...,
    en el rango 200-7.000 g.
    """
    if peso.max() > 100:                                   # rama 'gramos'
        return pd.cut(peso, [199, 999, 1499, 1999, 2499, 2999, 3499, 3999, 7000],
                      labels=range(1, 9)).astype("Int8")
    return peso.where(peso.between(1, 8)).astype("Int8")   # rama 'grupos'


_MAP_EDAD6 = {
    "De 10 a 14 años": 1, "De 15 a 19 años": 1, "De 20 a 24 años": 2,
    "De 25 a 29 años": 3, "De 30 a 34 años": 4, "De 35 a 39 años": 5,
    "De 40 a 44 años": 6, "De 45 a 49 años": 6, "De 50 a 54 años": 6,
}
_MAP_EDUC4 = {
    "Ninguno": 1, "Preescolar": 1, "Primaria": 2,
    "Secundaria y media": 3, "Superior": 4,
}
_MAP_REGIMEN = {
    "Contributivo": 1, "Excepción": 1, "Especial": 1,
    "Subsidiado": 2, "No asegurado": 3,
}
# Etnia: "Sin información" y Rom (menos de 250 al año) quedan sin dato.
_MAP_ETNIA3 = {
    "Indígena": 1, "Negro, mulato o afrodescendiente": 2, "Raizal": 2,
    "Palenquero": 2, "Ninguna": 3,
}
# Área: centro poblado y rural disperso se juntan ("Resto" es su suma en los
# años viejos).
_MAP_AREA2 = {"Cabecera": 1, "Centro poblado": 2, "Rural disperso": 2, "Resto": 2}
# Semanas de gestación (T_GES publica 28-37 juntas)
_MAP_GEST = {"Menos de 22": "Menos de 28 sem.", "De 22 a 27": "Menos de 28 sem.",
             "De 28 a 37": "28 a 37 sem.", "De 38 a 41": "38 sem. y más",
             "De 42 y más": "38 sem. y más"}
# Etiquetas de dane-data que se dejan sin dato a propósito
_SIN_DATO = {"Sin información", "Ignorado", "Rom", "Otro", "Particular", "Vinculado"}


def mapear(col: pd.Series, mapa: dict) -> pd.Series:
    """Etiquetas de dane-data -> categorías de `mapa`. Una etiqueta desconocida
    detiene el cálculo: si no, pasaría a sin dato y cambiaría los resultados sin
    aviso."""
    s = col.astype(object)
    nuevas = set(s.dropna().unique()) - set(mapa) - _SIN_DATO
    if nuevas:
        raise ValueError(f"{col.name}: etiquetas desconocidas de dane-data: {sorted(nuevas)}")
    return s.map(mapa)


_LLAVES = ["anio", "dpto_res", "cod_mpio", "educ4", "regimen", "edad6",
           "paridad3", "etnia3", "area2", "altitud_m"]
_CUENTAS = ["n", "con_peso", "bpn_n", "n_term", "bpn_term_n", "n_gest_u",
            "n_sem37", "bpn_sem37", "reg_conocido", "n_nocontrib", "n_sub",
            "edu_conocido", "n_bajaedu"]


def _armonizar(anio: int) -> pd.DataFrame:
    """Lee el año con dane-data y devuelve las celdas de conteos del año.

    Celdas por las columnas de _LLAVES; la altitud del CSV va por municipio,
    y su imputación se resuelve después, sobre la serie completa, usando la
    media ponderada por nacimientos.
    """
    d = dd.eevv.load(anio, tipo="nacimientos", columnas=["PESO_NAC"])

    peso_grupo = _peso_grupo(pd.to_numeric(d["PESO_NAC"], errors="coerce"))
    bpn = peso_grupo.between(1, 4).astype("boolean").where(peso_grupo.notna())

    # BPN a término (>=38 sem.) en parto único: T_GES 4-5 y MUL_PARTO 1;
    # ignorado (6) y sin información (9) quedan NA.
    gest = mapear(d["gestacion_grupo"], _MAP_GEST)
    termino = gest.eq("38 sem. y más").astype("boolean")
    unico = d["parto_multiple"].astype("boolean").map(
        {True: False, False: True}).astype("boolean")
    bpn_term = bpn.where(
        termino.fillna(False).to_numpy() & unico.fillna(False).to_numpy())

    # Semana 37 en partos únicos: T_GES 28-37 que T_GES_AGRU_CIE (`prematuro`)
    # no marca como <37. Sin esa variable (2005-2007, 2012, 2013 y 2020) no se
    # sabe: n_gest_u = 0.
    prem = d["prematuro"].astype("boolean")
    bpn_gest_u = bpn.where((unico.fillna(False) & prem.notna()).to_numpy())
    bpn_sem37 = bpn_gest_u.where(
        (gest.eq("28 a 37 sem.") & prem.eq(False).fillna(False)).to_numpy())

    edad6 = mapear(d["edad_madre"], _MAP_EDAD6).astype("Int8")
    educ4 = mapear(d["nivel_educativo_madre"], _MAP_EDUC4).astype("Int8")
    paridad3 = pd.cut(d["hijos_nacidos_vivos"].astype("float"), [0, 1, 2, np.inf],
                      labels=[1, 2, 3]).astype("Int8")
    etnia3 = mapear(d["etnia"], _MAP_ETNIA3).astype("Int8")
    area2 = mapear(d["area_residencia"], _MAP_AREA2).astype("Int8")
    if anio >= 2008:      # SEG_SOCIAL solo es comparable desde 2008
        regimen = mapear(d["regimen_salud"], _MAP_REGIMEN).astype("Int8")
    else:
        regimen = pd.Series(pd.NA, index=d.index, dtype="Int8")

    # Departamento: dane-data trae el CODPTORE crudo en dpto_residencia;
    # los códigos fuera de la tabla (1-4, 75) van a 0 como en el análisis.
    bruto = d["dpto_residencia"].fillna(0).astype("int8").to_numpy()
    dpto = pd.Series(np.where(np.isin(bruto, DPTOS_VALIDOS), bruto, 0),
                     index=d.index)

    # Municipio de residencia (DIVIPOLA, 5 dígitos = dpto*1000 + CODMUNRE)
    cod_mpio = pd.to_numeric(d["mpio_residencia"].astype(str),
                             errors="coerce").astype("Int64")

    alt = pd.read_csv(ALTITUD_CSV, usecols=["cod_mpio", "altitud_m"])
    df = pd.DataFrame({
        "anio": anio, "dpto_res": dpto, "cod_mpio": cod_mpio,
        "educ4": educ4, "regimen": regimen, "edad6": edad6,
        "paridad3": paridad3, "etnia3": etnia3, "area2": area2,
    }).merge(alt, on="cod_mpio", how="left")

    x = pd.concat([df.reset_index(drop=True),
                   pd.DataFrame({
        "n": np.ones(len(df)),
        "con_peso": bpn.notna().to_numpy(dtype=float),
        "bpn_n": bpn.fillna(False).to_numpy(dtype=float),
        "n_term": bpn_term.notna().to_numpy(dtype=float),
        "bpn_term_n": bpn_term.fillna(False).to_numpy(dtype=float),
        "n_gest_u": bpn_gest_u.notna().to_numpy(dtype=float),
        "n_sem37": bpn_sem37.notna().to_numpy(dtype=float),
        "bpn_sem37": bpn_sem37.fillna(False).to_numpy(dtype=float),
        "reg_conocido": df["regimen"].notna().to_numpy(dtype=float),
        "n_nocontrib": df["regimen"].isin([2, 3]).to_numpy(dtype=float),
        "n_sub": df["regimen"].eq(2).to_numpy(dtype=float),
        "edu_conocido": df["educ4"].notna().to_numpy(dtype=float),
        "n_bajaedu": df["educ4"].isin([1, 2]).to_numpy(dtype=float),
    }).reset_index(drop=True)], axis=1)
    celdas = (x.groupby(_LLAVES, observed=True, dropna=False)
                .agg({c: "sum" for c in _CUENTAS})
                .reset_index())
    return celdas


def _imputar_altitud(celdas: pd.DataFrame) -> pd.DataFrame:
    """Imputa los faltantes con la media departamental y crea categorías de
    altitud de 500 metros, con la última categoría abierta.
    La media del dpto pondera por nacimientos: Σ n·alt / Σ n entre las celdas
    del dpto con altitud conocida, sobre toda la serie.
    """
    con_alt = celdas["altitud_m"].notna()
    num = (celdas["n"] * celdas["altitud_m"]).where(con_alt, 0.0)
    den = celdas["n"].where(con_alt, 0.0)
    media = (num.groupby(celdas["dpto_res"]).sum()
             / den.groupby(celdas["dpto_res"]).sum())

    imputada = celdas["altitud_m"].isna() & celdas["dpto_res"].gt(0)
    celdas["altitud_m"] = celdas["altitud_m"].where(
        ~imputada, celdas["dpto_res"].map(media))
    celdas.loc[celdas["dpto_res"].eq(0), "altitud_m"] = np.nan

    cat = np.minimum(1 + np.floor(celdas["altitud_m"].to_numpy(dtype=float) / 500), 6)
    celdas["alt_cat"] = pd.array(cat, dtype="Int8")   # NaN -> <NA>
    return celdas


def _huella(fuente: Path) -> str:
    """Firma del caché: archivo del DANE + código de dane-data (los archivos
    del paquete, no solo la versión: la instalación es editable) + este módulo
    + CSV de altitud (la altitud queda guardada en las celdas)."""
    st = fuente.stat()
    h = hashlib.sha1()
    h.update(str(fuente).encode())
    h.update(f"{st.st_size}-{st.st_mtime_ns}".encode())
    h.update(importlib.metadata.version("dane-data").encode())
    paquete = Path(dd.__file__).resolve().parent
    for py in sorted(paquete.rglob("*.py")):
        h.update(py.read_bytes())
    h.update(Path(__file__).read_bytes())
    h.update(ALTITUD_CSV.read_bytes())
    return h.hexdigest()


def cargar_celdas() -> pd.DataFrame:
    """Celdas 2005-2024, con caché parquet por año.

    Devuelve un DataFrame con las llaves de _LLAVES, alt_cat y las cuentas
    de _CUENTAS, con la altitud faltante ya imputada.
    """
    SALIDAS.mkdir(parents=True, exist_ok=True)
    carpeta = PROCESADOS / "celdas"
    carpeta.mkdir(parents=True, exist_ok=True)

    partes, registro = [], []
    for anio in range(ANIO_INI, ANIO_FIN + 1):
        fuente = dd.eevv.find_files(anio, tipo="nacimientos")[anio]
        h = _huella(fuente)
        destino, meta = carpeta / f"celdas_{anio}.parquet", carpeta / f"celdas_{anio}.json"
        m = json.loads(meta.read_text()) if meta.exists() else None
        if destino.exists() and m and m.get("huella") == h:
            print(f"  {anio}: celdas en caché ({m['celdas']:,})")
            registro.append({"anio": anio, "archivo": m["archivo"],
                             "registros": m["registros"]})
            partes.append(pd.read_parquet(destino))

        else:
            t0 = time.time()
            c = _armonizar(anio)
            c.to_parquet(destino)
            m = {"huella": h, "celdas": len(c), "archivo": fuente.name,
                 "registros": int(c["n"].sum())}
            meta.write_text(json.dumps(m))
            print(f"  {anio}: {len(c):,} celdas en {time.time() - t0:.1f}s "
                  f"({m['registros']:,} registros)")
            registro.append({"anio": anio, "archivo": m["archivo"],
                             "registros": m["registros"]})
            partes.append(c)   # el parquet acaba de escribirse: no se relee

    pd.DataFrame(registro).to_csv(PROCESADOS / "control_carga.csv", index=False)
    return _imputar_altitud(pd.concat(partes, ignore_index=True))


# 4. FRECUENCIAS que no salen de las celdas (dd.eevv.serie_conteos)

def conteos(por, dropna: bool = True) -> pd.DataFrame:
    """Conteos de nacimientos 2005-2024 por año y las columnas `por`. Los años
    van explícitos: serie_conteos usaría todo lo descargado (2025 incompleto)."""
    return dd.eevv.serie_conteos(list(range(ANIO_INI, ANIO_FIN + 1)),
                                 tipo="nacimientos", por=por, dropna=dropna)


# 5. ESTADÍSTICA COMÚN

def quinquenio(anio):
    """Quinquenio del año: 1 = 2005-2009, ..., 4 = 2020-2024."""
    return 1 + (anio - ANIO_INI) // 5


def wilson(casos, n):
    """IC de Wilson de una proporción (li, ls) en porcentaje, como el análisis."""
    from statsmodels.stats.proportion import proportion_confint
    li, ls = proportion_confint(casos, n, method="wilson")
    return np.asarray(li) * 100, np.asarray(ls) * 100


def estandarizar_edad(d: pd.DataFrame, por: list[str], pesos: pd.Series,
                      n: str = "n", casos: str = "casos") -> pd.DataFrame:
    """Estandarización directa por edad6 (objetivos 1 y 3).

    `pesos`: w_edad de la población estándar, indexado por edad6.
    Devuelve, por las columnas `por`: n, casos, comp (prevalencia
    estandarizada, en proporción) y v (su varianza binomial)."""
    ae = (d.groupby([*por, "edad6"], observed=True, as_index=False)
          .agg(n=(n, "sum"), casos=(casos, "sum")))
    # sin un grupo de edad, los pesos no suman 1 y la prevalencia sale baja
    assert ae.groupby(por, observed=True)["edad6"].nunique().eq(len(pesos)).all(), \
        f"grupo de edad vacío ({por})"
    w = ae["edad6"].map(pesos)
    p = ae["casos"] / ae["n"]
    return (ae.assign(comp=w * p, v=w ** 2 * p * (1 - p) / ae["n"])
            .groupby(por, observed=True, as_index=False)[["n", "casos", "comp", "v"]]
            .sum())


def pesos_edad(d: pd.DataFrame, columna: str = "n") -> pd.Series:
    """Población estándar por edad6 (w_edad), ponderada por `columna`: los
    nacidos de `d`, que cada objetivo filtra antes (peso y edad conocidos)."""
    n = d.groupby("edad6", observed=True)[columna].sum()
    return n / n.sum()


def apc_poisson(df: pd.DataFrame, ini: int = ANIO_INI, fin: int = ANIO_FIN) -> dict:
    """Cambio porcentual anual (APC): Poisson con offset log(con_peso) y errores
    robustos. Requiere columnas anio, bpn_n y con_peso.
    """
    import math
    from scipy.stats import norm
    import statsmodels.api as sm
    d = df[(df["anio"] >= ini) & (df["anio"] <= fin)]
    X = sm.add_constant(d["anio"].to_numpy(float))
    res = sm.GLM(d["bpn_n"].to_numpy(float), X, family=sm.families.Poisson(),
                 offset=np.log(d["con_peso"].to_numpy(float))
                 ).fit(cov_type="HC0")
    # La corrección HC1 multiplica la varianza por n/(n-1); statsmodels no la
    # aplica automáticamente en GLM.
    b = float(res.params[1])
    se = float(res.bse[1]) * math.sqrt(len(d) / (len(d) - 1))
    return {"apc": 100 * (math.exp(b) - 1),
            "li": 100 * (math.exp(b - 1.96 * se) - 1),
            "ls": 100 * (math.exp(b + 1.96 * se) - 1),
            "p": 2 * norm.sf(abs(b / se)), "n_anios": len(d)}


# 5. EXPORT Y GRÁFICOS

def exportar_excel_nuevo(dfs: dict[str, pd.DataFrame], ruta_xlsx: str) -> None:
    """Escribe un libro completo de una vez (hojas en el orden del dict)."""
    SALIDAS.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(SALIDAS / ruta_xlsx, engine="openpyxl") as xl:
        for hoja, df in dfs.items():
            df.to_excel(xl, sheet_name=hoja, index=False)


def iniciar_estilo() -> None:
    """Estilo de los gráficos (equivale a set scheme s1color)."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#333333", "axes.grid": True,
        "grid.color": "#DDDDDD", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "font.size": 10.5, "axes.titlesize": 12,
        "legend.frameon": True, "legend.edgecolor": "white",
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def guardar_grafico(fig, nombre: str) -> None:
    """Guarda el png en SALIDAS (como graph export ... width(2400))."""
    ruta = SALIDAS / nombre if Path(nombre).suffix == ".png" else SALIDAS / f"{nombre}.png"
    fig.savefig(ruta)
    print(f"  Gráfico: {ruta.name}")
