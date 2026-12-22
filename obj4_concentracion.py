#  Objetivo 4: desigualdades socioeconómicas del BPN entre departamentos con
#  curvas e índices de concentración (C, Wagstaff W y Erreygers E), ponderados
#  por nacidos. Ordenamiento principal: % de madres NO afiliadas al régimen
#  contributivo (11 variantes). Regresión conveniente de Kakwani et al.
#  (1997). Inferencia: bootstrap por departamento (1.000 réplicas; pareado
#  para la diferencia entre trienios) con IC 95 % percentil. Estandarización
#  indirecta por altitud del municipio y edad materna mediante un modelo de
#  Poisson con efectos fijos de departamento, que se vuelve a estimar en cada
#  réplica: el IC de lo estandarizado incluye la incertidumbre del ajuste.
#
#  Enfoque de superpoblación: los 33 departamentos se tratan como una
#  realización de un proceso; el bootstrap por departamento mide la
#  variabilidad del índice ante esa realización (los nacimientos son censales).
#  Salidas: Objetivo4_Indice_Concentracion_BPN.xlsx, G2-G6 y G11, log.

import numpy as np
import pandas as pd
import statsmodels.api as sm

import comun_bpn as cb

EXCEL = "Objetivo4_Indice_Concentracion_BPN.xlsx"
ANIO_INI, ANIO_FIN = 2008, 2024          # el régimen es comparable desde 2008
REPS = 1_000                             # réplicas bootstrap
SEMILLA = 20241

# Variantes: (nombre, indicador h, ponderación w, orden rango, condición)
variantes = [
    ("Principal", "pct_bpn", "con_peso", "ses_nc", None),
    ("Estandarizado por altitud y edad materna", "pct_is", "n_s", "ses_nc", None),
    ("Sin Bogotá D.C.", "pct_bpn", "con_peso", "ses_nc", "dpto_res != 11"),
    ("Sin departamentos de altiplano", "pct_bpn", "con_peso", "ses_nc",
     "altiplano == 0"),
    ("Sin departamentos con >5 % sin peso", "pct_bpn", "con_peso", "ses_nc",
     "pct_falt <= 5"),
    ("Cota inferior (faltantes sin BPN)", "pct_inf", "nacidos", "ses_nc", None),
    ("Cota superior (faltantes con BPN)", "pct_sup", "nacidos", "ses_nc", None),
    ("BPN a término en partos únicos", "pct_term", "n_term", "ses_nc", None),
    ("Ordenamiento: % subsidiado", "pct_bpn", "con_peso", "ses_sub", None),
    ("Ordenamiento: % baja escolaridad", "pct_bpn", "con_peso", "ses_edu", None),
    # al final: no cambia el índice v (ni las semillas) de las anteriores
    ("Sin Chocó, La Guajira y Cesar", "pct_bpn", "con_peso", "ses_nc",
     f"dpto_res not in {cb.DPTOS_FALTANTE_PESO}"),
]
V_PRINCIPAL = 1
V_ESTAND = 2
V_SIN_BOGOTA = 3


# A. Panel departamento-año (2008-2024) con estandarización indirecta

ALT_ETQ = {1: "Menos de 500 m", 2: "500-999 m", 3: "1.000-1.499 m",
           4: "1.500-1.999 m", 5: "2.000-2.499 m", 6: "2.500 m y más"}
_REF_STD = {"alt_cat": 1, "edad6": 2}     # categorías de referencia del modelo


_ajuste_altitud = None      # caché del modelo: un único ajuste por corrida
_replicas = None            # caché de replicas_altitud


def _diseno_altitud(d: pd.DataFrame, alt: str = "alt_cat"):
    """Celdas (año, dpto, altitud, edad) con peso y su matriz de diseño."""
    k = (d[d[alt].notna() & d["edad6"].notna()]
         .groupby(["anio", "dpto_res", alt, "edad6"], as_index=False)
         [["con_peso", "bpn_n"]].sum())
    k = k[k["con_peso"] > 0].reset_index(drop=True)
    X = pd.concat([pd.get_dummies(k[c].astype(int), prefix=c, dtype=float)
                   .drop(columns=f"{c}_{ref}")
                   for c, ref in [*_REF_STD.items(), ("anio", int(k["anio"].min())),
                                  ("dpto_res", cb.DPTOS_VALIDOS[0])] if c in k]
                  + ([k["alt_km"]] if alt == "alt_km" else []), axis=1)
    return k, sm.add_constant(X)


def _modelo_altitud(d: pd.DataFrame, alt: str = "alt_cat"):
    """Poisson de BPN sobre altitud y edad materna, con año y efectos fijos de
    departamento como controles (errores agrupados por departamento).

    Los efectos fijos hacen que el efecto de la altitud se estime comparando
    municipios de un mismo departamento, sin mezclarlo con las demás
    diferencias entre departamentos (O'Donnell et al. 2008, cap. 5: se
    controla por el departamento, pero no se estandariza por él).

    `alt`: "alt_cat" (grupos) o "alt_km" (altitud continua, lineal en el log).
    El modelo principal es siempre el mismo (la serie completa 2005-2024, dpto
    > 0), así que se guarda el último ajuste y se reusa; la clave incluye la
    altitud porque la sensibilidad del objetivo 2 la cambia."""
    global _ajuste_altitud
    clave = (alt, len(d), float(d["con_peso"].sum()), float(d["bpn_n"].sum()),
             float((d[alt].astype(float) * d["con_peso"]).sum()))
    if _ajuste_altitud is not None and _ajuste_altitud[0] == clave:
        return _ajuste_altitud[1]
    k, X = _diseno_altitud(d, alt)
    res = sm.GLM(k["bpn_n"], X, family=sm.families.Poisson(),
                 offset=np.log(k["con_peso"])).fit(
        cov_type="cluster", cov_kwds={"groups": k["dpto_res"].to_numpy()})
    _ajuste_altitud = (clave, res)
    return res


def estandarizar_indirecta(d: pd.DataFrame, alt: str = "alt_cat") -> pd.DataFrame:
    """Estandarización indirecta por altitud y edad materna, celda a celda.

    Agrega n_s y casos_s (nacidos con peso y casos de BPN que entran al
    cálculo) y esperado_s: los casos esperados solo por la altitud y la edad,
    según los coeficientes de _modelo_altitud (un único modelo estimado con
    2005-2024 y compartido por los objetivos 2 y 4), y
    reescalados para que cada año sumen los casos observados. Celdas sin edad
    o sin altitud quedan fuera: n_s, casos_s y esperado_s = 0. `alt`: ver
    _modelo_altitud.
    La tasa estandarizada (pct_is) se obtiene después, en calc_ind."""
    b = _modelo_altitud(d, alt).params

    def efecto(var: str) -> pd.Series:      # coeficiente de la celda (ref. = 0)
        coef = {float(n.rsplit("_", 1)[1]): v
                for n, v in b.items() if n.startswith(f"{var}_")}
        return d[var].astype("float").map(coef).fillna(0.0)

    dentro = d[alt].notna() & d["edad6"].notna()
    casos = d["bpn_n"].where(dentro, 0.0)
    ef_alt = b["alt_km"] * d["alt_km"] if alt == "alt_km" else efecto("alt_cat")
    esp = (d["con_peso"] * np.exp(ef_alt + efecto("edad6"))).where(dentro, 0.0)
    esp *= (casos.groupby(d["anio"]).transform("sum")
            / esp.groupby(d["anio"]).transform("sum"))
    assert np.isclose(esp.sum(), casos.sum()), "esperados != observados"
    return d.assign(n_s=d["con_peso"].where(dentro, 0.0), casos_s=casos,
                    esperado_s=esp)


def _poisson(X: np.ndarray, y: np.ndarray, n: np.ndarray, w: np.ndarray,
             b: np.ndarray) -> np.ndarray:
    """Coeficientes del Poisson con exposición `n` y pesos `w` por mínimos
    cuadrados reponderados, desde `b`. Con lstsq, las indicadoras de un
    departamento que no está en la muestra se quedan en su valor inicial."""
    for _ in range(50):
        mu = np.exp(X @ b) * n
        paso = np.linalg.lstsq((X * (w * mu)[:, None]).T @ X, X.T @ (w * (y - mu)),
                               rcond=None)[0]
        b = b + paso
        if np.abs(paso).max() < 1e-8:
            return b
    raise RuntimeError("el Poisson de la altitud no convergió")


def reestimar_altitud(d: pd.DataFrame, veces: np.ndarray) -> dict:
    """Repite la estandarización con el modelo estimado en otras muestras de
    departamentos y aplicado siempre a los 33. `veces` (muestras x 33): cuántas
    veces entra cada departamento de cb.DPTOS_VALIDOS en cada muestra.

    Devuelve `panel` (dpto-año con n_s y casos_s), `esperado` (muestras x filas
    de panel, reescalado por año como en estandarizar_indirecta) y `rp_alto`
    (RP a 2.500 m o más de cada muestra)."""
    k, X = _diseno_altitud(d)
    b0 = _modelo_altitud(d).params.to_numpy()
    ef = X.columns.str.startswith(("alt_cat_", "edad6_"))
    alto = X.columns.get_loc("alt_cat_6")
    X, y, n = X.to_numpy(), k["bpn_n"].to_numpy(float), k["con_peso"].to_numpy(float)
    dpto = np.searchsorted(cb.DPTOS_VALIDOS, k["dpto_res"])
    g = k.groupby(["dpto_res", "anio"])
    fila = g.ngroup().to_numpy()
    s = (g[["con_peso", "bpn_n"]].sum().reset_index()
         .rename(columns={"con_peso": "n_s", "bpn_n": "casos_s"}))
    anio = pd.get_dummies(s["anio"]).to_numpy(float)              # filas x años
    esperado, rp_alto = np.empty((len(veces), len(s))), np.empty(len(veces))
    for i, v in enumerate(veces):
        w = v[dpto].astype(float)
        en = w > 0
        b = _poisson(X[en], y[en], n[en], w[en], b0)
        e = np.bincount(fila, n * np.exp(X[:, ef] @ b[ef]))
        esperado[i] = e * (anio @ ((s["casos_s"] @ anio) / (e @ anio)))
        rp_alto[i] = np.exp(b[alto])
    return {"panel": s, "esperado": esperado, "rp_alto": rp_alto}


def replicas_altitud(d: pd.DataFrame) -> dict:
    """Bootstrap por departamento de la estandarización: REPS muestras de 33
    departamentos con reemplazo (`idx`, posiciones en cb.DPTOS_VALIDOS), cada
    una con su modelo de altitud y edad (reestimar_altitud). Lo comparten los
    objetivos 2 y 4 y se calcula una vez por corrida."""
    global _replicas
    clave = (len(d), float(d["con_peso"].sum()), float(d["bpn_n"].sum()))
    if _replicas is None or _replicas[0] != clave:
        G = len(cb.DPTOS_VALIDOS)
        idx = np.random.default_rng(SEMILLA).integers(0, G, size=(REPS, G))
        veces = np.array([np.bincount(i, minlength=G) for i in idx])
        _replicas = (clave, {"idx": idx, **reestimar_altitud(d, veces)})
    return _replicas[1]


def efecto_altitud_edad(celdas: pd.DataFrame) -> pd.DataFrame:
    """Razones de prevalencia de BPN por altitud y edad del modelo de la
    estandarización (IC 95 % con errores agrupados por departamento)."""
    res = _modelo_altitud(celdas[celdas["dpto_res"].gt(0)])
    filas = []
    for var, etqs in [("alt_cat", ALT_ETQ), ("edad6", cb.EDAD6_ETQ)]:
        for nivel, etq in etqs.items():
            b, se = (0.0, 0.0) if nivel == _REF_STD[var] else (
                res.params[f"{var}_{nivel}"], res.bse[f"{var}_{nivel}"])
            filas.append({"variable": var, "categoria": etq, "rp": np.exp(b),
                          "li": np.exp(b - 1.96 * se), "ls": np.exp(b + 1.96 * se)})
    return pd.DataFrame(filas)


# Conteos que se suman por departamento y año, y por departamento y trienio
SUMAS = ["nacidos", "con_peso", "bpn_n", "reg_conocido", "n_nocontrib", "n_sub",
         "edu_conocido", "n_bajaedu", "n_term", "bpn_term_n", "n_s", "casos_s",
         "esperado_s"]


def panel_obj4(celdas: pd.DataFrame) -> pd.DataFrame:
    d = celdas[celdas["dpto_res"].gt(0)].rename(columns={"n": "nacidos"})
    d = estandarizar_indirecta(d)              # modelo con todos los años
    d = d[d["anio"].between(ANIO_INI, ANIO_FIN)]
    # Altitud media del dpto-año (ponderada por nacimientos) y nacidos a >=2.000 m
    d = d.assign(n_alt=d["nacidos"] * d["altitud_m"].fillna(0.0).to_numpy(),
                 n_alto=d["nacidos"].where(d["alt_cat"].astype(float) >= 5, 0.0))

    panel = d.groupby(["anio", "dpto_res"], as_index=False)[[*SUMAS, "n_alt", "n_alto"]].sum()
    panel = calc_ind(panel, "anio")

    # Altitud media del departamento (pond. por nacimientos) y altiplano:
    # más de la mitad de los nacimientos 2008-2024 en municipios >= 2.000 m
    g = panel.groupby("dpto_res", as_index=False).agg(
        a_alt=("n_alt", "sum"), n_alto=("n_alto", "sum"),
        n_total=("nacidos", "sum"))
    g["alt_dpto"] = g["a_alt"] / g["n_total"]
    g["pct_alto2000"] = 100 * g["n_alto"] / g["n_total"]
    g["altiplano"] = (g["pct_alto2000"] > 50).astype(int)
    panel = panel.merge(g[["dpto_res", "alt_dpto", "pct_alto2000", "altiplano"]],
                        on="dpto_res")
    panel.drop(columns=["n_alt", "n_alto"], inplace=True)
    panel.insert(1, "departamento", panel["dpto_res"].map(cb.DPTO_NOM))
    panel["anio"] = panel["anio"].astype(int)
    return panel.sort_values(["anio", "dpto_res"]).reset_index(drop=True)


def calc_ind(d: pd.DataFrame, grupo: str) -> pd.DataFrame:
    """calc_ind del análisis: prevalencias, estandarización indirecta y SES."""
    d = d.copy()
    d["pct_bpn"] = 100 * d["bpn_n"] / d["con_peso"]
    d["pct_falt"] = 100 * (d["nacidos"] - d["con_peso"]) / d["nacidos"]
    d["pct_inf"] = 100 * d["bpn_n"] / d["nacidos"]
    d["pct_sup"] = 100 * (d["bpn_n"] + d["nacidos"] - d["con_peso"]) / d["nacidos"]
    d["pct_term"] = 100 * d["bpn_term_n"] / d["n_term"]
    d["pct_nc"] = 100 * d["n_nocontrib"] / d["reg_conocido"]
    d["pct_sub"] = 100 * d["n_sub"] / d["reg_conocido"]
    d["pct_bajaedu"] = 100 * d["n_bajaedu"] / d["edu_conocido"]
    d["ses_nc"] = 100 - d["pct_nc"]
    d["ses_sub"] = 100 - d["pct_sub"]
    d["ses_edu"] = 100 - d["pct_bajaedu"]
    g = d.groupby(grupo)
    d["mu_s"] = (g["casos_s"].transform("sum")
                 / g["n_s"].transform("sum") * 100)
    d["pct_is"] = 100 * (d["casos_s"] - d["esperado_s"]) / d["n_s"] + d["mu_s"]
    return d


# ic_conc: índice de concentración por regresión conveniente (Kakwani 1997)

def ic_conc(h: pd.Series, w: pd.Series, rango: pd.Series) -> dict:
    """C por regresión conveniente con errores robustos; W y E."""
    fin = np.isfinite(h) & np.isfinite(w) & np.isfinite(rango)
    h, w, rango = h[fin].to_numpy(float), w[fin].to_numpy(float), rango[fin].to_numpy(float)
    o = np.argsort(rango, kind="stable")
    h, w = h[o], w[o]
    n = len(h)
    if n < 3:
        return {"C": np.nan, "se_reg": np.nan, "mu": np.nan, "W": np.nan,
                "E": np.nan, "N": n}
    Wt = w.sum()
    mu = (w * h).sum() / Wt
    r = (np.cumsum(w) - w / 2) / Wt
    var_r = (w * (r - 0.5) ** 2).sum() / Wt
    lhs = 2 * var_r * h / mu
    res = sm.WLS(lhs, sm.add_constant(np.column_stack([r])), weights=w).fit(cov_type="HC1")
    C, se = float(res.params[1]), float(res.bse[1])
    return {"C": C, "se_reg": se, "mu": mu, "W": C / (1 - mu / 100),
            "E": 4 * (mu / 100) * C, "N": n}


def ic_vec(h: np.ndarray, w: np.ndarray, rango: np.ndarray | None = None) -> np.ndarray:
    """Fórmula cerrada de la pendiente de la regresión conveniente (base del
    bootstrap). Si `rango` es None, h y w deben venir ya ordenados de menor a
    mayor condición. Devuelve C (escalar o vector de réplicas)."""
    if rango is not None:
        o = np.argsort(rango, axis=-1, kind="stable")
        h, w = np.take_along_axis(h, o, -1), np.take_along_axis(w, o, -1)
    Wt = w.sum(axis=-1, keepdims=True)
    r = (np.cumsum(w, axis=-1) - w / 2) / Wt
    mu = (w * h).sum(axis=-1, keepdims=True) / Wt
    var_r = (w * (r - 0.5) ** 2).sum(axis=-1, keepdims=True) / Wt
    lhs = 2 * var_r * h / mu
    rbar = (w * r).sum(axis=-1, keepdims=True) / Wt
    lbar = (w * lhs).sum(axis=-1, keepdims=True) / Wt
    covn = (w * (r - rbar) * (lhs - lbar)).sum(axis=-1)
    den = (w * (r - rbar) ** 2).sum(axis=-1)
    # sin keepdims: 2-D (réplicas,) o 1-D (escalar), según la entrada
    return covn / den


def ic_percentil(b: np.ndarray) -> dict:
    """IC 95 % percentil de las réplicas bootstrap y su valor p bilateral
    (el doble de la menor proporción de réplicas a un lado de cero).

    No se usa el IC normal (estimación ± 1,96·EE, el intervalo normal)
    porque las réplicas no siguen una normal: son bimodales, según salga o
    no Bogotá en la muestra."""
    lado = min((b <= 0).sum(), (b >= 0).sum())
    return {"li": np.percentile(b, 2.5), "ls": np.percentile(b, 97.5),
            "p": min(1.0, 2 * (lado + 1) / (len(b) + 1))}


def bootstrap_ic(h: np.ndarray, w: np.ndarray, rango: np.ndarray,
                 seed: int, reps: int = REPS) -> dict:
    """Bootstrap por departamento: remuestrea dptos con reemplazo y recalcula
    C, W y E en cada réplica. Devuelve los EE y el IC percentil y p de C."""
    n = len(h)
    o = np.argsort(rango, kind="stable")
    h_o, w_o = h[o], w[o]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    idx.sort(axis=1)              # h_o está ordenado por rango: así cada réplica también
    w_b = w_o[idx]
    h_b = h_o[idx]
    return _resumen_bs(ic_vec(h_b, w_b), (w_b * h_b).sum(1) / w_b.sum(1) / 100)


def _resumen_bs(C_b: np.ndarray, mu_b: np.ndarray) -> dict:
    """EE de C, W y E, e IC percentil y p de C (mu_b en proporción)."""
    return {"se_C": C_b.std(ddof=1), **ic_percentil(C_b),
            "se_W": (C_b / (1 - mu_b)).std(ddof=1),
            "se_E": (4 * mu_b * C_b).std(ddof=1), "C_b": C_b}


def replicas_estandarizado(d: pd.DataFrame, anios: tuple, bs: dict) -> tuple:
    """C y media (proporción) de la variante estandarizada en cada réplica de
    `bs` (replicas_altitud): la muestra de departamentos y el modelo de altitud
    y edad estimado en ella. `d`: los 33 dptos del periodo; `anios`: (a0, a1).
    Las muestras son las mismas en todos los periodos: las diferencias entre
    periodos quedan pareadas."""
    s, idx = bs["panel"], bs["idx"]
    en = s["anio"].between(*anios).to_numpy()
    suma = pd.get_dummies(s["dpto_res"]).to_numpy(float)[en]      # filas x 33
    casos, n = (s[c].to_numpy(float)[en] @ suma for c in ("casos_s", "n_s"))
    h = (casos - bs["esperado"][:, en] @ suma) / n + casos.sum() / n.sum()
    d = d.sort_values("dpto_res")
    assert d["dpto_res"].tolist() == cb.DPTOS_VALIDOS, "faltan departamentos"
    h, w = np.take_along_axis(h, idx, 1), n[idx]
    return (ic_vec(h, w, d[variantes[V_ESTAND - 1][3]].to_numpy(float)[idx]),
            (w * h).sum(1) / w.sum(1))


# B1. Índices por año, todas las variantes

def C_anual(panel: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for anio in range(ANIO_INI, ANIO_FIN + 1):
        dato = panel[panel["anio"] == anio]
        for v, (nombre, col_h, col_w, col_r, cond) in enumerate(variantes, start=1):
            sub = dato
            if cond:
                sub = dato.query(cond)
            r = ic_conc(sub[col_h], sub[col_w], sub[col_r])
            filas.append(dict(anio=anio, variante=nombre, se_reg=r["se_reg"], **{
                k: r[k] for k in ["C", "W", "E", "mu", "N"]}))
    return pd.DataFrame(filas)[["anio", "variante", "C", "se_reg", "W", "E", "mu", "N"]]


# B2. Bootstrap por departamento, anual (principal y estandarizado)

def C_anual_bootstrap(panel: pd.DataFrame, bs_alt: dict) -> pd.DataFrame:
    filas = []
    for anio in range(ANIO_INI, ANIO_FIN + 1):
        dato = panel[panel["anio"] == anio]
        for v in (V_PRINCIPAL, V_ESTAND):
            nombre, col_h, col_w, col_r, _ = variantes[v - 1]
            h = dato[col_h].to_numpy(float)
            w = dato[col_w].to_numpy(float)
            rg = dato[col_r].to_numpy(float)
            punto = ic_conc(dato[col_h], dato[col_w], dato[col_r])
            bs = (_resumen_bs(*replicas_estandarizado(dato, (anio, anio), bs_alt))
                  if v == V_ESTAND else bootstrap_ic(h, w, rg, SEMILLA + anio + 100 * v))
            filas.append({"anio": anio, "variante": nombre, "C": punto["C"],
                          "se_bs": bs["se_C"], "li": bs["li"], "ls": bs["ls"],
                          "p": bs["p"], "W": punto["W"], "se_W": bs["se_W"],
                          "E": punto["E"], "se_E": bs["se_E"]})
    return pd.DataFrame(filas)


# C. Trienios 2008-2010 vs 2022-2024 (y vs 2019-2021, antes del quiebre de registro)

def trienio_agregar(panel: pd.DataFrame, fin=(2022, 2024)) -> pd.DataFrame:
    """Periodo 1 = 2008-2010; periodo 2 = `fin` (2019-2021: antes del quiebre
    de registro de 2022)."""
    d = panel[panel["anio"].between(2008, 2010) | panel["anio"].between(*fin)]
    d = d.assign(periodo=np.where(d["anio"] <= 2010, 1, 2))
    d = (d.groupby(["periodo", "dpto_res"], as_index=False)
         .agg({**dict.fromkeys(SUMAS, "sum"),
               **dict.fromkeys(["alt_dpto", "pct_alto2000", "altiplano"], "first")}))
    d = calc_ind(d, "periodo")
    d.insert(1, "departamento", d["dpto_res"].map(cb.DPTO_NOM))
    return d.sort_values(["periodo", "dpto_res"]).reset_index(drop=True)


def _anios(etq: str) -> tuple:                          # "2022-2024" -> (2022, 2024)
    return tuple(map(int, etq.split("-")))


def C_trienios(trienios: pd.DataFrame, bs_alt: dict,
               etq_fin: str = "2022-2024") -> pd.DataFrame:
    filas = []
    for v, (nombre, col_h, col_w, col_r, cond) in enumerate(variantes, start=1):
        for p, etq in [(1, "2008-2010"), (2, etq_fin)]:
            sub = trienios[trienios["periodo"] == p]
            if cond:
                sub = sub.query(cond)
            punto = ic_conc(sub[col_h], sub[col_w], sub[col_r])
            bs = (_resumen_bs(*replicas_estandarizado(sub, _anios(etq), bs_alt))
                  if v == V_ESTAND else
                  bootstrap_ic(sub[col_h].to_numpy(float), sub[col_w].to_numpy(float),
                               sub[col_r].to_numpy(float), SEMILLA + 1000 * v + p))
            filas.append({"variante": nombre, "trienio": etq, "C": punto["C"],
                          "se_reg": punto["se_reg"], "se_bs": bs["se_C"],
                          "li": bs["li"], "ls": bs["ls"], "p": bs["p"],
                          "W": punto["W"], "se_W": bs["se_W"],
                          "E": punto["E"], "se_E": bs["se_E"],
                          "mu": punto["mu"], "N": punto["N"]})
    d = pd.DataFrame(filas)
    return d[["variante", "trienio", "N", "mu", "C", "se_reg", "se_bs", "li",
              "ls", "p", "W", "se_W", "E", "se_E"]]


def diferencia_indices(trienios: pd.DataFrame, bs_alt: dict,
                       etq_fin: str = "2022-2024") -> pd.DataFrame:
    """Diferencia entre periodos de C, W y E por variante. Bootstrap PAREADO por
    departamento: se remuestrean dptos con sus dos periodos, porque son los
    mismos. Solo entran los N dptos presentes en los dos periodos; por eso C1 y
    C2 pueden no coincidir con C_trienios cuando la condición de la variante
    deja fuera a un dpto en un solo periodo (% sin peso)."""
    filas = []
    for v, (nombre, col_h, col_w, col_r, cond) in enumerate(variantes, start=1):
        sub = trienios.query(cond) if cond else trienios
        t = [sub[sub["periodo"] == p].sort_values("dpto_res") for p in (1, 2)]
        comunes = set(t[0]["dpto_res"]) & set(t[1]["dpto_res"])
        G = len(comunes)
        # Alineados por dpto_res: el mismo idx toma los mismos dptos en ambos
        # periodos, y cada réplica se reordena por su propio rango.
        idx = np.random.default_rng(SEMILLA + 5000 + v).integers(0, G, size=(REPS, G))
        punto, rep = [], []
        for d, etq in zip(t, ("2008-2010", etq_fin)):
            d = d[d["dpto_res"].isin(comunes)]
            h, w, r = (d[c].to_numpy(float) for c in (col_h, col_w, col_r))
            punto.append(ic_conc(d[col_h], d[col_w], d[col_r]))
            if v == V_ESTAND:
                C_b, mu_b = replicas_estandarizado(d, _anios(etq), bs_alt)
            else:
                C_b = ic_vec(h[idx], w[idx], r[idx])
                mu_b = (w[idx] * h[idx]).sum(1) / w[idx].sum(1) / 100
            rep.append({"C": C_b, "W": C_b / (1 - mu_b), "E": 4 * mu_b * C_b})
        for i in ("C", "W", "E"):
            dif_b = rep[1][i] - rep[0][i]
            filas.append({"variante": nombre, "N": G, "indice": i, "ini": punto[0][i],
                          "fin": punto[1][i], "dif": punto[1][i] - punto[0][i],
                          "se_bs": dif_b.std(ddof=1), **ic_percentil(dif_b)})
    return pd.DataFrame(filas)


def diferencia_trienios(trienios: pd.DataFrame, bs_alt: dict,
                        etq_fin: str = "2022-2024") -> pd.DataFrame:
    """Las diferencias de C, en el formato de la hoja Diferencia_trienios."""
    d = diferencia_indices(trienios, bs_alt, etq_fin)
    return (d[d["indice"].eq("C")].drop(columns="indice")
            .rename(columns={"ini": "C1", "fin": "C2"}).reset_index(drop=True))


def orden_dptos(trienios: pd.DataFrame) -> pd.DataFrame:
    d = []
    for p in (1, 2):
        t = trienios[trienios["periodo"] == p].copy()
        t = t.sort_values("pct_nc").reset_index(drop=True)
        t["orden"] = len(t) - np.arange(len(t))          # 1 = más pobre (mayor nc)
        t["trienio"] = "2008-2010" if p == 1 else "2022-2024"
        d.append(t)
    d = pd.concat(d)
    return d[["trienio", "orden", "departamento", "pct_nc", "pct_sub",
              "pct_bajaedu", "pct_bpn", "pct_is", "pct_falt", "alt_dpto",
              "altiplano", "nacidos", "con_peso"]]


# D. Curvas de concentración (trienios; 3 muestras)

def curva(trienios: pd.DataFrame, muestra: int, periodo: int) -> pd.DataFrame:
    """muestra (numeración del análisis, no la de `variantes`):
    1 = principal, 2 = sin Bogotá, 3 = estandarizada."""
    t = trienios[trienios["periodo"] == periodo].sort_values("ses_nc")
    if muestra == 2:
        t = t[t["dpto_res"] != 11]
    w = t["con_peso"] if muestra != 3 else t["n_s"]
    b = t["bpn_n"] if muestra != 3 else t["pct_is"] / 100 * t["n_s"]
    Wt, Bt = w.sum(), b.sum()
    return pd.DataFrame({
        "muestra": muestra, "periodo": periodo, "dpto_res": t["dpto_res"].to_numpy(),
        "x": 100 * np.cumsum(w) / Wt, "y": 100 * np.cumsum(b) / Bt,
        "rotulo": np.where(t["dpto_res"].eq(11) & (muestra == 1), "Bogotá", ""),
    })


def curvas_datos(trienios: pd.DataFrame) -> pd.DataFrame:
    partes = [curva(trienios, m, p) for m in (1, 2, 3) for p in (1, 2)]
    d = pd.concat(partes, ignore_index=True)
    extras = pd.DataFrame([{"muestra": m, "periodo": p, "dpto_res": np.nan,
                            "x": 0.0, "y": 0.0, "rotulo": ""}
                           for m in (1, 2, 3) for p in (1, 2)])
    return pd.concat([d, extras], ignore_index=True).sort_values(
        ["muestra", "periodo", "x"]).reset_index(drop=True)


def _C_trienio(C_trienios_df: pd.DataFrame, m: int, p: int) -> str:
    noms = [variantes[V_PRINCIPAL - 1][0], variantes[V_SIN_BOGOTA - 1][0],
            variantes[V_ESTAND - 1][0]]
    etq = "2008-2010" if p == 1 else "2022-2024"
    v = C_trienios_df[(C_trienios_df["variante"] == noms[m - 1])
                      & (C_trienios_df["trienio"] == etq)]["C"].iloc[0]
    return f"{v:.3f}".replace(".", ",", 1)


def grafico_curvas(d: pd.DataFrame, t: pd.DataFrame) -> dict:
    """G3-G6 y G11: devuelve {nombre: figura}."""
    import matplotlib.pyplot as plt
    def axial(ax, m, p, color, titulo, texto_C, puntos=False, rotul=False):
        d_c = d[(d["muestra"] == m) & (d["periodo"] == p)]
        x, y = d_c["x"].to_numpy(), d_c["y"].to_numpy()
        ax.fill_between(x, y, x, color=color["area"], lw=0)
        ax.plot([0, 100], [0, 100], color="black", lw=1.6, label="Igualdad")
        ax.plot(x, y, color=color["linea"], lw=2.4)
        if puntos:
            # puntos observados = todos los departamentos de la muestra;
            # Bogotá en rojo solo cuando se rotula (G3)
            obs = d_c[d_c["dpto_res"].notna()]
            ax.scatter(obs["x"], obs["y"], s=14, color=color["linea"])
            if rotul:
                bog = d_c[d_c["dpto_res"] == 11]
                if len(bog):
                    bx, by = float(bog["x"].iloc[0]), float(bog["y"].iloc[0])
                    ax.scatter([bx], [by], s=28, color="#C00000", zorder=5)
                    ax.annotate("Bogotá", (bx, by), xytext=(6, 8),
                                textcoords="offset points", fontsize=8,
                                color="#C00000")
        ax.text(0.07, 0.88, texto_C, fontsize=10, transform=ax.transAxes)
        axial_estilado(ax, titulo)

    periodos = [(1, "2008-2010"), (2, "2022-2024")]
    figs = {}

    # G3. Principal, los dos trienios con área de concentración
    fig, ejes = plt.subplots(1, 2, figsize=(10, 5.4))
    for ax, (p, etq) in zip(ejes, periodos):
        axial(ax, 1, p, {"area": "#FFE699", "linea": "#08306B"}, etq,
              f"C = {_C_trienio(t, 1, p)}", puntos=True, rotul=True)
    fig.suptitle("Curvas de concentración del bajo peso al nacer en Colombia",
                 fontsize=12)
    fig.text(0.01, 0.005, "Ordenamiento: % de madres no afiliadas al régimen\n"
             "contributivo (mayor % = más pobre). Ponderación: nacidos vivos.\n"
             "Curva bajo la diagonal: el BPN se concentra en los departamentos\n"
             "menos pobres. Fuente: DANE, Estadísticas Vitales. Cálculos propios.",
             fontsize=6.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    figs["G3_curvas_concentracion_trienios"] = fig

    # G4. Superpuestas
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for p, etq, c in [(1, "2008-2010", "0.60"), (2, "2022-2024", "#08306B")]:
        d_c = d[(d["muestra"] == 1) & (d["periodo"] == p)]
        ax.plot(d_c["x"], d_c["y"], color=c, ls="--" if p == 1 else "-",
                lw=2.2,
                label=f"{etq} (C = {_C_trienio(t, 1, p)})")
    ax.plot([0, 100], [0, 100], color="black", lw=1.4, label="Igualdad")
    axial_estilado(ax, "Curvas de concentración del bajo peso al nacer")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    figs["G4_curvas_superpuestas"] = fig

    # G5. Sin Bogotá
    fig, ejes = plt.subplots(1, 2, figsize=(10, 5.4))
    for ax, (p, etq) in zip(ejes, periodos):
        axial(ax, 2, p, {"area": "#FDD07A", "linea": "#A63603"}, etq,
              f"C = {_C_trienio(t, 2, p)}", puntos=True)
    fig.suptitle("Curvas de concentración del bajo peso al nacer, sin Bogotá D.C.",
                 fontsize=12)
    fig.text(0.01, 0.005, "32 departamentos. Ordenamiento: % de madres no afiliadas\n"
             "al régimen contributivo. Ponderación: nacidos vivos. Fuente: DANE,\n"
             "Estadísticas Vitales. Cálculos propios.", fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    figs["G5_curvas_sin_Bogota_trienios"] = fig

    # G6. Con vs. sin Bogotá, por trienio
    fig, ejes = plt.subplots(1, 2, figsize=(10, 5.6))
    for ax, (p, etq) in zip(ejes, periodos):
        axial(ax, 1, p, {"area": "#FFE699", "linea": "#08306B"}, etq, "",
              puntos=True)
        d2 = d[(d["muestra"] == 2) & (d["periodo"] == p)]
        ax.plot(d2["x"], d2["y"], color="#A63603", ls="--", lw=2.2)
        C1, C2 = _C_trienio(t, 1, p), _C_trienio(t, 2, p)
        ax.legend(handles=[
            plt.Line2D([], [], color="#08306B", lw=2.4, label=f"Con Bogotá (C = {C1})"),
            plt.Line2D([], [], color="#A63603", ls="--", lw=2.2,
                       label=f"Sin Bogotá (C = {C2})"),
            plt.Line2D([], [], color="black", lw=1.6, label="Igualdad")],
            loc="lower right", fontsize=7.5)
    fig.suptitle("Curvas de concentración del BPN con y sin Bogotá D.C.", fontsize=12)
    fig.text(0.01, 0.005, "En la curva sin Bogotá, el eje X acumula los nacidos de\n"
             "los otros 32 departamentos. Fuente: DANE, Estadísticas Vitales.\n"
             "Cálculos propios.", fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    figs["G6_con_sin_Bogota_trienios"] = fig

    # G11. Observada vs. estandarizada, por trienio
    fig, ejes = plt.subplots(1, 2, figsize=(10, 5.6))
    for ax, (p, etq) in zip(ejes, periodos):
        axial(ax, 1, p, {"area": "#FFE699", "linea": "#08306B"}, etq, "", puntos=True)
        d3 = d[(d["muestra"] == 3) & (d["periodo"] == p)]
        ax.plot(d3["x"], d3["y"], color="#006D2C", ls="--", lw=2.2)
        C1, C3 = _C_trienio(t, 1, p), _C_trienio(t, 3, p)
        ax.legend(handles=[
            plt.Line2D([], [], color="#08306B", lw=2.4, label=f"Observada (C = {C1})"),
            plt.Line2D([], [], color="#006D2C", ls="--", lw=2.2,
                       label=f"Estandarizada (C = {C3})"),
            plt.Line2D([], [], color="black", lw=1.6, label="Igualdad")],
            loc="lower right", fontsize=7.5)
    fig.suptitle("Curvas de concentración del BPN observada y estandarizada "
                 "por altitud y edad", fontsize=12)
    fig.text(0.01, 0.005, "Estandarización indirecta por altitud del municipio de\n"
             "residencia (6 grupos) y edad materna (6 grupos), con efectos fijos\n"
             "de departamento. Fuente: DANE, Estadísticas Vitales. Cálculos propios.",
             fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    figs["G11_curvas_estandarizadas_trienios"] = fig
    return figs


def axial_estilado(ax, titulo: str) -> None:
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.set_xticks(range(0, 101, 10))
    ax.set_yticks(range(0, 101, 10))
    ax.set_xlabel("% acumulado de nacidos vivos\n"
                  "(departamentos del más pobre al menos pobre)", fontsize=8.5)
    ax.set_ylabel("% acumulado de casos\nde bajo peso al nacer", fontsize=8.5)
    ax.set_title(titulo, fontsize=11)


# G2. C anual: principal (IC bootstrap) y estandarizado y sin Bogotá

def grafico_g2(boot: pd.DataFrame, anual: pd.DataFrame):
    import matplotlib.pyplot as plt
    pr = boot[boot["variante"] == variantes[V_PRINCIPAL - 1][0]]
    anual_std = anual[anual["variante"] == variantes[V_ESTAND - 1][0]]
    anual_sb = anual[anual["variante"] == variantes[V_SIN_BOGOTA - 1][0]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(pr["anio"], pr["ls"], pr["li"], color="#C6DBEF", lw=0)
    ax.plot(pr["anio"], pr["C"], color="#08306B", marker="o", ms=4, lw=1.8,
            label="Principal")
    ax.plot(anual_std["anio"], anual_std["C"], color="#A63603", ls="--", marker="D",
            ms=4, label="Estandarizado por altitud y edad")
    ax.plot(anual_sb["anio"], anual_sb["C"], color="#888888", ls="-.", marker="^",
            ms=4, label="Sin Bogotá")
    ax.axhline(0, color="#666666", ls="--", lw=1)
    ax.set_xticks(range(ANIO_INI, ANIO_FIN + 1, 2))
    ax.set_ylabel("Índice de concentración (C)")
    ax.set_xlabel("Año")
    ax.set_title("Índice de concentración del bajo peso al nacer, 2008-2024\n"
                 "Departamentos ordenados por % de madres no afiliadas al "
                 "régimen contributivo", fontsize=11)
    ax.legend(loc="lower left", fontsize=8.5, ncols=1)
    ax.annotate("C > 0: el BPN se concentra en los departamentos menos pobres;\n"
                "C < 0: en los más pobres. IC 95 % bootstrap (percentil) para Principal.\n"
                "Fuente: DANE, Estadísticas Vitales. Cálculos propios.",
                xy=(1, -0.16), xycoords="axes fraction", ha="right", fontsize=7,
                va="top")
    fig.tight_layout()
    return fig


# E. Validación del ordenamiento contra la pobreza multidimensional (IPM) de 2018

def validacion_proxy(panel: pd.DataFrame) -> pd.DataFrame:
    """Correlación de Spearman, entre departamentos, del % no contributivo y del
    % subsidiado de 2018 con el IPM de 2018."""
    from scipy.stats import spearmanr
    ipm = pd.read_csv(cb.DATOS / "nbi_ipm_departamentos.csv", usecols=["dpto_res", "ipm_2018"])
    d = panel[panel["anio"].eq(2018)].merge(ipm, on="dpto_res", validate="one_to_one")
    filas = []
    for col in ("pct_nc", "pct_sub"):
        rho, pv = spearmanr(d[col], d["ipm_2018"])
        filas.append({"indicador": f"{col}2018", "referencia": "ipm_2018", "rho": rho,
                      "p": pv, "N": len(d)})
    return pd.DataFrame(filas)


# Interfaz del módulo: calcular -> imprimir / graficos (ver correr.py)

LOG = "log_04_objetivo4"


def calcular(celdas: pd.DataFrame) -> dict:
    """Tablas del objetivo 4; las claves con "_" son intermedias (no van al xlsx)."""
    panel = panel_obj4(celdas)
    trienios = trienio_agregar(panel)
    pre = trienio_agregar(panel, (2019, 2021))
    bs_alt = replicas_altitud(celdas[celdas["dpto_res"].gt(0)])
    return {
        "Panel_dpto_anio": panel,
        "C_anual_variantes": C_anual(panel),
        "C_anual_bootstrap": C_anual_bootstrap(panel, bs_alt),
        "C_trienios": C_trienios(trienios, bs_alt),
        "Diferencia_trienios": diferencia_trienios(trienios, bs_alt),
        "C_trienios_pre2022": C_trienios(pre, bs_alt, "2019-2021"),
        "Diferencia_trienios_pre2022": diferencia_trienios(pre, bs_alt, "2019-2021"),
        "Orden_dptos_trienios": orden_dptos(trienios),
        "Efecto_altitud_edad": efecto_altitud_edad(celdas),
        "_curvas": curvas_datos(trienios),
        "Validacion_proxy": validacion_proxy(panel),
    }


def imprimir(r: dict) -> None:
    print("\nOBJETIVO 4 - Índice de concentración del BPN (2008-2024)")
    panel = r["Panel_dpto_anio"]
    print("\n--- A. Panel departamento-año ---")
    alt = panel[panel["anio"].eq(ANIO_FIN) & panel["altiplano"].eq(1)]
    print("Departamentos de altiplano (>50 % de nacidos a >=2.000 m):")
    print(alt[["departamento", "alt_dpto", "pct_alto2000", "pct_nc", "pct_bpn"]]
          .round(2).to_string(index=False))
    print("\nModelo de la estandarización (RP por altitud y edad, EF de departamento):")
    print(r["Efecto_altitud_edad"].round(3).to_string(index=False))
    print("\n--- B2. Bootstrap anual (principal y estandarizado) ---")
    for f in r["C_anual_bootstrap"].itertuples():
        print(f"  {f.anio} - {f.variante}: C = {f.C:.4f}  EE bootstrap = {f.se_bs:.4f}")
    for etq, hoja in [("2022-2024", "Diferencia_trienios"),
                      ("2019-2021, antes del quiebre de registro",
                       "Diferencia_trienios_pre2022")]:
        print(f"\n--- C. Trienios 2008-2010 vs {etq} ---")
        for f in r[hoja].itertuples():
            print(f"  {f.variante}: C1 = {f.C1:.4f}  C2 = {f.C2:.4f}  "
                  f"cambio = {f.dif:.4f}  EE = {f.se_bs:.4f}  p = {f.p:.3f}")


def graficos(r: dict) -> dict:
    cb.iniciar_estilo()
    return {"G2_indice_concentracion_anual": grafico_g2(r["C_anual_bootstrap"],
                                                        r["C_anual_variantes"]),
            **grafico_curvas(r["_curvas"], r["C_trienios"])}
