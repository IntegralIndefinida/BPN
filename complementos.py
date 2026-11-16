#  Análisis complementarios pedidos en la revisión por pares del 16-11-2026.
#  No cambian las salidas de los objetivos 1-4: reutilizan sus funciones y
#  escriben un xlsx y un log aparte.
#  R3. Atribución del cambio del BPN por semanas de gestación con tres
#      convenciones (el reparto por grupo no es único).
#  R4. Distribución del peso dentro de cada grupo de semanas, por año.
#  R9. Tendencia nacional estandarizada por edad, paridad y educación, y
#      composición de las madres por año (la fecundidad cayó 37 %).
#  S2. Cambio porcentual anual por tramos (regresión segmentada).
#  R6. Registro y atención del parto en los departamentos de referencia.
#  R7. Controles prenatales por año.
#  R5. Cambio entre trienios de los índices de Wagstaff y de Erreygers.
#  S4. Influencia de cada departamento en el índice de concentración.
#  S10. Distribución de las madres por nivel educativo y quinquenio.
#  S3. Modelo de edad y año en la misma muestra del modelo principal.
#  Salidas: Complementos_revision_BPN.xlsx y el log.

from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm

import comun_bpn as cb
import obj1_evolucion as o1
import obj2_desigualdades as o2
import obj3_educacion as o3
import obj4_concentracion as o4

EXCEL = "Complementos_revision_BPN.xlsx"
LOG = "log_05_complementos"
TERMINO = "38 sem. y más"


# R3. Kitagawa: el efecto total de composición es único, su reparto por grupo no

def atribucion_gestacion(dg: pd.DataFrame) -> pd.DataFrame:
    """Reparte el efecto de composición de la descomposición de Kitagawa entre
    los grupos de semanas con tres convenciones, en los periodos que separan
    la semana 37.

    Las proporciones suman uno: lo que gana un grupo lo pierde otro, y por eso
    el efecto de composición de cada grupo depende de contra qué se mida:
    - propia: (s1 - s0) x prevalencia media del grupo (la de la Tabla 10);
    - desde_termino: (s1 - s0) x (prevalencia del grupo - la de 38 semanas y
      más): lo que sube el BPN si los nacimientos que gana el grupo vienen de
      38 semanas y más;
    - centrada: (s1 - s0) x (prevalencia del grupo - la del total).
    Las tres suman el mismo efecto total."""
    con37 = dg.groupby(["subconjunto", "periodo"])["gestacion"].transform(
        lambda g: g.eq("37 sem.").any())
    partes = []
    for _, d in dg[con37].groupby(["subconjunto", "periodo"], sort=False):
        es_total = d["gestacion"].eq("Total")
        tot, g = d[es_total].iloc[0], d[~es_total].copy()
        ds = (g["pct_nacidos_fin"] - g["pct_nacidos_ini"]) / 100
        pm = (g["pct_bpn_ini"] + g["pct_bpn_fin"]) / 2
        p_term = pm[g["gestacion"].eq(TERMINO)].iloc[0]
        p_total = (tot["pct_bpn_ini"] + tot["pct_bpn_fin"]) / 2
        g["comp_propia_pp"] = g["efecto_composicion_pp"]
        g["comp_desde_termino_pp"] = ds * (pm - p_term)
        g["comp_centrada_pp"] = ds * (pm - p_total)
        fila = {"subconjunto": tot["subconjunto"], "periodo": tot["periodo"],
                "gestacion": "Total", "efecto_tasas_pp": tot["efecto_tasas_pp"]}
        for c in ["propia", "desde_termino", "centrada"]:
            assert np.isclose(g[f"comp_{c}_pp"].sum(), tot["efecto_composicion_pp"]), \
                f"la convención {c} no suma el efecto de composición"
            g[f"aporte_{c}_pp"] = g[f"comp_{c}_pp"] + g["efecto_tasas_pp"]
            fila |= {f"comp_{c}_pp": tot["efecto_composicion_pp"],
                     f"aporte_{c}_pp": tot["cambio_pp"]}
        partes.append(pd.concat([g, pd.DataFrame([fila])], ignore_index=True))
    d = pd.concat(partes, ignore_index=True)
    return d[["subconjunto", "periodo", "gestacion", "efecto_tasas_pp",
              "comp_propia_pp", "comp_desde_termino_pp", "comp_centrada_pp",
              "aporte_propia_pp", "aporte_desde_termino_pp", "aporte_centrada_pp"]]


# R4. ¿Pesan menos a igual grupo de semanas? Distribución del peso por grupo

def peso_por_gestacion(tp: pd.DataFrame) -> pd.DataFrame:
    """% de nacidos en cada intervalo de peso dentro de cada grupo de semanas,
    por año, en todos los nacidos y en partos únicos. 28-37 y 38 y más en los
    20 años; 28-36 y 37 en los años con T_GES_AGRU_CIE."""
    partes = []
    for nombre, d in o1._subconjuntos(tp, ["Todos", "Partos únicos"]):
        for col, grupos, anios in [("gest3", ["28 a 37 sem.", TERMINO], None),
                                   ("gest", ["28 a 36 sem.", "37 sem."], o1.ANIOS_CIE)]:
            k = d[d[col].astype(object).isin(grupos)]
            if anios:
                k = k[k["anio"].isin(anios)]
            t = (k.assign(gestacion=k[col].astype(str))
                 .groupby(["anio", "gestacion", "peso"])["n"].sum()
                 .unstack("peso", fill_value=0))
            pct = (t.div(t.sum(axis=1), axis=0) * 100).rename(columns=cb.PESO_GRUPO_ETQ)
            partes.append(pct.assign(n=t.sum(axis=1), subconjunto=nombre).reset_index())
    d = pd.concat(partes, ignore_index=True)
    d.columns.name = None
    return d[["subconjunto", "gestacion", "anio", "n", *cb.PESO_GRUPO_ETQ.values()]]


# R9. ¿Cambió el BPN o cambió quién tiene hijos? Estandarización directa

ESTANDARES = {"est_edad": ["edad6"], "est_edad_paridad": ["edad6", "paridad3"],
              "est_edad_paridad_educ": ["edad6", "paridad3", "educ4"]}
PERIODOS_CAMBIO = [(2005, 2024), (2005, 2015), (2015, 2024), (2021, 2024)]


def _estandar_directa(base: pd.DataFrame, por: list[str]) -> pd.Series:
    """Prevalencia anual (%) con la composición por `por` de toda la serie."""
    g = base.groupby(["anio", *por], observed=True)[["con_peso", "bpn_n"]].sum()
    w = base.groupby(por, observed=True)["con_peso"].sum()
    p = (g["bpn_n"] / g["con_peso"]).unstack("anio")
    assert p.notna().all().all(), f"estrato vacío en algún año ({por})"
    return 100 * p.mul(w / w.sum(), axis=0).sum()


def tendencia_estandarizada(celdas: pd.DataFrame) -> pd.DataFrame:
    """Prevalencia nacional cruda y estandarizada por edad, por edad y paridad,
    y por edad, paridad y educación, entre los nacidos con peso y las tres
    variables conocidas. Población estándar: esos nacidos en 2005-2024."""
    llaves = ESTANDARES["est_edad_paridad_educ"]
    base = celdas[celdas["con_peso"].gt(0) & celdas[llaves].notna().all(axis=1)]
    d = base.groupby("anio")[["con_peso", "bpn_n"]].sum()
    out = pd.DataFrame({"n": d["con_peso"], "pct_cruda": 100 * d["bpn_n"] / d["con_peso"]})
    for nombre, por in ESTANDARES.items():
        out[nombre] = _estandar_directa(base, por)
    return out.reset_index()


def tendencia_cambios(est: pd.DataFrame) -> pd.DataFrame:
    """Cambio (pp) de cada serie de `tendencia_estandarizada` por periodo."""
    e = est.set_index("anio").drop(columns="n")
    return pd.DataFrame([{"periodo": f"{a0}-{a1}", **(e.loc[a1] - e.loc[a0])}
                         for a0, a1 in PERIODOS_CAMBIO])


def composicion_madres(celdas: pd.DataFrame) -> pd.DataFrame:
    """Por año, entre los nacidos con peso: % de primeros hijos, de terceros o
    más, de madres menores de 20 y de 35 o más, y con educación superior
    (cada uno sobre los que tienen el dato); % de partos múltiples y BPN en
    únicos y en múltiples."""
    c = celdas[celdas["con_peso"].gt(0)]

    def pct(col, valores):
        con = c[c[col].notna()]
        return 100 * (con[con[col].isin(valores)].groupby("anio")["con_peso"].sum()
                      / con.groupby("anio")["con_peso"].sum())

    d = pd.DataFrame({"pct_primer_hijo": pct("paridad3", [1]),
                      "pct_tercero_o_mas": pct("paridad3", [3]),
                      "pct_menor_20": pct("edad6", [1]),
                      "pct_35_o_mas": pct("edad6", [5, 6]),
                      "pct_educ_superior": pct("educ4", [4])})
    m = cb.conteos(["parto_multiple", "bajo_peso"],
                   list(range(cb.ANIO_INI, cb.ANIO_FIN + 1)), dropna=False)
    m = m[m["parto_multiple"].notna() & m["bajo_peso"].notna()]
    m = m.assign(mult=m["parto_multiple"].astype(bool),
                 bpn=m["n"].where(m["bajo_peso"].astype(bool), 0))
    k = m.groupby(["anio", "mult"])[["n", "bpn"]].sum().unstack("mult")
    d["pct_multiples"] = 100 * k["n"][True] / k["n"].sum(axis=1)
    d["pct_bpn_unicos"] = 100 * k["bpn"][False] / k["n"][False]
    d["pct_bpn_multiples"] = 100 * k["bpn"][True] / k["n"][True]
    return d.reset_index()


# S2. Cambio porcentual anual por tramos

MIN_TRAMO = 3     # años por tramo, contando los quiebres


def _ajuste_tramos(d: pd.DataFrame, quiebres: tuple):
    """Poisson log-lineal continuo con un cambio de pendiente en cada quiebre."""
    t = d["anio"].to_numpy(float)
    X = sm.add_constant(np.column_stack([t] + [np.clip(t - k, 0, None) for k in quiebres]))
    return sm.GLM(d["bpn_n"].to_numpy(float), X, family=sm.families.Poisson(),
                  offset=np.log(d["con_peso"].to_numpy(float))).fit(cov_type="HC0"), X


def apc_tramos(celdas: pd.DataFrame) -> pd.DataFrame:
    """APC nacional con 0, 1 y 2 quiebres. Para cada número de quiebres se
    eligen los años que minimizan la devianza; `elegido` marca el modelo de
    menor BIC (el de Joinpoint: ln(SCE/n) + k·ln(n)/n sobre el log de la
    prevalencia, con dos parámetros por quiebre).

    shortcut: rejilla de años enteros y BIC, sin la prueba de permutación de
    Kim et al. (2000) para el número de quiebres; usar el programa Joinpoint
    del NCI si se necesita esa prueba."""
    d = celdas.groupby("anio")[["con_peso", "bpn_n"]].sum().reset_index()
    anios, n = d["anio"].tolist(), len(d)
    y = np.log(d["bpn_n"] / d["con_peso"]).to_numpy()
    filas = []
    for j in (0, 1, 2):
        validos = [q for q in combinations(anios[MIN_TRAMO - 1:n - MIN_TRAMO + 1], j)
                   if all(b - a >= MIN_TRAMO - 1 for a, b in zip(q, q[1:]))]
        mejor = min(validos, key=lambda q: _ajuste_tramos(d, q)[0].deviance)
        res, X = _ajuste_tramos(d, mejor)
        sce = ((y - np.log(res.fittedvalues / d["con_peso"].to_numpy())) ** 2).sum()
        bic = np.log(sce / n) + (2 + 2 * j) * np.log(n) / n
        V = res.cov_params() * n / (n - X.shape[1])       # corrección HC1
        cortes = [anios[0], *mejor, anios[-1]]
        for m, (a, b) in enumerate(zip(cortes, cortes[1:])):
            c = np.zeros(X.shape[1])
            c[1:2 + m] = 1                  # pendiente del tramo m
            beta, se = c @ res.params, np.sqrt(c @ V @ c)
            filas.append({"quiebres": j, "tramo": f"{a}-{b}",
                          "apc": 100 * (np.exp(beta) - 1),
                          "li": 100 * (np.exp(beta - 1.96 * se) - 1),
                          "ls": 100 * (np.exp(beta + 1.96 * se) - 1), "bic": bic})
    out = pd.DataFrame(filas)
    return out.assign(elegido=out["bic"].eq(out["bic"].min()).astype(int))


# R6. ¿La referencia tiene poco BPN o lo registra peor? Registro y atención

REFERENCIA, RESTO, PAIS = "Referencia (5 departamentos)", "Resto de departamentos", "Colombia"
_SIN_DATO = "Sin información"


def _grupos(dpto: pd.Series) -> dict:
    """Máscaras por grupo de departamentos de residencia (códigos DIVIPOLA)."""
    valido = dpto.isin(cb.DPTOS_VALIDOS)
    ref = dpto.isin(o2.DPTOS_REF)
    return {REFERENCIA: ref, **{cb.DPTO_NOM[c]: dpto.eq(c) for c in o2.DPTOS_REF},
            RESTO: valido & ~ref, PAIS: valido}


def _pct(d: pd.DataFrame, caso: pd.Series, conocido: pd.Series, peso: str = "n") -> pd.Series:
    """% de `caso` entre los `conocido`, por quinquenio, ponderado por `peso`."""
    return 100 * (d[peso].where(caso & conocido, 0).groupby(d["quinq"]).sum()
                  / d[peso].where(conocido, 0).groupby(d["quinq"]).sum())


def registro_referencia(celdas: pd.DataFrame, tp: pd.DataFrame) -> pd.DataFrame:
    """Por quinquenio, en la referencia, cada uno de sus cinco departamentos,
    el resto y el país: % de partos en institución de salud y atendidos por
    médico, % de nacidos sin peso y en zona rural, y perfil obstétrico de los
    partos únicos (% de cesáreas, % de nacidos antes de las 38 semanas y BPN
    en los de 38 semanas y más). Cada porcentaje se calcula sobre los
    registros con el dato."""
    anios = list(range(cb.ANIO_INI, cb.ANIO_FIN + 1))
    quinq = lambda a: ((a - cb.ANIO_INI) // 5 + 1).map(o2.QUINQ_ETQ)
    sp = cb.conteos(["dpto_residencia", "sitio_parto", "atencion_parto"], anios, dropna=False)
    sp = sp.assign(quinq=quinq(sp["anio"]), dpto=sp["dpto_residencia"].astype("float"))
    sitio, aten = sp["sitio_parto"].astype(object), sp["atencion_parto"].astype(object)
    ce = celdas.assign(quinq=quinq(celdas["anio"]))
    u = tp[tp["pluralidad"].eq("Único")]
    u = u.assign(quinq=quinq(u["anio"]),
                 dpto=u["departamento"].map({v: k for k, v in cb.DPTO_NOM.items()}))
    partes = []
    for nombre in _grupos(sp["dpto"]):
        a, c, t = (x[_grupos(x[col])[nombre]] for x, col in
                   [(sp, "dpto"), (ce, "dpto_res"), (u, "dpto")])
        termino = t["gest3"].eq(TERMINO)
        partes.append(pd.DataFrame({
            "nacidos": c.groupby("quinq")["n"].sum(),
            "pct_institucional": _pct(a, sitio[a.index].eq("Institución de salud"),
                                      sitio[a.index].notna() & sitio[a.index].ne(_SIN_DATO)),
            "pct_medico": _pct(a, aten[a.index].eq("Médico"),
                               aten[a.index].notna() & aten[a.index].ne(_SIN_DATO)),
            "pct_sin_peso": 100 * (1 - c.groupby("quinq")["con_peso"].sum()
                                   / c.groupby("quinq")["n"].sum()),
            "pct_rural": _pct(c, c["area2"].eq(2), c["area2"].notna()),
            "pct_bpn": 100 * (c.groupby("quinq")["bpn_n"].sum()
                              / c.groupby("quinq")["con_peso"].sum()),
            "pct_cesarea_unicos": _pct(t, t["parto"].eq("Cesárea"), t["parto"].notna()),
            "pct_antes_38_unicos": _pct(t, ~termino, t["gest3"].notna()),
            "pct_bpn_38ymas_unicos": 100 * (t["bpn_n"].where(termino, 0).groupby(t["quinq"]).sum()
                                            / t["n"].where(termino, 0).groupby(t["quinq"]).sum()),
            "pct_bpn_antes_38_unicos": 100 * (t["bpn_n"].where(~termino, 0).groupby(t["quinq"]).sum()
                                              / t["n"].where(~termino, 0).groupby(t["quinq"]).sum()),
        }).assign(grupo=nombre).reset_index())
    d = pd.concat(partes, ignore_index=True)
    return d[["grupo", "quinq", *[c for c in d.columns if c not in ("grupo", "quinq")]]]


# R7. Controles prenatales por año

def controles_anual() -> pd.DataFrame:
    """Por año: % de nacidos sin dato de controles prenatales y, entre los que
    lo tienen, % sin ningún control, con cuatro o más y con ocho o más, y media."""
    d = cb.conteos(["consultas"], list(range(cb.ANIO_INI, cb.ANIO_FIN + 1)), dropna=False)
    k = d["consultas"].astype("float")
    con = d[k.notna()].assign(k=k[k.notna()])
    tot, n = d.groupby("anio")["n"].sum(), con.groupby("anio")["n"].sum()
    parte = lambda m: 100 * con["n"].where(m, 0).groupby(con["anio"]).sum() / n
    return pd.DataFrame({
        "pct_sin_dato": 100 * (1 - n / tot), "pct_ninguno": parte(con["k"].eq(0)),
        "pct_4_o_mas": parte(con["k"].ge(4)), "pct_8_o_mas": parte(con["k"].ge(8)),
        "media": (con["n"] * con["k"]).groupby(con["anio"]).sum() / n}).reset_index()


# R5. Desigualdad absoluta: ¿cambiaron W y E entre trienios?

def indices_absolutos(trienios: pd.DataFrame) -> pd.DataFrame:
    """Diferencia 2022-2024 menos 2008-2010 de C, W y E (principal y
    estandarizado por altitud y edad), con el bootstrap pareado y las semillas
    de obj4.diferencia_trienios: las réplicas de C son las mismas."""
    filas = []
    for v in (o4.V_PRINCIPAL, o4.V_ESTAND):
        nombre, col_h, col_w, col_r, _ = o4.variantes[v - 1]
        t = [trienios[trienios["periodo"] == k].sort_values("dpto_res") for k in (1, 2)]
        assert t[0]["dpto_res"].tolist() == t[1]["dpto_res"].tolist()
        G = len(t[0])
        idx = np.random.default_rng(o4.SEMILLA + 5000 + v).integers(0, G, size=(o4.REPS, G))
        punto, rep = [], []
        for d in t:
            h, w, r = (d[c].to_numpy(float) for c in (col_h, col_w, col_r))
            punto.append(o4.ic_conc(d[col_h], d[col_w], d[col_r]))
            C_b = o4.ic_vec(h[idx], w[idx], r[idx])
            mu_b = (w[idx] * h[idx]).sum(1) / w[idx].sum(1) / 100
            rep.append({"C": C_b, "W": C_b / (1 - mu_b), "E": 4 * mu_b * C_b})
        for i in ("C", "W", "E"):
            filas.append({"variante": nombre, "indice": i, "t2008_2010": punto[0][i],
                          "t2022_2024": punto[1][i], "dif": punto[1][i] - punto[0][i],
                          **o4.ic_percentil(rep[1][i] - rep[0][i])})
    return pd.DataFrame(filas)


# S4. Influencia de cada departamento en C

def influencia_departamentos(trienios: pd.DataFrame) -> pd.DataFrame:
    """C principal de cada trienio al dejar fuera un departamento a la vez."""
    _, col_h, col_w, col_r, _ = o4.variantes[o4.V_PRINCIPAL - 1]
    filas = []
    for dpto in sorted(trienios["dpto_res"].unique()):
        sin = trienios[trienios["dpto_res"] != dpto]
        c = [o4.ic_conc(k[col_h], k[col_w], k[col_r])["C"]
             for k in (sin[sin["periodo"] == 1], sin[sin["periodo"] == 2])]
        filas.append({"sin_departamento": cb.DPTO_NOM[dpto], "C_2008_2010": c[0],
                      "C_2022_2024": c[1], "dif": c[1] - c[0]})
    return pd.DataFrame(filas).sort_values("C_2022_2024").reset_index(drop=True)


# S10. ¿Cuántas madres hay en cada nivel educativo?

def educacion_distribucion(celdas: pd.DataFrame) -> pd.DataFrame:
    """Por quinquenio, entre los nacidos con peso: % de madres en cada nivel
    educativo (sobre las que tienen el dato) y % de indígenas en el nivel más
    bajo y en el total (sobre las que tienen etnia registrada)."""
    c = celdas[celdas["con_peso"].gt(0)]
    c = c.assign(quinq=((c["anio"] - cb.ANIO_INI) // 5 + 1).map(o2.QUINQ_ETQ))
    e = c[c["educ4"].notna()]
    t = e.groupby(["quinq", "educ4"], observed=True)["con_peso"].sum().unstack("educ4")
    d = (100 * t.div(t.sum(axis=1), axis=0)).rename(
        columns={k: f"pct_{v.lower().replace(' ', '_')}" for k, v in cb.EDUC4_ETQ.items()})
    d.insert(0, "madres_con_dato", t.sum(axis=1))
    et = c[c["etnia3"].notna()]
    ind = lambda k: 100 * (k[k["etnia3"].eq(1)].groupby("quinq")["con_peso"].sum()
                           / k.groupby("quinq")["con_peso"].sum())
    d["pct_indigena_nivel_mas_bajo"] = ind(et[et["educ4"].eq(1)])
    d["pct_indigena_total"] = ind(et)
    d.columns.name = None
    return d.reset_index()


# S3. El gradiente sin lugar de residencia, en la muestra del modelo principal

def modelo_misma_muestra(celdas: pd.DataFrame) -> pd.DataFrame:
    """Educación ajustada por edad y año (M1) y con altitud y efectos fijos de
    departamento (M4 sin régimen), las dos en la muestra de M4: 2008-2024 con
    educación, régimen y altitud conocidos."""
    c = o3.celdas_obj3(celdas)
    d = c[(c["anio"] >= 2008) & (c["educ4"] != 9) & (c["regimen"] != 9)
          & (c["alt_cat"] != 9)]
    base = [o3._dummies(d, "educ4", 4), o3._dummies(d, "edad6", 2),
            o3._dummies(d, "anio", 2008)]
    lugar = [o3._dummies(d, "alt_cat", 1), o3._dummies(d, "dpto_res", 5)]
    filas = []
    for modelo, X in [("Edad y año (muestra de M4)", base),
                      ("Edad, año, altitud y EF de departamento", base + lugar)]:
        for resultado, (y, n) in o3.RESULTADOS.items():
            k = d[d[n] > 0]
            b, se, N, G = o3._ajustar(k, y, pd.concat(X, axis=1), n)
            filas += [{"resultado": resultado, **f} for f in
                      o3._filas(modelo, b, se, cb.EDUC4_ETQ, "educ4", [1, 2, 3], N, G)]
    return pd.DataFrame(filas)


def calcular(celdas: pd.DataFrame) -> dict:
    """Tablas complementarias; cada clave es una hoja del xlsx."""
    tp = o1.tabla_parto()
    dg = o1.descomp_gestacion_conocida(tp, o1.gestacion_fina(tp))
    est = tendencia_estandarizada(celdas)
    trienios = o4.trienio_agregar(o4.panel_obj4(celdas))
    return {"Atribucion_gestacion": atribucion_gestacion(dg),
            "Peso_por_gestacion": peso_por_gestacion(tp),
            "Tendencia_estandarizada": est,
            "Tendencia_cambios": tendencia_cambios(est),
            "Composicion_madres": composicion_madres(celdas),
            "APC_tramos": apc_tramos(celdas),
            "Registro_referencia": registro_referencia(celdas, tp),
            "Controles_prenatales": controles_anual(),
            "Indices_absolutos": indices_absolutos(trienios),
            "Influencia_departamentos": influencia_departamentos(trienios),
            "Educacion_distribucion": educacion_distribucion(celdas),
            "Modelo_misma_muestra": modelo_misma_muestra(celdas)}


def imprimir(r: dict) -> None:
    print("\nCOMPLEMENTOS DE LA REVISIÓN POR PARES")
    print("\n--- R3. Aporte de cada grupo de semanas según la convención (pp) ---")
    a = r["Atribucion_gestacion"]
    print(a[a["subconjunto"].eq("Todos")].drop(columns="subconjunto")
          .round(2).to_string(index=False))
    print("\n--- R4. Peso dentro de 38 semanas y más y de la semana 37 (%; todos) ---")
    p = r["Peso_por_gestacion"]
    p = p[p["subconjunto"].eq("Todos") & p["gestacion"].isin([TERMINO, "37 sem."])
          & p["anio"].isin([2005, 2008, 2015, 2021, 2024])]
    print(p.drop(columns="subconjunto").round(2).to_string(index=False))
    print("\n--- R9. Prevalencia nacional cruda y estandarizada (%) ---")
    print(r["Tendencia_estandarizada"].round(2).to_string(index=False))
    print("\nCambio por periodo (pp):")
    print(r["Tendencia_cambios"].round(2).to_string(index=False))
    print("\nComposición de las madres y partos múltiples (%):")
    print(r["Composicion_madres"].round(2).to_string(index=False))
    print("\n--- S2. APC por tramos (0, 1 y 2 quiebres) ---")
    print(r["APC_tramos"].round(3).to_string(index=False))
    print("\n--- R6. Registro y atención del parto en la referencia ---")
    print(r["Registro_referencia"].round(2).to_string(index=False))
    print("\n--- R7. Controles prenatales por año ---")
    print(r["Controles_prenatales"].round(2).to_string(index=False))
    print("\n--- R5. C, W y E: diferencia entre trienios ---")
    print(r["Indices_absolutos"].round(4).to_string(index=False))
    print("\n--- S4. C principal sin un departamento (extremos) ---")
    inf = r["Influencia_departamentos"]
    print(pd.concat([inf.head(3), inf.tail(3)]).round(3).to_string(index=False))
    print("\n--- S10. Madres por nivel educativo y quinquenio (%) ---")
    print(r["Educacion_distribucion"].round(2).to_string(index=False))
    print("\n--- S3. Gradiente educativo con y sin lugar de residencia, misma muestra ---")
    print(r["Modelo_misma_muestra"].round(3).to_string(index=False))


def graficos(r: dict) -> dict:
    return {}
