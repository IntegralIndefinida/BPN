#  Pruebas rápidas de la lógica central, sin pytest ni datos reales:
#
#    ~/.venvs/datascience/bin/python test_bpn.py
#
#  1. ic_vec (fórmula cerrada del bootstrap) == ic_conc (regresión conveniente)
#  2. _peso_grupo: grupos 1-8; con gramos se detiene
#  3. _armonizar: definición de BPN y BPN a término sobre datos sintéticos
#  4. _p_wild: el bootstrap wild distingue un efecto real de ninguno
#  5. referencia fija del objetivo 2: códigos de DPTOS_REF y su prevalencia
#  6. IC del Theil: cobertura cercana al 95 %
#  7. estandarización por altitud y edad: quita su efecto entre dptos
#  8. prevalencia_desplazada (S5): desplazamiento de la distribución del peso
#  9. conteos: sin años explícitos usa 2005-2024 (no 2025)
#  10. rii_sii: ajuste de M4, con régimen (2008-2024)
#  11. _imputar_altitud: media del dpto ponderada por nacimientos
#  12. mapear: una etiqueta desconocida de dane-data detiene el cálculo
#  13. _ajustar: mismos coeficientes y errores que statsmodels sin sumar celdas
#  14. bootstrap_ic: cada réplica es ic_conc de los departamentos sorteados
#  15. wilson, estandarizar_edad y apc_poisson contra cuentas hechas aparte
#  16. reestimar_altitud: con cada departamento una vez, la estandarización de
#      siempre; con repetidos, el modelo ajustado a los datos repetidos
#  17. replicas_estandarizado: el mismo C que ic_conc sobre pct_is
#  18. cambio_quinquenios: los mismos valores que las tablas por quinquenio

import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import create_autospec

import numpy as np
import pandas as pd

import comun_bpn as cb
from obj4_concentracion import ic_conc, ic_vec


def test_ic_vec_igual_ic_conc():
    rng = np.random.default_rng(7)
    for _ in range(5):
        n = rng.integers(5, 40)
        h = pd.Series(rng.uniform(1, 30, n))
        w = pd.Series(rng.uniform(1, 100, n))
        rango = pd.Series(rng.uniform(0, 100, n))
        c = ic_conc(h, w, rango)["C"]
        o = np.argsort(rango.to_numpy(), kind="stable")
        assert np.isclose(c, ic_vec(h.to_numpy(float), w.to_numpy(float),
                                    rango.to_numpy(float))), \
            "ic_vec != ic_conc con rango"
        assert np.isclose(c, ic_vec(h.to_numpy(float)[o], w.to_numpy(float)[o])), \
            "ic_vec != ic_conc preordenado (como bootstrap_ic)"


def test_peso_grupo():
    grupos = pd.Series([1, 4, 5, 8, 9, np.nan], dtype="float")
    g = cb._peso_grupo(grupos)
    assert list(g) == [1, 4, 5, 8, pd.NA, pd.NA]
    try:
        cb._peso_grupo(pd.Series([1500, 2500, np.nan]))
    except ValueError:
        pass
    else:
        raise AssertionError("aceptó pesos en gramos")


def test_armonizar():
    # 6 nacimientos sintéticos; anio=2008 para que el régimen se mapee
    d = pd.DataFrame({
        "PESO_NAC": [1, 1, 1, 5, 9, 8],
        "gestacion_grupo": ["De 38 a 41", "De 38 a 41", "De 28 a 37",
                            "De 38 a 41", "Sin información", "Sin información"],
        "parto_multiple": [False, True, False, False, pd.NA, True],
        "edad_madre": ["De 20 a 24 años", "De 20 a 24 años", "De 25 a 29 años",
                       "De 30 a 34 años", "De 15 a 19 años", "De 40 a 44 años"],
        "nivel_educativo_madre": ["Primaria", "Primaria", "Primaria",
                                  "Secundaria y media", "Ninguno", "Superior"],
        "regimen_salud": ["Contributivo", "Contributivo", "Subsidiado",
                          "Contributivo", "Sin información", "No asegurado"],
        "dpto_residencia": [5, 5, 5, 5, 5, 5],
        "mpio_residencia": [5001, 5001, 5001, 5001, 5001, 5001],
        # semana 37 = T_GES 28-37 que T_GES_AGRU_CIE no marca como <37 (fila 3)
        "prematuro": pd.array([False, False, False, False, pd.NA, pd.NA],
                              dtype="boolean"),
        "hijos_nacidos_vivos": [1, 1, 2, 5, np.nan, 1],
        "etnia": ["Ninguna", "Ninguna", "Indígena", "Raizal", "Rom", "Sin información"],
        "area_residencia": ["Cabecera", "Cabecera", "Rural disperso",
                            "Centro poblado", "Cabecera", "Cabecera"],
    })
    alt = "cod_mpio,altitud_m\n5001,1500\n"
    with TemporaryDirectory() as tmp:
        ruta = Path(tmp) / "alt.csv"
        ruta.write_text(alt)
        original_load, original_alt = cb.dd.eevv.load, cb.ALTITUD_CSV
        # create_autospec: falla si dane-data cambia el nombre de un parámetro
        cb.dd.eevv.load = create_autospec(original_load, return_value=d)
        cb.ALTITUD_CSV = ruta
        try:
            celdas = cb._armonizar(2008)
        finally:
            cb.dd.eevv.load = original_load
            cb.ALTITUD_CSV = original_alt
    #  las celdas se parten por (educ4, regimen, edad6, paridad3, etnia3,
    #  area2): las filas 1 y 2 coinciden en todo, 5 combinaciones
    assert len(celdas) == 5
    assert celdas["n"].sum() == 6                    # todos los nacidos
    assert celdas["con_peso"].sum() == 5             # fuera el peso 9
    assert celdas["bpn_n"].sum() == 3                # grupos 1-4
    #  término = 38+ semanas y parto único, con peso: filas 1 y 4
    assert celdas["n_term"].sum() == 2
    assert celdas["bpn_term_n"].sum() == 1
    #  únicos con peso y T_GES_AGRU_CIE conocida: filas 1, 3 y 4; semana 37: la 3
    assert celdas["n_gest_u"].sum() == 3
    assert celdas["n_sem37"].sum() == 1 and celdas["bpn_sem37"].sum() == 1
    assert celdas["paridad3"].eq(3).sum() == 1               # 5 hijos -> 3 o más
    assert celdas["etnia3"].isna().sum() == 2                # Rom y sin información
    assert sorted(celdas["area2"].dropna().unique()) == [1, 2]
    assert celdas["reg_conocido"].sum() == 5         # fuera "Sin información"
    assert celdas["n_nocontrib"].sum() == 2          # subsidiado + no asegurado
    assert celdas["n_sub"].sum() == 1
    assert celdas["altitud_m"].eq(1500).all()


def test_etiqueta_desconocida():
    """Lo que se deja sin dato a propósito da NaN; una etiqueta nueva, error."""
    r = cb.mapear(pd.Series(["Primaria", "Sin información", None]), cb._MAP_EDUC4)
    assert r.iloc[0] == 2 and r.iloc[1:].isna().all()
    try:
        cb.mapear(pd.Series(["Primaria", "Educación superior"]), cb._MAP_EDUC4)
    except ValueError as e:
        assert "Educación superior" in str(e)
    else:
        raise AssertionError("una etiqueta desconocida pasó a sin dato sin aviso")


def test_ajustar():
    """Sumar las celdas iguales antes de ajustar no cambia los coeficientes ni
    los errores agrupados por departamento."""
    import statsmodels.api as sm
    from obj3_educacion import _ajustar, _dummies
    rng = np.random.default_rng(0)
    m = 2000
    d = pd.DataFrame({"dpto_res": rng.integers(1, 34, m), "educ4": rng.integers(1, 5, m),
                      "n": rng.integers(5, 300, m).astype(float)})
    d["y"] = rng.poisson(d["n"] * np.exp(-2.4 + 0.1 * d["educ4"].eq(1)))
    X = _dummies(d, "educ4", 4)
    b, se, N, G = _ajustar(d, "y", X, "n")
    r = sm.GLM(d["y"], sm.add_constant(X), family=sm.families.Poisson(),
               offset=np.log(d["n"])).fit(
        cov_type="cluster", cov_kwds={"groups": d["dpto_res"].to_numpy()})
    assert (N, G) == (m, 33)
    assert np.allclose(pd.Series(b)[r.params.index], r.params)
    assert np.allclose(pd.Series(se)[r.bse.index], r.bse)


def test_bootstrap_ic():
    from obj4_concentracion import bootstrap_ic
    rng = np.random.default_rng(5)
    n, reps = 12, 50
    h, w, rango = rng.uniform(5, 12, n), rng.uniform(1, 100, n), rng.uniform(0, 100, n)
    bs = bootstrap_ic(h, w, rango, seed=1, reps=reps)
    o = np.argsort(rango)
    rep = pd.DataFrame([ic_conc(*(pd.Series(v[o][i]) for v in (h, w, rango)))
                        for i in np.random.default_rng(1).integers(0, n, size=(reps, n))])
    assert np.allclose(bs["C_b"], rep["C"])
    assert np.allclose([bs["li"], bs["ls"]], np.percentile(rep["C"], [2.5, 97.5]))
    for i in "CWE":
        assert np.isclose(bs[f"se_{i}"], rep[i].std()), i


def test_wilson():
    li, ls = cb.wilson(10, 100)                  # 10 de 100: 5,52 a 17,44 %
    assert np.allclose([li, ls], [5.5229, 17.4366], atol=1e-3)


def test_estandarizar_edad():
    """10 % de 100 y 5 % de 300, con mitad y mitad de población estándar."""
    d = pd.DataFrame({"anio": 2008, "edad6": [1, 2], "n": [100.0, 300.0],
                      "casos": [10.0, 15.0]})
    e = cb.estandarizar_edad(d, ["anio"], pd.Series({1: 0.5, 2: 0.5})).iloc[0]
    assert e["n"] == 400 and e["casos"] == 25 and np.isclose(e["comp"], 0.075)
    assert np.isclose(e["v"], 0.25 * 0.1 * 0.9 / 100 + 0.25 * 0.05 * 0.95 / 300)
    try:
        cb.estandarizar_edad(d.iloc[:1], ["anio"], pd.Series({1: 0.5, 2: 0.5}))
    except AssertionError as error:
        assert "vacío" in str(error)
    else:
        raise RuntimeError("estandarizó sin uno de los grupos de edad")


def test_apc_poisson():
    """Un alza exacta del 2 % anual da APC = 2; con ruido, el error es el
    robusto de la fórmula, con la corrección n/(n-1)."""
    import statsmodels.api as sm
    d = pd.DataFrame({"anio": np.arange(2005, 2015), "con_peso": 1e5})
    exacto = d.assign(bpn_n=8000 * 1.02 ** (d["anio"] - 2005))
    with warnings.catch_warnings():          # el ajuste es exacto a propósito
        warnings.simplefilter("ignore")
        assert np.isclose(cb.apc_poisson(exacto)["apc"], 2)
    d["bpn_n"] = np.random.default_rng(2).poisson(exacto["bpn_n"])
    X = sm.add_constant((d["anio"] - 2010).to_numpy(float))
    mu = sm.GLM(d["bpn_n"], X, family=sm.families.Poisson(),
                offset=np.log(d["con_peso"])).fit().mu
    A = np.linalg.inv(X.T @ (X * mu[:, None]))
    V = A @ (X.T @ (X * ((d["bpn_n"].to_numpy() - mu) ** 2)[:, None])) @ A * 10 / 9
    r = cb.apc_poisson(d)
    ancho = np.log((1 + r["ls"] / 100) / (1 + r["li"] / 100))
    assert np.isclose(ancho, 2 * 1.96 * np.sqrt(V[1, 1]))


def test_p_wild():
    """Con un efecto real el valor p es chico; sin efecto, no."""
    from obj3_educacion import _p_wild
    rng = np.random.default_rng(3)
    G, m = 30, 60
    d = pd.DataFrame({"dpto_res": np.repeat(np.arange(G), m),
                      "x": rng.normal(size=G * m), "z": rng.normal(size=G * m),
                      "n": 200.0})
    efecto_dpto = np.repeat(rng.normal(0, 0.2, G), m)
    for beta, esperado in [(0.0, lambda p: p > 0.05), (0.3, lambda p: p < 0.01)]:
        mu = d["n"] * np.exp(-2 + 0.2 * d["x"] + beta * d["z"] + efecto_dpto)
        d["y"] = rng.poisson(mu)
        p = _p_wild(d, "y", "n", d[["x", "z"]], ["z"], reps=999)
        assert esperado(p), f"p wild = {p} con beta = {beta}"


def test_referencia_fija():
    import obj2_desigualdades as o2
    assert [cb.DPTO_NOM[c] for c in o2.DPTOS_REF] == [
        "Caquetá", "Putumayo", "Casanare", "Tolima", "Huila", "Meta"]
    d = pd.DataFrame({"dpto_res": [18, 86, 11], "quinq": 1,
                      "nacidos": [1000.0, 3000.0, 5000.0],
                      "con_peso": [1000.0, 3000.0, 5000.0],
                      "bpn_n": [50.0, 210.0, 600.0]})
    f = o2._referencia(o2._con_elegible(d, 0), "quinq", fija=True)
    assert np.allclose(f["ref"], 6.5) and np.allclose(f["n_ref"], 4000)   # 260 / 4000
    assert f["es_ref"].tolist() == [True, True, False]
    m = o2._referencia(o2._con_elegible(d, 0), "quinq", fija=False)
    assert np.allclose(m["ref"], 5.0) and m["es_ref"].tolist() == [True, False, False]


def test_ic_theil():
    """El IC 95 % del Theil contiene el valor verdadero cerca del 95 % de las
    veces (el percentil, corrido hacia arriba, no llega al 85 %)."""
    import obj2_desigualdades as o2
    rng = np.random.default_rng(1)
    n, p = rng.integers(2_000, 60_000, 33).astype(float), rng.uniform(0.08, 0.10, 33)
    r = p / (n @ p / n.sum())
    real = 1000 * (n / n.sum()) @ (r * np.log(r))
    dentro = 0
    for _ in range(200):
        d = pd.DataFrame({"dpto_res": range(33), "departamento": "x", "nacidos": n,
                          "con_peso": n, "bpn_n": rng.binomial(n.astype(int), p)})
        f = o2.resumen_desig(o2._con_elegible(d, 0), "x", "Año")
        dentro += f["theil_li"] <= real <= f["theil_ls"]
    assert dentro >= 180, f"cobertura del IC del Theil: {dentro / 2} %"


def test_estandarizacion_altitud():
    """Tres dptos que solo difieren en cuánta gente vive en lo alto y en la edad
    de las madres: la prevalencia cruda difiere y la ajustada es la misma, con
    la altitud en grupos y continua."""
    from obj2_desigualdades import panel_ajustado, panel_dpto_anio
    alto = {5: 0.2, 8: 0.8, 11: 0.5}             # % de nacidos a 2.500 m o más
    joven = {5: 0.3, 8: 0.5, 11: 0.1}            # % de madres menores de 20
    d = pd.DataFrame([{"anio": a, "dpto_res": dp, "alt_cat": alt, "edad6": e,
                       "n": 1e5 * (alto[dp] if alt == 6 else 1 - alto[dp])
                            * (joven[dp] if e == 1 else 1 - joven[dp])}
                      for a in (2005, 2006) for dp in alto for alt in (1, 6) for e in (1, 2)])
    d["con_peso"] = d["n"]
    d["bpn_n"] = d["n"] * 0.07 * np.where(d["alt_cat"] == 6, 1.5, 1) * np.where(
        d["edad6"] == 1, 1.2, 1)
    panel = panel_dpto_anio(d)
    with warnings.catch_warnings():          # el ajuste es exacto a propósito
        warnings.simplefilter("ignore")
        aj = {"alt_cat": panel_ajustado(d, panel),
              "alt_km": panel_ajustado(d.assign(alt_km=d["alt_cat"] / 2.0), panel, "alt_km")}
    cruda = panel["bpn_n"] / panel["con_peso"]
    assert cruda.max() - cruda.min() > 0.01
    for alt, p in aj.items():
        ajustada = p["bpn_n"] / p["con_peso"]
        assert np.allclose(ajustada, ajustada.iloc[0]), (alt, ajustada.tolist())


def _celdas_altitud():
    """Cuatro dptos, dos años, tres alturas y dos edades, con azar."""
    d = pd.DataFrame([{"anio": a, "dpto_res": dp, "alt_cat": alt, "edad6": e,
                       "con_peso": 1000.0 * (1 + (dp + alt + e) % 4)}
                      for a in (2005, 2006) for dp in (5, 8, 11, 13)
                      for alt in (1, 4, 6) for e in (1, 2)])
    tasa = 0.07 * (1 + 0.1 * d["alt_cat"]) * (1 + d["dpto_res"] / 50)
    return d.assign(n=d["con_peso"], bpn_n=np.random.default_rng(4).poisson(
        d["con_peso"] * tasa).astype(float))


def test_reestimar_altitud():
    from obj2_desigualdades import _casos_ajustados, panel_ajustado, panel_dpto_anio
    from obj4_concentracion import _modelo_altitud, estandarizar_indirecta, reestimar_altitud
    d = _celdas_altitud()
    veces = np.zeros((2, len(cb.DPTOS_VALIDOS)), int)
    veces[0] = 1
    veces[1, [0, 1, 2]] = 1, 2, 1                    # Atlántico dos veces, sin Bolívar
    assert cb.DPTOS_VALIDOS[:4] == [5, 8, 11, 13]
    r = reestimar_altitud(d, veces)
    igual = estandarizar_indirecta(d).groupby(["dpto_res", "anio"])["esperado_s"].sum()
    assert np.allclose(r["esperado"][0], igual)
    panel = panel_dpto_anio(d)
    s = r["panel"]
    aj = _casos_ajustados(panel, s, s["casos_s"].to_numpy()[None, :], r["esperado"][:1])
    assert np.allclose(aj[0], panel_ajustado(d, panel)["bpn_n"])
    # el dpto repetido entra dos veces, con el mismo efecto fijo
    repetido = pd.concat([d[d["dpto_res"].ne(13)], d[d["dpto_res"].eq(8)]])
    b = _modelo_altitud(repetido).params
    assert np.isclose(r["rp_alto"][1], np.exp(b["alt_cat_6"]))


def test_cambio_quinquenios():
    """Los valores observados son los de medidas_resumen y rt_dt_quinquenio, y
    réplicas iguales a lo observado dan un IC de ancho cero."""
    import obj2_desigualdades as o2
    rng = np.random.default_rng(8)
    d = pd.DataFrame([{"anio": a, "dpto_res": dp, "n": float(rng.integers(3000, 9000))}
                      for dp in cb.DPTOS_VALIDOS for a in range(2005, 2025)])
    d["con_peso"] = d["n"]
    d["bpn_n"] = rng.binomial(d["n"].astype(int), 0.06 + d["dpto_res"] / 2000).astype(float)
    p = o2.panel_dpto_anio(d)
    c = o2.cambio_quinquenios(p, pd.DataFrame({i: p["bpn_n"] for i in range(3)}), "x").set_index("medida")
    m = o2.medidas_resumen(p, True).set_index("periodo").loc[["2005-2009", "2020-2024"]]
    for medida, col in [("Theil (x1000)", "theil"), ("PAF (%)", "paf"),
                        ("Nacional menos referencia (pp)", "par")]:
        assert np.allclose(c.loc[medida, ["ini", "fin"]].astype(float), m[col]), medida
    bog = o2.rt_dt_quinquenio(p, True).query("dpto_res == 11").set_index("quinq")
    assert np.isclose(c.loc["RP de Bogotá", "fin"], bog.loc["2020-2024", "rt"])
    assert np.isclose(c.loc["DP de Bogotá (pp)", "ini"], bog.loc["2005-2009", "dt"])
    assert np.allclose(c["cambio_li"], c["cambio"]) and np.allclose(c["cambio_ls"], c["cambio"])


def test_replicas_estandarizado():
    """Con cada departamento una vez, el C estandarizado de la réplica es el
    de ic_conc sobre pct_is."""
    from obj4_concentracion import (calc_ind, estandarizar_indirecta, reestimar_altitud,
                                    replicas_estandarizado)
    rng, G = np.random.default_rng(6), len(cb.DPTOS_VALIDOS)
    d = pd.DataFrame([{"anio": a, "dpto_res": dp, "alt_cat": alt, "edad6": e,
                       "con_peso": float(rng.integers(500, 5000))}
                      for a in (2008, 2009) for dp in cb.DPTOS_VALIDOS
                      for alt in (1, 6) for e in (1, 2)])
    d["bpn_n"] = rng.poisson(d["con_peso"] * 0.09).astype(float)
    s = estandarizar_indirecta(d).groupby("dpto_res", as_index=False)[
        ["con_peso", "bpn_n", "n_s", "casos_s", "esperado_s"]].sum()
    s = calc_ind(s.assign(nacidos=s["con_peso"], bpn_term_n=1.0, n_term=1.0, n_sub=1.0,
                          reg_conocido=100.0, n_nocontrib=rng.uniform(0, 100, G),
                          n_bajaedu=1.0, edu_conocido=1.0, periodo=1), "periodo")
    bs = {"idx": np.arange(G)[None, :], **reestimar_altitud(d, np.ones((1, G), int))}
    C, mu = replicas_estandarizado(s, (2008, 2009), bs)
    punto = ic_conc(s["pct_is"], s["n_s"], s["ses_nc"])
    assert np.isclose(C[0], punto["C"]) and np.isclose(100 * mu[0], punto["mu"])


def test_atribucion_gestacion():
    """Las tres convenciones reparten el mismo efecto de composición."""
    import obj1_evolucion as o1
    from complementos import atribucion_gestacion
    g = pd.DataFrame({"anio": [2008] * 3 + [2024] * 3,
                      "gestacion": ["28 a 36 sem.", "37 sem.", "38 sem. y más"] * 2,
                      "pct_nacidos": [9.0, 9.0, 82.0, 11.0, 17.0, 72.0],
                      "pct_bpn": [54.0, 13.0, 3.0, 58.0, 18.0, 2.0]})
    dg = o1._kitagawa(g, "gestacion", 2008, 2024).assign(subconjunto="Todos")
    a = atribucion_gestacion(dg).set_index("gestacion")
    # 8 puntos pasan de 38 y más (2,5 %) a la semana 37 (15,5 %): 0,08 x 13 pp
    assert np.isclose(a.loc["37 sem.", "comp_desde_termino_pp"], 0.08 * 13.0)
    assert np.isclose(a.loc["38 sem. y más", "comp_desde_termino_pp"], 0.0)
    for c in ["propia", "desde_termino", "centrada"]:
        assert np.isclose(a.loc["Total", f"aporte_{c}_pp"],
                          a.drop("Total")[f"aporte_{c}_pp"].sum())


def test_prevalencia_desplazada():
    """Con 10 % en 2.000-2.499 y 50 % en 2.500-2.999, bajar 100 g suma 10 pp."""
    from complementos import prevalencia_desplazada
    pct = [0, 0, 0, 10, 50, 30, 10, 0]
    assert np.isclose(prevalencia_desplazada(pct, 0), 10.0)
    assert np.isclose(prevalencia_desplazada(pct, 100), 20.0)
    assert np.isclose(prevalencia_desplazada(pct, 500), 60.0)


def test_conteos_anios():
    """Sin años explícitos (como en S5), conteos pide 2005-2024: 2025 no se usa."""
    pedidos = []
    original = cb.dd.eevv.serie_conteos
    cb.dd.eevv.serie_conteos = lambda anios, **k: pedidos.append(list(anios))
    try:
        cb.conteos(["peso_grupo", "mpio_residencia"])
    finally:
        cb.dd.eevv.serie_conteos = original
    assert pedidos == [list(range(2005, 2025))]


def test_rii_ajuste_m4():
    """El RII/SII lleva el ajuste de M4: si el BPN depende solo del régimen y
    el subsidiado se concentra en la educación baja, RII = 1 y SII = 0 (sin
    régimen saldrían mayores). Y ningún periodo empieza antes de 2008."""
    import obj3_educacion as o3
    d = pd.DataFrame([{"anio": a, "dpto_res": dp, "educ4": e, "regimen": r, "edad6": 2,
                       "alt_cat": 1, "n": 100.0 * ((5 - e) if r == 2 else e),
                       "casos": 5.0 * r * ((5 - e) if r == 2 else e)}
                      for a in (2008, 2009) for dp in (5, 8, 11)
                      for e in (1, 2, 3, 4) for r in (1, 2)])
    d = d.merge(o3.ridit_educacion(d), on=["anio", "educ4"])
    with warnings.catch_warnings():          # el ajuste es exacto a propósito
        warnings.simplefilter("ignore")
        t = o3.rii_sii(d, 2008, 2009, "BPN").set_index("indice")["valor"]
    assert np.isclose(t["RII"], 1) and np.isclose(t["SII (pp)"], 0, atol=1e-8), t
    assert min(a0 for a0, _ in o3.PERIODOS) >= 2008


def test_imputar_altitud():
    """La media del dpto pondera por nacimientos; sin dpto no hay altitud."""
    out = cb._imputar_altitud(pd.DataFrame({
        "dpto_res": [5, 5, 5, 0], "n": [9.0, 1.0, 3.0, 1.0],
        "altitud_m": [np.nan, 1000.0, 2000.0, 300.0]}))
    assert out["altitud_m"].iloc[0] == 1750          # (1000 + 3·2000) / 4
    assert out["alt_cat"].iloc[:3].tolist() == [4, 3, 5] and pd.isna(out["alt_cat"].iloc[3])


if __name__ == "__main__":
    for nombre, prueba in list(globals().items()):
        if nombre.startswith("test_"):
            prueba()
            print("ok:", nombre)
    print("Todas las pruebas pasaron.")
