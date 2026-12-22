#  Pruebas rápidas de la lógica central, sin pytest ni datos reales:
#
#    ~/.venvs/datascience/bin/python test_bpn.py
#
#  1. ic_vec (fórmula cerrada del bootstrap) == ic_conc (regresión conveniente)
#  2. _peso_grupo: rama de grupos y rama de gramos
#  3. _armonizar: definición de BPN y BPN a término sobre datos sintéticos
#  4. _p_wild: el bootstrap wild distingue un efecto real de ninguno
#  5. referencia fija del objetivo 2: códigos de DPTOS_REF y su prevalencia
#  6. IC del Theil: cobertura cercana al 95 %
#  7. estandarización por altitud y edad: quita su efecto entre dptos
#  8. prevalencia_desplazada (S5): desplazamiento de la distribución del peso
#  9. conteos: sin años explícitos usa 2005-2024 (no 2025)
#  10. rii_sii: ajuste de M4, con régimen (2008-2024)
#  11. _imputar_altitud: media del dpto tomada de la referencia 2005-2024

import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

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
    gramos = pd.Series([1500, 2500, 150, 7500, np.nan])
    g = cb._peso_grupo(gramos)
    assert list(g) == [3, 5, pd.NA, pd.NA, pd.NA]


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
        cb.dd.eevv.load = lambda anio, **k: d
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
        "Caquetá", "Putumayo", "Casanare", "Meta", "Huila"]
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
    de las madres: la prevalencia cruda difiere y la ajustada es la misma."""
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
        aj = panel_ajustado(d, panel)
    cruda, ajustada = panel["bpn_n"] / panel["con_peso"], aj["bpn_n"] / aj["con_peso"]
    assert cruda.max() - cruda.min() > 0.01
    assert np.allclose(ajustada, ajustada.iloc[0]), ajustada.tolist()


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


def test_imputar_altitud_referencia():
    """La media del dpto sale de la referencia 2005-2024, no de los años pedidos."""
    ref = pd.DataFrame({"dpto_res": [5, 5, 5], "n": [1.0, 3.0, 9.0],
                        "altitud_m": [1000.0, 2000.0, np.nan]})
    sub = pd.DataFrame({"dpto_res": [5, 5, 0], "n": [1.0, 1.0, 1.0],
                        "altitud_m": [np.nan, 1000.0, 300.0]})
    out = cb._imputar_altitud(sub, ref)
    assert out["altitud_m"].iloc[0] == 1750          # (1000 + 3·2000) / 4, no 1000
    assert out["alt_cat"].iloc[:2].tolist() == [4, 3] and pd.isna(out["alt_cat"].iloc[2])


if __name__ == "__main__":
    test_ic_vec_igual_ic_conc()
    print("ok: ic_vec == ic_conc")
    test_peso_grupo()
    print("ok: _peso_grupo (grupos y gramos)")
    test_armonizar()
    print("ok: _armonizar (BPN, término, semana 37, régimen, altitud, llaves)")
    test_referencia_fija()
    print("ok: referencia fija y móvil del objetivo 2")
    test_ic_theil()
    print("ok: cobertura del IC del Theil")
    test_estandarizacion_altitud()
    print("ok: la estandarización quita el efecto de la altitud y la edad")
    test_p_wild()
    print("ok: _p_wild (bootstrap wild por departamento)")
    test_atribucion_gestacion()
    print("ok: atribución del cambio por semanas (tres convenciones)")
    test_prevalencia_desplazada()
    print("ok: prevalencia con la distribución del peso desplazada")
    test_conteos_anios()
    print("ok: conteos usa 2005-2024 por defecto")
    test_rii_ajuste_m4()
    print("ok: RII/SII con el ajuste de M4 (régimen, 2008-2024)")
    test_imputar_altitud_referencia()
    print("ok: altitud imputada con la referencia 2005-2024")
    print("Todas las pruebas pasaron.")
