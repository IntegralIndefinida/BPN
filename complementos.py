#  Análisis complementarios pedidos en la revisión por pares del 16-11-2026.
#  No cambian las salidas de los objetivos 1-4: reutilizan sus funciones y
#  escriben un xlsx y un log aparte.
#  R3. Atribución del cambio del BPN por semanas de gestación con tres
#      convenciones (el reparto por grupo no es único).
#  R4. Distribución del peso dentro de cada grupo de semanas, por año.
#  Salidas: Complementos_revision_BPN.xlsx y el log.

import numpy as np
import pandas as pd

import comun_bpn as cb
import obj1_evolucion as o1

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


def calcular(celdas: pd.DataFrame) -> dict:
    """Tablas complementarias; cada clave es una hoja del xlsx."""
    tp = o1.tabla_parto()
    dg = o1.descomp_gestacion_conocida(tp, o1.gestacion_fina(tp))
    return {"Atribucion_gestacion": atribucion_gestacion(dg),
            "Peso_por_gestacion": peso_por_gestacion(tp)}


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


def graficos(r: dict) -> dict:
    return {}
