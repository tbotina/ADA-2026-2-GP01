"""Mide el tiempo de cada pieza nueva al crecer su tamaño y lo compara con su $T(n)$.

`medir_tiempo.py` hace esto para el backtracking, la referencia exacta. La guía de la entrega pide
lo mismo para cada pieza nueva: «el tiempo de cada pieza nueva se mide en al menos cinco tamaños y
se contrasta con T(n)». Este script mide seis piezas, cada una en 6 o 7 tamaños con semillas fijas:

| Pieza | Eje | $T(n)$ deducido en el informe | Unidades de costo que se cuentan |
|---|---|---|---|
| Búsqueda local | $m$, $K$ y $n$ | $O(I\\,mK(m+n)\\rho)$ | evaluaciones · $(m+n)$ |
| Recocido simulado | $E$ | $O(Pm+E(m+n)\\rho)$ | $E\\,(m+n)+P\\,m$ |
| Reparto uniforme | $B$ | $O(B+\\lvert C\\rvert)$ | $B+\\lvert C\\rvert m$ |
| UCB1 | $B$ y $\\lvert C\\rvert$ | $O(B\\lvert C\\rvert)$ | $B\\lvert C\\rvert$ |
| Eliminación sucesiva | $\\lvert C\\rvert$ | $O(T+\\lvert C\\rvert\\log\\lvert C\\rvert+Rn)$ | $T+\\lvert C\\rvert\\log_2\\lvert C\\rvert+Rn$ |
| Variante de temperatura | niveles $L$ ($\\lvert C\\rvert=144L$) | el de la eliminación sucesiva | igual |

Las unidades son el $T(n)$ con las constantes quitadas, contadas en cada corrida ($\\rho=30$ fijo,
así que el factor $\\rho$ es una constante más). Para la búsqueda local y el recocido se usan las
evaluaciones y propuestas que la corrida reporta, porque $I$ y $P$ dependen de la instancia.
El término $\\lvert C\\rvert m$ del reparto uniforme es el cálculo de las reglas de cada
configuración la primera vez que se consulta, que el oráculo del simulador hace una sola vez.

Comparación con la teoría, igual que en `medir_tiempo.py`:

- Por pieza se estima **una sola** constante $c$, la mediana de tiempo/unidades sobre todos sus
  puntos, y se reporta el cociente medido/teórico de cada tamaño: si $T(n)$ describe bien el
  crecimiento, queda cerca de 1 en todos los tamaños.
- Además se reporta la pendiente log-log del tiempo entre el primer y el último tamaño de cada
  eje, junto a la que predicen las unidades.

Los tiempos dependen de la máquina; las instancias, no (semillas fijas). Cada tiempo es el mínimo de
3 repeticiones de un lote de al menos 50 ms, con el recolector de basura apagado (`cronometrar` de
`medir_tiempo.py`). Cada tamaño se mide con 5 semillas y se toma la mediana.

Uso, desde la raíz del repo (requiere matplotlib; unos 5 min):

    python experimentos/medir_tiempo_piezas.py
    python experimentos/medir_tiempo_piezas.py --solo-figura   # redibuja desde el CSV

Salida: experimentos/resultados/tiempo_piezas.csv y figuras/tiempo_piezas.png.
"""
import csv
import math
import platform
import statistics
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experimentos"))

from medir_nodos import prob_regla_para  # noqa: E402
from medir_tiempo import cronometrar  # noqa: E402
from simulador.heuristica import busqueda_local  # noqa: E402
from simulador.modelo import (N_BASE, PROB_REGLA_BASE, RHO_BASE, con_temperatura, configuraciones,  # noqa: E402
                              generar, instancia_base)
from simulador.recocido import recocido  # noqa: E402
from simulador.ruidoso import OraculoRuidoso, consumo, eliminacion_sucesiva, reparto_uniforme, rondas, ucb1  # noqa: E402

CSV = RAIZ / "experimentos" / "resultados" / "tiempo_piezas.csv"
FIGURA = RAIZ / "figuras" / "tiempo_piezas.png"
SEMILLAS = 5
EPSILON = DELTA = 0.05
K_GRANDE = (4,) * 6  # 4 096 configuraciones: alcanza para los ejes de E y de |C|

# (pieza, eje) -> tamaños del eje
EJES = {
    ("busqueda_local", "m"): [2, 3, 4, 5, 6, 7, 8],
    ("busqueda_local", "K"): [2, 3, 4, 5, 6, 7, 8],
    ("busqueda_local", "n"): [150, 300, 600, 1200, 2400, 4800],
    ("recocido", "E"): [10, 20, 40, 80, 160, 320],
    ("uniforme", "B"): [1_440, 2_880, 7_200, 14_400, 28_800, 57_600],
    ("ucb1", "B"): [720, 1_440, 2_880, 5_760, 11_520],
    ("ucb1", "C"): [32, 64, 128, 256, 512],
    ("eliminacion", "C"): [128, 256, 512, 1_024, 2_048, 4_096],
    ("temperatura", "L"): [1, 2, 3, 4, 6, 8],
}
B_EJE_C_UCB1 = 6_000  # presupuesto fijo del eje |C| de UCB1


def log2(x):
    return math.log2(x) if x > 1 else 0.0


def unidades_eliminacion(tamano, n):
    return consumo(tamano, 1, n) + tamano * log2(tamano) + len(rondas(tamano, 1, n)) * n


def caso(pieza, eje, x, semilla):
    """Arma una corrida: devuelve (función a cronometrar, unidades de T(n), datos para el CSV)."""
    if pieza == "busqueda_local":
        m, K, n = {"m": (x, 4, N_BASE), "K": (5, x, N_BASE), "n": (5, 4, x)}[eje]
        prob = prob_regla_para(m) if eje == "m" else PROB_REGLA_BASE
        instancia = generar((K,) * m, n, RHO_BASE, 20_000 + 100 * x + semilla, prob)
        r = busqueda_local(instancia, max_pasadas=n + 2)
        return (lambda: busqueda_local(instancia, max_pasadas=n + 2), r.evaluaciones * (m + n),
                dict(C=instancia.tamano_espacio, n=n, m=m, K=K, evaluaciones=r.evaluaciones, pasadas=r.pasadas))
    if pieza == "recocido":
        instancia = generar(K_GRANDE, N_BASE, RHO_BASE, 30_000 + semilla)
        m = instancia.m
        r = recocido(instancia, semilla=semilla, evaluaciones=x)
        return (lambda: recocido(instancia, semilla=semilla, evaluaciones=x),
                r.evaluaciones * (m + instancia.n) + r.pasos * m,
                dict(C=instancia.tamano_espacio, n=instancia.n, m=m, K=4, evaluaciones=r.evaluaciones, pasadas=r.pasos))
    if pieza == "uniforme":
        instancia = instancia_base()
        brazos = list(configuraciones(instancia))
        return (lambda: reparto_uniforme(OraculoRuidoso(instancia, x, semilla, EPSILON, DELTA), brazos),
                x + len(brazos) * instancia.m, dict(C=len(brazos), n=instancia.n, B=x))
    if pieza == "ucb1":
        if eje == "B":
            instancia = instancia_base()
            brazos, B = list(configuraciones(instancia)), x
        else:
            instancia = generar(K_GRANDE, N_BASE, RHO_BASE, 40_000 + semilla)
            brazos, B = list(configuraciones(instancia))[:x], B_EJE_C_UCB1
        return (lambda: ucb1(OraculoRuidoso(instancia, B, semilla, EPSILON, DELTA), brazos),
                B * len(brazos), dict(C=len(brazos), n=instancia.n, B=B))
    if pieza == "eliminacion":
        instancia = generar(K_GRANDE, N_BASE, RHO_BASE, 50_000 + semilla)
        brazos = list(configuraciones(instancia))[:x]
        T = consumo(x, 1, instancia.n)
        return (lambda: eliminacion_sucesiva(OraculoRuidoso(instancia, T, semilla, EPSILON, DELTA), brazos,
                                             n0=1, semilla=semilla),
                unidades_eliminacion(x, instancia.n), dict(C=x, n=instancia.n, B=T))
    if pieza == "temperatura":
        # La semilla de la temperatura es distinta de la de la instancia (ver variante_temperatura.py).
        instancia = con_temperatura(instancia_base(), 1000 + semilla, niveles=x)
        brazos = list(configuraciones(instancia))
        T = consumo(len(brazos), 1, instancia.n)
        return (lambda: eliminacion_sucesiva(OraculoRuidoso(instancia, T, semilla, EPSILON, DELTA), brazos,
                                             n0=1, semilla=semilla),
                unidades_eliminacion(len(brazos), instancia.n), dict(C=len(brazos), n=instancia.n, B=T))
    raise ValueError(pieza)


def medir():
    filas = []
    for (pieza, eje), tamanos in EJES.items():
        for x in tamanos:
            for semilla in range(SEMILLAS):
                funcion, unidades, datos = caso(pieza, eje, x, semilla)
                segundos, veces = cronometrar(funcion)
                filas.append({"pieza": pieza, "eje": eje, "x": x, "semilla": semilla, **{
                    c: datos.get(c, "") for c in ("C", "n", "m", "K", "B", "evaluaciones", "pasadas")},
                    "unidades": round(unidades, 3), "segundos": f"{segundos:.7f}", "veces": veces})
            print(f"  {pieza} {eje} = {x}", flush=True)
    return filas


def leer():
    with open(CSV, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    for f in filas:
        f["x"] = int(f["x"])
        f["unidades"] = float(f["unidades"])
        f["segundos"] = float(f["segundos"])
    return filas


def constante(filas, pieza):
    """$c$ de la pieza: mediana de tiempo/unidades sobre todos sus puntos."""
    return statistics.median(f["segundos"] / f["unidades"] for f in filas if f["pieza"] == pieza)


def resumir(filas, pieza, eje):
    """Por tamaño: mediana del tiempo y de las unidades, y mínimo y máximo del tiempo."""
    grupos = {}
    for f in filas:
        if (f["pieza"], f["eje"]) == (pieza, eje):
            grupos.setdefault(f["x"], []).append(f)
    return [{"x": x, "C": g[0]["C"],
             "mediana": statistics.median(h["segundos"] for h in g),
             "minimo": min(h["segundos"] for h in g), "maximo": max(h["segundos"] for h in g),
             "unidades": statistics.median(h["unidades"] for h in g)} for x, g in sorted(grupos.items())]


def pendiente(resumen, clave):
    a, b = resumen[0], resumen[-1]
    return math.log(b[clave] / a[clave]) / math.log(b["x"] / a["x"])


def informar(filas):
    print(f"\nMáquina: {platform.processor() or platform.machine()} · Python {platform.python_version()}")
    print(f"\n{'pieza':>15} {'eje':>3} {'tamaños':>7} {'cociente mín.–máx.':>19} {'pendiente medida':>17} "
          f"{'pendiente predicha':>19}")
    for (pieza, eje) in EJES:
        c = constante(filas, pieza)
        r = resumir(filas, pieza, eje)
        cocientes = [s["mediana"] / (c * s["unidades"]) for s in r]
        print(f"{pieza:>15} {eje:>3} {len(r):>7} {min(cocientes):>9.2f} – {max(cocientes):<7.2f} "
              f"{pendiente(r, 'mediana'):>17.2f} {pendiente(r, 'unidades'):>19.2f}")
    for (pieza, eje) in EJES:
        c = constante(filas, pieza)
        print(f"\n{pieza}, eje {eje} (c = {c * 1e9:.1f} ns por unidad)")
        print(f"{'tamaño':>8} {'|C|':>6} {'T medido (s)':>13} {'T teórico (s)':>14} {'cociente':>9}")
        for s in resumir(filas, pieza, eje):
            print(f"{s['x']:>8} {s['C']:>6} {s['mediana']:>13.5f} {c * s['unidades']:>14.5f} "
                  f"{s['mediana'] / (c * s['unidades']):>9.2f}")


TITULOS = {
    ("busqueda_local", "m"): "Búsqueda local: $m$ ($K=4$, $n=150$)",
    ("busqueda_local", "K"): "Búsqueda local: $K$ ($m=5$, $n=150$)",
    ("busqueda_local", "n"): "Búsqueda local: $n$ ($m=5$, $K=4$)",
    ("recocido", "E"): "Recocido: presupuesto $E$ ($4^6$ configs.)",
    ("uniforme", "B"): "Reparto uniforme: $B$ ($|C|=144$)",
    ("ucb1", "B"): "UCB1: $B$ ($|C|=144$)",
    ("ucb1", "C"): f"UCB1: $|C|$ ($B={B_EJE_C_UCB1:,}$)".replace(",", "\\,"),
    ("eliminacion", "C"): "Eliminación sucesiva: $|C|$ ($n=150$)",
    ("temperatura", "L"): "Temperatura: niveles $L$ ($|C|=144L$)",
}


def dibujar(filas):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    AZUL, TINTA, TINTA_2, REJILLA = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "mathtext.fontset": "stix"})
    fig, ejes = plt.subplots(3, 3, figsize=(8.5, 8.2), dpi=200)
    fig.patch.set_facecolor("white")
    for ax, (pieza, eje) in zip(ejes.flat, EJES):
        c = constante(filas, pieza)
        r = resumir(filas, pieza, eje)
        x = [s["x"] for s in r]
        ax.plot(x, [c * s["unidades"] for s in r], color=TINTA_2, lw=1.2, ls=(0, (3, 2)), zorder=4,
                label="Teoría: $c\\,\\cdot$ unidades de $T(n)$, una $c$ por pieza")
        ax.fill_between(x, [s["minimo"] for s in r], [s["maximo"] for s in r], color=AZUL, alpha=0.15, lw=0)
        ax.plot(x, [s["mediana"] for s in r], color=AZUL, lw=2, marker="o", ms=3.5, zorder=3,
                label="Medido: mediana de 5 semillas (banda: mín.–máx.)")
        ax.set_yscale("log")
        if eje not in ("m", "K", "L"):
            ax.set_xscale("log")
            ax.minorticks_off()
        ax.set_xticks(x, [f"{v:,}".replace(",", " ") for v in x], fontsize=8)
        ax.set_title(TITULOS[(pieza, eje)], fontsize=10, color=TINTA)
        ax.grid(axis="y", which="major", color=REJILLA, lw=1)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(TINTA_2)
        ax.tick_params(colors=TINTA_2, labelsize=8)
    for ax in ejes[:, 0]:
        ax.set_ylabel("Tiempo (s, escala log.)", color=TINTA)
    manijas, etiquetas = ejes[0, 0].get_legend_handles_labels()
    fig.legend([manijas[1], manijas[0]], [etiquetas[1], etiquetas[0]], loc="lower center", ncol=2,
               frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.2)
    FIGURA.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURA, facecolor="white")


def main():
    if "--solo-figura" not in sys.argv:
        filas = medir()
        CSV.parent.mkdir(parents=True, exist_ok=True)
        with open(CSV, "w", newline="", encoding="utf-8") as f:
            escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
            escritor.writeheader()
            escritor.writerows(filas)
        print("datos:", CSV)
    filas = leer()
    informar(filas)
    dibujar(filas)
    print("\nfigura:", FIGURA)


if __name__ == "__main__":
    main()
