"""Mide el tiempo del backtracking al crecer cada parámetro y lo compara con $T=\\Theta(N\\,n\\,\\rho)$.

El Teorema 2 (`docs/entrega_final/02_algoritmo_exacto.md`, §3.4) dice que el backtracking cuesta
$O(N\\,n\\,\\rho)$, y la §3.5 muestra que sin poda ese costo se alcanza: recorre los $N$ nodos y en
cada uno prueba las $n$ instancias. Aquí se mide el tiempo real con cuatro ejes de tamaño, cada uno
con al menos 5 tamaños y semillas fijas:

1. `crece_m`: $k=(4,\\dots,4)$ con $m=2,\\dots,8$ ($n=150$, $\\rho=30$).
2. `crece_K`: $k=(K,\\dots,K)$ con $m=5$ y $K=2,\\dots,8$.
3. `crece_n`: $k=(4,\\dots,4)$, $m=5$, con $n=150,\\dots,4\\,800$.
4. `crece_rho`: $k=(4,\\dots,4)$, $m=5$, $n=150$, con $\\rho=30,\\dots,100\\,000$.

En cada tamaño se mide el árbol completo (`podar=False`, el peor caso del teorema) y, en los ejes
de $m$ y $K$, también el backtracking con poda. En el eje de $m$ se ajusta la probabilidad por
regla como en `medir_nodos.py`, para que las instancias no se vuelvan más fáciles al crecer.

Comparación con la teoría:

- Con $\\rho=30$ fijo (ejes 1 a 3) la teoría predice $T=c\\,N\\,n$. Se estima **una sola**
  constante $c$, la mediana de $T/(N\\,n)$ sobre todos los puntos de esos tres ejes, y se reporta
  el cociente medido/teórico de cada tamaño: si la teoría describe bien el crecimiento, queda
  cerca de 1 en todos los tamaños y en los tres ejes a la vez.
- En el eje de $\\rho$ se usa el modelo de palabra de la §3.1: cada prueba de contención cuesta
  $a+b\\lceil\\rho/w\\rceil$, con $w=30$ bits por dígito de los enteros de Python. $a$ y $b$ se
  ajustan por mínimos cuadrados. Para $\\rho\\gg w$ el costo es lineal en $\\rho$, como dice el
  teorema; para $\\rho$ pequeño domina el costo fijo $a$ del intérprete.
- Además se reporta la pendiente log-log entre el primer y el último tamaño de cada eje: 1 en
  $N$, en $n$ y en $\\rho$ grande.

Los tiempos dependen de la máquina; las instancias, no (semillas fijas). Cada tiempo es el mínimo
de 3 repeticiones de un lote de al menos 50 ms, con el recolector de basura apagado.

Uso, desde la raíz del repo (requiere matplotlib):

    python experimentos/medir_tiempo.py

Salida: experimentos/resultados/tiempo_crecimiento.csv y figuras/tiempo_crecimiento.png.
"""
import csv
import gc
import math
import platform
import statistics
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experimentos"))

from medir_nodos import prob_regla_para  # noqa: E402
from simulador.exacto import backtracking, nodos_peor_caso  # noqa: E402
from simulador.modelo import N_BASE, PROB_REGLA_BASE, RHO_BASE, generar  # noqa: E402

CSV = RAIZ / "experimentos" / "resultados" / "tiempo_crecimiento.csv"
FIGURA = RAIZ / "figuras" / "tiempo_crecimiento.png"
SEMILLAS = 10
W = 30  # bits por dígito de un entero de Python (sys.int_info.bits_per_digit)
LOTE_MINIMO = 0.05
REPETICIONES = 3

EJES = {
    "crece_m": [dict(k=(4,) * m, n=N_BASE, rho=RHO_BASE, prob=prob_regla_para(m), semilla_base=3000 * m)
                for m in range(2, 9)],
    "crece_K": [dict(k=(K,) * 5, n=N_BASE, rho=RHO_BASE, prob=PROB_REGLA_BASE, semilla_base=4000 * K)
                for K in range(2, 9)],
    "crece_n": [dict(k=(4,) * 5, n=n, rho=RHO_BASE, prob=PROB_REGLA_BASE, semilla_base=5000 + n)
                for n in (150, 300, 600, 1200, 2400, 4800)],
    "crece_rho": [dict(k=(4,) * 5, n=N_BASE, rho=rho, prob=PROB_REGLA_BASE, semilla_base=7000 + rho)
                  for rho in (30, 100, 300, 1000, 3000, 10_000, 30_000, 100_000)],
}
CON_PODA = {"crece_m", "crece_K"}


def cronometrar(funcion):
    """Mínimo de `REPETICIONES` lotes; cada lote repite la llamada hasta durar `LOTE_MINIMO`."""
    gc.disable()
    try:
        t0 = time.perf_counter()
        funcion()
        primera = time.perf_counter() - t0
        veces = max(1, math.ceil(LOTE_MINIMO / max(primera, 1e-9)))
        mejor = primera
        for _ in range(REPETICIONES if veces > 1 or primera < 1 else 1):
            t0 = time.perf_counter()
            for _ in range(veces):
                funcion()
            mejor = min(mejor, (time.perf_counter() - t0) / veces)
        return mejor, veces
    finally:
        gc.enable()


def medir():
    filas = []
    for experimento, tamanos in EJES.items():
        for t in tamanos:
            for semilla in range(SEMILLAS):
                instancia = generar(t["k"], t["n"], t["rho"], t["semilla_base"] + semilla, t["prob"])
                for podar in ((False, True) if experimento in CON_PODA else (False,)):
                    r = backtracking(instancia, podar)
                    segundos, veces = cronometrar(lambda: backtracking(instancia, podar))
                    filas.append({
                        "experimento": experimento, "m": instancia.m, "K": instancia.K, "n": instancia.n,
                        "rho": instancia.rho, "prob_regla": round(t["prob"], 4), "semilla": semilla,
                        "configuraciones": instancia.tamano_espacio, "peor_caso": nodos_peor_caso(instancia.k),
                        "podar": podar, "nodos": r.nodos, "segundos": f"{segundos:.7f}", "veces": veces,
                    })
            print(f"  {experimento} {t['k'][0]}^{len(t['k'])} n={t['n']} rho={t['rho']}", flush=True)
    return filas


def leer():
    with open(CSV, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    for f in filas:
        for c in ("m", "K", "n", "rho", "semilla", "configuraciones", "peor_caso", "nodos", "veces"):
            f[c] = int(f[c])
        f["segundos"] = float(f["segundos"])
        f["podar"] = f["podar"] == "True"
    return filas


CLAVE = {"crece_m": "m", "crece_K": "K", "crece_n": "n", "crece_rho": "rho"}


def resumir(filas, experimento, podar):
    """Por tamaño: mediana, mínimo y máximo del tiempo, y medianas de nodos."""
    grupos = {}
    for f in filas:
        if f["experimento"] == experimento and f["podar"] == podar:
            grupos.setdefault(f[CLAVE[experimento]], []).append(f)
    return [{
        "x": x, "n": g[0]["n"], "rho": g[0]["rho"], "N": g[0]["peor_caso"],
        "configuraciones": g[0]["configuraciones"],
        "mediana": statistics.median(h["segundos"] for h in g),
        "minimo": min(h["segundos"] for h in g), "maximo": max(h["segundos"] for h in g),
        "nodos": statistics.median(h["nodos"] for h in g),
    } for x, g in sorted(grupos.items())]


def constante_c(filas):
    """$c$ de $T=c\\,N\\,n$: mediana de $T/(N n)$ en los ejes con $\\rho=30$, sin poda."""
    return statistics.median(f["segundos"] / (f["peor_caso"] * f["n"]) for f in filas
                             if not f["podar"] and f["experimento"] != "crece_rho")


def ajuste_palabra(filas):
    """$a, b$ de $T=N\\,n\\,(a+b\\lceil\\rho/w\\rceil)$ por mínimos cuadrados relativos en el eje de $\\rho$."""
    puntos = [(math.ceil(r["rho"] / W), r["mediana"] / (r["N"] * r["n"])) for r in resumir(filas, "crece_rho", False)]
    # Error relativo: cada punto pesa igual aunque los tiempos vayan de ms a s.
    sxx = sum((d / y) ** 2 for d, y in puntos)
    sx = sum(d / y ** 2 for d, y in puntos)
    s1 = sum(1 / y ** 2 for d, y in puntos)
    sxy = sum(d / y for d, y in puntos)
    sy = sum(1 / y for d, y in puntos)
    det = s1 * sxx - sx * sx
    return (sxx * sy - sx * sxy) / det, (s1 * sxy - sx * sy) / det


def pendiente(resumen, x):
    """Pendiente log-log del tiempo entre el primer y el último tamaño."""
    a, b = resumen[0], resumen[-1]
    return math.log(b["mediana"] / a["mediana"]) / math.log(x(b) / x(a))


def informar(filas):
    c = constante_c(filas)
    a, b = ajuste_palabra(filas)
    print(f"\nMáquina: {platform.processor() or platform.machine()} · Python {platform.python_version()}")
    print(f"c = {c * 1e9:.1f} ns por (nodo · instancia), con rho = {RHO_BASE}")
    print(f"modelo de palabra: a = {a * 1e9:.1f} ns, b = {b * 1e9:.2f} ns por dígito de {W} bits")
    for experimento in EJES:
        print(f"\n{experimento}  ({CLAVE[experimento]})")
        print(f"{'tamaño':>8} {'|C|':>7} {'N':>7} {'T medido':>10} {'T teórico':>10} {'cociente':>8}"
              + ("  T poda   nodos" if experimento in CON_PODA else ""))
        con_poda = {r["x"]: r for r in resumir(filas, experimento, True)}
        for r in resumir(filas, experimento, False):
            teorico = r["N"] * r["n"] * (c if experimento != "crece_rho" else a + b * math.ceil(r["rho"] / W))
            linea = (f"{r['x']:>8} {r['configuraciones']:>7} {r['N']:>7} {r['mediana']:>10.5f} {teorico:>10.5f} "
                     f"{r['mediana'] / teorico:>8.2f}")
            if r["x"] in con_poda:
                linea += f"  {con_poda[r['x']]['mediana']:.5f} {con_poda[r['x']]['nodos']:>7.0f}"
            print(linea)
    sin = {e: resumir(filas, e, False) for e in EJES}
    print("\nPendientes log-log (teoría: 1):")
    print(f"  T frente a N, al crecer m: {pendiente(sin['crece_m'], lambda r: r['N']):.3f}")
    print(f"  T frente a N, al crecer K: {pendiente(sin['crece_K'], lambda r: r['N']):.3f}")
    print(f"  T frente a n:              {pendiente(sin['crece_n'], lambda r: r['n']):.3f}")
    grande = [r for r in sin["crece_rho"] if r["rho"] >= 10_000]
    print(f"  T frente a rho (rho >= 10 000): {pendiente(grande, lambda r: r['rho']):.3f}")
    print(f"  T frente a rho (rho <= 300):    {pendiente([r for r in sin['crece_rho'] if r['rho'] <= 300], lambda r: r['rho']):.3f}")
    # Con poda: el tiempo por nodo visitado debe ser el mismo c·n.
    por_nodo = [f["segundos"] / (f["nodos"] * f["n"]) for f in filas if f["podar"]]
    print(f"\nCon poda, T / (nodos visitados · n): mediana {statistics.median(por_nodo) * 1e9:.1f} ns "
          f"(sin poda: {c * 1e9:.1f} ns)")


def dibujar(filas):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    AZUL, NARANJA, GRIS, TINTA, TINTA_2, REJILLA = "#2a78d6", "#eb6834", "#9a9893", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "mathtext.fontset": "stix"})
    fig, ejes = plt.subplots(2, 2, figsize=(8.5, 6.6), dpi=200)
    fig.patch.set_facecolor("white")
    c = constante_c(filas)
    a, b = ajuste_palabra(filas)

    paneles = [
        ("crece_m", "Número de categorías $m$ ($K=4$, $n=150$, $\\rho=30$)", False),
        ("crece_K", "Opciones por categoría $K$ ($m=5$, $n=150$, $\\rho=30$)", False),
        ("crece_n", "Instancias de prueba $n$ ($m=5$, $K=4$, $\\rho=30$)", True),
        ("crece_rho", "Universo de reglas $\\rho$ ($m=5$, $K=4$, $n=150$)", True),
    ]
    for ax, (experimento, etiqueta, x_log) in zip(ejes.flat, paneles):
        sin = resumir(filas, experimento, False)
        x = [r["x"] for r in sin]
        if experimento == "crece_rho":
            xs = sorted(set(x) | {round(30 * 10 ** (i / 8)) for i in range(0, 29)})
            teoria = [N_BASE * sin[0]["N"] * (a + b * math.ceil(v / W)) for v in xs]
        else:
            xs, teoria = x, [c * r["N"] * r["n"] for r in sin]
        # La teoría va encima y punteada: donde coincide con lo medido se ve sobre la línea azul.
        ax.plot(xs, teoria, color=TINTA_2, lw=1.2, ls=(0, (3, 2)), zorder=4,
                label="Teoría: $c\\,N\\,n$; en $\\rho$, $N\\,n\\,(a+b\\lceil\\rho/w\\rceil)$")
        ax.fill_between(x, [r["minimo"] for r in sin], [r["maximo"] for r in sin], color=AZUL, alpha=0.15, lw=0)
        ax.plot(x, [r["mediana"] for r in sin], color=AZUL, lw=2, marker="o", ms=4,
                label="Medido sin poda: árbol completo", zorder=3)
        if experimento in CON_PODA:
            con = resumir(filas, experimento, True)
            ax.fill_between(x, [r["minimo"] for r in con], [r["maximo"] for r in con], color=NARANJA, alpha=0.15, lw=0)
            ax.plot(x, [r["mediana"] for r in con], color=NARANJA, lw=2, marker="s", ms=4,
                    label="Medido con poda", zorder=2)
        ax.set_yscale("log")
        if x_log:
            ax.set_xscale("log")
            ax.minorticks_off()
            marcas = x if experimento == "crece_n" else [v for v in x if v == 30 or str(v)[0] == "1"]
            ax.set_xticks(marcas, [f"{v:,}".replace(",", " ") for v in marcas])
        else:
            ax.set_xticks(x)
        ax.set_xlabel(etiqueta, color=TINTA)
        ax.grid(axis="y", which="major", color=REJILLA, lw=1)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(TINTA_2)
        ax.tick_params(colors=TINTA_2)
    for ax in ejes[:, 0]:
        ax.set_ylabel("Tiempo (s, escala log.)", color=TINTA)
    manijas, etiquetas = ejes[0, 0].get_legend_handles_labels()
    orden = [1, 2, 0]  # medido sin poda, con poda, teoría
    fig.legend([manijas[i] for i in orden], [etiquetas[i] for i in orden], loc="lower center", ncol=3,
               frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.5)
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
