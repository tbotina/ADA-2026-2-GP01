"""Parte 2: qué algoritmo aprovecha mejor un mismo presupuesto B (enunciado, §2.4.3).

Compara el reparto uniforme, UCB1 y la eliminación sucesiva (versión de presupuesto fijo).

Sobre la instancia base (|C| = 144, con ruido ε = δ = 0.05), para varios B y 100 semillas por B,
mide con qué frecuencia cada algoritmo identifica c* y su arrepentimiento simple promedio
p_{c*} − p_{ĉ}. Se calculan además las cotas de error del reparto uniforme (Prop. 2.4.1) y de la
eliminación sucesiva (Teorema 2.4.1, Karnin et al., 2013). La eliminación sucesiva solo corre si
B alcanza para n0 = 1 (976 consultas con |C| = 144).

Uso, desde la raíz del repo (requiere matplotlib para la figura):

    python experimentos/comparar_presupuesto.py

Salida: experimentos/resultados/presupuesto.csv y figuras/presupuesto.png.
"""
import csv
import statistics
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from simulador.modelo import configuraciones, instancia_base  # noqa: E402
from simulador.ruidoso import (OraculoRuidoso, cota_karnin, cota_uniforme, eliminacion_sucesiva,  # noqa: E402
                               n0_para_presupuesto, reparto_uniforme, ucb1)

CSV = RAIZ / "experimentos" / "resultados" / "presupuesto.csv"
FIGURA = RAIZ / "figuras" / "presupuesto.png"
EPSILON = DELTA = 0.05
SEMILLAS = 100
POR_BRAZO = (1, 2, 5, 10, 20, 50, 100, 200)  # B = |C| · m
ALGORITMOS = {"uniforme": lambda o, b, s: reparto_uniforme(o, b), "ucb1": lambda o, b, s: ucb1(o, b),
              "eliminacion": lambda o, b, s: eliminacion_sucesiva(o, b, semilla=s)}


def main():
    instancia = instancia_base()
    brazos = list(configuraciones(instancia))
    referencia = OraculoRuidoso(instancia, 0, 0, EPSILON, DELTA)
    p = {c: referencia.p(c) for c in brazos}
    mejor = max(brazos, key=p.get)
    brechas = sorted((p[mejor] - p[c] for c in brazos if c != mejor))
    print(f"|C| = {len(brazos)}; p_c* = {p[mejor]:.4f}; brecha mínima Δ = {brechas[0]:.4f}")

    filas = []
    for m in POR_BRAZO:
        B = m * len(brazos)
        cota_u, cota_k = cota_uniforme(brechas, B), cota_karnin(brechas, B)
        for nombre, algoritmo in ALGORITMOS.items():
            if nombre == "eliminacion" and n0_para_presupuesto(len(brazos), B, instancia.n) is None:
                print(f"B = {B:>5} {nombre:>8}: no alcanza ni con n0 = 1")
                continue
            t0 = time.perf_counter()
            for semilla in range(SEMILLAS):
                r = algoritmo(OraculoRuidoso(instancia, B, semilla, EPSILON, DELTA), brazos, semilla)
                filas.append({"B": B, "algoritmo": nombre, "semilla": semilla, "acierta": int(r.elegida == mejor),
                              "arrepentimiento": round(p[mejor] - p[r.elegida], 6), "consultas": r.consultas,
                              "cota_error_uniforme": round(cota_u, 6), "cota_error_karnin": round(cota_k, 6)})
            print(f"B = {B:>5} {nombre:>8}: {time.perf_counter() - t0:.1f} s")

    CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)
    print("\ndatos:", CSV)

    resumen = {}
    print(f"\n{'B':>6} {'algoritmo':>11} {'identifica c*':>14} {'arrep. medio':>13} {'cota unif.':>11} {'cota Karnin':>12}")
    for B in sorted({f["B"] for f in filas}):
        for nombre in ALGORITMOS:
            g = [f for f in filas if f["B"] == B and f["algoritmo"] == nombre]
            if not g:
                continue
            frecuencia = statistics.mean(f["acierta"] for f in g)
            arrep = statistics.mean(f["arrepentimiento"] for f in g)
            resumen[(B, nombre)] = (frecuencia, arrep, g[0]["cota_error_uniforme"], g[0]["cota_error_karnin"])
            print(f"{B:>6} {nombre:>11} {frecuencia:>13.0%} {arrep:>13.4f} {g[0]['cota_error_uniforme']:>11.3f} "
                  f"{g[0]['cota_error_karnin']:>12.3f}")
    dibujar(resumen)
    print("figura:", FIGURA)


def dibujar(resumen):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    COLORES = {"uniforme": "#2a78d6", "ucb1": "#eb6834", "eliminacion": "#1f9e6e"}
    NOMBRES = {"uniforme": "Reparto uniforme", "ucb1": "UCB1", "eliminacion": "Eliminación sucesiva"}
    TINTA, TINTA_2, REJILLA = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
    fig, (izq, der) = plt.subplots(1, 2, figsize=(8.5, 3.9), dpi=200)
    fig.patch.set_facecolor("white")
    presupuestos = sorted({B for B, _ in resumen})
    for nombre in ALGORITMOS:
        xs = [B for B in presupuestos if (B, nombre) in resumen]
        izq.plot(xs, [resumen[(B, nombre)][0] for B in xs], marker="o", ms=4, lw=2,
                 color=COLORES[nombre], label=NOMBRES[nombre])
        der.plot(xs, [resumen[(B, nombre)][1] for B in xs], marker="o", ms=4, lw=2,
                 color=COLORES[nombre])
    izq.plot(presupuestos, [1 - resumen[(B, "uniforme")][2] for B in presupuestos], color="#9a9893", lw=1.5, ls="--",
             label="Uniforme: garantía de Hoeffding")
    izq.plot(presupuestos, [1 - resumen[(B, "uniforme")][3] for B in presupuestos], color="#9a9893", lw=1.5, ls=":",
             label="Eliminación: garantía de Karnin et al.")
    izq.set_ylabel("Frecuencia con que se identifica $c^*$", color=TINTA)
    der.set_ylabel("Arrepentimiento simple promedio", color=TINTA)
    izq.set_ylim(-0.02, 1.02)
    for ax in (izq, der):
        ax.set_xscale("log")
        ax.set_xticks(presupuestos, [str(B) for B in presupuestos])
        ax.minorticks_off()
        ax.set_xlabel("Presupuesto $B$ (consultas, escala log.)", color=TINTA)
        ax.grid(axis="y", color=REJILLA, lw=1)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(TINTA_2)
        ax.tick_params(colors=TINTA_2, labelsize=9)
    manijas, etiquetas = izq.get_legend_handles_labels()
    fig.legend(manijas, etiquetas, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(FIGURA, facecolor="white")


if __name__ == "__main__":
    main()
