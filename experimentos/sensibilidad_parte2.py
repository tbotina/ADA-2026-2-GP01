"""Parte 2: cuánto dependen las frecuencias de identificación del orden de la lista y del muestreo.

`comparar_presupuesto.py` compara los tres algoritmos con dos elecciones que no son del algoritmo:

1. **Orden de la lista.** Los tres desempatan a favor de la primera configuración de la lista, y
   c* = (3,1,1,0,0) está en el índice 124 de 144 (desde 0; es la 125). Aquí se repite la comparación
   con la lista en orden original, invertida (c* en el índice 19) y al azar (una permutación por semilla).
2. **Muestreo.** El reparto uniforme y UCB1 consultan cada configuración en instancias al azar,
   con reemplazo e independientes entre configuraciones; la eliminación sucesiva evalúa a todas las
   sobrevivientes de una ronda en las mismas instancias, sin reemplazo. Para separar el efecto del
   algoritmo del efecto del muestreo se agregan dos controles: el reparto uniforme con instancias
   comunes sin reemplazo, y la eliminación sucesiva con instancias independientes con reemplazo.

Instancia base, ruido ε = δ = 0.05, 100 semillas por caso. Los algoritmos de `simulador/ruidoso.py`
no cambian: los controles se definen aquí.

Uso, desde la raíz del repo (solo biblioteca estándar; unos 6 min):

    python experimentos/sensibilidad_parte2.py

Salida: experimentos/resultados/sensibilidad_parte2.csv.
"""
import csv
import random
import statistics
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from simulador.modelo import configuraciones, instancia_base  # noqa: E402
from simulador.ruidoso import (OraculoRuidoso, Resultado, eliminacion_sucesiva, mejor_estimada,  # noqa: E402
                               n0_para_presupuesto, reparto_uniforme, rondas, ucb1)

CSV = RAIZ / "experimentos" / "resultados" / "sensibilidad_parte2.csv"
EPSILON = DELTA = 0.05
SEMILLAS = 100
POR_BRAZO = (10, 20, 50, 100)  # B = 144 · m
SEMILLA_ORDEN = 10_000  # la permutación al azar de la semilla s usa SEMILLA_ORDEN + s


def uniforme_comun(oraculo, brazos, semilla):
    """Control: reparto uniforme con las mismas m instancias, sin reemplazo, para todas."""
    m = oraculo.restante // len(brazos)
    if not 1 <= m <= oraculo.n:
        raise ValueError(f"se necesitan entre 1 y {oraculo.n} consultas por configuración; hay {m}")
    indices = random.Random(semilla).sample(range(oraculo.n), m)
    aciertos = [sum(oraculo.consultar_lote(c, indices)) for c in brazos]
    elegida = mejor_estimada(brazos, aciertos, [m] * len(brazos))
    return Resultado(brazos[elegida], [a / m for a in aciertos], m * len(brazos), [m] * len(brazos))


def eliminacion_independiente(oraculo, brazos, semilla):
    """Control: eliminación sucesiva igual, pero cada configuración en sus propias instancias al azar,
    con reemplazo, como el reparto uniforme. Mismo plan de rondas, mismo consumo y mismo desempate."""
    n0 = n0_para_presupuesto(len(brazos), oraculo.restante, oraculo.n)
    if n0 is None:
        raise ValueError(f"con B = {oraculo.restante} no alcanza ni con n0 = 1")
    estimaciones, tiradas = [0.0] * len(brazos), [0] * len(brazos)
    vivas, usadas = list(range(len(brazos))), 0
    for ronda in rondas(len(brazos), n0, oraculo.n):
        for b in vivas:
            estimaciones[b] = sum(oraculo.consultar(brazos[b]) for _ in range(ronda.instancias)) / ronda.instancias
            tiradas[b] += ronda.instancias
        usadas += ronda.consultas
        vivas = sorted(vivas, key=lambda b: (-estimaciones[b], b))[:max(1, len(vivas) // 2)]
    return Resultado(brazos[vivas[0]], estimaciones, usadas, tiradas)


# (algoritmo, muestreo) -> función(oráculo, brazos, semilla)
CASOS = {
    ("uniforme", "independiente"): lambda o, b, s: reparto_uniforme(o, b),
    ("uniforme", "comun"): uniforme_comun,
    ("ucb1", "independiente"): lambda o, b, s: ucb1(o, b),
    ("eliminacion", "comun"): lambda o, b, s: eliminacion_sucesiva(o, b, semilla=s),
    ("eliminacion", "independiente"): eliminacion_independiente,
}
ORDENES = ("original", "invertido", "al azar")


def ordenar(brazos, orden, semilla):
    if orden == "original":
        return list(brazos)
    if orden == "invertido":
        return list(reversed(brazos))
    permutados = list(brazos)
    random.Random(SEMILLA_ORDEN + semilla).shuffle(permutados)
    return permutados


def main():
    instancia = instancia_base()
    brazos = list(configuraciones(instancia))
    referencia = OraculoRuidoso(instancia, 0, 0, EPSILON, DELTA)
    p = {c: referencia.p(c) for c in brazos}
    mejor = max(brazos, key=p.get)
    print(f"c* = {mejor}, posición {brazos.index(mejor)} de {len(brazos)} (desde 0); p_c* = {p[mejor]:.3f}")

    filas = []
    for m in POR_BRAZO:
        B = m * len(brazos)
        for (algoritmo, muestreo), correr in CASOS.items():
            t0 = time.perf_counter()
            for orden in ORDENES:
                for semilla in range(SEMILLAS):
                    lista = ordenar(brazos, orden, semilla)
                    r = correr(OraculoRuidoso(instancia, B, semilla, EPSILON, DELTA), lista, semilla)
                    filas.append({"B": B, "algoritmo": algoritmo, "muestreo": muestreo, "orden": orden,
                                  "posicion_c_estrella": lista.index(mejor), "semilla": semilla,
                                  "acierta": int(r.elegida == mejor),
                                  "arrepentimiento": round(p[mejor] - p[r.elegida], 6)})
            print(f"B = {B:>5} {algoritmo:>11} {muestreo:>13}: {time.perf_counter() - t0:.1f} s", flush=True)

    CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)

    print(f"\nFrecuencia con que se identifica c* ({SEMILLAS} semillas), por orden de la lista")
    print(f"{'B':>6} {'algoritmo':>11} {'muestreo':>13} " + " ".join(f"{o:>10}" for o in ORDENES))
    for B in sorted({f["B"] for f in filas}):
        for algoritmo, muestreo in CASOS:
            celdas = []
            for orden in ORDENES:
                g = [f["acierta"] for f in filas
                     if (f["B"], f["algoritmo"], f["muestreo"], f["orden"]) == (B, algoritmo, muestreo, orden)]
                celdas.append(f"{statistics.mean(g):>10.0%}")
            print(f"{B:>6} {algoritmo:>11} {muestreo:>13} " + " ".join(celdas))
    print("\ndatos:", CSV)


if __name__ == "__main__":
    main()
