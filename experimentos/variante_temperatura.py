"""Variante de temperatura (enunciado, §2.5): la temperatura como sexta categoría con 3 niveles.

Mide tres cosas:

1. Rondas, factibilidad y consumo de la eliminación sucesiva con y sin temperatura, en el simulador
   (|C| = 144 y 432, n = 150) y en el oráculo real (|C| = 243 y 729, n = 100).
2. El efecto sobre el backtracking de la Parte 1: nodos, podas y óptimo en 30 instancias generadas
   con los parámetros de la base (semillas 0 a 29), antes y después de agregar la temperatura
   (semillas 1000 a 1029, distintas de las de la instancia).
3. El efecto sobre la Parte 2: con el mismo número de consultas por configuración, con qué
   frecuencia el reparto uniforme y la eliminación sucesiva identifican c* en 144 y en 432
   configuraciones (100 semillas, ruido ε = δ = 0.05).

Uso, desde la raíz del repo (solo biblioteca estándar):

    python experimentos/variante_temperatura.py

Salida: experimentos/resultados/temperatura_rondas.csv, temperatura_backtracking.csv y
temperatura_identificacion.csv.
"""
import csv
import statistics
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from simulador.exacto import backtracking, nodos_peor_caso  # noqa: E402
from simulador.modelo import (K_BASE, N_BASE, RHO_BASE, con_temperatura, configuraciones, generar,  # noqa: E402
                              instancia_base)
from simulador.ruidoso import (OraculoRuidoso, consumo, cota_karnin, cota_uniforme, eliminacion_sucesiva,  # noqa: E402
                               factible, reparto_uniforme, rondas)

RESULTADOS = RAIZ / "experimentos" / "resultados"
SEMILLAS_BT = 30
SEMILLA_TEMPERATURA = 1000  # desplazamiento de la semilla de la temperatura en la parte 2
SEMILLAS = 100
EPSILON = DELTA = 0.05
POR_BRAZO = (10, 20, 50, 100)


def escribir(nombre, filas):
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    with open(RESULTADOS / nombre, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def parte_rondas():
    casos = [("simulador", 144, 150), ("simulador con temperatura", 432, 150),
             ("oráculo real", 243, 100), ("oráculo real con temperatura", 729, 100)]
    filas = []
    print("1. Eliminación sucesiva con n0 = 1")
    for nombre, tamano, n in casos:
        plan = rondas(tamano, 1, n)
        R = len(plan)
        print(f"  {nombre}: |C| = {tamano}, n = {n}, R = {R}, n0·2^(R-1) = {2 ** (R - 1)} "
              f"({'factible' if factible(tamano, 1, n) else 'no factible: se recorta a n'}), "
              f"consumo = {consumo(tamano, 1, n)}, cota |C|·R = {tamano * R}, exhaustiva = {tamano * n}")
        for x in plan:
            filas.append({"caso": nombre, "C": tamano, "n": n, "r": x.r, "configuraciones": x.configuraciones,
                          "instancias": x.instancias, "consultas": x.consultas,
                          "recortada": int(x.instancias < 2 ** x.r)})
    escribir("temperatura_rondas.csv", filas)


def parte_backtracking():
    filas = []
    for semilla in range(SEMILLAS_BT):
        base = generar(K_BASE, N_BASE, RHO_BASE, semilla)
        # La temperatura usa otra semilla: con la misma de `generar`, sus 3 opciones copiarían las 3
        # primeras de la categoría 1 (ambas salen del mismo flujo de números al azar).
        temperatura = con_temperatura(base, SEMILLA_TEMPERATURA + semilla)
        for variante, instancia in (("sin temperatura", base), ("con temperatura", temperatura)):
            t0 = time.perf_counter()
            r = backtracking(instancia)
            filas.append({"semilla": semilla, "variante": variante, "C": instancia.tamano_espacio,
                          "aciertos": r.aciertos, "nodos": r.nodos, "podas": r.podas,
                          "peor_caso": nodos_peor_caso(instancia.k),
                          "milisegundos": round(1000 * (time.perf_counter() - t0), 3)})
    escribir("temperatura_backtracking.csv", filas)

    print("\n2. Backtracking con poda (30 instancias con los parámetros de la base)")
    print(f"  {'variante':>16} {'|C|':>4} {'peor caso':>9} {'nodos (mediana)':>16} {'nodos (máx.)':>12} "
          f"{'fracción':>9} {'óptimo (mediana)':>17} {'ms (mediana)':>12}")
    for variante in ("sin temperatura", "con temperatura"):
        g = [f for f in filas if f["variante"] == variante]
        nodos = [f["nodos"] for f in g]
        print(f"  {variante:>16} {g[0]['C']:>4} {g[0]['peor_caso']:>9} {statistics.median(nodos):>16} "
              f"{max(nodos):>12} {statistics.median(nodos) / g[0]['peor_caso']:>9.2f} "
              f"{statistics.median(f['aciertos'] for f in g):>17} "
              f"{statistics.median(f['milisegundos'] for f in g):>12.2f}")
    razones = [c["nodos"] / s["nodos"] for s, c in zip(filas[0::2], filas[1::2])]
    mejora = [c["aciertos"] - s["aciertos"] for s, c in zip(filas[0::2], filas[1::2])]
    print(f"  nodos con / sin temperatura: mediana {statistics.median(razones):.2f}, "
          f"rango {min(razones):.2f}–{max(razones):.2f}")
    print(f"  aciertos que gana el óptimo: mediana {statistics.median(mejora)}, rango {min(mejora)}–{max(mejora)}")


def parte_identificacion():
    base = instancia_base()
    espacios = {"144 (sin temperatura)": base, "432 (con temperatura)": con_temperatura(base, semilla=1)}
    filas = []
    print("\n3. Identificación de c* con el mismo número de consultas por configuración")
    print(f"  {'espacio':>22} {'m':>4} {'B':>6} {'uniforme':>9} {'eliminación':>12} "
          f"{'cota unif.':>11} {'cota Karnin':>12}")
    for nombre, instancia in espacios.items():
        brazos = list(configuraciones(instancia))
        referencia = OraculoRuidoso(instancia, 0, 0, EPSILON, DELTA)
        p = {c: referencia.p(c) for c in brazos}
        mejor = max(brazos, key=p.get)
        brechas = [p[mejor] - p[c] for c in brazos if c != mejor]
        assert min(brechas) > 0, "c* debe ser único"
        for m in POR_BRAZO:
            B = m * len(brazos)
            aciertos = {}
            for algoritmo, correr in (("uniforme", lambda o, s: reparto_uniforme(o, brazos)),
                                      ("eliminacion", lambda o, s: eliminacion_sucesiva(o, brazos, semilla=s))):
                resultados = [correr(OraculoRuidoso(instancia, B, s, EPSILON, DELTA), s) for s in range(SEMILLAS)]
                aciertos[algoritmo] = statistics.mean(int(r.elegida == mejor) for r in resultados)
                filas.append({"espacio": nombre, "C": len(brazos), "por_brazo": m, "B": B, "algoritmo": algoritmo,
                              "identifica": aciertos[algoritmo],
                              "arrepentimiento": round(statistics.mean(p[mejor] - p[r.elegida] for r in resultados), 6),
                              "p_mejor": round(p[mejor], 6), "brecha_minima": round(min(brechas), 6),
                              "cota_uniforme": round(cota_uniforme(brechas, B), 6),
                              "cota_karnin": round(cota_karnin(brechas, B), 6)})
            print(f"  {nombre:>22} {m:>4} {B:>6} {aciertos['uniforme']:>9.0%} {aciertos['eliminacion']:>12.0%} "
                  f"{filas[-1]['cota_uniforme']:>11.3f} {filas[-1]['cota_karnin']:>12.3f}")
        print(f"  {nombre}: c* = {mejor}, p_c* = {p[mejor]:.3f}, brecha mínima = {min(brechas):.3f}")
    escribir("temperatura_identificacion.csv", filas)


if __name__ == "__main__":
    parte_rondas()
    parte_backtracking()
    parte_identificacion()
    print("\ndatos:", RESULTADOS)
