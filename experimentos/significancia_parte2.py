"""Parte 2: qué diferencias entre algoritmos de `comparar_presupuesto.py` son significativas.

Lee `experimentos/resultados/presupuesto.csv` (100 semillas por presupuesto) y, para cada $B$,
calcula:

1. **Intervalo de Wilson al 95 %** de la frecuencia con que cada algoritmo identifica c*.
2. **McNemar exacta** sobre la identificación de c*. Es pareada: con la misma semilla los tres
   algoritmos usan el mismo `OraculoRuidoso(instancia, B, semilla, ...)`. Solo cuentan las semillas
   en que acierta uno y el otro no; bajo la hipótesis nula, cada una cae de un lado con
   probabilidad 1/2.
3. **Prueba de signos exacta** sobre el arrepentimiento simple, pareada por semilla. Cuenta en
   cuántas semillas cada algoritmo dejó menos arrepentimiento; los empates no cuentan.

Se comparan UCB1 con el reparto uniforme (todos los $B$) y la eliminación sucesiva con UCB1 (los $B$
en que corre la eliminación sucesiva). Los valores p son bilaterales y por presupuesto, sin
corrección por comparaciones múltiples.

Uso, desde la raíz del repo (solo biblioteca estándar; menos de 1 s):

    python experimentos/significancia_parte2.py

Salida: experimentos/resultados/significancia_parte2.csv.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "experimentos" / "resultados" / "presupuesto.csv"
CSV = RAIZ / "experimentos" / "resultados" / "significancia_parte2.csv"
Z_95 = 1.959964
COMPARACIONES = (("ucb1", "uniforme"), ("eliminacion", "ucb1"))


def wilson(aciertos, total, z=Z_95):
    """Intervalo de Wilson para una proporción: (inferior, superior)."""
    if total == 0:
        raise ValueError("no hay observaciones")
    p = aciertos / total
    centro = (p + z * z / (2 * total)) / (1 + z * z / total)
    radio = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centro - radio), min(1.0, centro + radio)


def binomial_bilateral(a, b):
    """Valor p bilateral exacto de que `a` y `b` salgan de una binomial con p = 1/2."""
    n = a + b
    if n == 0:
        return 1.0
    cola = sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n
    return min(1.0, 2 * cola)


def mcnemar(primero, segundo):
    """McNemar exacta: (semillas en que solo acierta `primero`, solo `segundo`, valor p)."""
    solo_1 = sum(1 for s in primero if primero[s]["acierta"] and not segundo[s]["acierta"])
    solo_2 = sum(1 for s in primero if segundo[s]["acierta"] and not primero[s]["acierta"])
    return solo_1, solo_2, binomial_bilateral(solo_1, solo_2)


def signos(primero, segundo):
    """Prueba de signos: (semillas con menos arrepentimiento en `primero`, en `segundo`, valor p)."""
    menor_1 = sum(1 for s in primero if primero[s]["arrepentimiento"] < segundo[s]["arrepentimiento"])
    menor_2 = sum(1 for s in primero if segundo[s]["arrepentimiento"] < primero[s]["arrepentimiento"])
    return menor_1, menor_2, binomial_bilateral(menor_1, menor_2)


def leer(ruta=ENTRADA):
    """{(B, algoritmo): {semilla: {"acierta": 0/1, "arrepentimiento": float}}}."""
    datos = defaultdict(dict)
    with open(ruta, encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            datos[(int(fila["B"]), fila["algoritmo"])][int(fila["semilla"])] = {
                "acierta": int(fila["acierta"]), "arrepentimiento": float(fila["arrepentimiento"])}
    return datos


def analizar(datos):
    filas = []
    for B in sorted({b for b, _ in datos}):
        for primero, segundo in COMPARACIONES:
            if (B, primero) not in datos or (B, segundo) not in datos:
                continue
            a, b = datos[(B, primero)], datos[(B, segundo)]
            if set(a) != set(b):
                raise ValueError(f"B={B}: {primero} y {segundo} no tienen las mismas semillas")
            k_a, k_b = (sum(v["acierta"] for v in d.values()) for d in (a, b))
            (lo_a, hi_a), (lo_b, hi_b) = wilson(k_a, len(a)), wilson(k_b, len(b))
            solo_a, solo_b, p_mc = mcnemar(a, b)
            menor_a, menor_b, p_sg = signos(a, b)
            filas.append({
                "B": B, "comparacion": f"{primero} frente a {segundo}", "semillas": len(a),
                "acierta_1": k_a / len(a), "wilson_1": f"[{lo_a:.2f}, {hi_a:.2f}]",
                "acierta_2": k_b / len(b), "wilson_2": f"[{lo_b:.2f}, {hi_b:.2f}]",
                "solo_acierta_1": solo_a, "solo_acierta_2": solo_b, "p_mcnemar": float(f"{p_mc:.3g}"),
                "menos_arrepentimiento_1": menor_a, "menos_arrepentimiento_2": menor_b,
                "p_signos": float(f"{p_sg:.3g}"),
            })
    return filas


def main():
    filas = analizar(leer())
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)
    print(f"{'B':>6}  {'comparación':<26} {'acierta':>13}  {'McNemar':>14}  {'signos (arrep.)':>18}")
    for f in filas:
        print(f"{f['B']:>6}  {f['comparacion']:<26} {f['acierta_1']:>5.0%} / {f['acierta_2']:<5.0%}"
              f"  {f['solo_acierta_1']:>2}/{f['solo_acierta_2']:<2} p={f['p_mcnemar']:<8.2g}"
              f"  {f['menos_arrepentimiento_1']:>2}/{f['menos_arrepentimiento_2']:<2} p={f['p_signos']:.2g}")
    print(f"\nCSV: {CSV.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
