"""Compara el recocido simulado con la búsqueda local y el exacto, sobre el simulador y con semillas fijas.

Las dos heurísticas reciben el mismo presupuesto de E configuraciones distintas evaluadas, que es
lo que cuesta en el oráculo real (repetir una sale de la caché). La búsqueda local lo gasta en
reinicios desde configuraciones al azar y se corta cuando pediría una más; el recocido, en un
solo recorrido.

0. Calibración: 40 instancias (semilla 999, distinta de las demás) y una rejilla de temperaturas.
1. Instancia base: 100 semillas por cada E.
2. Caso general: 300 instancias al azar con 4 a 8 categorías, una semilla por instancia y por E.
3. Contraejemplo generalizado: 100 semillas desde la configuración trampa, para varios m y E.

Uso, desde la raíz del repo:

    python experimentos/comparar_recocido.py

Salida: experimentos/resultados/recocido_vs_local.csv, experimentos/resultados/recocido_calibracion.csv,
figuras/recocido_contraejemplo.png (si hay matplotlib) y un resumen en pantalla.
"""
import csv
import random
import statistics
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from simulador.exacto import backtracking  # noqa: E402
import simulador.heuristica as heuristica  # noqa: E402
from simulador.heuristica import busqueda_local  # noqa: E402
from simulador.instancias import contraejemplo  # noqa: E402
from simulador.modelo import generar, instancia_base  # noqa: E402
from simulador.recocido import recocido  # noqa: E402

RESULTADOS = RAIZ / "experimentos" / "resultados"
CSV = RESULTADOS / "recocido_vs_local.csv"
CSV_CALIBRACION = RESULTADOS / "recocido_calibracion.csv"
FIGURA = RAIZ / "figuras" / "recocido_contraejemplo.png"

SEMILLAS = 100
CUANTAS = 300
PRESUPUESTOS = (15, 30, 60)
PRESUPUESTOS_TRAMPA = (10, 30, 100)
MS_TRAMPA = (2, 3, 4, 5, 6, 8, 10)
TEMPERATURAS = ((0.5, 0.05), (1, 0.1), (2, 0.1), (2, 0.5), (4, 0.1), (4, 0.5), (8, 0.1), (8, 0.5))


class _Agotado(Exception):
    pass


def local_con_reinicios(instancia, semilla, evaluaciones):
    """Búsqueda local desde inicios al azar hasta gastar `evaluaciones` configuraciones distintas.

    Devuelve `(aciertos, distintas usadas, reinicios)`. Se intercepta la función objetivo de
    `simulador.heuristica` para contar las distintas y cortar justo antes de pedir una de más.
    Como la búsqueda local solo cambia de opción si mejora, su valor es el máximo de lo evaluado.
    """
    azar = random.Random(semilla)
    vistos = {}
    original = heuristica.aciertos_parcial

    def contando(inst, config):
        config = tuple(config)
        if config not in vistos:
            if len(vistos) == evaluaciones:
                raise _Agotado
            vistos[config] = original(inst, config)
        return vistos[config]

    heuristica.aciertos_parcial = contando
    reinicios = 0
    try:
        while True:
            inicio = tuple(azar.randrange(kj) for kj in instancia.k)
            reinicios += 1
            busqueda_local(instancia, inicio, max_pasadas=instancia.m * max(instancia.k))
            if len(vistos) == instancia.tamano_espacio:
                break
    except _Agotado:
        pass
    finally:
        heuristica.aciertos_parcial = original
    return max(vistos.values()), len(vistos), reinicios


def al_azar(azar):
    k = tuple(azar.randint(2, 5) for _ in range(azar.randint(4, 8)))
    return generar(k, azar.randint(50, 150), azar.randint(15, 30), azar.randrange(10**6),
                   prob_regla=azar.choice((0.1, 0.2, 0.3)), reglas_por_instancia=(2, 3))


def fila(experimento, instancia, semilla, metodo, presupuesto, valor, optimo, distintas, pasos="", reinicios="",
         nodos=""):
    return {"experimento": experimento, "semilla": semilla, "m": instancia.m, "K": instancia.K,
            "n": instancia.n, "configuraciones": instancia.tamano_espacio, "metodo": metodo,
            "presupuesto": presupuesto, "aciertos": valor, "optimo": optimo,
            "razon": round(valor / optimo, 4) if optimo else 1.0, "distintas": distintas,
            "pasos": pasos, "reinicios": reinicios, "nodos_exacto": nodos}


def calibrar():
    azar = random.Random(999)
    instancias = [al_azar(azar) for _ in range(40)]
    optimos = [backtracking(i).aciertos for i in instancias]
    filas = []
    for presupuesto in (30, 60):
        for t_inicial, t_final in TEMPERATURAS:
            razones, exactas = [], 0
            for s, (instancia, optimo) in enumerate(zip(instancias, optimos)):
                r = recocido(instancia, s, presupuesto, t_inicial=t_inicial, t_final=t_final)
                razones.append(r.aciertos / optimo)
                exactas += r.aciertos == optimo
            filas.append({"presupuesto": presupuesto, "t_inicial": t_inicial, "t_final": t_final,
                          "razon_media": round(statistics.mean(razones), 4),
                          "razon_minima": round(min(razones), 4), "optimo_en": exactas,
                          "instancias": len(instancias)})
    return filas


def main():
    filas = []

    base = instancia_base()
    exacto = backtracking(base)
    for presupuesto in PRESUPUESTOS:
        for s in range(SEMILLAS):
            r = recocido(base, s, presupuesto)
            filas.append(fila("base", base, s, "recocido", presupuesto, r.aciertos, exacto.aciertos,
                              r.evaluaciones, r.pasos, r.reinicios, exacto.nodos))
            valor, usadas, reinicios = local_con_reinicios(base, s, presupuesto)
            filas.append(fila("base", base, s, "local_reinicios", presupuesto, valor, exacto.aciertos,
                              usadas, reinicios=reinicios, nodos=exacto.nodos))

    azar = random.Random(2026)
    for semilla in range(CUANTAS):
        instancia = al_azar(azar)
        exacto = backtracking(instancia)
        for presupuesto in PRESUPUESTOS:
            r = recocido(instancia, semilla, presupuesto)
            filas.append(fila("varias_reglas", instancia, semilla, "recocido", presupuesto, r.aciertos,
                              exacto.aciertos, r.evaluaciones, r.pasos, r.reinicios, exacto.nodos))
            valor, usadas, reinicios = local_con_reinicios(instancia, semilla, presupuesto)
            filas.append(fila("varias_reglas", instancia, semilla, "local_reinicios", presupuesto, valor,
                              exacto.aciertos, usadas, reinicios=reinicios, nodos=exacto.nodos))

    for q in (10, 100):
        for m in MS_TRAMPA:
            instancia = contraejemplo(q, m)
            trampa = (0,) * m
            local = busqueda_local(instancia, trampa)
            # Desde la trampa, una pasada ve la trampa y sus m vecinos: m + 1 configuraciones distintas.
            filas.append(fila("contraejemplo", instancia, f"q={q},m={m}", "local_desde_trampa", "",
                              local.aciertos, q, m + 1))
            for presupuesto in PRESUPUESTOS_TRAMPA:
                for s in range(SEMILLAS):
                    r = recocido(instancia, s, presupuesto, inicial=trampa)
                    filas.append(fila("contraejemplo", instancia, f"q={q},m={m},s={s}", "recocido_desde_trampa",
                                      presupuesto, r.aciertos, q, r.evaluaciones, r.pasos, r.reinicios))
                    # Control: con inicios al azar la búsqueda local no depende de caer en la trampa.
                    valor, usadas, reinicios = local_con_reinicios(instancia, s, presupuesto)
                    filas.append(fila("contraejemplo", instancia, f"q={q},m={m},s={s}", "local_reinicios",
                                      presupuesto, valor, q, usadas, reinicios=reinicios))

    RESULTADOS.mkdir(parents=True, exist_ok=True)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)
    calibracion = calibrar()
    with open(CSV_CALIBRACION, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(calibracion[0]))
        escritor.writeheader()
        escritor.writerows(calibracion)
    print("datos:", CSV, "y", CSV_CALIBRACION, "\n")

    print("Calibración (40 instancias, semilla 999): razón media / óptimo en")
    for c in calibracion:
        print(f"  E={c['presupuesto']:>3} T={c['t_inicial']:>3} → {c['t_final']:<4}: "
              f"{c['razon_media']:.3f} / {c['optimo_en']}")

    def resumen(experimento, metodo, presupuesto):
        g = [x for x in filas if x["experimento"] == experimento and x["metodo"] == metodo
             and x["presupuesto"] == presupuesto]
        razones = [x["razon"] for x in g]
        exactas = sum(x["aciertos"] == x["optimo"] for x in g)
        texto = (f"{experimento:>14} {metodo:>16} E={presupuesto:>4}: razón mín {min(razones):.3f}, "
                 f"media {statistics.mean(razones):.3f}; óptimo en {exactas}/{len(g)} "
                 f"({100 * exactas / len(g):.0f} %)")
        campo = "pasos" if metodo == "recocido" else "reinicios"
        texto += f"; {campo} mediana {statistics.median(x[campo] for x in g):.0f}"
        return texto

    print()
    for experimento in ("base", "varias_reglas"):
        for presupuesto in PRESUPUESTOS:
            for metodo in ("recocido", "local_reinicios"):
                print(resumen(experimento, metodo, presupuesto))
    nodos = [x["nodos_exacto"] for x in filas if x["experimento"] == "varias_reglas" and x["metodo"] == "recocido"
             and x["presupuesto"] == PRESUPUESTOS[0]]
    tamanos = [x["configuraciones"] for x in filas if x["experimento"] == "varias_reglas"
               and x["metodo"] == "recocido" and x["presupuesto"] == PRESUPUESTOS[0]]
    print(f"{'':>14} exacto: nodos mediana {statistics.median(nodos):.0f}; |C| mediana "
          f"{statistics.median(tamanos):.0f} (de {min(tamanos)} a {max(tamanos)})")

    print("\nContraejemplo: fracción de semillas que llegan al óptimo con E configuraciones distintas")
    print("(el espacio tiene 2^m; la búsqueda local desde la trampa se queda siempre en 1/q).")
    print("Recocido desde la trampa | búsqueda local con reinicios al azar:")
    escapes = {}
    for q in (10, 100):
        for m in MS_TRAMPA:
            partes = []
            for presupuesto in PRESUPUESTOS_TRAMPA:
                for metodo in ("recocido_desde_trampa", "local_reinicios"):
                    g = [x for x in filas if x["experimento"] == "contraejemplo" and x["metodo"] == metodo
                         and x["presupuesto"] == presupuesto and x["semilla"].startswith(f"q={q},m={m},")]
                    escapes[(q, m, presupuesto, metodo)] = sum(x["aciertos"] == q for x in g) / len(g)
                partes.append(f"E={presupuesto}: {escapes[(q, m, presupuesto, 'recocido_desde_trampa')]:.2f}"
                              f" | {escapes[(q, m, presupuesto, 'local_reinicios')]:.2f}")
            print(f"  q={q:>3} m={m:>2}: " + ", ".join(partes))

    try:
        dibujar(escapes)
    except ImportError:
        print("\n(sin matplotlib: no se dibuja la figura)")


def dibujar(escapes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    COLORES = {10: "#2a78d6", 30: "#eb6834", 100: "#1f9e6e"}
    TINTA, TINTA_2, REJILLA = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "mathtext.fontset": "stix"})
    fig, ax = plt.subplots(figsize=(8.5, 3.9), dpi=200)
    fig.patch.set_facecolor("white")
    ms = MS_TRAMPA
    for presupuesto in PRESUPUESTOS_TRAMPA:
        ax.plot(ms, [escapes[(10, m, presupuesto, "recocido_desde_trampa")] for m in ms], marker="o", ms=4, lw=2,
                color=COLORES[presupuesto], label=f"Recocido desde la trampa, $E={presupuesto}$")
        ax.plot(ms, [escapes[(10, m, presupuesto, "local_reinicios")] for m in ms], marker="s", ms=3.5, lw=1.5,
                ls="--", color=COLORES[presupuesto], label=f"Local con reinicios, $E={presupuesto}$")
    ax.plot(ms, [0] * len(ms), color="#9a9893", lw=1.5, ls=":", label="Local desde la trampa (cualquier $E$)")
    ax.set_xlabel("Categorías $m$ del contraejemplo ($q=10$; el espacio tiene $2^m$ configuraciones)", color=TINTA)
    ax.set_ylabel("Fracción de semillas que\nllegan al óptimo", color=TINTA)
    ax.set_xticks(ms)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", color=REJILLA, lw=1)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(TINTA_2)
    ax.tick_params(colors=TINTA_2)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    FIGURA.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURA, facecolor="white")
    print("\nfigura:", FIGURA)


if __name__ == "__main__":
    main()
