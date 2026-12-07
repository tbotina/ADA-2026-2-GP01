"""
recocido.py — recocido simulado sobre el modelo común: variante de la búsqueda local (Parte 1, §2.5).

    from simulador.modelo import instancia_base
    from simulador.recocido import recocido

    r = recocido(instancia_base(), semilla=0, evaluaciones=60)
    r.aciertos, r.config, r.evaluaciones, r.pasos, r.peores_aceptados

Usa la misma vecindad que la búsqueda local (cambiar la opción de una sola categoría), pero
acepta un vecino que empeora en $\\Delta < 0$ aciertos con probabilidad $e^{\\Delta / T}$ (criterio
de Metropolis). Así puede salir de la trampa del contraejemplo 2.1, donde la búsqueda local se
detiene.

El presupuesto $E$ cuenta configuraciones **distintas** evaluadas: volver a una ya vista no
cuesta nada, igual que en el oráculo real, donde sale de la caché. La temperatura baja de forma
geométrica de `t_inicial` a `t_final` según la fracción de $E$ ya gastada. Cada paso propone un
vecino y lo evalúa a lo sumo una vez en $O(n\\rho)$; con a lo sumo $P$ pasos,
$T(P, n, \\rho) = O(P \\cdot n \\cdot \\rho)$, con $E \\le P \\le$ `max_pasos`.

`recocido_sobre` recibe la función objetivo en lugar de la instancia, para usarlo también con el
oráculo real (`busqueda/consultas.py`).
"""

import math
import random
from collections import namedtuple

from simulador.modelo import aciertos

Resultado = namedtuple("Resultado", "aciertos config evaluaciones pasos peores_aceptados reinicios")

# Temperaturas en aciertos: con T = 4, empeorar en 1 se acepta con probabilidad 0.78 y en 5 con
# 0.29; con T = 0.5, en 1 con 0.14 y en 5 casi nunca. Se calibraron con 40 instancias de semillas
# distintas de las del experimento (ver `experimentos/comparar_recocido.py`): entre 8 pares de
# temperaturas la razón media varió a lo sumo 0.016, así que el resultado depende poco de ellas.
T_INICIAL = 4.0
T_FINAL = 0.5
# Reinicio por estancamiento: si en ESTANCAMIENTO * V pasos seguidos no se propone ninguna
# configuración nueva (V = vecinos de una configuración), el recorrido salta a una al azar. Sin
# esto, al enfriarse en un óptimo local con todos sus vecinos vistos, la temperatura deja de bajar
# (depende de lo gastado) y el resto del presupuesto se pierde dando vueltas.
ESTANCAMIENTO = 5
# Tope de pasos por cada evaluación del presupuesto: corta el recorrido si casi todo lo que
# propone ya se había visto, por ejemplo cuando el espacio es más chico que $E$.
PASOS_POR_EVALUACION = 50


def temperatura(fraccion, t_inicial=T_INICIAL, t_final=T_FINAL):
    """Enfriamiento geométrico: `t_inicial` con 0 del presupuesto gastado y `t_final` con todo."""
    return t_inicial * (t_final / t_inicial) ** min(fraccion, 1.0)


def recocido_sobre(valor, k, semilla, evaluaciones, inicial=None, t_inicial=T_INICIAL, t_final=T_FINAL,
                   max_pasos=None):
    """Recocido simulado sobre una función objetivo cualquiera.

    Parameters
    ----------
    valor:
        `valor(config)`: aciertos de la configuración (una tupla). Se llama una sola vez por
        configuración distinta.
    k:
        Número de opciones de cada categoría.
    semilla:
        Semilla del generador. Es obligatoria: con la misma semilla el recorrido es el mismo.
    evaluaciones:
        Presupuesto $E$ de configuraciones distintas, contando la inicial.
    inicial:
        Configuración de partida. Con `None` se sortea una al azar.
    t_inicial, t_final:
        Temperaturas del enfriamiento, en aciertos. Deben cumplir `t_inicial >= t_final > 0`.
    max_pasos:
        Tope de vecinos propuestos; por omisión `PASOS_POR_EVALUACION * evaluaciones`.

    Returns
    -------
    `Resultado(aciertos, config, evaluaciones, pasos, peores_aceptados, reinicios)` con la mejor
    configuración vista, no la última; en un empate se conserva la primera. `evaluaciones` son
    las distintas que se usaron, `pasos` los vecinos propuestos y `reinicios` los saltos por
    estancamiento.
    """
    if evaluaciones < 1:
        raise ValueError("evaluaciones debe ser al menos 1")
    if not t_inicial >= t_final > 0:
        raise ValueError("las temperaturas deben cumplir t_inicial >= t_final > 0")
    if max_pasos is None:
        max_pasos = PASOS_POR_EVALUACION * evaluaciones
    movibles = [j for j, kj in enumerate(k) if kj > 1]
    azar = random.Random(semilla)  # local: no toca el estado global de `random`
    if inicial is None:
        actual = tuple(azar.randrange(kj) for kj in k)
    else:
        if len(inicial) != len(k):
            raise ValueError(f"la configuración tiene {len(inicial)} categorías; se esperan {len(k)}")
        actual = tuple(inicial)

    vistos = {actual: valor(actual)}
    v_actual = vistos[actual]
    mejor, v_mejor = actual, v_actual
    pasos = peores = reinicios = sin_nueva = 0
    paciencia = ESTANCAMIENTO * sum(kj - 1 for kj in k)
    # La mejor es el máximo de lo evaluado, así que el recorrido termina en cuanto ya no puede
    # evaluar nada nuevo: se gastó el presupuesto o se vio todo el espacio.
    tope = min(evaluaciones, math.prod(k))
    while movibles and pasos < max_pasos and len(vistos) < tope:
        if sin_nueva >= paciencia:
            actual = tuple(azar.randrange(kj) for kj in k)
            if actual not in vistos:
                vistos[actual] = valor(actual)
                if vistos[actual] > v_mejor:
                    mejor, v_mejor = actual, vistos[actual]
            v_actual = vistos[actual]
            reinicios += 1
            sin_nueva = 0
            if len(vistos) == tope:
                break
        j = azar.choice(movibles)
        o = azar.randrange(k[j] - 1)
        o += o >= actual[j]  # una opción distinta de la actual, uniforme
        vecino = actual[:j] + (o,) + actual[j + 1:]
        if vecino in vistos:
            sin_nueva += 1
        else:
            vistos[vecino] = valor(vecino)
            sin_nueva = 0
        pasos += 1
        delta = vistos[vecino] - v_actual
        # Se sortea en todo paso, aunque el vecino mejore: cada paso consume lo mismo del generador.
        u = azar.random()
        if delta >= 0 or u < math.exp(delta / temperatura(len(vistos) / evaluaciones, t_inicial, t_final)):
            peores += delta < 0
            actual, v_actual = vecino, vistos[vecino]
            if v_actual > v_mejor:
                mejor, v_mejor = actual, v_actual

    return Resultado(v_mejor, mejor, len(vistos), pasos, peores, reinicios)


def recocido(instancia, semilla, evaluaciones, inicial=None, t_inicial=T_INICIAL, t_final=T_FINAL, max_pasos=None):
    """Recocido simulado sobre una `Instancia` del modelo común (ver `recocido_sobre`)."""
    return recocido_sobre(lambda c: aciertos(instancia, c), instancia.k, semilla, evaluaciones,
                          inicial, t_inicial, t_final, max_pasos)
