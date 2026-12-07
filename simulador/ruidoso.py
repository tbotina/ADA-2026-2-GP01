"""
ruidoso.py — Parte 2: oráculo ruidoso con presupuesto, reparto uniforme (Alg. 2.4.1), UCB1 y
eliminación sucesiva (Alg. 2.4.2).

    from simulador.modelo import instancia_base, configuraciones
    from simulador.ruidoso import OraculoRuidoso, reparto_uniforme, ucb1, eliminacion_sucesiva, rondas

    instancia = instancia_base()
    brazos = list(configuraciones(instancia))            # C explícito: las 144 configuraciones
    oraculo = OraculoRuidoso(instancia, presupuesto=14_400, semilla=1)
    r = reparto_uniforme(oraculo, brazos)                 # r.elegida, r.estimaciones, r.consultas
    rondas(144, n0=1, n=150)                              # la Tabla 2.1: 7 rondas, 976 consultas

Una consulta de la configuración $c$ elige una instancia al azar y devuelve 1 si la respuesta
fue correcta. Con ruido de generación, devuelve 1 con probabilidad
$p_c = (1 - \\varepsilon)\\,\\mathrm{Acc}(c) + \\delta\\,(1 - \\mathrm{Acc}(c))$.

El presupuesto $B$ cuenta consultas (pares configuración–instancia) y se comprueba **antes** de
cada una: el oráculo se niega a responder si ya se gastó. Ningún algoritmo puede excederlo.
"""

import math
import random
from collections import namedtuple

from simulador.modelo import reglas_de

Resultado = namedtuple("Resultado", "elegida estimaciones consultas tiradas")


class PresupuestoAgotado(RuntimeError):
    """Se pidió una consulta cuando ya se habían gastado las $B$ disponibles."""


class OraculoRuidoso:
    """Oráculo de la Parte 2 sobre una instancia del simulador.

    Parameters
    ----------
    instancia:
        Una `Instancia` del modelo común; los algoritmos no ven sus reglas, solo consultan.
    presupuesto:
        $B$: número máximo de consultas.
    semilla:
        Semilla del azar del oráculo (instancia elegida y ruido).
    epsilon, delta:
        Ruido de generación: probabilidad de fallar una instancia resuelta ($\\varepsilon$) y de
        acertar una no resuelta ($\\delta$). Como $p_c = \\delta + (1 - \\varepsilon - \\delta)\\,\\mathrm{Acc}(c)$,
        el modelo del informe pide $\\varepsilon + \\delta < 1$: así $p_c$ crece con la precisión y $c^*$
        sigue siendo la mejor. Con $\\varepsilon + \\delta \\ge 1$ todas valen lo mismo o el orden se invierte.
        No se rechaza porque las pruebas usan $\\varepsilon = \\delta = 1$ para comprobar el ruido de forma
        determinista; ningún experimento lo hace (todos usan $0.05$).
    """

    def __init__(self, instancia, presupuesto, semilla, epsilon=0.0, delta=0.0):
        if presupuesto < 0:
            raise ValueError("el presupuesto no puede ser negativo")
        if not (0 <= epsilon <= 1 and 0 <= delta <= 1):
            raise ValueError("epsilon y delta deben estar entre 0 y 1")
        self.instancia = instancia
        self.presupuesto = presupuesto
        self.epsilon, self.delta = epsilon, delta
        self.consultas = 0
        self._azar = random.Random(semilla)
        self._reglas = {}  # S(c) de cada configuración ya consultada

    @property
    def restante(self):
        return self.presupuesto - self.consultas

    def consultar(self, config):
        """Una consulta: 1 si la respuesta fue correcta, 0 si no. Gasta una unidad de $B$."""
        if self.consultas >= self.presupuesto:
            raise PresupuestoAgotado(f"se agotó el presupuesto de {self.presupuesto} consultas")
        self.consultas += 1
        if config not in self._reglas:
            self._reglas[config] = reglas_de(self.instancia, config)
        requisito = self.instancia.requisitos[self._azar.randrange(self.instancia.n)]
        resuelta = requisito & ~self._reglas[config] == 0
        ruido = self._azar.random()
        return int(ruido >= self.epsilon) if resuelta else int(ruido < self.delta)

    @property
    def n(self):
        """Número de instancias entre las que se elige."""
        return self.instancia.n

    def consultar_lote(self, config, indices):
        """Una consulta de `config` en cada instancia de `indices`. Gasta `len(indices)` unidades de $B$.

        El presupuesto se comprueba antes de responder la primera: si no alcanza para todas, no se
        responde ninguna. La eliminación sucesiva lo usa para evaluar en instancias distintas.
        """
        indices = list(indices)
        if self.consultas + len(indices) > self.presupuesto:
            raise PresupuestoAgotado(f"{len(indices)} consultas exceden las {self.restante} que quedan de {self.presupuesto}")
        if config not in self._reglas:
            self._reglas[config] = reglas_de(self.instancia, config)
        respuestas = []
        for i in indices:
            self.consultas += 1
            resuelta = self.instancia.requisitos[i] & ~self._reglas[config] == 0
            ruido = self._azar.random()
            respuestas.append(int(ruido >= self.epsilon) if resuelta else int(ruido < self.delta))
        return respuestas

    def p(self, config):
        """$p_c$ exacto. Solo para medir los resultados; los algoritmos no lo usan."""
        cubiertas = reglas_de(self.instancia, config)
        acc = sum(1 for r in self.instancia.requisitos if r & ~cubiertas == 0) / self.instancia.n
        return (1 - self.epsilon) * acc + self.delta * (1 - acc)


def mejor_estimada(brazos, aciertos, tiradas):
    """Índice con mayor proporción de aciertos; en empate, el primero de la lista."""
    return max(range(len(brazos)), key=lambda b: (aciertos[b] / tiradas[b] if tiradas[b] else -1, -b))


def reparto_uniforme(oraculo, brazos):
    """Alg. 2.4.1: $\\lfloor B/|C| \\rfloor$ consultas a cada configuración y se elige la de mayor estimación.

    Usa exactamente $|C| \\cdot \\lfloor B/|C| \\rfloor \\le B$ consultas. Cómputo: $O(B + |C|)$.
    """
    if not brazos:
        raise ValueError("no hay configuraciones candidatas")
    por_brazo = oraculo.restante // len(brazos)
    if por_brazo < 1:
        raise ValueError(f"con B = {oraculo.restante} no alcanza ni una consulta por cada una de {len(brazos)} configuraciones")
    aciertos = [sum(oraculo.consultar(c) for _ in range(por_brazo)) for c in brazos]
    tiradas = [por_brazo] * len(brazos)
    elegida = mejor_estimada(brazos, aciertos, tiradas)
    estimaciones = [a / por_brazo for a in aciertos]
    return Resultado(brazos[elegida], estimaciones, por_brazo * len(brazos), tiradas)


def ucb1(oraculo, brazos):
    """UCB1 (Auer, Cesa-Bianchi y Fischer, 2002) con todo el presupuesto restante.

    Consulta cada configuración una vez y luego, en cada paso $t$, la de mayor índice
    $\\hat p_c + \\sqrt{2 \\ln t / n_c}$, donde $n_c$ es cuántas veces se consultó. Al terminar elige la
    de mayor estimación $\\hat p_c$ (en empate, la más consultada y luego la primera).

    La implementación directa recalcula el índice de todas las configuraciones en cada paso,
    porque $\\ln t$ cambia para todas: cuesta $O(B \\cdot |C|)$ de cómputo con exactamente $B$ consultas.
    Su garantía clásica acota el arrepentimiento *acumulado*, no la probabilidad de identificar $c^*$.
    """
    if not brazos:
        raise ValueError("no hay configuraciones candidatas")
    total = oraculo.restante
    if total < len(brazos):
        raise ValueError(f"con B = {total} no alcanza para consultar una vez cada una de {len(brazos)} configuraciones")
    aciertos = [oraculo.consultar(c) for c in brazos]
    tiradas = [1] * len(brazos)
    for t in range(len(brazos) + 1, total + 1):
        log_t = math.log(t)
        b = max(range(len(brazos)), key=lambda i: (aciertos[i] / tiradas[i] + math.sqrt(2 * log_t / tiradas[i]), -i))
        aciertos[b] += oraculo.consultar(brazos[b])
        tiradas[b] += 1
    elegida = max(range(len(brazos)), key=lambda i: (aciertos[i] / tiradas[i], tiradas[i], -i))
    estimaciones = [a / n for a, n in zip(aciertos, tiradas)]
    return Resultado(brazos[elegida], estimaciones, total, tiradas)


# Eliminación sucesiva (Alg. 2.4.2)

Ronda = namedtuple("Ronda", "r configuraciones instancias consultas")


def rondas(tamano, n0, n):
    """Plan de la eliminación sucesiva: una `Ronda` por cada ronda evaluada.

    En la ronda $r$ sobreviven $|C_r|$ configuraciones y cada una se evalúa con
    $n_r = \\min(n_0 2^r, n)$ instancias distintas; después se conserva
    $|C_{r+1}| = \\max(1, \\lfloor |C_r|/2 \\rfloor)$. Termina cuando queda una sola configuración,
    así que hay $R = \\lfloor \\log_2 |C| \\rfloor$ rondas evaluadas.
    """
    if tamano < 1 or n0 < 1 or n < 1:
        raise ValueError("el número de configuraciones, n0 y n deben ser positivos")
    plan, vivas, r = [], tamano, 0
    while vivas > 1:
        nr = min(n0 * 2 ** r, n)
        plan.append(Ronda(r, vivas, nr, vivas * nr))
        vivas, r = max(1, vivas // 2), r + 1
    return plan


def consumo(tamano, n0, n):
    """Consultas que usa la eliminación sucesiva completa."""
    return sum(ronda.consultas for ronda in rondas(tamano, n0, n))


def factible(tamano, n0, n):
    """Condición de factibilidad del enunciado: $n_0 \\cdot 2^{R-1} \\le n$.

    Si no se cumple, `rondas` recorta con $n_r = \\min(n_0 2^r, n)$ y el consumo cambia.
    """
    R = tamano.bit_length() - 1  # floor(log2 |C|)
    return R == 0 or n0 * 2 ** (R - 1) <= n


def n0_para_presupuesto(tamano, presupuesto, n):
    """El mayor $n_0$ cuyo consumo cabe en el presupuesto, o `None` si ni $n_0 = 1$ cabe.

    Es la versión de presupuesto fijo (Karnin et al., 2013): cada ronda recibe aproximadamente
    $B / R$ consultas. Con $n_0 \\ge n$ todas las rondas quedan recortadas a $n$, así que no se
    busca más allá.
    """
    if consumo(tamano, 1, n) > presupuesto:
        return None
    n0 = 1
    while n0 < n and consumo(tamano, n0 + 1, n) <= presupuesto:
        n0 += 1
    return n0


def eliminacion_sucesiva(oraculo, brazos, n0=None, semilla=0, opciones=None, traza=None):
    """Alg. 2.4.2: rondas con el doble de instancias, conservando la mejor mitad.

    En cada ronda se sortean $n_r$ instancias **distintas**, las mismas para todas las
    sobrevivientes, y cada una se evalúa en ellas. La estimación de la ronda decide quién pasa;
    en empate pasa la primera de la lista. Si `n0` es `None`, se usa el mayor que cabe en el
    presupuesto restante del oráculo (versión de presupuesto fijo).

    Regla 1 (sustentación individual): si `opciones` trae cuántos índices tiene cada ranura, al
    salir de la última ronda la ganadora se mide en las `oraculo.n` instancias y se prueba cambiar
    el índice de **una sola ranura**. Si los aciertos sobre las `oraculo.n` instancias suben, se
    acepta el cambio y se vuelve a probar desde la nueva ganadora; termina cuando ningún cambio de
    una ranura sube. Cada configuración se mide una sola vez. Con `opciones=None` no se aplica y
    el algoritmo es el entregado. Si `traza` es una lista, recibe `(config, aciertos)` de cada
    configuración medida por la Regla 1, en el orden en que se midió.

    Consultas: `consumo(len(brazos), n0, n)`, que es $O(|C| \\log |C|)$ si la ronda final cabe en
    $n$, más $n\\,(1 + \\sum_j (k_j - 1))$ por cada pasada de la Regla 1. Cómputo: lo mismo más
    ordenar las sobrevivientes, $O(|C| \\log |C|)$ por ronda.
    """
    if not brazos:
        raise ValueError("no hay configuraciones candidatas")
    if n0 is None:
        n0 = n0_para_presupuesto(len(brazos), oraculo.restante, oraculo.n)
        if n0 is None:
            raise ValueError(f"con B = {oraculo.restante} no alcanza ni con n0 = 1 "
                             f"({consumo(len(brazos), 1, oraculo.n)} consultas)")
    azar = random.Random(semilla)
    estimaciones = [0.0] * len(brazos)
    tiradas = [0] * len(brazos)
    vivas = list(range(len(brazos)))
    usadas = 0
    for ronda in rondas(len(brazos), n0, oraculo.n):
        indices = azar.sample(range(oraculo.n), ronda.instancias)
        for b in vivas:
            estimaciones[b] = sum(oraculo.consultar_lote(brazos[b], indices)) / ronda.instancias
            tiradas[b] += ronda.instancias
        usadas += ronda.consultas
        vivas = sorted(vivas, key=lambda b: (-estimaciones[b], b))[:max(1, len(vivas) // 2)]
    elegida = brazos[vivas[0]]
    if opciones is not None:
        # Regla 1: al salir de la última ronda, cambios de una sola ranura medidos en las n instancias.
        todas = range(oraculo.n)
        medidas = {elegida: sum(oraculo.consultar_lote(elegida, todas))}
        usadas += oraculo.n
        if traza is not None:
            traza.append((elegida, medidas[elegida]))
        mejoro = True
        while mejoro:
            mejoro = False
            for j, k in enumerate(opciones):
                for v in range(k):
                    vecina = elegida[:j] + (v,) + elegida[j + 1:]
                    # Una ya medida no puede subir: no superó a una ganadora que desde entonces solo mejoró.
                    if vecina in medidas:
                        continue
                    medidas[vecina] = sum(oraculo.consultar_lote(vecina, todas))
                    usadas += oraculo.n
                    if traza is not None:
                        traza.append((vecina, medidas[vecina]))
                    if medidas[vecina] > medidas[elegida]:
                        elegida, mejoro = vecina, True
                        break
                if mejoro:
                    break
    return Resultado(elegida, estimaciones, usadas, tiradas)


# Cotas de error, para contrastar con lo medido

def cota_uniforme(brechas, presupuesto):
    """Prop. 2.4.1: $\\sum_{c \\ne c^*} e^{-m \\Delta_c^2}$ con $m = \\lfloor B/|C| \\rfloor$, recortada a 1.

    `brechas` son las $\\Delta_c$ de las $|C| - 1$ configuraciones distintas de $c^*$.
    """
    m = presupuesto // (len(brechas) + 1)
    return min(1.0, sum(math.exp(-m * d * d) for d in brechas))


def complejidad_h2(brechas):
    """$H_2 = \\max_i i / \\Delta_{(i)}^2$ con las brechas ordenadas de menor a mayor e $i = 2, \\dots, |C|$."""
    orden = sorted(brechas)
    if not orden or orden[0] <= 0:
        raise ValueError("las brechas deben ser positivas (c* único)")
    return max((i + 2) / d ** 2 for i, d in enumerate(orden))


def cota_karnin(brechas, presupuesto):
    """Teorema 2.4.1 (Karnin, Koren y Somekh, 2013): $3 \\log_2 |C| \\cdot e^{-B / (8 H_2 \\log_2 |C|)}$, recortada a 1."""
    log_c = math.log2(len(brechas) + 1)
    return min(1.0, 3 * log_c * math.exp(-presupuesto / (8 * complejidad_h2(brechas) * log_c)))
