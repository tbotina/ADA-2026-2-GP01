"""
consultas.py — el oráculo real del curso con la interfaz del oráculo ruidoso del simulador.

    from busqueda.consultas import ConsultasReales, subespacio_desde_registro
    from simulador.ruidoso import reparto_uniforme, ucb1

    brazos = subespacio_desde_registro("notebooks/registro_evaluaciones.csv", por_ranura=3)
    consultas = ConsultasReales(oraculo, busqueda, presupuesto=1944, semilla=2026, bloque=8)
    r = reparto_uniforme(consultas, brazos)       # el mismo código que en el simulador
    # eliminacion_sucesiva usa consultar_lote: las mismas instancias para todas las de una ronda

Una **consulta** es un par configuración–instancia: la configuración se prueba sobre una
instancia de `busqueda` elegida al azar y la respuesta es 1 si cumplió todas sus restricciones.
El presupuesto $B$ cuenta esas consultas y se comprueba **antes** de cada una.

`oraculo.py` se usa solo a través de su API pública (`evaluar` y las trazas del resultado).
"""

import csv
import itertools
import random

from simulador.ruidoso import PresupuestoAgotado

RANURAS = ("rol", "estrategia", "formato", "estilo", "cierre")


def como_dict(config):
    """`(rol, estrategia, formato, estilo, cierre[, temperatura])` → la configuración del oráculo."""
    temperatura = config[5] if len(config) > 5 else 0.0
    return dict(zip(RANURAS, config[:5]), temperatura=temperatura)


class ConsultasReales:
    """Adaptador del oráculo real con presupuesto de consultas.

    Parameters
    ----------
    oraculo:
        El `Oraculo` del curso (o cualquier objeto con `evaluar(config, instancias, semilla)` que
        devuelva un resultado con `trazas`, la lista de instancias fallidas con su `id`).
    instancias:
        Las instancias de `busqueda`. Nunca las de validación.
    presupuesto:
        $B$: número máximo de pares configuración–instancia que los algoritmos pueden consultar.
    semilla:
        Fija el orden al azar en que cada configuración recorre las instancias.
    bloque:
        Cuántas instancias de una configuración se piden juntas al oráculo, para aprovechar la
        generación por lotes de la GPU. Solo se gasta presupuesto por las que el algoritmo consume;
        para no generar de más conviene que coincida con lo que consumirá (por ejemplo,
        $\\lfloor B/|C| \\rfloor$ en el reparto uniforme y 1 en UCB1).
    semilla_oraculo:
        Semilla de generación del oráculo; la misma de la primera búsqueda para reutilizar la caché.
    """

    def __init__(self, oraculo, instancias, presupuesto, semilla, bloque=1, semilla_oraculo=1):
        if presupuesto < 0 or bloque < 1:
            raise ValueError("el presupuesto no puede ser negativo y el bloque debe ser al menos 1")
        self.oraculo = oraculo
        self.instancias = list(instancias)
        self.presupuesto = presupuesto
        self.semilla = semilla
        self.bloque = bloque
        self.semilla_oraculo = semilla_oraculo
        self.consultas = 0
        self.generadas = 0      # pares pedidos al oráculo (incluye los precargados del bloque)
        self.llamadas = 0       # llamadas a oraculo.evaluar
        self.registro = []      # una fila por consulta consumida
        self._orden = {}        # config -> lista de índices de instancia, en orden al azar
        self._posicion = {}     # config -> cuántas instancias de su orden ya se pidieron
        self._pendientes = {}   # config -> respuestas ya generadas que aún no se consumen

    @property
    def restante(self):
        return self.presupuesto - self.consultas

    def _siguientes(self, config, cuantas):
        """Los próximos índices de instancia para `config`, sin repetir hasta recorrer las n.

        Cada vuelta por las n instancias usa una permutación distinta, fijada por la semilla, la
        configuración y el número de vuelta. Con temperatura 0.0 repetir una instancia da la misma
        respuesta, así que más de n consultas a una configuración ya no aportan información.
        """
        indices = []
        orden = self._orden.setdefault(config, [])
        while len(indices) < cuantas:
            posicion = self._posicion.get(config, 0)
            if posicion == len(orden):
                vuelta = list(range(len(self.instancias)))
                random.Random(f"{self.semilla}|{config}|{len(orden) // len(self.instancias)}").shuffle(vuelta)
                orden.extend(vuelta)
            tomar = min(cuantas - len(indices), len(orden) - posicion)
            indices += orden[posicion:posicion + tomar]
            self._posicion[config] = posicion + tomar
        return indices

    def _generar(self, config):
        """Pide al oráculo el siguiente bloque de instancias de `config`."""
        indices = self._siguientes(config, self.bloque)
        elegidas = [self.instancias[i] for i in indices]
        r = self.oraculo.evaluar(como_dict(config), elegidas, semilla=self.semilla_oraculo)
        fallidas = {t["id"] for t in r.trazas}
        self.llamadas += 1
        self.generadas += len(elegidas)
        self._pendientes.setdefault(config, []).extend(
            (x["id"], 0 if x["id"] in fallidas else 1) for x in elegidas)

    def consultar(self, config):
        """Una consulta: 1 si la configuración resolvió la instancia elegida. Gasta una unidad de $B$."""
        config = tuple(config)
        if self.consultas >= self.presupuesto:
            raise PresupuestoAgotado(f"se agotó el presupuesto de {self.presupuesto} consultas")
        if not self._pendientes.get(config):
            self._generar(config)
        instancia, respuesta = self._pendientes[config].pop(0)
        self.consultas += 1
        self.registro.append({"consulta": self.consultas, **como_dict(config), "instancia": instancia,
                              "resuelta": respuesta})
        return respuesta

    @property
    def n(self):
        """Número de instancias de `busqueda` disponibles."""
        return len(self.instancias)

    def consultar_lote(self, config, indices):
        """Una consulta de `config` en cada instancia de `indices` (posiciones en `instancias`).

        Gasta `len(indices)` unidades de $B$, comprobadas **antes** de llamar al oráculo: si no
        alcanzan para todas, no se responde ninguna. Se pide todo en una sola llamada a
        `oraculo.evaluar`, para aprovechar la generación por lotes. La eliminación sucesiva lo usa
        para evaluar a todas las sobrevivientes de una ronda en las mismas instancias.
        """
        config = tuple(config)
        indices = list(indices)
        if self.consultas + len(indices) > self.presupuesto:
            raise PresupuestoAgotado(f"{len(indices)} consultas exceden las {self.restante} que quedan "
                                     f"de {self.presupuesto}")
        elegidas = [self.instancias[i] for i in indices]
        r = self.oraculo.evaluar(como_dict(config), elegidas, semilla=self.semilla_oraculo)
        fallidas = {t["id"] for t in r.trazas}
        self.llamadas += 1
        self.generadas += len(elegidas)
        respuestas = []
        for x in elegidas:
            respuesta = 0 if x["id"] in fallidas else 1
            self.consultas += 1
            self.registro.append({"consulta": self.consultas, **como_dict(config), "instancia": x["id"],
                                  "resuelta": respuesta})
            respuestas.append(respuesta)
        return respuestas

    def guardar_registro(self, ruta):
        """Escribe una fila por consulta consumida."""
        if not self.registro:
            return
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            escritor = csv.DictWriter(f, fieldnames=list(self.registro[0]))
            escritor.writeheader()
            escritor.writerows(self.registro)


def subespacio_desde_registro(ruta, por_ranura=3):
    """Candidatas: el producto de las `por_ranura` mejores opciones de cada ranura.

    Cada opción se puntúa con los aciertos de la mejor configuración que la contenía en el registro
    de la primera búsqueda (solo `busqueda`, temperatura 0.0). Las opciones nunca evaluadas valen −1.
    En empate gana el índice menor. Devuelve tuplas `(rol, estrategia, formato, estilo, cierre)`.
    """
    with open(ruta, encoding="utf-8") as f:
        filas = [x for x in csv.DictReader(f) if float(x["temperatura"]) == 0.0]
    opciones = []
    for ranura in RANURAS:
        puntaje = {o: -1 for o in range(8)}
        for x in filas:
            o = int(x[ranura])
            puntaje[o] = max(puntaje[o], int(x["aciertos"]))
        opciones.append(sorted(range(8), key=lambda o: (-puntaje[o], o))[:por_ranura])
    return [tuple(c) for c in itertools.product(*opciones)]
