"""Pruebas del adaptador del oráculo real (`busqueda/consultas.py`): solo biblioteca estándar.

El oráculo real se reemplaza por uno falso con la misma interfaz (`evaluar` y `trazas`), cuya
respuesta sale de una instancia del simulador: así se sabe qué debe responder cada consulta.

Uso, desde cualquier carpeta:

    python pruebas/probar_consultas_reales.py
"""
import csv
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from busqueda.consultas import ConsultasReales, como_dict, subespacio_desde_registro  # noqa: E402
from simulador.modelo import aciertos, instancia_base, resuelve  # noqa: E402
from simulador.ruidoso import PresupuestoAgotado, eliminacion_sucesiva, reparto_uniforme, rondas, ucb1  # noqa: E402

RANURAS = ("rol", "estrategia", "formato", "estilo", "cierre")


class OraculoFalso:
    """Responde como el oráculo del curso, con la verdad de una instancia del simulador."""

    def __init__(self, instancia):
        self.instancia = instancia
        self.llamadas = []

    def evaluar(self, config, instancias, semilla=1):
        self.llamadas.append((dict(config), [x["id"] for x in instancias], semilla))
        c = tuple(config[r] for r in RANURAS)
        trazas = [{"id": x["id"], "violo": "x:y", "salida": "..."} for x in instancias
                  if not resuelve(self.instancia, c, x["indice"])]
        return SimpleNamespace(precision=1 - len(trazas) / len(instancias), trazas=trazas, n=len(instancias))


def preparar(presupuesto, bloque=1, semilla=2026):
    instancia = instancia_base()
    busqueda = [{"id": f"b{i}", "indice": i} for i in range(instancia.n)]
    oraculo = OraculoFalso(instancia)
    return instancia, busqueda, oraculo, ConsultasReales(oraculo, busqueda, presupuesto, semilla, bloque)


class Adaptador(unittest.TestCase):
    def test_responde_la_verdad_de_cada_instancia(self):
        instancia, busqueda, _, consultas = preparar(300)
        config = (3, 1, 1, 0, 0)
        for _ in range(150):
            respuesta = consultas.consultar(config)
            indice = int(consultas.registro[-1]["instancia"][1:])
            self.assertEqual(respuesta, int(resuelve(instancia, config, indice)))

    def test_no_repite_instancias_hasta_recorrerlas_todas(self):
        instancia, _, _, consultas = preparar(400)
        config = (0, 0, 0, 0, 0)
        for _ in range(instancia.n):
            consultas.consultar(config)
        vistas = [f["instancia"] for f in consultas.registro]
        self.assertEqual(len(set(vistas)), instancia.n)
        for _ in range(instancia.n):  # segunda vuelta: otra permutación de las mismas n
            consultas.consultar(config)
        segunda = [f["instancia"] for f in consultas.registro[instancia.n:]]
        self.assertEqual(set(segunda), set(vistas))
        self.assertNotEqual(segunda, vistas)

    def test_n_consultas_dan_la_precision_exacta(self):
        instancia, _, _, consultas = preparar(instancia_base().n)
        config = (3, 1, 1, 0, 0)
        total = sum(consultas.consultar(config) for _ in range(instancia.n))
        self.assertEqual(total, aciertos(instancia, config))

    def test_el_presupuesto_se_comprueba_antes_de_cada_consulta(self):
        _, _, oraculo, consultas = preparar(5)
        for _ in range(5):
            consultas.consultar((0, 0, 0, 0, 0))
        llamadas = len(oraculo.llamadas)
        with self.assertRaises(PresupuestoAgotado):
            consultas.consultar((0, 0, 0, 0, 0))
        self.assertEqual((consultas.consultas, consultas.restante), (5, 0))
        self.assertEqual(len(oraculo.llamadas), llamadas)  # rechazada sin tocar el oráculo

    def test_bloque_agrupa_las_llamadas(self):
        _, _, oraculo, consultas = preparar(100, bloque=8)
        for _ in range(20):
            consultas.consultar((1, 1, 1, 1, 1))
        self.assertEqual((consultas.llamadas, consultas.generadas), (3, 24))  # 8 + 8 + 8
        self.assertEqual([len(ids) for _, ids, _ in oraculo.llamadas], [8, 8, 8])
        self.assertEqual(consultas.consultas, 20)  # el presupuesto solo cuenta lo consumido

    def test_usa_la_semilla_del_oraculo_y_la_configuracion_correcta(self):
        _, _, oraculo, consultas = preparar(10)
        consultas.consultar((2, 1, 0, 1, 0))
        config, _, semilla = oraculo.llamadas[0]
        self.assertEqual(config, {"rol": 2, "estrategia": 1, "formato": 0, "estilo": 1, "cierre": 0,
                                  "temperatura": 0.0})
        self.assertEqual(semilla, 1)

    def test_temperatura_como_sexta_componente(self):
        self.assertEqual(como_dict((1, 2, 3, 4, 5, 0.7))["temperatura"], 0.7)

    def test_es_determinista(self):
        respuestas = []
        for _ in range(2):
            _, _, _, consultas = preparar(200, semilla=9)
            respuestas.append([consultas.consultar((c % 3, 0, 1, 1, 0)) for c in range(200)])
        self.assertEqual(respuestas[0], respuestas[1])

    def test_guarda_el_registro(self):
        _, _, _, consultas = preparar(10)
        for _ in range(10):
            consultas.consultar((0, 1, 2, 1, 0))
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "registro.csv"
            consultas.guardar_registro(ruta)
            filas = list(csv.DictReader(open(ruta, encoding="utf-8")))
        self.assertEqual(len(filas), 10)
        self.assertEqual(set(filas[0]), {"consulta", *RANURAS, "temperatura", "instancia", "resuelta"})


class AlgoritmosDelSimuladorSobreElAdaptador(unittest.TestCase):
    """Los mismos `reparto_uniforme` y `ucb1` del simulador corren sobre el adaptador."""

    BRAZOS = [(3, 1, 1, 0, 0), (0, 0, 0, 0, 0), (1, 2, 0, 1, 1), (2, 0, 2, 0, 1), (3, 1, 2, 0, 1)]

    def test_uniforme_con_todas_las_instancias_elige_la_mejor_exacta(self):
        instancia, _, oraculo, consultas = preparar(len(self.BRAZOS) * 150, bloque=150)
        r = reparto_uniforme(consultas, self.BRAZOS)
        mejor = max(self.BRAZOS, key=lambda c: aciertos(instancia, c))
        self.assertEqual(r.elegida, mejor)
        self.assertEqual(r.estimaciones, [aciertos(instancia, c) / 150 for c in self.BRAZOS])
        self.assertEqual(len(oraculo.llamadas), len(self.BRAZOS))  # una llamada por configuración

    def test_uniforme_no_genera_de_mas_si_el_bloque_coincide(self):
        _, _, _, consultas = preparar(len(self.BRAZOS) * 8, bloque=8)
        reparto_uniforme(consultas, self.BRAZOS)
        self.assertEqual(consultas.generadas, consultas.consultas)

    def test_lote_responde_la_verdad_en_una_sola_llamada(self):
        instancia, _, oraculo, consultas = preparar(50)
        indices = [4, 0, 99, 17]
        respuestas = consultas.consultar_lote((3, 1, 1, 0, 0), indices)
        self.assertEqual(respuestas, [int(resuelve(instancia, (3, 1, 1, 0, 0), i)) for i in indices])
        self.assertEqual((len(oraculo.llamadas), consultas.consultas, consultas.generadas), (1, 4, 4))
        self.assertEqual([f["instancia"] for f in consultas.registro], ["b4", "b0", "b99", "b17"])

    def test_lote_comprueba_el_presupuesto_antes_de_llamar(self):
        _, _, oraculo, consultas = preparar(5)
        consultas.consultar_lote((0, 0, 0, 0, 0), [0, 1, 2])
        with self.assertRaises(PresupuestoAgotado):
            consultas.consultar_lote((0, 0, 0, 0, 0), [3, 4, 5])
        self.assertEqual((consultas.consultas, len(oraculo.llamadas)), (3, 1))

    def test_eliminacion_sucesiva_sobre_el_adaptador(self):
        instancia, _, oraculo, consultas = preparar(len(self.BRAZOS) * 150 * 2)
        r = eliminacion_sucesiva(consultas, self.BRAZOS, n0=150)
        self.assertEqual(r.elegida, max(self.BRAZOS, key=lambda c: aciertos(instancia, c)))
        self.assertEqual(r.consultas, consultas.consultas)
        self.assertEqual(len(oraculo.llamadas), sum(x.configuraciones for x in rondas(5, 150, 150)))

    def test_ucb1_gasta_exactamente_el_presupuesto(self):
        _, _, _, consultas = preparar(300)
        r = ucb1(consultas, self.BRAZOS)
        self.assertEqual((r.consultas, consultas.consultas, consultas.generadas), (300, 300, 300))
        self.assertEqual(Counter(f["rol"] for f in consultas.registro).total(), 300)


class Subespacio(unittest.TestCase):
    def test_con_el_registro_de_la_primera_busqueda(self):
        brazos = subespacio_desde_registro(RAIZ / "notebooks" / "registro_evaluaciones.csv", por_ranura=3)
        self.assertEqual(len(brazos), 243)
        opciones = [sorted({c[j] for c in brazos}) for j in range(5)]
        self.assertEqual(opciones, [[0, 1, 3], [0, 5, 7], [0, 1, 3], [1, 2, 5], [0, 3, 6]])
        self.assertIn((0, 5, 0, 2, 3), brazos)  # la configuración entregada
        self.assertEqual(brazos[0], (0, 5, 0, 2, 3))  # y va primera: gana los empates

    def test_otro_tamano(self):
        brazos = subespacio_desde_registro(RAIZ / "notebooks" / "registro_evaluaciones.csv", por_ranura=2)
        self.assertEqual(len(brazos), 32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
