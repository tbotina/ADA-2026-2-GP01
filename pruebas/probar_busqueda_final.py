"""Pruebas de `notebooks/busqueda_final.ipynb`: ejecuta sus celdas (desde los parámetros) con un
oráculo falso, sin GPU ni Colab.

El oráculo falso responde con la verdad de una instancia del simulador con 8 opciones por ranura
y la temperatura como sexta categoría, así que se sabe qué debe elegir cada algoritmo. Se comprueba que el presupuesto nunca se excede,
que el notebook elige lo mismo que los algoritmos del simulador sobre el mismo adaptador, que se
valida una sola vez por algoritmo y que los JSON tienen el formato de la entrega.

Uso, desde cualquier carpeta (requiere pandas, que el notebook usa para sus tablas):

    python pruebas/probar_busqueda_final.py
"""
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import pandas  # noqa: F401
except ImportError:
    sys.exit("Estas pruebas requieren pandas: pip install pandas")

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from busqueda.consultas import ConsultasReales, como_dict  # noqa: E402
from simulador.modelo import aciertos, generar, resuelve  # noqa: E402
from simulador.ruidoso import consumo, eliminacion_sucesiva, reparto_uniforme, ucb1  # noqa: E402

RANURAS = ("rol", "estrategia", "formato", "estilo", "cierre")
TEMPERATURAS = [0.0, 0.3, 0.7]
ALGORITMOS = ("uniforme", "ucb1", "eliminacion_sucesiva", "eliminacion_sucesiva_temperatura")
K = (8,) * 5 + (3,)


def tupla(config):
    return tuple(config[r] for r in RANURAS) + (TEMPERATURAS.index(config["temperatura"]),)


class OraculoFalso:
    def __init__(self, semilla=5):
        self.busqueda = generar(K, 100, 30, semilla, prob_regla=0.2)
        self.validacion = self.busqueda._replace(requisitos=generar(K, 87, 30, semilla + 1, prob_regla=0.2).requisitos)
        self.evaluaciones = []
        self.validaciones = []

    def evaluar(self, config, instancias, semilla=1):
        self.evaluaciones.append((dict(config), [x["id"] for x in instancias], semilla))
        c = tupla(config)
        trazas = [{"id": x["id"], "violo": "x:y", "salida": "..."} for x in instancias
                  if not resuelve(self.busqueda, c, x["indice"])]
        return SimpleNamespace(precision=1 - len(trazas) / len(instancias), trazas=trazas, n=len(instancias))

    def validar(self, config, n=None):
        self.validaciones.append(dict(config))
        c = tupla(config)
        return SimpleNamespace(precision=aciertos(self.validacion, c) / 87, trazas=[], n=87)


def celdas_desde_parametros():
    nb = json.loads((RAIZ / "notebooks" / "busqueda_final.ipynb").read_text(encoding="utf-8"))
    codigo = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    inicio = next(i for i, s in enumerate(codigo) if "POR_BRAZO = " in s)
    return codigo[inicio:]


def correr_notebook(oraculo):
    descargas = []
    ayudas = types.ModuleType("ayudas")

    def entrega(grupo, config, semana, ruta="entrega.json"):
        d = {"grupo": grupo, "config": config, "semana": semana}
        Path(ruta).write_text(json.dumps(d, indent=1), encoding="utf-8")
        return d

    ayudas.entrega = entrega
    modulo_oraculo = types.ModuleType("oraculo")
    modulo_oraculo.TEMPERATURAS = TEMPERATURAS
    colab = types.ModuleType("google.colab")
    colab.files = SimpleNamespace(download=descargas.append)
    sys.modules.update({"ayudas": ayudas, "oraculo": modulo_oraculo, "google": types.ModuleType("google"), "google.colab": colab})

    carpeta = tempfile.mkdtemp()
    busqueda = [{"id": f"b{i}", "indice": i} for i in range(100)]
    ns = {"oraculo": oraculo, "busqueda": busqueda, "validacion": [], "GRUPO_DIR": str(RAIZ),
          "display": lambda tabla: None, "os": __import__("os")}
    with contextlib.redirect_stdout(io.StringIO()):
        for celda in celdas_desde_parametros():
            celda = celda.replace('"/content/drive/MyDrive/oraculo_adag1/final"', repr(f"{carpeta}/drive"))
            celda = celda.replace('"/content/entregas"', repr(f"{carpeta}/entregas"))
            exec(compile(celda, "<notebook>", "exec"), ns)
    ns["_descargas"] = descargas
    ns["_carpeta"] = Path(carpeta)
    return ns


class BusquedaFinal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oraculo = OraculoFalso()
        cls.ns = correr_notebook(cls.oraculo)

    def test_candidatas_y_presupuesto(self):
        self.assertEqual(len(self.ns["BRAZOS"]), 243)
        self.assertEqual(self.ns["PRESUPUESTO"], 8 * 243)
        self.assertEqual(len(self.ns["BRAZOS_T"]), 729)
        self.assertEqual(self.ns["BRAZOS_T"][0], self.ns["BRAZOS"][0] + (0.0,))
        self.assertEqual(self.ns["PRESUPUESTO_T"], 8 * 729)

    def test_el_presupuesto_nunca_se_excede(self):
        usadas = {"uniforme": 1944, "ucb1": 1944, "eliminacion_sucesiva": consumo(243, 1, 100),
                  "eliminacion_sucesiva_temperatura": consumo(729, 1, 100)}
        self.assertEqual(usadas["eliminacion_sucesiva_temperatura"], 5741)
        for nombre in ALGORITMOS:
            consultas = self.ns["RESULTADOS"][nombre]["consultas"]
            self.assertEqual(consultas.consultas, usadas[nombre], nombre)
            self.assertEqual(len(consultas.registro), usadas[nombre])
            self.assertLessEqual(consultas.consultas, consultas.presupuesto)

    def test_uniforme_no_genera_de_mas(self):
        consultas = self.ns["RESULTADOS"]["uniforme"]["consultas"]
        self.assertEqual((consultas.generadas, consultas.llamadas), (consultas.consultas, 243))

    def test_elige_lo_mismo_que_los_algoritmos_del_simulador(self):
        casos = [("uniforme", reparto_uniforme, 8, "BRAZOS"), ("ucb1", ucb1, 1, "BRAZOS"),
                 ("eliminacion_sucesiva", lambda c, b: eliminacion_sucesiva(c, b, semilla=2026), 1, "BRAZOS"),
                 ("eliminacion_sucesiva_temperatura", lambda c, b: eliminacion_sucesiva(c, b, semilla=2026), 1,
                  "BRAZOS_T")]
        for nombre, algoritmo, bloque, brazos in casos:
            consultas = ConsultasReales(OraculoFalso(), [{"id": f"b{i}", "indice": i} for i in range(100)],
                                        8 * len(self.ns[brazos]), 2026, bloque=bloque)
            esperado = algoritmo(consultas, self.ns[brazos])
            self.assertEqual(self.ns["RESULTADOS"][nombre]["resultado"], esperado)

    def test_solo_consulta_instancias_de_busqueda(self):
        ids = {f"b{i}" for i in range(100)}
        for _, consultadas, semilla in self.oraculo.evaluaciones:
            self.assertTrue(set(consultadas) <= ids)
            self.assertEqual(semilla, 1)

    def test_valida_una_vez_cada_configuracion_ya_elegida(self):
        elegidas = [self.ns["PRIMERA"]] + [como_dict(self.ns["RESULTADOS"][n]["resultado"].elegida)
                                           for n in ALGORITMOS]
        self.assertEqual(self.oraculo.validaciones, elegidas)

    def test_tabla_de_comparacion(self):
        tabla = self.ns["COMPARACION"]
        self.assertEqual(list(tabla["algoritmo"]), ["coordenadas (primera entrega)", *ALGORITMOS])
        for _, fila in tabla.iloc[1:].iterrows():
            c = fila["config"] + (TEMPERATURAS.index(fila["temperatura"]),)
            self.assertAlmostEqual(fila["busqueda_100"], aciertos(self.oraculo.busqueda, c) / 100)
        self.assertEqual(set(tabla["temperatura"].iloc[1:4]), {0.0})

    def test_un_json_valido_por_algoritmo(self):
        for nombre in ALGORITMOS:
            d = json.loads((self.ns["_carpeta"] / "entregas" / f"{nombre}.json").read_text(encoding="utf-8"))
            self.assertEqual(set(d), {"grupo", "config", "semana"})
            self.assertEqual(d["grupo"], "ADAG1")
            self.assertEqual(d["config"], como_dict(self.ns["RESULTADOS"][nombre]["resultado"].elegida))
            self.assertTrue(all(type(d["config"][r]) is int and 0 <= d["config"][r] <= 7 for r in RANURAS))
            self.assertIn(d["config"]["temperatura"], (0.0, 0.3, 0.7))
            self.assertTrue((self.ns["_carpeta"] / "drive" / f"{nombre}.json").exists())

    def test_guarda_registros_y_descarga(self):
        for archivo in ["comparacion.csv"] + [f"consultas_{n}.csv" for n in ALGORITMOS]:
            self.assertTrue((self.ns["_carpeta"] / "drive" / archivo).exists(), archivo)
        self.assertEqual(len(self.ns["_descargas"]), 9)

    def test_la_variante_elige_la_mejor_exacta_entre_las_finalistas(self):
        # Las dos últimas rondas se recortan a las 100 instancias: entre las que llegan, la
        # comparación es exacta.
        d = self.ns["RESULTADOS"]["eliminacion_sucesiva_temperatura"]
        r, brazos = d["resultado"], d["brazos"]
        finalistas = [c for c, n in zip(brazos, r.tiradas) if n == max(r.tiradas)]
        self.assertEqual(len(finalistas), 2)
        exacta = lambda c: aciertos(self.oraculo.busqueda, c[:5] + (TEMPERATURAS.index(c[5]),))
        self.assertEqual(exacta(r.elegida), max(exacta(c) for c in finalistas))
        self.assertEqual(r.estimaciones[brazos.index(r.elegida)], exacta(r.elegida) / 100)

if __name__ == "__main__":
    unittest.main(verbosity=2)
