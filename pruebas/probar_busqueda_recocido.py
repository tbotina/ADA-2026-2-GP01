"""Pruebas de `notebooks/busqueda_recocido.ipynb`: ejecuta sus celdas (desde los parámetros) con un
oráculo falso, sin GPU ni Colab.

El oráculo falso responde con la verdad de una instancia del simulador con 8 opciones por ranura,
así que se sabe qué debe elegir el recocido. Se comprueba que el presupuesto nunca se excede, que
cada configuración se consulta una sola vez, que el notebook elige lo mismo que `recocido_sobre`
sobre el simulador, que se valida una sola vez y que el JSON tiene el formato de la entrega.

Uso, desde cualquier carpeta (requiere pandas, que el notebook usa para sus tablas):

    python pruebas/probar_busqueda_recocido.py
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

from busqueda.consultas import como_dict  # noqa: E402
from simulador.modelo import aciertos, generar, resuelve  # noqa: E402
from simulador.recocido import recocido_sobre  # noqa: E402

RANURAS = ("rol", "estrategia", "formato", "estilo", "cierre")
K = (8,) * 5
INICIAL = (0, 5, 0, 2, 3)


def tupla(config):
    assert config["temperatura"] == 0.0
    return tuple(config[r] for r in RANURAS)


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
        return SimpleNamespace(precision=aciertos(self.validacion, tupla(config)) / 87, trazas=[], n=87)


def celdas_desde_parametros():
    nb = json.loads((RAIZ / "notebooks" / "busqueda_recocido.ipynb").read_text(encoding="utf-8"))
    codigo = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    inicio = next(i for i, s in enumerate(codigo) if "INICIAL = " in s)
    return codigo[inicio:]


def correr_notebook(oraculo):
    descargas, curvas = [], []
    ayudas = types.ModuleType("ayudas")

    def entrega(grupo, config, semana, ruta="entrega.json"):
        d = {"grupo": grupo, "config": config, "semana": semana}
        Path(ruta).write_text(json.dumps(d, indent=1), encoding="utf-8")
        return d

    ayudas.entrega = entrega
    ayudas.curva = curvas.append
    colab = types.ModuleType("google.colab")
    colab.files = SimpleNamespace(download=descargas.append)
    sys.modules.update({"ayudas": ayudas, "google": types.ModuleType("google"), "google.colab": colab})

    carpeta = tempfile.mkdtemp()
    busqueda = [{"id": f"b{i}", "indice": i} for i in range(100)]
    ns = {"oraculo": oraculo, "busqueda": busqueda, "validacion": [], "GRUPO_DIR": str(RAIZ),
          "display": lambda tabla: None, "os": __import__("os")}
    with contextlib.redirect_stdout(io.StringIO()):
        for celda in celdas_desde_parametros():
            celda = celda.replace('"/content/drive/MyDrive/oraculo_adag1/final"', repr(f"{carpeta}/drive"))
            celda = celda.replace('"/content/entregas"', repr(f"{carpeta}/entregas"))
            exec(compile(celda, "<notebook>", "exec"), ns)
    ns["_descargas"], ns["_curvas"], ns["_carpeta"] = descargas, curvas, Path(carpeta)
    return ns


class BusquedaRecocido(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oraculo = OraculoFalso()
        cls.ns = correr_notebook(cls.oraculo)

    def test_parametros(self):
        self.assertEqual((self.ns["INICIAL"], self.ns["E"], self.ns["PRESUPUESTO"]), (INICIAL, 40, 4000))
        self.assertEqual(self.ns["PRIMERA"], {**dict(zip(RANURAS, INICIAL)), "temperatura": 0.0})

    def test_el_presupuesto_nunca_se_excede(self):
        r, consultas = self.ns["r"], self.ns["consultas"]
        self.assertEqual(r.evaluaciones, 40)
        self.assertEqual(consultas.consultas, 100 * r.evaluaciones)
        self.assertLessEqual(consultas.consultas, consultas.presupuesto)
        self.assertEqual(len(consultas.registro), consultas.consultas)

    def test_cada_configuracion_se_consulta_una_vez_en_las_100(self):
        ids = [f"b{i}" for i in range(100)]
        configs = [tupla(c) for c, _, _ in self.oraculo.evaluaciones]
        self.assertEqual(len(configs), len(set(configs)))
        self.assertEqual(len(configs), self.ns["r"].evaluaciones)
        self.assertEqual(configs[0], INICIAL)
        for _, consultadas, semilla in self.oraculo.evaluaciones:
            self.assertEqual((consultadas, semilla), (ids, 1))

    def test_elige_lo_mismo_que_el_recocido_del_simulador(self):
        esperado = recocido_sobre(lambda c: aciertos(self.oraculo.busqueda, c), K, 2026, 40, inicial=INICIAL)
        self.assertEqual(self.ns["r"], esperado)
        self.assertEqual(self.ns["ELEGIDA"], como_dict(esperado.config))
        self.assertGreaterEqual(esperado.aciertos, aciertos(self.oraculo.busqueda, INICIAL))

    def test_repetir_la_corrida_da_lo_mismo(self):
        """La reanudación tras un corte depende de esto: con la caché, lo ya hecho se repite igual."""
        self.assertEqual(correr_notebook(OraculoFalso())["r"], self.ns["r"])

    def test_valida_una_vez_la_ya_elegida_y_la_referencia(self):
        self.assertEqual(self.oraculo.validaciones, [self.ns["PRIMERA"], self.ns["ELEGIDA"]])

    def test_tabla_de_comparacion(self):
        tabla = self.ns["COMPARACION"]
        self.assertEqual(list(tabla["algoritmo"]), ["coordenadas (primera entrega)", "recocido"])
        self.assertAlmostEqual(tabla["busqueda_100"].iloc[0], aciertos(self.oraculo.busqueda, INICIAL) / 100)
        self.assertAlmostEqual(tabla["busqueda_100"].iloc[1], aciertos(self.oraculo.busqueda, self.ns["r"].config) / 100)
        self.assertAlmostEqual(tabla["validacion_87"].iloc[1], aciertos(self.oraculo.validacion, self.ns["r"].config) / 87)

    def test_registro_e_historial(self):
        registro = self.ns["REGISTRO"]
        self.assertEqual(len(registro), self.ns["r"].evaluaciones)
        self.assertEqual(tuple(registro[0][k] for k in RANURAS), INICIAL)
        self.assertEqual(max(x["aciertos"] for x in registro), self.ns["r"].aciertos)
        self.assertEqual(self.ns["_curvas"], [self.ns["historial"]])
        self.assertEqual(len(self.ns["historial"]), len(registro))

    def test_json_valido(self):
        d = json.loads((self.ns["_carpeta"] / "entregas" / "recocido.json").read_text(encoding="utf-8"))
        self.assertEqual(set(d), {"grupo", "config", "semana"})
        self.assertEqual(d["grupo"], "ADAG1")
        self.assertEqual(d["config"], self.ns["ELEGIDA"])
        self.assertTrue(all(type(d["config"][r]) is int and 0 <= d["config"][r] <= 7 for r in RANURAS))
        self.assertEqual(d["config"]["temperatura"], 0.0)

    def test_guarda_registros_y_descarga(self):
        for archivo in ("recocido.json", "registro_recocido.csv", "consultas_recocido.csv", "comparacion_recocido.csv"):
            self.assertTrue((self.ns["_carpeta"] / "drive" / archivo).exists(), archivo)
        self.assertEqual(len(self.ns["_descargas"]), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
