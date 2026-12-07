"""Pruebas de `notebooks/evaluacion.ipynb`: ejecuta sus celdas (desde la sección 2) con módulos
falsos de `oraculo`, `ayudas`, `torch` y `transformers`, sin GPU ni Colab.

El oráculo falso responde con una precisión que depende solo de la configuración, así que se sabe
qué debe mostrar cada tabla. Se comprueba que se evalúan todos los JSON de `entregas/` y el de la
raíz, en el orden del informe; que una configuración repetida se evalúa una sola vez; que los JSON
inválidos se informan y no se evalúan; que la sección 7 exporta y descarga los resultados; que sin `entregas/` local se clona el repositorio (y se pasa
a `entrega-final` si `main` todavía no tiene la carpeta); que con `datos_prueba.json` se usa
`evaluar` y no `validar`, y que los JSON reales del repositorio son válidos.

Uso, desde cualquier carpeta (requiere pandas, que el notebook usa para sus tablas):

    python pruebas/probar_evaluacion.py
"""
import contextlib
import io
import json
import os
import subprocess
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
RANURAS = ("rol", "estrategia", "formato", "estilo", "cierre")
TEMPERATURAS = (0.0, 0.3, 0.7)
ORDEN = ["coordenadas", "uniforme", "ucb1", "eliminacion_sucesiva", "eliminacion_sucesiva_temperatura", "recocido"]


def config(*valores, temperatura=0.0):
    return {**dict(zip(RANURAS, valores)), "temperatura": temperatura}


def entrega(c, semana=2):
    return {"grupo": "ADAG1", "config": c, "semana": semana}


PRIMERA = config(0, 5, 0, 2, 3)
UNIFORME = config(1, 5, 3, 1, 3)
UCB1 = config(3, 7, 3, 1, 3)


def aciertos_falsos(c, n):
    """Aciertos deterministas que dependen solo de la configuración."""
    return (sum((i + 1) * c[r] for i, r in enumerate(RANURAS)) + int(10 * c["temperatura"])) % (n // 3)


class OraculoFalso:
    def __init__(self, modelo, busqueda, validacion, lote=None, presupuesto=None):
        self.validacion = validacion
        self.validaciones, self.evaluaciones = [], []

    def _resultado(self, c, n):
        a = aciertos_falsos(c, n)
        trazas = [{"id": i, "violo": f"familia{i % 3}:regla", "salida": "..."} for i in range(n - a)]
        return SimpleNamespace(precision=a / n, trazas=trazas, n=n)

    def validar(self, c, n=None):
        self.validaciones.append(dict(c))
        return self._resultado(c, len(self.validacion))

    def evaluar(self, c, instancias, semilla=1):
        self.evaluaciones.append((dict(c), len(instancias), semilla))
        return self._resultado(c, len(instancias))


def instalar_modulos(registro):
    oraculo = types.ModuleType("oraculo")
    oraculo.RANURAS, oraculo.TEMPERATURAS = RANURAS, TEMPERATURAS

    def crear(*args, **kwargs):
        registro["oraculo"] = OraculoFalso(*args, **kwargs)
        return registro["oraculo"]

    oraculo.Oraculo = crear
    ayudas = types.ModuleType("ayudas")
    ayudas.cargar_modelo = lambda nombre: registro.setdefault("modelo", nombre)
    ayudas.cargar_datos = lambda ruta="datos_visibles.json": (
        json.loads(Path(ruta).read_text(encoding="utf-8")) if ruta != "datos_visibles.json" else list(range(187)))
    ayudas.dividir = lambda datos: (datos[:100], datos[100:])
    ayudas.ver_prompt = lambda c, x: f"prompt de {c}"
    torch = types.ModuleType("torch")
    torch.__version__ = "falso"
    torch.cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "GPU falsa")
    transformers = types.ModuleType("transformers")
    transformers.__version__ = "falso"
    colab = types.ModuleType("google.colab")
    colab.files = SimpleNamespace(upload=lambda: registro["subir"](),
                                  download=lambda ruta: registro.setdefault("descargas", []).append(ruta))
    sys.modules.update({"oraculo": oraculo, "ayudas": ayudas, "torch": torch, "transformers": transformers,
                        "google": types.ModuleType("google"), "google.colab": colab})


def celdas_desde_entregas():
    nb = json.loads((RAIZ / "notebooks" / "evaluacion.ipynb").read_text(encoding="utf-8"))
    codigo = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    inicio = next(i for i, s in enumerate(codigo) if "def verificar_entrega" in s)
    return codigo[inicio:]


def escribir(carpeta, archivos):
    """archivos: {ruta relativa: dict o texto crudo}."""
    for ruta, contenido in archivos.items():
        destino = Path(carpeta) / ruta
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(contenido if isinstance(contenido, str) else json.dumps(contenido, indent=1),
                           encoding="utf-8")


def correr_notebook(locales=None, remotos=None, subidos=None):
    """Ejecuta el notebook en una carpeta de trabajo nueva.

    locales: archivos en el directorio de trabajo. remotos: {rama: archivos} que «clona» un git
    falso. subidos: {nombre: dict} que devuelve `files.upload`.
    """
    registro = {"clones": [], "subir": lambda: {n: json.dumps(d).encode() for n, d in (subidos or {}).items()}}
    instalar_modulos(registro)
    trabajo = tempfile.mkdtemp()
    grupo = Path(trabajo) / "_grupo"
    escribir(trabajo, locales or {})
    run_real = subprocess.run

    def run_falso(args, *a, **k):
        assert args[:2] == ["git", "clone"], args
        rama = args[args.index("-b") + 1]
        registro["clones"].append(rama)
        if rama not in (remotos or {}):
            return SimpleNamespace(returncode=128)
        escribir(args[-1], remotos[rama])
        return SimpleNamespace(returncode=0)

    anterior = os.getcwd()
    os.chdir(trabajo)
    subprocess.run = run_falso
    ns = {"display": lambda tabla: registro.setdefault("tablas", []).append(tabla)}
    try:
        with contextlib.redirect_stdout(io.StringIO()) as salida:
            for celda in celdas_desde_entregas():
                celda = celda.replace('"/content/grupo"', repr(str(grupo)))
                exec(compile(celda, "<notebook>", "exec"), ns)
    finally:
        subprocess.run = run_real
        os.chdir(anterior)
    ns.update(_registro=registro, _salida=salida.getvalue(), _trabajo=Path(trabajo))
    return ns


def completas(raiz=PRIMERA):
    """Los seis JSON por algoritmo más el de la raíz. Como en la corrida real, las dos eliminaciones
    sucesivas (con y sin temperatura) y el recocido eligieron la configuración de la primera entrega."""
    return {
        "entregas/recocido.json": entrega(PRIMERA),
        "entregas/ucb1.json": entrega(UCB1),
        "entregas/coordenadas.json": entrega(PRIMERA),
        "entregas/eliminacion_sucesiva_temperatura.json": entrega(PRIMERA),
        "entregas/uniforme.json": entrega(UNIFORME),
        "entregas/eliminacion_sucesiva.json": entrega(PRIMERA),
        "entrega.json": entrega(raiz),
    }


class TodasLasEntregas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = correr_notebook(locales=completas())
        cls.oraculo = cls.ns["_registro"]["oraculo"]

    def test_orden_del_informe_y_la_raiz_al_final(self):
        self.assertEqual(list(self.ns["ENTREGAS"]), ORDEN + ["entrega.json (raíz)"])
        self.assertEqual(list(self.ns["TABLA"]["entrega"]), ORDEN + ["entrega.json (raíz)"])
        self.assertEqual(self.ns["INVALIDAS"], {})
        self.assertEqual(self.ns["ORIGEN"], "directorio de trabajo")
        self.assertEqual(self.ns["_registro"]["clones"], [])

    def test_cada_configuracion_distinta_se_valida_una_vez(self):
        claves = [tuple(c[r] for r in RANURAS) + (c["temperatura"],) for c in self.oraculo.validaciones]
        self.assertEqual(len(claves), len(set(claves)))
        self.assertEqual(len(claves), 3)  # 7 archivos: las eliminaciones sucesivas, el recocido y la raíz repiten la primera
        self.assertEqual(self.oraculo.validaciones[0], PRIMERA)
        self.assertEqual(self.oraculo.evaluaciones, [])

    def test_precision_de_cada_entrega(self):
        for fila in self.ns["TABLA"].itertuples():
            c = self.ns["ENTREGAS"][fila.entrega]["config"]
            self.assertAlmostEqual(fila.precision, aciertos_falsos(c, 87) / 87)
            self.assertEqual((fila.aciertos, fila.instancias), (aciertos_falsos(c, 87), 87))
            self.assertEqual(fila.temperatura, c["temperatura"])
        filas = self.ns["TABLA"].set_index("entrega")
        for repetida in ("eliminacion_sucesiva", "eliminacion_sucesiva_temperatura", "recocido", "entrega.json (raíz)"):
            self.assertEqual(filas.loc[repetida, "precision"], filas.loc["coordenadas", "precision"])

    def test_fallos_por_familia_y_exportacion(self):
        familias = self.ns["FAMILIAS"]
        self.assertEqual(list(familias.columns), list(self.ns["PRIMERO"].values()))
        self.assertEqual(len(familias.columns), 3)  # una columna por configuración distinta
        for k, r in self.ns["RESULTADOS"].items():
            self.assertEqual(familias[self.ns["PRIMERO"][k]].sum(), len(r.trazas))

        # Sección 7: las tablas de las secciones 4 y 5 y las trazas se exportan y se descargan.
        import zipfile
        descargas = self.ns["_registro"]["descargas"]
        self.assertEqual(len(descargas), 1)
        with zipfile.ZipFile(descargas[0]) as z:
            nombres = set(z.namelist())
            resumen = json.loads(z.read("resumen.json"))
        self.assertEqual(nombres, {"resumen.json", "precision_por_entrega.csv", "fallos_por_familia.csv",
                                   "trazas_coordenadas.csv", "trazas_uniforme.csv", "trazas_ucb1.csv"})
        self.assertEqual([e["entrega"] for e in resumen["entregas"]], ORDEN + ["raiz"])
        for e in resumen["entregas"]:
            self.assertEqual((e["aciertos"], e["instancias"]), (aciertos_falsos(e["config"], 87), 87))
        self.assertTrue(resumen["evaluado_sobre"].startswith("validación"))

    def test_comparacion_con_lo_registrado(self):
        comparacion = self.ns["COMPARACION"].set_index("entrega")
        self.assertTrue(comparacion.loc["coordenadas", "config_igual"])
        self.assertTrue(comparacion.loc["entrega.json (raíz)", "config_igual"])
        self.assertTrue(comparacion.loc["uniforme", "config_igual"])
        self.assertTrue(comparacion.loc["eliminacion_sucesiva_temperatura", "config_igual"])
        self.assertTrue(comparacion.loc["recocido", "config_igual"])
        self.assertEqual(comparacion.loc["recocido", "validacion_registrada"], 0.172)
        self.assertEqual(comparacion.loc["ucb1", "validacion_registrada"], 0.138)
        self.assertEqual(comparacion.loc["coordenadas", "validacion_registrada"], 0.172)
        self.assertIn("coinciden con las registradas", self.ns["_salida"])

    def test_prompt_de_la_principal(self):
        self.assertIn(f"prompt de {PRIMERA}", self.ns["_salida"])
        self.assertEqual(self.ns["_registro"]["modelo"], "qwen17b")


class EntregasInvalidas(unittest.TestCase):
    def test_se_informan_y_no_se_evaluan(self):
        malas = {
            "entregas/uniforme.json": entrega(config(1, 5, 9, 1, 3)),                  # opción fuera de rango
            "entregas/ucb1.json": {**entrega(UCB1), "nota": "x"},                      # campo de más
            "entregas/recocido.json": "{no es json",                                  # ilegible
            "entregas/eliminacion_sucesiva.json": entrega({**PRIMERA, "temperatura": 0.5}),
            "entregas/eliminacion_sucesiva_temperatura.json": entrega(PRIMERA, semana="2"),
            "entregas/otra.json": [1, 2],                                             # no es objeto
            "entregas/coordenadas.json": entrega({**PRIMERA, "rol": True}),           # bool no es int
        }
        ns = correr_notebook(locales={**malas, "entrega.json": entrega(PRIMERA)})
        self.assertEqual(list(ns["ENTREGAS"]), ["entrega.json (raíz)"])
        self.assertEqual(set(ns["INVALIDAS"]), {Path(r).stem for r in malas})
        self.assertEqual(ns["_registro"]["oraculo"].validaciones, [PRIMERA])
        self.assertIn("INVÁLIDO", ns["_salida"])

    def test_config_distinta_de_la_registrada(self):
        ns = correr_notebook(locales={"entregas/ucb1.json": entrega(UNIFORME)})
        self.assertFalse(ns["COMPARACION"].set_index("entrega").loc["ucb1", "config_igual"])
        self.assertIn("ATENCIÓN", ns["_salida"])

    def test_sin_ninguna_valida_se_detiene(self):
        with self.assertRaises(AssertionError):
            correr_notebook(locales={"entregas/ucb1.json": "[]"})


class Origen(unittest.TestCase):
    def test_sin_carpeta_local_clona_main(self):
        ns = correr_notebook(remotos={"main": completas(), "entrega-final": completas()})
        self.assertEqual(ns["_registro"]["clones"], ["main"])
        self.assertIn("rama main", ns["ORIGEN"])
        self.assertEqual(len(ns["ENTREGAS"]), 7)

    def test_si_main_no_tiene_entregas_usa_entrega_final(self):
        ns = correr_notebook(remotos={"main": {"entrega.json": entrega(PRIMERA)}, "entrega-final": completas()})
        self.assertEqual(ns["_registro"]["clones"], ["main", "entrega-final"])
        self.assertIn("rama entrega-final", ns["ORIGEN"])
        self.assertEqual(len(ns["ENTREGAS"]), 7)

    def test_sin_repositorio_pide_subir(self):
        ns = correr_notebook(subidos={"ucb1.json": entrega(UCB1), "entrega.json": entrega(PRIMERA)})
        self.assertEqual(ns["_registro"]["clones"], ["main", "entrega-final"])
        self.assertEqual(ns["ORIGEN"], "archivos subidos")
        self.assertEqual(list(ns["ENTREGAS"]), ["ucb1", "entrega.json (raíz)"])

    def test_faltantes_se_avisan(self):
        ns = correr_notebook(locales={"entregas/coordenadas.json": entrega(PRIMERA)})
        self.assertIn("No se encontraron", ns["_salida"])
        self.assertIn("entregas/recocido.json", ns["_salida"])


class DatosDePrueba(unittest.TestCase):
    def test_con_datos_prueba_usa_evaluar(self):
        ns = correr_notebook(locales={"entregas/coordenadas.json": entrega(PRIMERA),
                                      "datos_prueba.json": json.dumps(list(range(30)))})
        oraculo = ns["_registro"]["oraculo"]
        self.assertEqual(oraculo.validaciones, [])
        self.assertEqual(oraculo.evaluaciones, [(PRIMERA, 30, 1)])
        self.assertEqual(ns["TABLA"]["instancias"].iloc[0], 30)
        self.assertTrue(ns["COMPARACION"]["diferencia"].isna().all())
        resumen = json.loads((ns["_trabajo"] / "resultados_ADAG1" / "resumen.json").read_text(encoding="utf-8"))
        self.assertEqual(resumen["evaluado_sobre"], "datos_prueba.json (30 instancias)")
        self.assertEqual(resumen["entregas"][0]["instancias"], 30)


class ArchivosDelRepositorio(unittest.TestCase):
    """Los JSON reales del repositorio pasan la comprobación del notebook."""

    def test_son_validos(self):
        ns = correr_notebook(locales={str(p.relative_to(RAIZ)): p.read_text(encoding="utf-8")
                                      for p in [RAIZ / "entrega.json", *sorted((RAIZ / "entregas").glob("*.json"))]})
        self.assertEqual(ns["INVALIDAS"], {})
        self.assertIn("coordenadas", ns["ENTREGAS"])

    def test_coordenadas_es_la_primera_entrega(self):
        raiz = json.loads((RAIZ / "entrega.json").read_text(encoding="utf-8"))
        coordenadas = json.loads((RAIZ / "entregas" / "coordenadas.json").read_text(encoding="utf-8"))
        self.assertEqual(coordenadas, raiz)


if __name__ == "__main__":
    unittest.main(verbosity=2)
