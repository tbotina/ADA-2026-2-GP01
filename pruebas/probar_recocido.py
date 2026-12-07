"""Pruebas del recocido simulado (variante de la búsqueda local): solo biblioteca estándar.

La referencia es el backtracking (`simulador/exacto.py`), ya probado contra la fuerza bruta. El
recocido es aleatorio, pero con semilla fija: cada prueba fija la semilla y comprueba propiedades
que deben valer para cualquiera (presupuesto, mejor vista, criterio de aceptación).

Uso, desde cualquier carpeta:

    python pruebas/probar_recocido.py
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulador.exacto import backtracking  # noqa: E402
from simulador.heuristica import busqueda_local  # noqa: E402
from simulador.instancias import contraejemplo  # noqa: E402
from simulador.modelo import Instancia, aciertos, generar, instancia_base  # noqa: E402
from simulador.recocido import recocido, recocido_sobre, temperatura  # noqa: E402


def bits(*reglas):
    return sum(1 << r for r in reglas)


class Contador:
    """Función objetivo que cuenta cuántas veces se la llama con cada configuración."""

    def __init__(self, instancia):
        self.instancia = instancia
        self.llamadas = {}

    def __call__(self, config):
        self.llamadas[config] = self.llamadas.get(config, 0) + 1
        return aciertos(self.instancia, config)


class Presupuesto(unittest.TestCase):
    def test_cada_configuracion_se_evalua_una_sola_vez(self):
        instancia = instancia_base()
        for semilla in range(10):
            contador = Contador(instancia)
            r = recocido_sobre(contador, instancia.k, semilla, evaluaciones=40)
            self.assertTrue(all(v == 1 for v in contador.llamadas.values()))
            self.assertEqual(len(contador.llamadas), r.evaluaciones)

    def test_nunca_excede_el_presupuesto(self):
        azar = random.Random(7)
        for semilla in range(30):
            instancia = generar(tuple(azar.randint(2, 4) for _ in range(azar.randint(2, 6))), 40, 15, semilla)
            presupuesto = azar.randint(1, 50)
            r = recocido(instancia, semilla, presupuesto)
            self.assertLessEqual(r.evaluaciones, presupuesto)
            self.assertLessEqual(r.evaluaciones, instancia.tamano_espacio)

    def test_el_reinicio_gasta_todo_el_presupuesto(self):
        """En la base, al enfriarse se queda sin vecinos nuevos: sin reinicio usaba unas 34 de 60."""
        r = recocido(instancia_base(), 0, 60)
        self.assertEqual(r.evaluaciones, 60)
        self.assertGreaterEqual(r.reinicios, 1)

    def test_sin_estancamiento_no_reinicia(self):
        """Paisaje plano en un hipercubo grande: casi todo vecino es nuevo y nunca se acumulan
        5V propuestas repetidas seguidas, aunque en total se repitan muchas."""
        instancia = Instancia(((0, 0),) * 12, (bits(0),), 1)
        for semilla in range(10):
            r = recocido(instancia, semilla, 1000)
            self.assertEqual((r.evaluaciones, r.reinicios), (1000, 0))

    def test_un_reinicio_no_pasa_el_presupuesto(self):
        """En frío desde la trampa: evalúa los 6 vecinos (7 con la trampa), no se mueve y reinicia;
        el reinicio que cae en una nueva gasta la evaluación 8. Ahí debe parar, sin evaluar un
        vecino más."""
        instancia = contraejemplo(10, 6)
        for semilla in range(10):
            contador = Contador(instancia)
            r = recocido_sobre(contador, instancia.k, semilla, 8, inicial=(0,) * 6, t_inicial=1e-9, t_final=1e-9)
            self.assertEqual((len(contador.llamadas), r.evaluaciones), (8, 8))
            self.assertGreaterEqual(r.reinicios, 1)

    def test_el_vecino_propuesto_es_distinto(self):
        """Con una categoría de 2 opciones, el primer paso tiene que proponer la otra."""
        instancia = Instancia(((bits(0), bits(1)),), (bits(1),), 2)
        for semilla in range(10):
            r = recocido(instancia, semilla, 2, inicial=(0,))
            self.assertEqual((r.config, r.evaluaciones, r.pasos), ((1,), 2, 1))

    def test_para_al_ver_todo_el_espacio(self):
        """Con más presupuesto que configuraciones no sigue dando vueltas hasta el tope de pasos."""
        instancia = Instancia(((bits(0), bits(1)),), (bits(1),), 2)
        r = recocido(instancia, 0, 10, inicial=(0,))
        self.assertEqual((r.config, r.evaluaciones, r.pasos), ((1,), 2, 1))

    def test_con_presupuesto_uno_solo_evalua_la_inicial(self):
        r = recocido(instancia_base(), 3, 1, inicial=(1, 2, 0, 1, 0))
        self.assertEqual((r.config, r.evaluaciones, r.pasos), ((1, 2, 0, 1, 0), 1, 0))


class Resultado(unittest.TestCase):
    def test_misma_semilla_mismo_recorrido(self):
        instancia = instancia_base()
        self.assertEqual(recocido(instancia, 5, 30), recocido(instancia, 5, 30))

    def test_devuelve_la_mejor_vista_y_su_valor(self):
        instancia = instancia_base()
        for semilla in range(20):
            contador = Contador(instancia)
            r = recocido_sobre(contador, instancia.k, semilla, evaluaciones=25)
            self.assertEqual(r.aciertos, aciertos(instancia, r.config))
            self.assertEqual(r.aciertos, max(aciertos(instancia, c) for c in contador.llamadas))
            self.assertIn(r.config, contador.llamadas)

    def test_un_reinicio_tambien_puede_dar_la_mejor(self):
        """En frío no baja de la trampa: solo sale si un reinicio cae cerca o en el óptimo."""
        instancia = contraejemplo(10, 3)
        for semilla in range(30):
            contador = Contador(instancia)
            r = recocido_sobre(contador, instancia.k, semilla, 8, inicial=(0, 0, 0), t_inicial=1e-9, t_final=1e-9)
            self.assertEqual(r.aciertos, max(aciertos(instancia, c) for c in contador.llamadas))

    def test_si_recorre_todo_el_espacio_da_el_optimo(self):
        azar = random.Random(11)
        completos = 0
        for semilla in range(40):
            instancia = generar(tuple(azar.randint(2, 3) for _ in range(3)), 30, 12, semilla)
            r = recocido(instancia, semilla, instancia.tamano_espacio)
            if r.evaluaciones == instancia.tamano_espacio:
                completos += 1
                self.assertEqual(r.aciertos, backtracking(instancia).aciertos)
        self.assertGreater(completos, 0)

    def test_inicial_al_azar_dentro_del_espacio(self):
        instancia = instancia_base()
        for semilla in range(20):
            r = recocido(instancia, semilla, 1)
            self.assertTrue(all(0 <= o < kj for o, kj in zip(r.config, instancia.k)))

    def test_igual_sobre_la_instancia_y_sobre_la_funcion(self):
        instancia = instancia_base()
        self.assertEqual(recocido(instancia, 2, 30),
                         recocido_sobre(lambda c: aciertos(instancia, c), instancia.k, 2, 30))

    def test_categorias_de_una_sola_opcion(self):
        instancia = Instancia(((bits(0),), (bits(1),)), (bits(0, 1),), 2)
        r = recocido(instancia, 0, 10)
        self.assertEqual((r.aciertos, r.config, r.evaluaciones, r.pasos), (1, (0, 0), 1, 0))
        # Mezcladas: solo se mueve la categoría de tres opciones.
        instancia = Instancia(((bits(0),), (0, 0, bits(1))), (bits(0, 1),), 2)
        for semilla in range(5):
            r = recocido(instancia, semilla, 3, inicial=(0, 0))
            self.assertEqual((r.aciertos, r.config, r.evaluaciones), (1, (0, 2), 3))


class Aceptacion(unittest.TestCase):
    def test_enfriamiento_geometrico(self):
        self.assertAlmostEqual(temperatura(0, 4, 0.5), 4)
        self.assertAlmostEqual(temperatura(1, 4, 0.5), 0.5)
        self.assertAlmostEqual(temperatura(0.5, 4, 1), 2)  # media geométrica
        self.assertAlmostEqual(temperatura(3, 4, 0.5), 0.5)  # no baja de t_final
        valores = [temperatura(f / 10, 4, 0.5) for f in range(11)]
        self.assertEqual(valores, sorted(valores, reverse=True))

    def test_casi_en_cero_no_acepta_empeorar(self):
        instancia = instancia_base()
        for semilla in range(10):
            r = recocido(instancia, semilla, 60, t_inicial=1e-9, t_final=1e-9)
            self.assertEqual(r.peores_aceptados, 0)

    def test_caliente_acepta_empeorar(self):
        r = recocido(instancia_base(), 0, 60, t_inicial=1000, t_final=1000)
        self.assertGreater(r.peores_aceptados, 0)


class ContraejemploDelEnunciado(unittest.TestCase):
    """Ejemplo 2.1: la búsqueda local se queda en 1 desde la trampa; el recocido sale."""

    def test_sale_de_la_trampa_con_dos_categorias(self):
        for q in (2, 10, 1000):
            instancia = contraejemplo(q)
            self.assertEqual(busqueda_local(instancia, (0, 0)).aciertos, 1)
            for semilla in range(20):
                r = recocido(instancia, semilla, 4, inicial=(0, 0))
                self.assertEqual((r.aciertos, r.config), (q, (1, 1)))
                self.assertGreaterEqual(r.peores_aceptados + r.reinicios, 1)  # bajar a 0 o saltar

    def test_sale_de_la_trampa_con_mas_categorias(self):
        instancia = contraejemplo(10, 4)
        llegan = sum(recocido(instancia, s, 16, inicial=(0,) * 4).aciertos == 10 for s in range(20))
        self.assertGreaterEqual(llegan, 15)


class ParametrosInvalidos(unittest.TestCase):
    def test_rechaza_parametros_invalidos(self):
        instancia = instancia_base()
        with self.assertRaises(ValueError):
            recocido(instancia, 0, 0)
        with self.assertRaises(ValueError):
            recocido(instancia, 0, 10, t_inicial=1, t_final=2)
        with self.assertRaises(ValueError):
            recocido(instancia, 0, 10, t_inicial=1, t_final=0)
        with self.assertRaises(ValueError):
            recocido(instancia, 0, 10, inicial=(0, 0))


if __name__ == "__main__":
    unittest.main()
