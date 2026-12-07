"""Pruebas de la eliminación sucesiva (Alg. 2.4.2), sus cotas y la variante de temperatura.

Solo biblioteca estándar. Los resultados esperados salen de la Tabla 2.1 del enunciado, de cuentas
hechas a mano, de la fórmula $R = \\lfloor \\log_2 |C| \\rfloor$ y del óptimo exacto (fuerza bruta),
que la eliminación sucesiva debe encontrar cuando cada ronda mide con todas las instancias y sin ruido.

Uso, desde cualquier carpeta:

    python pruebas/probar_eliminacion.py
"""
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulador.exacto import backtracking, nodos_peor_caso  # noqa: E402
from simulador.modelo import (Instancia, con_temperatura, configuraciones, fuerza_bruta, generar,  # noqa: E402
                              instancia_base, resuelve)
from simulador.ruidoso import (OraculoRuidoso, PresupuestoAgotado, complejidad_h2, consumo,  # noqa: E402
                               cota_karnin, cota_uniforme, eliminacion_sucesiva, factible,
                               n0_para_presupuesto, rondas)


class Espia(OraculoRuidoso):
    """Oráculo ruidoso que anota cada lote: (configuración, instancias)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lotes = []

    def consultar_lote(self, config, indices):
        self.lotes.append((config, list(indices)))
        return super().consultar_lote(config, indices)


class Rondas(unittest.TestCase):
    def test_totales_de_control_de_la_guia(self):
        # Guía de la segunda entrega: sobre las 32 768 configuraciones con n0 = 1 y n = 100 el
        # consumo es 280 376; con las tres temperaturas (98 304 configuraciones), 841 428.
        # Desde la ronda 7 (2^7 > 100) cada sobreviviente se evalúa en las 100 instancias.
        for tamano, total, R in ((32_768, 280_376, 15), (98_304, 841_428, 16)):
            plan = rondas(tamano, n0=1, n=100)
            self.assertEqual((consumo(tamano, 1, 100), len(plan)), (total, R))
            self.assertEqual([x.instancias for x in plan], [2 ** r for r in range(7)] + [100] * (R - 7))
            self.assertFalse(factible(tamano, 1, 100))
            self.assertLessEqual(total, tamano * min(R, 7 + 2))  # Proposición 14, con r0 = 7

    def test_reproduce_la_tabla_2_1(self):
        plan = rondas(144, n0=1, n=150)
        self.assertEqual([(x.configuraciones, x.instancias, x.consultas) for x in plan],
                         [(144, 1, 144), (72, 2, 144), (36, 4, 144), (18, 8, 144), (9, 16, 144),
                          (4, 32, 128), (2, 64, 128)])
        self.assertEqual(consumo(144, 1, 150), 976)
        self.assertLessEqual(976, 144 * 1 * 7)       # la cota del enunciado, 1008
        self.assertLess(976, 144 * 150)              # la evaluación exhaustiva, 21 600

    def test_numero_de_rondas_es_piso_de_log2(self):
        for tamano in range(1, 3000):
            self.assertEqual(len(rondas(tamano, 1, 10 ** 6)), math.floor(math.log2(tamano)), tamano)

    def test_consumo_acotado_por_c_n0_R_si_es_factible(self):
        for tamano in range(2, 600):
            for n0 in (1, 2, 3):
                R = math.floor(math.log2(tamano))
                n = n0 * 2 ** (R - 1)  # justo factible
                self.assertTrue(factible(tamano, n0, n))
                self.assertLessEqual(consumo(tamano, n0, n), tamano * n0 * R)
                for x in rondas(tamano, n0, n):
                    self.assertLessEqual(x.consultas, tamano * n0)

    def test_variante_de_temperatura_en_el_simulador(self):
        plan = rondas(432, n0=1, n=150)
        self.assertEqual(len(plan), 8)
        self.assertEqual(plan[-1].instancias, 128)   # 128 <= 150: factible
        self.assertTrue(factible(432, 1, 150))
        self.assertEqual(consumo(432, 1, 150), 3344)
        self.assertLessEqual(3344, 432 * 8)

    def test_infactible_recorta_a_n(self):
        # Oráculo real con temperatura: 243 * 3 = 729 candidatas y 100 instancias.
        self.assertFalse(factible(729, 1, 100))      # pediría 1 * 2^8 = 256 > 100
        plan = rondas(729, 1, 100)
        self.assertEqual([x.instancias for x in plan], [1, 2, 4, 8, 16, 32, 64, 100, 100])
        self.assertEqual(consumo(729, 1, 100), 5741)
        self.assertTrue(factible(243, 1, 100))
        self.assertEqual(consumo(243, 1, 100), 1621)

    def test_n0_para_presupuesto(self):
        for tamano, B, n in [(144, 976, 150), (144, 5000, 150), (243, 1944, 100), (729, 5832, 100), (144, 28800, 150)]:
            n0 = n0_para_presupuesto(tamano, B, n)
            self.assertLessEqual(consumo(tamano, n0, n), B)
            if n0 < n:
                self.assertGreater(consumo(tamano, n0 + 1, n), B)
        self.assertIsNone(n0_para_presupuesto(144, 975, 150))
        self.assertEqual(n0_para_presupuesto(243, 1944, 100), 1)


class Algoritmo(unittest.TestCase):
    def test_sin_ruido_y_con_todas_las_instancias_encuentra_el_optimo(self):
        for semilla in range(8):
            instancia = generar((3, 3, 2, 2), 40, 12, semilla)
            brazos = list(configuraciones(instancia))
            r = eliminacion_sucesiva(OraculoRuidoso(instancia, 10 ** 6, semilla), brazos, n0=instancia.n)
            self.assertEqual(r.elegida, fuerza_bruta(instancia)[1], semilla)

    def test_instancia_base(self):
        instancia = instancia_base()
        r = eliminacion_sucesiva(OraculoRuidoso(instancia, 10 ** 6, 1), list(configuraciones(instancia)), n0=150)
        self.assertEqual(r.elegida, (3, 1, 1, 0, 0))

    def test_gasta_lo_que_dice_el_plan_y_nunca_mas_que_B(self):
        instancia = instancia_base()
        brazos = list(configuraciones(instancia))
        for B in (976, 1500, 7200, 28800):
            o = OraculoRuidoso(instancia, B, 3, 0.05, 0.05)
            r = eliminacion_sucesiva(o, brazos)
            n0 = n0_para_presupuesto(144, B, 150)
            self.assertEqual(r.consultas, consumo(144, n0, 150))
            self.assertEqual((o.consultas, sum(r.tiradas)), (r.consultas, r.consultas))
            self.assertLessEqual(o.consultas, B)

    def test_rechaza_un_presupuesto_que_no_alcanza(self):
        instancia = instancia_base()
        with self.assertRaises(ValueError):
            eliminacion_sucesiva(OraculoRuidoso(instancia, 975, 1), list(configuraciones(instancia)))
        o = OraculoRuidoso(instancia, 500, 1)
        with self.assertRaises(PresupuestoAgotado):  # con n0 fijo, el oráculo corta antes de excederse
            eliminacion_sucesiva(o, list(configuraciones(instancia)), n0=1)
        self.assertLessEqual(o.consultas, 500)

    def test_cada_ronda_usa_instancias_distintas_y_las_mismas_para_todas(self):
        instancia = instancia_base()
        o = Espia(instancia, 10 ** 5, 1)
        eliminacion_sucesiva(o, list(configuraciones(instancia)), n0=2)
        plan = rondas(144, 2, 150)
        inicio = 0
        for ronda in plan:
            lotes = o.lotes[inicio:inicio + ronda.configuraciones]
            inicio += ronda.configuraciones
            self.assertEqual(len({c for c, _ in lotes}), ronda.configuraciones)
            self.assertEqual(len(set(lotes[0][1])), ronda.instancias)  # distintas
            self.assertTrue(all(ids == lotes[0][1] for _, ids in lotes))  # las mismas
        self.assertEqual(inicio, len(o.lotes))

    def test_conserva_la_mejor_mitad(self):
        # Sin ruido y con todas las instancias, la ronda 0 deja las 72 de mayor precisión.
        instancia = instancia_base()
        brazos = list(configuraciones(instancia))
        o = Espia(instancia, 10 ** 6, 1)
        eliminacion_sucesiva(o, brazos, n0=150)
        pasan = {c for c, _ in o.lotes[144:144 + 72]}
        exactas = sorted(range(144), key=lambda b: (-o.p(brazos[b]), b))[:72]
        self.assertEqual(pasan, {brazos[b] for b in exactas})

    def test_en_empate_gana_la_primera(self):
        # Tres configuraciones idénticas: ninguna mejora a otra.
        instancia = Instancia(((1, 1, 1),), (1,), 1)
        r = eliminacion_sucesiva(OraculoRuidoso(instancia, 100, 1), [(2,), (0,), (1,)], n0=1)
        self.assertEqual(r.elegida, (2,))

    def test_es_determinista(self):
        instancia = instancia_base()
        brazos = list(configuraciones(instancia))
        a = eliminacion_sucesiva(OraculoRuidoso(instancia, 3000, 4, 0.05, 0.05), brazos, semilla=7)
        b = eliminacion_sucesiva(OraculoRuidoso(instancia, 3000, 4, 0.05, 0.05), brazos, semilla=7)
        self.assertEqual(a, b)

    def test_el_lote_aplica_el_ruido(self):
        # (0,) resuelve la única instancia y (1,) no. Con ε = δ = 1 las respuestas se invierten.
        instancia = Instancia(((1, 0),), (1,), 1)
        o = OraculoRuidoso(instancia, 20, 1, epsilon=1.0, delta=1.0)
        self.assertEqual(o.consultar_lote((0,), [0] * 5) + o.consultar_lote((1,), [0] * 5), [0] * 5 + [1] * 5)
        o = OraculoRuidoso(instancia, 20, 1)
        self.assertEqual(o.consultar_lote((0,), [0] * 5) + o.consultar_lote((1,), [0] * 5), [1] * 5 + [0] * 5)

    def test_un_solo_brazo(self):
        r = eliminacion_sucesiva(OraculoRuidoso(instancia_base(), 0, 1), [(0, 0, 0, 0, 0)], n0=1)
        self.assertEqual((r.elegida, r.consultas), ((0, 0, 0, 0, 0), 0))

    def test_regla1_termina_en_un_optimo_de_una_ranura(self):
        # Sin ruido, los aciertos de la Regla 1 son exactos. Se parte de pocas candidatas para que
        # la ganadora de las rondas no sea ya el óptimo y la Regla 1 tenga que mejorarla.
        instancia = instancia_base()
        opciones = tuple(len(o) for o in instancia.opciones)
        brazos = [c for c in configuraciones(instancia) if c[0] == 0 and c[1] == 0]
        sin = eliminacion_sucesiva(OraculoRuidoso(instancia, 10 ** 6, 1), brazos, n0=1, semilla=3)
        o, traza = OraculoRuidoso(instancia, 10 ** 6, 1), []
        con = eliminacion_sucesiva(o, brazos, n0=1, semilla=3, opciones=opciones, traza=traza)
        exacto = {c: sum(1 for i in range(instancia.n) if resuelve(instancia, c, i)) for c in configuraciones(instancia)}
        # Las rondas son las mismas; la Regla 1 parte de su ganadora y nunca baja.
        self.assertEqual(traza[0], (sin.elegida, exacto[sin.elegida]))
        self.assertGreater(exacto[con.elegida], exacto[sin.elegida])
        # Ningún cambio de una sola ranura sube.
        for j, k in enumerate(opciones):
            for v in range(k):
                vecina = con.elegida[:j] + (v,) + con.elegida[j + 1:]
                self.assertLessEqual(exacto[vecina], exacto[con.elegida])
        # Cada configuración se mide una sola vez, en las n instancias, y se cuenta en el presupuesto.
        self.assertEqual(len({c for c, _ in traza}), len(traza))
        self.assertTrue(all(a == exacto[c] for c, a in traza))
        self.assertEqual(con.consultas, sin.consultas + instancia.n * len(traza))
        self.assertEqual(con.consultas, o.consultas)
        # Sin `opciones` el algoritmo es el entregado.
        self.assertEqual(sin, eliminacion_sucesiva(OraculoRuidoso(instancia, 10 ** 6, 1), brazos, n0=1, semilla=3))


class Cotas(unittest.TestCase):
    def test_h2_a_mano(self):
        # Brechas 0.1, 0.2, 0.5 -> i/Δ² = 2/0.01, 3/0.04, 4/0.25 = 200, 75, 16.
        self.assertAlmostEqual(complejidad_h2([0.5, 0.1, 0.2]), 200)

    def test_karnin_a_mano(self):
        brechas = [0.1, 0.2, 0.5]  # |C| = 4, log2 = 2
        B = 10_000
        self.assertAlmostEqual(cota_karnin(brechas, B), 3 * 2 * math.exp(-B / (8 * 200 * 2)))

    def test_uniforme_a_mano(self):
        brechas = [0.1, 0.2, 0.5]
        self.assertAlmostEqual(cota_uniforme(brechas, 400), sum(math.exp(-100 * d * d) for d in brechas))

    def test_las_cotas_son_probabilidades_y_decrecen_con_B(self):
        azar = random.Random(1)
        brechas = [azar.uniform(0.01, 0.5) for _ in range(50)]
        anterior = (1.0, 1.0)
        for B in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7):
            actual = (cota_uniforme(brechas, B), cota_karnin(brechas, B))
            self.assertTrue(all(0 <= x <= 1 for x in actual))
            self.assertTrue(all(x <= y for x, y in zip(actual, anterior)))
            anterior = actual
        self.assertLess(anterior[1], 1)

    def test_c_estrella_unico(self):
        with self.assertRaises(ValueError):
            complejidad_h2([0.0, 0.1])


class Temperatura(unittest.TestCase):
    def test_agrega_una_categoria_de_tres_niveles(self):
        base = instancia_base()
        t = con_temperatura(base, semilla=1)
        self.assertEqual((t.k, t.tamano_espacio), (base.k + (3,), 432))
        self.assertEqual((t.opciones[:5], t.requisitos, t.rho), (base.opciones, base.requisitos, base.rho))
        self.assertEqual(t, con_temperatura(base, semilla=1))

    def test_la_semilla_del_experimento_no_copia_la_categoria_1(self):
        # Con la misma semilla que `generar`, la temperatura repetiría las 3 primeras opciones de la
        # categoría 1; el experimento de la variante usa otra semilla para evitarlo.
        for semilla in range(30):
            base = generar((4, 3, 3, 2, 2), 150, 30, semilla)
            self.assertEqual(con_temperatura(base, semilla).opciones[-1], base.opciones[0][:3])
            self.assertNotEqual(con_temperatura(base, 1000 + semilla).opciones[-1], base.opciones[0][:3])

    def test_nunca_empeora_el_optimo(self):
        base = instancia_base()
        for semilla in range(5):
            self.assertGreaterEqual(backtracking(con_temperatura(base, semilla)).aciertos, 73)

    def test_backtracking_sigue_coincidiendo_con_la_fuerza_bruta(self):
        t = con_temperatura(instancia_base(), semilla=2)
        r = backtracking(t)
        self.assertEqual((r.aciertos, r.config), fuerza_bruta(t))
        self.assertLessEqual(r.nodos, nodos_peor_caso(t.k))
        self.assertEqual(nodos_peor_caso(t.k), 1 + 4 + 12 + 36 + 72 + 144 + 432)


if __name__ == "__main__":
    unittest.main(verbosity=2)
