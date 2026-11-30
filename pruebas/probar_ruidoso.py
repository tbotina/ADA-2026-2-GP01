"""Pruebas del oráculo ruidoso, el reparto uniforme y UCB1: solo biblioteca estándar.

Los resultados esperados salen de casos con $p_c \\in \\{0, 1\\}$ (sin azar), de cuentas exactas de
consultas y de las cotas teóricas: la de Hoeffding para el reparto uniforme (Prop. 2.4.1) y la de
Auer et al. (2002) para las consultas a brazos subóptimos en UCB1.

Uso, desde cualquier carpeta:

    python pruebas/probar_ruidoso.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulador.modelo import Instancia, aciertos, configuraciones, instancia_base  # noqa: E402
from simulador.ruidoso import OraculoRuidoso, PresupuestoAgotado, reparto_uniforme, ucb1  # noqa: E402


def bits(*reglas):
    return sum(1 << r for r in reglas)


def dos_brazos():
    """La configuración (0,) resuelve la única instancia y (1,) no: p = 1 y p = 0 sin ruido."""
    return Instancia(((bits(0), 0),), (bits(0),), 1)


class Oraculo(unittest.TestCase):
    def test_sin_ruido_responde_si_la_instancia_elegida_se_resuelve(self):
        o = OraculoRuidoso(dos_brazos(), presupuesto=20, semilla=1)
        self.assertEqual([o.consultar((0,)) for _ in range(10)], [1] * 10)
        self.assertEqual([o.consultar((1,)) for _ in range(10)], [0] * 10)

    def test_el_presupuesto_se_comprueba_antes_de_cada_consulta(self):
        o = OraculoRuidoso(dos_brazos(), presupuesto=3, semilla=1)
        for _ in range(3):
            o.consultar((0,))
        self.assertEqual((o.consultas, o.restante), (3, 0))
        with self.assertRaises(PresupuestoAgotado):
            o.consultar((0,))
        self.assertEqual(o.consultas, 3)  # la consulta rechazada no se cuenta

    def test_presupuesto_cero(self):
        with self.assertRaises(PresupuestoAgotado):
            OraculoRuidoso(dos_brazos(), presupuesto=0, semilla=1).consultar((0,))

    def test_p_exacto(self):
        instancia = instancia_base()
        o = OraculoRuidoso(instancia, 0, semilla=1, epsilon=0.1, delta=0.05)
        for config in [(0, 0, 0, 0, 0), (3, 1, 1, 0, 0)]:
            acc = aciertos(instancia, config) / instancia.n
            self.assertAlmostEqual(o.p(config), 0.9 * acc + 0.05 * (1 - acc))

    def test_la_frecuencia_converge_a_p(self):
        """Con 40 000 consultas, Hoeffding da |p̂ − p| < 0.02 con probabilidad > 1 − 2e^{-32}."""
        instancia = instancia_base()
        for epsilon, delta in [(0, 0), (0.1, 0.05), (0.3, 0.2)]:
            o = OraculoRuidoso(instancia, 40_000, semilla=7, epsilon=epsilon, delta=delta)
            config = (3, 1, 1, 0, 0)
            frecuencia = sum(o.consultar(config) for _ in range(40_000)) / 40_000
            self.assertLess(abs(frecuencia - o.p(config)), 0.02)

    def test_ruido_extremo(self):
        o = OraculoRuidoso(dos_brazos(), 20, semilla=1, epsilon=1, delta=1)
        self.assertEqual([o.consultar((0,)) for _ in range(5)], [0] * 5)  # resuelta, pero ε = 1
        self.assertEqual([o.consultar((1,)) for _ in range(5)], [1] * 5)  # no resuelta, pero δ = 1

    def test_es_determinista(self):
        respuestas = []
        for _ in range(2):
            o = OraculoRuidoso(instancia_base(), 500, semilla=3, epsilon=0.1, delta=0.1)
            respuestas.append([o.consultar((1, 0, 2, 1, 0)) for _ in range(500)])
        self.assertEqual(respuestas[0], respuestas[1])

    def test_rechaza_parametros_invalidos(self):
        for kw in [dict(presupuesto=-1), dict(presupuesto=1, epsilon=1.5), dict(presupuesto=1, delta=-0.1)]:
            with self.assertRaises(ValueError):
                OraculoRuidoso(dos_brazos(), semilla=1, **kw)


class RepartoUniforme(unittest.TestCase):
    def test_reparte_piso_de_B_entre_C(self):
        brazos = [(0,), (1,)]
        o = OraculoRuidoso(dos_brazos(), presupuesto=11, semilla=1)
        r = reparto_uniforme(o, brazos)
        self.assertEqual((r.tiradas, r.consultas, o.consultas), ([5, 5], 10, 10))
        self.assertEqual((r.elegida, r.estimaciones), ((0,), [1.0, 0.0]))

    def test_en_empate_elige_la_primera(self):
        instancia = Instancia(((bits(0), bits(0)),), (bits(0),), 1)
        r = reparto_uniforme(OraculoRuidoso(instancia, 10, semilla=1), [(1,), (0,)])
        self.assertEqual(r.elegida, (1,))

    def test_no_alcanza(self):
        with self.assertRaises(ValueError):
            reparto_uniforme(OraculoRuidoso(dos_brazos(), 1, semilla=1), [(0,), (1,)])
        with self.assertRaises(ValueError):
            reparto_uniforme(OraculoRuidoso(dos_brazos(), 1, semilla=1), [])

    def test_identifica_el_optimo_cuando_hoeffding_lo_garantiza(self):
        """Prop. 2.4.1: con m consultas por brazo, Pr[error] ≤ Σ e^{-m Δ_c²}. Se elige m con cota < 1 %."""
        instancia = instancia_base()
        brazos = list(configuraciones(instancia))
        o = OraculoRuidoso(instancia, 0, semilla=0)
        p = {c: o.p(c) for c in brazos}
        mejor = max(brazos, key=p.get)
        brechas = [p[mejor] - p[c] for c in brazos if c != mejor]
        m = 1
        while sum(math.exp(-m * d * d) for d in brechas) >= 0.01:
            m *= 2
        cota = sum(math.exp(-m * d * d) for d in brechas)
        self.assertLess(cota, 0.01)
        for semilla in range(3):
            r = reparto_uniforme(OraculoRuidoso(instancia, m * len(brazos), semilla=semilla), brazos)
            self.assertEqual(r.elegida, mejor)


class UCB1(unittest.TestCase):
    def test_primero_consulta_cada_brazo_una_vez(self):
        brazos = [(0,), (1,)]
        o = OraculoRuidoso(dos_brazos(), presupuesto=2, semilla=1)
        r = ucb1(o, brazos)
        self.assertEqual((r.tiradas, r.consultas), ([1, 1], 2))

    def test_indice_calculado_a_mano(self):
        """Tras (0,)→1 y (1,)→0, en t = 3: índice 1 + √(2 ln 3) frente a 0 + √(2 ln 3): consulta (0,)."""
        o = OraculoRuidoso(dos_brazos(), presupuesto=3, semilla=1)
        r = ucb1(o, [(0,), (1,)])
        self.assertEqual(r.tiradas, [2, 1])

    def test_gasta_exactamente_el_presupuesto(self):
        instancia = instancia_base()
        brazos = list(configuraciones(instancia))[:20]
        for B in (20, 21, 137, 1000):
            o = OraculoRuidoso(instancia, B, semilla=2, epsilon=0.05, delta=0.05)
            r = ucb1(o, brazos)
            self.assertEqual((r.consultas, sum(r.tiradas), o.consultas), (B, B, B))

    def test_concentra_las_consultas_en_el_mejor(self):
        r = ucb1(OraculoRuidoso(dos_brazos(), 1000, semilla=1), [(0,), (1,)])
        self.assertEqual(r.elegida, (0,))
        self.assertGreater(r.tiradas[0], 900)

    def test_sigue_explorando_el_brazo_malo(self):
        """Con p = 1 y p = 0 sin azar, (1,) se consulta cuando √(2 ln t / n) > 1 + √(2 ln t / n_mejor):
        unas 2 ln B veces. Un voraz, sin el término de exploración, no volvería a consultarlo."""
        for B, esperado in [(100, 6), (1000, 12), (10_000, 17)]:
            r = ucb1(OraculoRuidoso(dos_brazos(), B, semilla=1), [(0,), (1,)])
            self.assertEqual(r.tiradas[1], esperado)
            self.assertLessEqual(r.tiradas[1], 2 * math.log(B) + 1)

    def test_cota_de_auer_sobre_los_brazos_suboptimos(self):
        """E[n_c] ≤ 8 ln B / Δ_c² + 1 + π²/3 (Auer et al., 2002, Teorema 1). Se comprueba el promedio."""
        instancia = instancia_base()
        brazos = [(3, 1, 1, 0, 0), (0, 0, 0, 0, 0), (1, 2, 0, 1, 1), (2, 0, 2, 0, 1)]
        B, repeticiones = 3000, 20
        o = OraculoRuidoso(instancia, 0, semilla=0)
        p = [o.p(c) for c in brazos]
        mejor = max(range(len(brazos)), key=lambda i: p[i])
        promedio = [0.0] * len(brazos)
        for semilla in range(repeticiones):
            r = ucb1(OraculoRuidoso(instancia, B, semilla=semilla), brazos)
            for i, n in enumerate(r.tiradas):
                promedio[i] += n / repeticiones
        comprobadas = 0
        for i in range(len(brazos)):
            if i != mejor and p[mejor] > p[i]:
                cota = 8 * math.log(B) / (p[mejor] - p[i]) ** 2 + 1 + math.pi ** 2 / 3
                if cota < B:  # si la cota supera a B, no dice nada
                    self.assertLessEqual(promedio[i], cota)
                    comprobadas += 1
        self.assertGreater(comprobadas, 0)
        self.assertEqual(max(range(len(brazos)), key=lambda i: promedio[i]), mejor)

    def test_es_determinista(self):
        instancia = instancia_base()
        brazos = list(configuraciones(instancia))[:30]
        a = ucb1(OraculoRuidoso(instancia, 600, semilla=4, epsilon=0.1, delta=0.1), brazos)
        b = ucb1(OraculoRuidoso(instancia, 600, semilla=4, epsilon=0.1, delta=0.1), brazos)
        self.assertEqual(a, b)

    def test_no_alcanza(self):
        with self.assertRaises(ValueError):
            ucb1(OraculoRuidoso(dos_brazos(), 1, semilla=1), [(0,), (1,)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
