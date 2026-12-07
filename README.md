# Proyecto Oráculo — Grupo ADAG1

Análisis y Diseño de Algoritmos · 2026-B · Universidad de Caldas

| | |
|---|---|
| **Subproyecto** | 1 — Proyecto Oráculo: configuración de prompt con un oráculo |
| **Grupo** | ADAG1 |
| **Integrante** | Tania Botina |
| **Versión** | Entrega final (7 de diciembre de 2026), rama `main` |
| **Repositorio** | https://github.com/tbotina/ADA-2026-2-GP01 (fork de [JuManoel/ADA-2026-2-GP01](https://github.com/JuManoel/ADA-2026-2-GP01)) |

El problema es elegir, entre 32 768 combinaciones de instrucciones (5 ranuras con 8 opciones cada una) y 3 temperaturas, la configuración de prompt que hace que un modelo de lenguaje cumpla más restricciones de formato. El enunciado lo estudia en dos partes:

- **Parte 1, oráculo exacto:** se sabe qué reglas satisface cada opción. Encontrar la mejor configuración es NP-difícil (reducción desde 3-SAT).
- **Parte 2, oráculo ruidoso:** solo se puede consultar, con un presupuesto $B$ de consultas. La dificultad es de complejidad de muestreo.

Este repositorio tiene las dos mitades del trabajo:

- un **simulador** del modelo del enunciado, sin GPU, donde corren todos los algoritmos con el óptimo conocido y se hacen las mediciones;
- la aplicación al **oráculo real** del curso (un modelo de lenguaje en Colab), donde cada algoritmo que puede correr ahí deja su propio `entrega.json`.

El enunciado, las reglas y la API del oráculo están en [README_curso.md](README_curso.md). El método, el código y su uso están en el [manual técnico](MANUAL_TECNICO.md).

## Algoritmos

| Algoritmo | Parte | Código | Simulador | Oráculo real |
|---|---|---|---|---|
| Búsqueda por coordenadas en dos fases (primera entrega) | Caso base | `notebooks/busqueda.ipynb` | — | [`entregas/coordenadas.json`](entregas/coordenadas.json) |
| Backtracking con poda (exacto) | 1 | `simulador/exacto.py` | Sí | No: su cota necesita las reglas de cada opción, que el oráculo real no muestra |
| Búsqueda local por coordenadas (heurística) | 1 | `simulador/heuristica.py` | Sí | Es la fase 1 de la búsqueda de la primera entrega |
| Recocido simulado (variante de la búsqueda local) | 1 | `simulador/recocido.py` | Sí | `entregas/recocido.json` |
| Reparto uniforme | 2 | `simulador/ruidoso.py` | Sí | `entregas/uniforme.json` |
| UCB1 (variante del reparto uniforme) | 2 | `simulador/ruidoso.py` | Sí | `entregas/ucb1.json` |
| Eliminación sucesiva | 2 | `simulador/ruidoso.py` | Sí | `entregas/eliminacion_sucesiva.json` |
| Eliminación sucesiva con temperatura (variante) | 2 | `simulador/ruidoso.py` | Sí | `entregas/eliminacion_sucesiva_temperatura.json` |

Los algoritmos de la Parte 2 son el mismo código en los dos lados: `busqueda/consultas.py` le da al oráculo real la interfaz del oráculo del simulador, con el presupuesto $B$ comprobado antes de cada consulta.

## Resultados

**Algoritmo exacto: el crecimiento medido es el que predice la teoría.** El Teorema 2 del informe dice que el backtracking cuesta $T=O(K^m\,n\,\rho)$, y que ese peor caso se alcanza. Sin poda, una sola constante explica el tiempo medido en los 20 tamaños de los ejes $m$, $K$ y $n$, con cocientes entre 0.93 y 1.06. Con cada categoría nueva el tiempo se multiplica por unas 4 veces.

![Tiempo del backtracking al crecer m, K, n y ρ, frente a la predicción del Teorema 2](figuras/tiempo_crecimiento.png)

**Piezas nuevas: también crecen como su $T(n)$.** La búsqueda local, el recocido, el reparto uniforme, UCB1, la eliminación sucesiva y su variante de temperatura se midieron en 5 a 7 tamaños cada una (`experimentos/medir_tiempo_piezas.py`). Con una constante por pieza, el tiempo queda entre 0.85 y 1.16 veces lo predicho en los 54 tamaños. La búsqueda local pasa de 0.16 ms a 0.96 ms cuando el espacio crece de 16 a 65 536 configuraciones, mientras que el backtracking sin poda crece unas 4 000 veces.

![Tiempo de cada pieza nueva al crecer su tamaño, frente a su T(n)](figuras/tiempo_piezas.png)

**Oráculo real.** Precisión de la configuración de cada algoritmo sobre las 100 instancias de búsqueda y las 87 de validación, que ningún algoritmo usó para elegir:

| Algoritmo | Configuración (`rol, estrategia, formato, estilo, cierre`), temperatura | Búsqueda (100) | Validación (87) |
|---|---|---|---|
| Coordenadas (primera entrega) | (0, 5, 0, 2, 3), 0.0 | 17.0 % | 17.2 % |
| Reparto uniforme | (1, 5, 3, 1, 3), 0.0 | 13.0 % | 11.5 % |
| UCB1 | (3, 7, 3, 1, 3), 0.0 | 14.0 % | 13.8 % |
| Eliminación sucesiva | (0, 5, 0, 2, 3), 0.0: la misma de la primera entrega | 17.0 % | 17.2 % |
| Eliminación sucesiva con temperatura | (0, 5, 0, 2, 3), 0.0: la misma; 0.3 empató con 17 % y perdió por el desempate | 17.0 % | 17.2 % |
| Recocido simulado | (0, 5, 0, 2, 3), 0.0: la misma; (7, 7, 0, 2, 3) empató con 17 % y perdió por el desempate | 17.0 % | 17.2 % |

Como referencia, una configuración al azar resuelve menos del 5 %. En el test privado del curso, la configuración de la primera entrega obtuvo **0.160**, el 79.7 % del máximo teórico (0.201).

En la Parte 2 el orden del simulador se repitió: la eliminación sucesiva (17 %) supera a UCB1 (14 %) y al reparto uniforme (13 %). Es una sola corrida por algoritmo, y entre UCB1 y el reparto uniforme hay un solo acierto de diferencia. Los dos algoritmos que eligen la mejor estimación con 8 a 13 consultas la sobreestimaron entre 2.7 y 3.8 veces (sesgo del ganador). Los registros de consultas están en [`notebooks/resultados_busqueda_final/`](notebooks/resultados_busqueda_final/).

El recocido partió de la configuración de la primera entrega y recorrió 40 configuraciones del espacio completo, no solo de las 243 candidatas. Aceptó 10 empeoramientos y ninguna superó 17 %; la única que la igualó, (7, 7, 0, 2, 3), cambia dos ranuras. Sus registros están en [`notebooks/resultados_recocido/`](notebooks/resultados_recocido/).

**`entrega.json` de la raíz:** es la configuración principal del grupo. Conserva la de la primera entrega, salvo que algún algoritmo nuevo logre al menos 20 de 100 en búsqueda. La regla se fijó antes de las corridas, como convención: protege la configuración ya probada en el test privado y exige una mejora visible antes de cambiarla. No es una prueba de significancia: con 100 instancias, diferencias menores de unos 8 aciertos están dentro del ruido. Ningún algoritmo nuevo llegó a 20: los que eligieron otra configuración se quedaron en 13 % y 14 %, y el recocido empató en 17 %. La raíz conserva (0, 5, 0, 2, 3) con temperatura 0.0.

## Estructura

| Archivo o carpeta | Qué es | Autor |
|---|---|---|
| `entrega.json` | Configuración principal: grupo, semana y config | Grupo |
| `entregas/` | Un `entrega.json` por algoritmo que corrió sobre el oráculo real | Grupo |
| `simulador/` | Modelo del enunciado (instancias, generador con semilla, reducción desde 3-SAT) y algoritmos de las Partes 1 y 2 | Grupo |
| `busqueda/consultas.py` | Adaptador del oráculo real con presupuesto de consultas | Grupo |
| `notebooks/busqueda.ipynb` | Búsqueda por coordenadas de la primera entrega, con salidas | Grupo |
| `notebooks/registro_evaluaciones.csv` | Las 90 configuraciones que evaluó esa búsqueda | Grupo |
| `notebooks/busqueda_final.ipynb` | Reparto uniforme, UCB1, eliminación sucesiva y su variante sobre el oráculo real | Grupo |
| `notebooks/resultados_busqueda_final/` | Comparación final y un registro de consultas por algoritmo de la Parte 2 | Grupo |
| `notebooks/busqueda_recocido.ipynb` | Recocido simulado sobre el oráculo real | Grupo |
| `notebooks/resultados_recocido/` | Las 40 configuraciones que evaluó el recocido, su registro de consultas y la comparación | Grupo |
| `notebooks/evaluacion.ipynb` | Carga todos los `entrega.json` y los evalúa sin editar nada | Grupo |
| `experimentos/` | Un script por experimento, con semillas fijas; datos en `experimentos/resultados/` | Grupo |
| `pruebas/` | 12 suites, 216 pruebas, sin GPU | Grupo |
| `figuras/` | Figuras del informe y de este README | Grupo |
| `MANUAL_TECNICO.md` | Manual técnico | Grupo |
| `oraculo.py`, `ayudas.py`, `datos_visibles.json` | Oráculo (caja negra), utilidades y datos del curso | Curso |
| `proyecto_oraculo.ipynb`, `README_curso.md` | Notebook y README originales del curso | Curso |

Los notebooks no usan las copias locales de `oraculo.py`, `ayudas.py` y `datos_visibles.json`: las descargan en Colab desde el [repositorio del curso](https://github.com/DanielMelo404/Proyecto-Oraculo-AyD).

## Requisitos

**Simulador, experimentos y pruebas:** Python 3.9 o superior, sin GPU. El simulador y 8 de las 12 suites usan solo la biblioteca estándar. Las 4 suites que ejecutan celdas de los notebooks necesitan pandas, y las figuras, matplotlib; las versiones están en `requirements.txt`.

**Notebooks:** Google Colab con **GPU T4**. Se usaron Python 3.13.16, torch 2.11.0+cu130 y transformers 5.22.1, con el modelo `qwen17b` (`Qwen/Qwen3-1.7B`). La celda 1 de cada notebook instala el resto (bitsandbytes, accelerate, nltk, spacy, `open-instruct` y otros; el detalle está en el manual técnico).

## Cómo ejecutar

### 1. Pruebas, sin GPU (unos segundos)

```
pip install -r requirements.txt
for f in pruebas/probar_*.py; do python "$f" || echo "FALLÓ: $f"; done
```

Las 216 pruebas deben terminar en `OK`. Comparan cada algoritmo con un resultado conocido:
- el backtracking, con la fuerza bruta;
- la heurística y el recocido, con el backtracking;
- la Parte 2, con casos sin azar y con las cotas teóricas;
- los notebooks, ejecutando sus celdas reales contra oráculos falsos.

### 2. Usar el simulador

```python
from simulador.modelo import instancia_base
from simulador.exacto import backtracking

backtracking(instancia_base())   # Resultado(aciertos=73, config=(3, 1, 1, 0, 0), nodos=169, podas=30)
```

Más ejemplos en el manual técnico, §4.3.

### 3. Repetir un experimento

```
pip install -r requirements.txt
python experimentos/medir_tiempo.py          # backtracking: tiempo frente a T(n)
python experimentos/medir_tiempo_piezas.py   # cada pieza nueva: tiempo frente a su T(n)
python experimentos/significancia_parte2.py   # Parte 2: qué diferencias son significativas
```

Cada script de `experimentos/` usa semillas fijas y vuelve a producir los mismos datos, salvo los tiempos, que dependen de la máquina. La lista completa está en el manual técnico, §4.4.

### 4. Evaluar las configuraciones entregadas (~20 min)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tbotina/ADA-2026-2-GP01/blob/main/notebooks/evaluacion.ipynb)

1. Entorno de ejecución ▸ Cambiar tipo de entorno ▸ **T4 GPU**.
2. Ejecutar la celda 1 y luego Entorno de ejecución ▸ **Reiniciar sesión**.
3. Entorno de ejecución ▸ **Ejecutar todo**. La última sección descarga `resultados_ADAG1.zip` con las tablas y las trazas.

El notebook baja de este repositorio los JSON de `entregas/` y `entrega.json`, los valida y evalúa cada configuración distinta sobre las 87 instancias de validación, que hacen de conjunto de prueba del grupo. Al final compara cada resultado con el que registró su notebook de búsqueda. La evaluación sobre los datos privados la hace la profesora aparte, con los JSON.

### 5. Repetir las búsquedas sobre el oráculo real

| Notebook | GPU sin caché | Abrir |
|---|---|---|
| `busqueda.ipynb` (primera entrega) | ≈ 4.7 h | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tbotina/ADA-2026-2-GP01/blob/main/notebooks/busqueda.ipynb) |
| `busqueda_final.ipynb` (Parte 2) | varias horas | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tbotina/ADA-2026-2-GP01/blob/main/notebooks/busqueda_final.ipynb) |
| `busqueda_recocido.ipynb` | ≈ 1 h (64 min medidos) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tbotina/ADA-2026-2-GP01/blob/main/notebooks/busqueda_recocido.ipynb) |

Los pasos son los mismos del punto anterior. Los notebooks piden acceso a Google Drive, donde guardan la caché del oráculo. Si Colab se desconecta, se vuelve a ejecutar todo: el recorrido es determinista y lo ya generado sale de la caché en 0 s. No hay que correr dos de ellos a la vez, porque comparten la caché.

## Casos de control

Cada control se ejecuta desde la raíz del repositorio, sin GPU, y su resultado es determinista.

| Control | Comando | Resultado esperado |
|---|---|---|
| Eliminación sucesiva sobre las 32 768 configuraciones (temperatura 0.0), con $n_0=1$ y $n=100$ | `python -c "from simulador.ruidoso import rondas, consumo; [print(r) for r in rondas(32768, 1, 100)]; print('total:', consumo(32768, 1, 100))"` | 15 rondas, de `r=0` a `r=14`. De la 0 a la 6, cada ronda usa 32 768 consultas. Desde la 7, como $2^7>100$, cada sobreviviente se evalúa en las 100 instancias (`Ronda(r=7, configuraciones=256, instancias=100, consultas=25600)`). Última línea: `total: 280376` |
| Variante de temperatura sobre la eliminación sucesiva: temperaturas 0.0, 0.3 y 0.7, es decir, $3\cdot 32\,768=98\,304$ configuraciones, con $n_0=1$ y $n=100$ | `python -c "from simulador.ruidoso import rondas, consumo; [print(r) for r in rondas(98304, 1, 100)]; print('total:', consumo(98304, 1, 100))"` | 16 rondas, de `r=0` a `r=15`. De la 0 a la 6, cada ronda usa 98 304 consultas. Desde la 7, 100 instancias por sobreviviente (`Ronda(r=7, configuraciones=768, instancias=100, consultas=76800)`). Última línea: `total: 841428` |
| UCB1 frente al reparto uniforme, con 8 presupuestos $B$ y 100 repeticiones (semillas) por presupuesto. Instancia base del simulador ($\lvert C\rvert=144$), con ruido $\varepsilon=\delta=0.05$. Incluye también la eliminación sucesiva | `python experimentos/comparar_presupuesto.py` (unos 4 min; la figura requiere matplotlib) | Escribe `experimentos/resultados/presupuesto.csv` y `figuras/presupuesto.png`, e imprime la tabla de frecuencias. Identificación de $c^*$, uniforme / UCB1: $B=144$: 0 % / 0 %; 288: 0 % / 0 %; 720: 0 % / 5 %; 1 440: 5 % / 7 %; 2 880: 9 % / 13 %; 7 200: 29 % / 35 %; 14 400: 46 % / 64 %; 28 800: 60 % / 89 % |
| Contraejemplo de la búsqueda local (Ejemplo 2.1 del enunciado), con $q=10$. Dos ranuras con dos opciones; el índice 0 es $A_1$ o $B_1$ y el 1 es $A_2$ o $B_2$. La búsqueda local parte de $(A_1,B_1)$ | `python -c "from simulador.instancias import contraejemplo; from simulador.modelo import aciertos; from simulador.heuristica import busqueda_local; from simulador.exacto import backtracking; i = contraejemplo(10); print({c: aciertos(i, c) for c in [(0, 0), (1, 0), (0, 1), (1, 1)]}); print(busqueda_local(i, inicial=(0, 0))); print(backtracking(i))"` | `{(0, 0): 1, (1, 0): 0, (0, 1): 0, (1, 1): 10}`<br>`Resultado(aciertos=1, config=(0, 0), pasadas=1, evaluaciones=4, convergio=True)`<br>`Resultado(aciertos=10, config=(1, 1), nodos=7, podas=0)`<br>La búsqueda local se queda en 1 y el óptimo, $(A_2,B_2)$, vale $q=10$ |

El mismo contraejemplo, con $q\in\{2,10,100,1000\}$ y 2, 3 y 5 ranuras, está en las filas `contraejemplo` de `experimentos/resultados/heuristica_vs_exacto.csv` (`python experimentos/comparar_heuristica.py`). La comparación del recocido que parte de la trampa con la búsqueda local está en `python experimentos/comparar_recocido.py`.

## Reproducibilidad

- **Semillas fijas** en todo: el generador de instancias del simulador exige una semilla, los experimentos y los notebooks usan `SEMILLA = 2026`, y el oráculo, semilla 1.
- **Generación determinista:** las configuraciones van con temperatura 0.0, salvo en la variante que estudia la temperatura.
- **Parámetros del oráculo fijos:** `lote=32` y `presupuesto=64_000_000`, porque lotes de distinto tamaño pueden cambiar levemente las salidas en fp16.
- **Validación única:** `oraculo.validar` se llama una sola vez por configuración ya elegida, nunca para escoger entre candidatas.
- **Resultado reproducido:** la validación de la primera entrega (15 de 87) se reprodujo en otra sesión de Colab, sin caché.
- **Límite de la validación:** comparte la distribución de la búsqueda. El test privado trae familias de restricciones nuevas, así que su resultado puede diferir.
