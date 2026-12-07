# Manual técnico — Proyecto Oráculo (ADAG1)

| | |
|---|---|
| **Curso** | Análisis y Diseño de Algoritmos · 2026-B · Universidad de Caldas |
| **Subproyecto** | 1 — Proyecto Oráculo: configuración de prompt con un oráculo |
| **Grupo** | ADAG1 · **Integrante:** Tania Botina |
| **Versión** | Entrega final (7 de diciembre de 2026), rama `main` de https://github.com/tbotina/ADA-2026-2-GP01 |

Este manual explica cómo está construida la solución y cómo reproducir cada resultado. El planteamiento formal, las demostraciones (NP-dureza, función de eficiencia del exacto, cotas de la heurística y de la Parte 2) y la discusión de los experimentos están en el informe. Para una vista rápida del repositorio, ver el [README](README.md). La versión del manual de la primera entrega está en el historial de git (commit `1a38f38`).

La solución tiene dos mitades que comparten algoritmos:

- **Simulador** (`simulador/`): el modelo común del enunciado (Definición 2.2.1) en Python puro, sin GPU. Ahí corren todos los algoritmos con el óptimo conocido, y de ahí salen los experimentos.
- **Oráculo real** (`notebooks/`, `busqueda/`): el modelo de lenguaje del curso en Colab. Ahí corren los algoritmos que solo necesitan consultar el valor de una configuración, y cada uno deja su `entrega.json` en `entregas/`.

## 1. Entorno

### 1.1 Oráculo real (Google Colab)

| Componente | Versión usada | Nota |
|---|---|---|
| Plataforma | Google Colab, GPU **NVIDIA Tesla T4** (15 GB) | La GPU es obligatoria: sin CUDA, `cargar_modelo` falla. |
| Python | 3.13.16 | El de Colab en las corridas de octubre y diciembre de 2026. |
| torch | 2.11.0+cu130 | Viene preinstalado en Colab. |
| transformers | 5.22.1 | Lo instala la celda 1. |
| Modelo | `qwen17b` → `Qwen/Qwen3-1.7B`, fp16, 3.44 GB de VRAM | Se descarga de Hugging Face. El mismo en todas las corridas. |
| Sistema operativo | Linux de Colab | Probado solo ahí. |

La celda 1 de cada notebook instala las **dependencias**:

- `bitsandbytes>=0.46.1`, `transformers`, `accelerate`;
- `nltk` con `punkt`, `punkt_tab`, `averaged_perceptron_tagger` y `averaged_perceptron_tagger_eng`, que se bajan a mano;
- `spacy` con `en_core_web_sm`, `emoji`, `langdetect`, `immutabledict`;
- un clon de `allenai/open-instruct`, de donde salen los verificadores de restricciones del oráculo.

`pandas` y `matplotlib` ya vienen en Colab. Los notebooks de búsqueda final y de recocido clonan además este repositorio (rama `entrega-final`, o `main` si no existe) para importar `simulador/` y `busqueda/`.

### 1.2 Simulador, experimentos y pruebas (cualquier computador)

| Componente | Versión usada | Para qué |
|---|---|---|
| Python | ≥ 3.9 (`busqueda.ipynb` une diccionarios con el operador de unión, nuevo en 3.9, y `probar_busqueda.py` ejecuta esa celda); probado con 3.12.6 en Windows 11 | Todo lo de esta sección |
| Biblioteca estándar | — | `simulador/`, `busqueda/`, 8 de las 12 suites de pruebas y los experimentos sin figura |
| pandas | 2.2.3 | Las 4 suites que ejecutan celdas de los notebooks |
| matplotlib | 3.9.2 | Las figuras de `experimentos/` y `figuras/generar_curva.py` |

Las dos dependencias externas están en `requirements.txt` (`pip install -r requirements.txt`). No hace falta GPU, Colab ni `oraculo.py`. En Windows, si la consola no muestra bien los caracteres como `→`, ejecutar con `PYTHONIOENCODING=utf-8`.

## 2. Arquitectura

```
ADA-2026-2-GP01/
├── entrega.json                        configuración principal del grupo (grupo, semana, config)
├── entregas/                           un entrega.json por algoritmo que corrió sobre el oráculo real
│   ├── coordenadas.json                búsqueda por coordenadas (primera entrega)
│   ├── uniforme.json · ucb1.json       reparto uniforme y su variante UCB1
│   ├── eliminacion_sucesiva.json       eliminación sucesiva
│   ├── eliminacion_sucesiva_temperatura.json   su variante con la temperatura como categoría
│   └── recocido.json                   recocido simulado, variante de la búsqueda local
├── simulador/                          modelo común del enunciado y algoritmos (sin GPU)
│   ├── modelo.py                       instancias, Acc, generador con semilla, fuerza bruta, reducción desde 3-SAT
│   ├── exacto.py                       backtracking con poda por cota superior (Parte 1)
│   ├── heuristica.py                   búsqueda local por coordenadas y voraz (Parte 1)
│   ├── recocido.py                     recocido simulado (variante de la búsqueda local)
│   ├── instancias.py                   contraejemplo del enunciado, generalizado
│   └── ruidoso.py                      oráculo ruidoso con presupuesto B, reparto uniforme, UCB1, eliminación sucesiva y cotas (Parte 2)
├── busqueda/
│   └── consultas.py                    adaptador: el oráculo real con la interfaz del oráculo ruidoso
├── notebooks/
│   ├── busqueda.ipynb                  búsqueda por coordenadas (primera entrega), con salidas
│   ├── registro_evaluaciones.csv       las 90 configuraciones que evaluó esa búsqueda
│   ├── busqueda_final.ipynb            reparto uniforme, UCB1, eliminación sucesiva y su variante sobre el oráculo real
│   ├── resultados_busqueda_final/      comparacion.csv y un registro de consultas por algoritmo
│   ├── busqueda_recocido.ipynb         recocido simulado sobre el oráculo real
│   ├── resultados_recocido/            registro, consultas y comparación del recocido
│   └── evaluacion.ipynb                carga todos los entrega.json y los evalúa
├── experimentos/                       un script por experimento; resultados en experimentos/resultados/*.csv
├── pruebas/                            12 suites, 216 pruebas (sin GPU)
├── figuras/                            figuras del informe y del README
├── README.md · MANUAL_TECNICO.md · requirements.txt
└── oraculo.py · ayudas.py · datos_visibles.json · proyecto_oraculo.ipynb · README_curso.md   (del curso)
```

| Archivo | Responsabilidad | Autor |
|---|---|---|
| `oraculo.py` | **Caja negra.** Arma el prompt, genera con el modelo, verifica las restricciones, guarda la caché y devuelve un `Resultado`. Se usa solo su API pública: `Oraculo`, `evaluar`, `validar`, `espacio`, `RANURAS` y `TEMPERATURAS` | Curso |
| `ayudas.py` | `cargar_modelo`, `cargar_datos`, `dividir`, `ver_prompt`, `curva` y `entrega` | Curso |
| `datos_visibles.json` | 450 instancias: 100 de `busqueda`, 87 de `validacion` y 263 `descartada` | Curso |
| `simulador/*.py` | Modelo común y algoritmos de las Partes 1 y 2 (§3.3 a §3.5) | Grupo |
| `busqueda/consultas.py` | `ConsultasReales`: presupuesto $B$ en pares configuración–instancia sobre el oráculo real (§3.6.2) | Grupo |
| `notebooks/*.ipynb` | Corridas sobre el oráculo real y evaluación (§3.6) | Grupo |
| `entrega.json`, `entregas/*.json` | Resultados entregados. Los escribe `ayudas.entrega` | Grupo, generados por los notebooks |
| `experimentos/*.py` | Experimentos con semilla fija sobre el simulador (§4.4) | Grupo |
| `pruebas/*.py` | Pruebas sin GPU (§5.1) | Grupo |

Los notebooks **descargan** `oraculo.py`, `ayudas.py` y `datos_visibles.json` del [repositorio del curso](https://github.com/DanielMelo404/Proyecto-Oraculo-AyD) al ejecutarse. Las copias de este repositorio están solo como referencia.

**Dependencias entre módulos.** Los algoritmos de la Parte 2 no saben si hablan con el simulador o con el modelo de lenguaje: solo llaman `consultar`, `consultar_lote`, `restante` y `n`. Por eso el mismo código corre en los dos lados.

```mermaid
flowchart LR
    M["simulador/modelo.py<br/>Instancia, aciertos, generar"] --> E["exacto.py<br/>backtracking"]
    M --> H["heuristica.py<br/>busqueda_local, voraz"]
    M --> R["recocido.py<br/>recocido_sobre"]
    M --> I["instancias.py<br/>contraejemplo"]
    M --> O["ruidoso.py<br/>OraculoRuidoso"]
    O --> A["ruidoso.py<br/>reparto_uniforme, ucb1,<br/>eliminacion_sucesiva"]
    C["busqueda/consultas.py<br/>ConsultasReales"] --> A
    OR[("oraculo.py<br/>caja negra")] --> C
    A --> NB["busqueda_final.ipynb"]
    R --> NR["busqueda_recocido.ipynb"]
    OR --> NR
    NB --> J[("entregas/*.json")]
    NR --> J
    J --> EV["evaluacion.ipynb"]
```

## 3. Funcionamiento

### 3.1 Algoritmos y dónde corren

| Algoritmo | Parte del enunciado | Código | Simulador | Oráculo real | Archivo de entrega |
|---|---|---|---|---|---|
| Búsqueda por coordenadas en dos fases | Heurística, caso base | `notebooks/busqueda.ipynb` | — (las pruebas usan oráculos falsos) | Sí | `entregas/coordenadas.json` y `entrega.json` |
| Backtracking con poda | Parte 1, exacto | `simulador/exacto.py` | Sí | **No** (§3.6.1) | — |
| Búsqueda local por coordenadas y voraz | Parte 1, heurística | `simulador/heuristica.py` | Sí | La versión real es la de `busqueda.ipynb` | — |
| Recocido simulado | Variante de la búsqueda local | `simulador/recocido.py` | Sí | Sí | `entregas/recocido.json` |
| Reparto uniforme | Parte 2, Alg. 2.4.1 | `simulador/ruidoso.py` | Sí | Sí | `entregas/uniforme.json` |
| UCB1 | Variante del reparto uniforme | `simulador/ruidoso.py` | Sí | Sí | `entregas/ucb1.json` |
| Eliminación sucesiva | Parte 2, Alg. 2.4.2 | `simulador/ruidoso.py` | Sí | Sí | `entregas/eliminacion_sucesiva.json` |
| Eliminación sucesiva con temperatura | Variante de la eliminación sucesiva | `simulador/ruidoso.py`, `modelo.con_temperatura` | Sí | Sí | `entregas/eliminacion_sucesiva_temperatura.json` |

### 3.2 Estructuras de datos

**En el simulador:**

- **Conjunto de reglas:** un entero de Python usado como vector de bits; el bit `r` encendido significa que la regla `r` está en el conjunto. La unión es `|`, y $R\subseteq X$ se prueba con `R & ~X == 0`.
- **`Instancia(opciones, requisitos, rho)`** (`modelo.py`), una `namedtuple`:
  - `opciones[j][o]` es el conjunto $S_o$ de reglas que satisface la opción `o` de la categoría `j`;
  - `requisitos[i]` es el conjunto $R_i$ que exige la instancia de prueba `i`;
  - `rho` es el tamaño del universo de reglas.
  - Propiedades derivadas: `m`, `k` (opciones por categoría), `K` (máximo), `n` y `tamano_espacio` ($\lvert C\rvert$).
- **Configuración:** una tupla con el índice de la opción elegida en cada categoría, por ejemplo `(3, 1, 1, 0, 0)`.
- **Resultados:** cada algoritmo devuelve una `namedtuple` con el valor, la configuración y sus contadores de costo (nodos, evaluaciones, consultas, pasos).

**En el oráculo real:**

- **Configuración:** `dict` con `rol`, `estrategia`, `formato`, `estilo` y `cierre` (enteros de 0 a 7), más `temperatura` (0.0, 0.3 o 0.7). Hay $8^5 = 32\,768$ configuraciones por temperatura. `busqueda.consultas.como_dict` convierte entre la tupla y el `dict`.
- **Resultado** del oráculo:
  - `precision` es la fracción de instancias resueltas. Es todo o nada: una instancia vale 1 solo si la respuesta cumple todas sus restricciones.
  - `n` es el número de instancias.
  - `trazas` es una lista de `{id, violo, salida}`, una por cada instancia fallada. `violo` es la **primera** restricción incumplida, por ejemplo `keywords:frequency`.
- **Caché del oráculo:** un archivo JSON (`/content/drive/MyDrive/oraculo_cache.json`) indexado por modelo, configuración, instancia y semilla. Repetir una consulta no gasta GPU, y por eso los notebooks se pueden reanudar tras una desconexión. Todas las corridas usan la misma caché.

### 3.3 Simulador: `simulador/modelo.py`

| Función | Entrada → salida | Qué hace |
|---|---|---|
| `generar(k, n, rho, semilla, prob_regla=0.2, reglas_por_instancia=(2, 3))` | parámetros → `Instancia` | Generador con semilla obligatoria: cada opción satisface cada regla con probabilidad `prob_regla`; cada instancia exige de 2 a 3 reglas distintas. Usa un `random.Random` local, así que no toca el azar global |
| `instancia_base(semilla=2026)` | → `Instancia` | La del enunciado: $k=(4,3,3,2,2)$, $\lvert C\rvert=144$, $n=150$, $\rho=30$. Con la semilla 2026 el óptimo es 73 en $(3,1,1,0,0)$, único |
| `reglas_de(instancia, config)` | → entero | $S(c)$: la unión de las reglas de las opciones elegidas |
| `resuelve(instancia, config, i)` | → bool | Si la configuración cubre todas las reglas de la instancia `i` |
| `aciertos(instancia, config)` | → entero | Instancias resueltas; `precision` divide entre $n$. Cuesta $O((m+n)\rho)$: $m$ uniones para $S(c)$ y $n$ contenciones |
| `configuraciones(instancia)` | → iterador | Las $\lvert C\rvert$ configuraciones en orden lexicográfico |
| `fuerza_bruta(instancia)` | → `(aciertos, config)` | Óptimo exacto evaluando todo; es la referencia de las pruebas. En empate, la primera en orden lexicográfico |
| `con_temperatura(instancia, semilla, niveles=3)` | → `Instancia` | Variante del enunciado: agrega la temperatura como una categoría más; $\lvert C\rvert$ pasa de 144 a 432 |
| `desde_3sat(clausulas, variables)` | 3-CNF → `Instancia` | La reducción de la prueba de NP-dureza: la fórmula es satisfacible si y solo si alguna configuración resuelve las $n$ instancias. `asignacion_de(config)` traduce de vuelta |

`instancias.contraejemplo(q, m=2)` construye el Ejemplo 2.1 del enunciado generalizado a $m$ categorías: desde todas las opciones en 0 la búsqueda local se detiene con valor 1, y el óptimo vale $q$.

### 3.4 Parte 1: exacto, heurística y recocido

**Backtracking con poda** (`exacto.py`, Alg. 2.3.1). Asigna una opción por categoría, en orden. En cada nodo calcula la cota

$$\mathrm{UB}(P_j)=\#\{i: R_i\subseteq P_j\cup U_{>j}\},$$

donde $P_j$ es la unión de las opciones ya elegidas y $U_{>j}$ la de *todas* las opciones de las categorías que faltan, y corta la rama si $\mathrm{UB}\le$ la mejor hallada.

| Función | Qué hace |
|---|---|
| `uniones_restantes(instancia)` | Precalcula $U_{>j}$ de la última categoría a la primera: $O(mK\rho)$ |
| `contar_cubiertas(requisitos, reglas)` | Cuántos $R_i$ están contenidos en `reglas`: $O(n\rho)$, el costo de cada nodo |
| `backtracking(instancia, podar=True)` | Recorrido recursivo; devuelve `Resultado(aciertos, config, nodos, podas)`. Con `podar=False` recorre el árbol completo |
| `nodos_peor_caso(k)` | $N=\sum_j\prod_{l\le j}k_l$, los nodos del árbol completo |

Costo: $T=O(N\,n\,\rho)=O(K^m\,n\,\rho)$, y el peor caso se alcanza. El núcleo del recorrido:

```python
def visitar(j, cubiertas):
    nodos += 1
    cota = contar_cubiertas(requisitos, cubiertas | resto[j])
    if j == m:                                  # en una hoja la cota es el valor exacto
        if cota > mejor_valor:
            mejor_valor, mejor_config = cota, tuple(prefijo)
        return
    if podar and cota <= mejor_valor:           # ninguna completación puede mejorar
        podas += 1
        return
    for o, reglas in enumerate(opciones[j]):
        prefijo[j] = o
        visitar(j + 1, cubiertas | reglas)
```

**Búsqueda local por coordenadas** (`heuristica.py`, Alg. 2.3.2).

- `busqueda_local(instancia, inicial=None, max_pasadas=10)`: recorre las categorías; en cada una fija las demás, prueba todas sus opciones y se queda con la mejor (en empate, la actual). Para cuando una pasada no cambia nada. Devuelve `Resultado(aciertos, config, pasadas, evaluaciones, convergio)`.
- `voraz(instancia)`: una sola pasada desde ninguna opción elegida (`SIN_OPCION`); es el algoritmo del Teorema 2.3.1.
- `aciertos_parcial` evalúa configuraciones con categorías sin elegir.
- Costo: $O(I\,mK(m+n)\rho)$, que es $O(I\,mKn\rho)$ si $n\ge m$, con a lo sumo $n+1$ pasadas desde una configuración completa y $n+2$ desde ninguna opción.

**Recocido simulado** (`recocido.py`, variante de la búsqueda local).

- `recocido_sobre(valor, k, semilla, evaluaciones, inicial=None, ...)` recibe la **función objetivo** como parámetro, así que el mismo código corre sobre el simulador (`recocido`) y sobre el oráculo real (`busqueda_recocido.ipynb`).
- Vecino: cambiar la opción de una sola categoría, al azar. Aceptación de Metropolis: un vecino peor en $\Delta$ aciertos se acepta con probabilidad $e^{\Delta/T}$.
- Enfriamiento geométrico de $T_0=4$ a $T_f=0.5$ aciertos (`T_INICIAL`, `T_FINAL`), según la fracción gastada del presupuesto.
- El presupuesto $E$ cuenta **configuraciones distintas**: una repetida sale de una memoria sin costo, como en la caché del oráculo real.
- Si en $5\sum_j(k_j-1)$ propuestas seguidas no aparece ninguna configuración nueva, salta a una al azar (`ESTANCAMIENTO`).
- Termina al gastar $E$ o al ver todo el espacio; devuelve la mejor vista: `Resultado(aciertos, config, evaluaciones, pasos, peores_aceptados, reinicios)`.
- Costo: $O(P\,m + E\,(m+n)\rho)$, con $P\le 50E$ propuestas.

### 3.5 Parte 2: oráculo ruidoso y algoritmos con presupuesto (`ruidoso.py`)

**`OraculoRuidoso(instancia, presupuesto, semilla, epsilon=0, delta=0)`.** Una consulta de $c$ elige una instancia al azar y responde 1 con probabilidad $p_c=(1-\varepsilon)\,\mathrm{Acc}(c)+\delta\,(1-\mathrm{Acc}(c))$. Los algoritmos no ven las reglas, solo consultan.

- `consultar(config)`: una consulta al azar. `consultar_lote(config, indices)`: una consulta en cada instancia de `indices`.
- **El presupuesto $B$ se comprueba antes de cada consulta**: si no alcanza, se lanza `PresupuestoAgotado` y no se responde nada. Ningún algoritmo puede excederlo.
- `restante` y `n` son lo único más que los algoritmos leen. `p(config)` da $p_c$ exacto, solo para medir.

| Función | Qué hace | Consultas | Cómputo |
|---|---|---|---|
| `reparto_uniforme(oraculo, brazos)` | $\lfloor B/\lvert C\rvert\rfloor$ consultas a cada candidata; elige la de mayor estimación (en empate, la primera) | $\lvert C\rvert\lfloor B/\lvert C\rvert\rfloor\le B$ | $O(B+\lvert C\rvert)$ |
| `ucb1(oraculo, brazos)` | Una consulta a cada una y luego la de mayor $\hat p_c+\sqrt{2\ln t/n_c}$; elige la de mayor $\hat p_c$ | $B$ | $O(B\,\lvert C\rvert)$ |
| `eliminacion_sucesiva(oraculo, brazos, n0=None, semilla=0)` | Rondas con $n_r=\min(n_0 2^r,n)$ instancias **distintas y comunes** a todas las sobrevivientes; pasa la mejor mitad (en empate, la de menor posición). Con `n0=None` usa el mayor $n_0$ que cabe en $B$ | `consumo(|C|, n0, n)` | $O(\lvert C\rvert\log\lvert C\rvert)$ por ronda |
| `rondas`, `consumo`, `factible`, `n0_para_presupuesto` | Plan de rondas (Tabla 2.1 del enunciado), consultas totales, condición $n_0 2^{R-1}\le n$ y $n_0$ de presupuesto fijo | — | — |
| `cota_uniforme`, `complejidad_h2`, `cota_karnin` | Cotas de error: Prop. 2.4.1 (Hoeffding) y Teorema 2.4.1 (Karnin et al., 2013) | — | — |

Todos devuelven `Resultado(elegida, estimaciones, consultas, tiradas)`.

### 3.6 Sobre el oráculo real

#### 3.6.1 Por qué el backtracking no corre aquí

La cota $\mathrm{UB}$ necesita $U_{>j}$, la unión de las reglas que satisface cada opción. El oráculo real no muestra esas reglas (y `oraculo.py` se trata como caja negra), así que la cota no se puede calcular. Sin cota, el backtracking es la búsqueda exhaustiva: $32\,768$ configuraciones a unos 3 min cada una, unos 68 días de GPU. El recocido simulado, la variante de la búsqueda local, solo necesita el valor de una configuración, y esa sí corre.

#### 3.6.2 Adaptador `busqueda/consultas.py`

`ConsultasReales(oraculo, instancias, presupuesto, semilla, bloque=1, semilla_oraculo=1)` da al oráculo real la misma interfaz que `OraculoRuidoso`:

- Una **consulta** es un par configuración–instancia de `busqueda`. `presupuesto` es $B$ y se comprueba **antes** de llamar al oráculo, igual que en el simulador.
- `consultar(config)`: la siguiente instancia del orden de esa configuración. El orden es una permutación al azar fijada por `f"{semilla}|{config}|{vuelta}"`, así que no repite instancia hasta recorrer las 100 y es el mismo en cada corrida.
- `bloque`: cuántas instancias se piden juntas a `oraculo.evaluar`, para aprovechar la generación por lotes de la GPU. Solo se gasta presupuesto por las que el algoritmo consume.
- `consultar_lote(config, indices)`: todas las instancias de `indices` en una sola llamada al oráculo.
- Contadores: `consultas` (presupuesto gastado), `generadas` (pares pedidos al oráculo, incluidos los que salen de la caché) y `llamadas`. `guardar_registro(ruta)` escribe una fila por consulta.
- `subespacio_desde_registro(ruta, por_ranura=3)`: las candidatas $C$. Puntúa cada opción con los aciertos de la mejor configuración que la contenía en `registro_evaluaciones.csv` y toma el producto de las 3 mejores por ranura: $3^5=243$ configuraciones. La primera de la lista es la de la primera entrega.

Se usan solo `oraculo.evaluar` y las `trazas`, que es la API pública.

#### 3.6.3 Búsqueda por coordenadas (primera entrega): `notebooks/busqueda.ipynb`

```mermaid
flowchart TD
    A["Configuración inicial aleatoria · 8 %"] --> B["<b>Fase 1, pasada 1</b> · NB §4<br/>en cada ranura, con las otras 4 fijas,<br/>probar las 8 opciones y quedarse con la mejor<br/>36 evaluaciones"]
    B --> C["<b>Poda entre pasadas</b><br/>descartar opciones a más de 2 aciertos de la mejor<br/>24 de 40 descartadas, justificadas con las trazas"]
    C --> D["<b>Fase 1, pasada 2</b> · NB §4<br/>volver a probar solo las opciones vivas<br/>11 evaluaciones · rol 1 → 3 · 14 %"]
    D --> E{{"¿Ninguna ranura cambió o ya van 2 pasadas?"}}
    E -- "no" --> D
    E -- "sí" --> F["<b>Poda final</b> · NB §5–6<br/>tolerancia + mínimo 2 por ranura + tope de 64<br/>subespacio de 48 configuraciones"]
    F --> G["<b>Fase 2: exhaustivo</b> · NB §7<br/>todas las combinaciones del subespacio<br/>41 evaluaciones nuevas"]
    G --> H["<b>Mejor a temperatura 0.0</b> · NB §8<br/>{0, 5, 0, 2, 3} · 17 %"]
    H --> I{{"¿0.3 o 0.7 superan a 0.0 por más de 2 aciertos?"}}
    I -- "no (se queda 0.0)" --> L["<b>oraculo.validar</b>, una sola vez · NB §10<br/>17.2 % en 87 instancias"]
    I -- "sí" --> J["Se adopta esa temperatura"] --> L
    L --> M["<b>entrega.json</b> · NB §11"]
    Z[("medir() + caché en Drive<br/>cada configuración se evalúa una vez")]
    Z -.- B
    Z -.- D
    Z -.- G
```

«NB §k» es la sección del notebook. Toda consulta pasa por `medir(config)`: si la configuración ya está en `RESULTADOS`, la devuelve sin evaluar; si no, la evalúa sobre las 100 instancias de búsqueda con semilla 1, la registra y la guarda. **Aciertos** = `round(precision · n)`.

| Parámetro | Valor | Para qué |
|---|---|---|
| `SEMILLA` | 2026 | Fija la configuración inicial: `{rol:1, estrategia:7, formato:1, estilo:7, cierre:6}` |
| `SEMILLA_ORACULO` | 1 | Semilla de generación del oráculo (la misma en todos los notebooks, para reutilizar la caché) |
| `TOLERANCIA` | 2 aciertos | Con $n = 100$, una diferencia de 1–2 aciertos no se toma como evidencia |
| `PASADAS` | 2 | Número de pasadas de la fase 1 |
| `MAX_SUBESPACIO` | 64 | Tope de configuraciones de la fase 2 |

**Fase 1: ascenso por coordenadas.**

```
actual ← INICIO;  VIVAS[j] ← {0..7} para cada ranura j
para p = 1, 2:
    para cada ranura j en (rol, estrategia, formato, estilo, cierre):
        evaluar actual con cada opción o ∈ VIVAS[j] en la ranura j (las otras cuatro fijas)
        actual[j] ← opción con más aciertos            (en empate se conserva la actual)
        si p = 1:  VIVAS[j] ← opciones a ≤ TOLERANCIA de la mejor (mínimo 2)
    si p > 1 y ninguna ranura cambió: parar (convergencia)
```

Se hacen dos pasadas por el **enmascaramiento**: con evaluación todo-o-nada, mientras las otras ranuras dañan la respuesta, el beneficio de mejorar una sola ranura no se ve. Una *pérdida* es evidencia de daño, pero un *empate* no. La pasada 1 descarta solo lo que pierde, y la pasada 2 vuelve a evaluar lo que sobrevive en un contexto más limpio.

**Poda.** En el último barrido de cada ranura sobreviven las 2 mejores opciones y todas las que estén a `TOLERANCIA` o menos de la mejor; en empate va primero la opción elegida en la fase 1, para que esa configuración siempre quede en el subespacio (un `assert` lo comprueba). Si el producto supera `MAX_SUBESPACIO`, se quita la candidata de mayor brecha de alguna ranura con más de 2. Cada descarte queda en `poda.csv` con su motivo y las familias de restricciones en que falla de más.

**Fase 2, selección y temperatura.** Se evalúa el producto cartesiano de las candidatas. Se elige la de más aciertos a temperatura 0.0 (en empate, la primera evaluada) y se prueban 0.3 y 0.7 sobre ella; otra temperatura solo se adopta si supera a 0.0 en más de `TOLERANCIA` aciertos.

**Costo.** Con $m=5$ ranuras y $K=8$ opciones, el número de evaluaciones (sin contar las ya hechas) es

$$E \le \big(1 + m(K-1)\big) + \sum_j \big(|V_j| - 1\big) + S_{\max} + \big(|T| - 1\big) = O(mK + S_{\max} + |T|),$$

frente a $K^m$ de la búsqueda exhaustiva. En la corrida entregada fueron 36 + 11 + 41 + 2 = **90 evaluaciones** (≈ 9 000 generaciones, ≈ 4.7 h de GPU), el 0.27 % del espacio.

![Precisión durante la búsqueda](figuras/curva_busqueda.png)

Puntos grises: precisión de cada configuración evaluada, en orden. Línea azul: mejor resultado hasta esa evaluación. Se regenera con `python figuras/generar_curva.py`.

**Recorrido por el código.**

| Sección | Código | Qué hace |
|---|---|---|
| NB §1–2 | Instalación, `cargar_modelo("qwen17b")`, `Oraculo(modelo, busqueda, validacion, cache=..., lote=32, presupuesto=64_000_000)`, `CONFIGS = espacio()` | Prepara el entorno y el oráculo con la caché en Drive |
| NB §3 | `clave`, `aciertos`, `fallidas`, `familia`, `fallos_por_familia`, `medir` | Funciones auxiliares; `medir` es la única puerta al oráculo y guarda el registro tras cada evaluación |
| NB §4 | Bucle de `PASADAS` × `RANURAS`; `max(barrido, key=lambda o: (aciertos(barrido[o]), o == contexto[ranura], -o))` | Fase 1: más aciertos, luego conservar la actual, luego el índice menor |
| NB §5–6 | `ranking`, `tabla_ranura`, `podar` | Análisis por ranura con trazas y poda al subespacio |
| NB §7 | `itertools.product` sobre `CANDIDATAS` | Fase 2 exhaustiva |
| NB §8–9 | Selección, temperatura, `curva(historial)` | Elegida, costo y fallos por familia |
| NB §10–11 | `oraculo.validar(mejor[1])`, `entrega(...)` | Validación única y escritura de `entrega.json` |

#### 3.6.4 Parte 2 sobre el oráculo real: `notebooks/busqueda_final.ipynb`

| Sección | Qué hace |
|---|---|
| §1–2 | Instala, clona este repositorio (para importar `simulador/` y `busqueda/`), carga el modelo y crea el oráculo con la caché en Drive |
| §3 | `BRAZOS = subespacio_desde_registro(...)` (243 candidatas); `PRESUPUESTO = 8 · 243 = 1 944`; `BRAZOS_T` (729 = 243 × 3 temperaturas) y `PRESUPUESTO_T = 5 832` para la variante. `resumir` guarda el registro de consultas, escribe el JSON apenas termina cada algoritmo y comprueba que no se excedió $B$ |
| §4 | `reparto_uniforme(ConsultasReales(..., bloque=8), BRAZOS)` |
| §5 | `ucb1(ConsultasReales(..., bloque=1), BRAZOS)` |
| §6 | `eliminacion_sucesiva(ConsultasReales(...), BRAZOS, semilla=SEMILLA)`; con $B=1\,944$ cabe $n_0=1$: 7 rondas y 1 621 consultas |
| §7 | La misma eliminación sucesiva sobre `BRAZOS_T` |
| §8 | Medición de cada elegida en las 100 de `busqueda` (**fuera** de $B$; solo describe, no elige) y `oraculo.validar` **una vez** por elegida; tabla `comparacion.csv` |
| §9 | Descarga los 4 JSON y los registros |

Son los mismos algoritmos del simulador, sin copiar código: el notebook los importa de `simulador/ruidoso.py`. Las pruebas (§5.1) comprueban que eligen lo mismo que en el simulador.

#### 3.6.5 Recocido sobre el oráculo real: `notebooks/busqueda_recocido.ipynb`

- `valor(config)` = aciertos de `config` en las 100 de `busqueda`, pedidos con una sola llamada a `consultas.consultar_lote`. `recocido_sobre(valor, (8,)*5, 2026, E=40, inicial=(0,5,0,2,3))` la llama una vez por configuración distinta.
- Parte de la configuración de la primera entrega: con 40 evaluaciones, partir al azar sería casi inútil.
- $B = 100\cdot E = 4\,000$ pares, comprobado antes de cada consulta; un `assert` verifica que se gastaron exactamente $100\cdot$`r.evaluaciones`.
- Escribe `entregas/recocido.json` apenas termina y valida una sola vez la elegida y la de referencia.
- No debe correr al mismo tiempo que `busqueda_final.ipynb`, porque comparten la caché de Drive (§5.2).

#### 3.6.6 Notebook de evaluación: `notebooks/evaluacion.ipynb`

| Sección | Código | Qué hace |
|---|---|---|
| 1 | Celda de instalación | El archivo `/content/.oraculo_instalado` evita repetirla con *Ejecutar todo* |
| 2 | `bajar_repo()`, `verificar_entrega(d)` | Usa `entregas/` del directorio de trabajo; si no hay, clona el repositorio (`main` y, si no tiene `entregas/`, `entrega-final`); si falla, pide subir los archivos. Comprueba cada JSON (campos, tipos, índices de 0 a 7, temperatura válida). Un JSON inválido se informa y no se evalúa; también avisa de los que faltan |
| 3 | `Oraculo(..., lote=32, presupuesto=64_000_000)` | Mismos parámetros que la búsqueda, con caché local. `ver_prompt` muestra el prompt de la configuración principal |
| 4 | `medir = oraculo.validar`; `RESULTADOS` por configuración | Evalúa cada configuración **distinta** una sola vez sobre las 87 de validación (o sobre `datos_prueba.json` si existe). Tabla `TABLA` con una fila por archivo |
| 5 | `FAMILIAS` | Fallos por familia de restricciones, una columna por configuración |
| 6 | `REGISTRADO`, `COMPARACION` | Compara cada archivo con la configuración y la validación que registró su notebook de búsqueda; avisa si una configuración no coincide |
| 7 | `RESUMEN`, `shutil.make_archive` | Guarda `resumen.json`, la tabla de la sección 4, la de la sección 5 y las trazas de cada configuración distinta en `resultados_ADAG1.zip`, y lo descarga |

### 3.7 Resultados sobre el oráculo real

| Algoritmo | Configuración | `busqueda` (100) | Validación (87) | Consultas | Minutos de GPU |
|---|---|---|---|---|---|
| Coordenadas (primera entrega) | (0,5,0,2,3), 0.0 | 0.170 | 0.172 | 90 evaluaciones × 100 | ≈ 280 |
| Reparto uniforme | (1,5,3,1,3), 0.0 | 0.130 | 0.115 | 1 944 de 1 944 | 77.7 |
| UCB1 | (3,7,3,1,3), 0.0 | 0.140 | 0.138 | 1 944 de 1 944 | 20.3 |
| Eliminación sucesiva | (0,5,0,2,3), 0.0 | 0.170 | 0.172 | 1 621 de 1 944 | 99.2 |
| Elim. sucesiva con temperatura | (0,5,0,2,3), 0.0 | 0.170 | 0.172 | 5 741 de 5 832 | más de 87, en dos sesiones |
| Recocido simulado | (0,5,0,2,3), 0.0 | 0.170 | 0.172 | 4 000 de 4 000 (40 configuraciones) | 64.2 |

Búsqueda y validación son la medición final de `busqueda_final.ipynb` (sección 8), fuera del presupuesto. La variante con temperatura se cortó por la cuota de Colab y se terminó en otra sesión; en la final, 0.0 y 0.3 empataron con 17 de 100 y ganó 0.0 por el desempate. Los registros de consultas y `comparacion.csv` están en `notebooks/resultados_busqueda_final/`.

El recocido (`busqueda_recocido.ipynb`) mide cada configuración en las 100 de `busqueda`, así que su valor es exacto y no hay medición final aparte. Hizo 42 propuestas, aceptó 10 empeoramientos y no reinició; 4 de sus 40 configuraciones salieron de la caché. Devolvió la inicial: (7,7,0,2,3) también resolvió 17 de 100, pero en un empate se conserva la primera vista. Sus registros (`registro_recocido.csv`, `consultas_recocido.csv`, `comparacion_recocido.csv`) están en `notebooks/resultados_recocido/`.

El `entrega.json` de la raíz conserva la configuración de la primera entrega salvo que algún algoritmo nuevo logre al menos 20 de 100 en `busqueda` (regla fijada antes de las corridas; ver el informe). Ningún algoritmo nuevo llegó a 20, así que la raíz no cambia. En el test privado del curso, la configuración de la primera entrega obtuvo 0.160, el 79.7 % del máximo teórico (0.201).

## 4. Uso

### 4.1 Evaluar las configuraciones entregadas: `notebooks/evaluacion.ipynb`

1. Abrir el notebook en Colab; el README tiene el botón. Elegir *Entorno de ejecución ▸ Cambiar tipo de entorno ▸ T4 GPU*.
2. Ejecutar la **celda 1** (unos 5 min) y luego *Entorno de ejecución ▸ Reiniciar sesión*.
3. *Entorno de ejecución ▸ Ejecutar todo*. No hay que editar ninguna celda.

**Entrada:** los JSON de `entregas/` y `entrega.json`, tomados del repositorio. Los datos de prueba son las 87 instancias de validación; si se deja un `datos_prueba.json` con el formato de `datos_visibles.json`, se evalúa ese archivo en su lugar. Al final, la sección 7 descarga `resultados_ADAG1.zip` con las tablas y las trazas. Los datos privados del curso no pasan por este notebook: la profesora evalúa los JSON aparte.

**Tiempo:** unos 3 min por cada configuración distinta. Son 3 (coordenadas, uniforme y UCB1), porque las dos eliminaciones sucesivas, el recocido y la raíz repiten la configuración de la primera entrega.

**Salida esperada** (sección 2 y la primera fila de la sección 4):

```
Entregas tomadas de: https://github.com/tbotina/ADA-2026-2-GP01 (rama main)

  coordenadas                          grupo ADAG1 · semana 2 · {'rol': 0, 'estrategia': 5, 'formato': 0, 'estilo': 2, 'cierre': 3, 'temperatura': 0.0}
  ...
coordenadas                           17.2%  (15 de 87)  ·  ...
eliminacion_sucesiva                 misma configuración que coordenadas: no se vuelve a evaluar
...
Todas las configuraciones coinciden con las registradas.
```

### 4.2 Repetir las búsquedas

| Notebook | Qué produce | GPU sin caché | Requisito |
|---|---|---|---|
| `busqueda.ipynb` | `entrega.json`, `registro_evaluaciones.csv` | ≈ 4.7 h | — |
| `busqueda_final.ipynb` | `uniforme.json`, `ucb1.json`, `eliminacion_sucesiva.json`, `eliminacion_sucesiva_temperatura.json`, registros de consultas y `comparacion.csv` | ≈ 3.3 h para los tres primeros algoritmos en la corrida de diciembre (parte salió de la caché) y más de 1.5 h la variante con temperatura, repartida en dos sesiones por el corte de la cuota | `registro_evaluaciones.csv` (lo trae el repositorio) |
| `busqueda_recocido.ipynb` | `recocido.json` y sus registros | ≈ 1 h (64 min medidos) | El mismo `entrega.json` de la raíz (lo comprueba un `assert`) |

En los tres: los mismos pasos 1–3 de la §4.1; la celda 2 pide autorizar Google Drive, donde están la caché y la carpeta `MyDrive/oraculo_adag1/`. Los JSON se descargan al final y se copian a `entregas/` del repositorio.

**Si Colab se desconecta o se agota la cuota de GPU:** volver a ejecutar todo. Como todo es determinista (semillas fijas y temperatura 0.0), lo ya generado sale de la caché en ~0 s y la corrida continúa donde quedó. Para seguir en **otra cuenta de Google**, copiar `oraculo_cache.json` a la raíz de *Mi unidad* de esa cuenta, con el mismo nombre.

### 4.3 Usar el simulador

Desde la raíz del repositorio, solo con la biblioteca estándar:

```python
from simulador.modelo import instancia_base, generar, fuerza_bruta, configuraciones
from simulador.exacto import backtracking
from simulador.heuristica import busqueda_local
from simulador.recocido import recocido
from simulador.ruidoso import OraculoRuidoso, eliminacion_sucesiva

base = instancia_base()                       # k = (4, 3, 3, 2, 2), n = 150
backtracking(base)                            # Resultado(aciertos=73, config=(3, 1, 1, 0, 0), nodos=..., podas=...)
busqueda_local(base, inicial=(0, 0, 0, 0, 0)) # óptimo local y su costo
recocido(base, semilla=1, evaluaciones=60)

oraculo = OraculoRuidoso(base, presupuesto=2_000, semilla=1, epsilon=0.05, delta=0.05)
eliminacion_sucesiva(oraculo, list(configuraciones(base)))

otra = generar((5,) * 6, n=200, rho=40, semilla=7)   # cualquier tamaño, reproducible
```

### 4.4 Experimentos

Cada script se ejecuta desde la raíz con `python experimentos/<script>.py`, usa semillas fijas y escribe sus datos en `experimentos/resultados/`. Volver a correrlo da los mismos datos, salvo los tiempos.

| Script | Qué mide | Salida | Requiere |
|---|---|---|---|
| `medir_nodos.py` | Nodos que visita la poda frente al árbol completo, al crecer $m$ y $K$ | `nodos_poda.csv`, `figuras/nodos_poda.png` | matplotlib |
| `medir_tiempo.py` | Tiempo frente a tamaño en $m$, $K$, $n$ y $\rho$, comparado con $T=\Theta(N\,n\,\rho)$; unos 4.5 min. Con `--solo-figura` redibuja desde el CSV | `tiempo_crecimiento.csv`, `figuras/tiempo_crecimiento.png` | matplotlib |
| `medir_tiempo_piezas.py` | Tiempo de cada pieza nueva (búsqueda local, recocido, reparto uniforme, UCB1, eliminación sucesiva y variante de temperatura) en 5 a 7 tamaños, comparado con su $T(n)$; unos 5 min. Con `--solo-figura` redibuja desde el CSV | `tiempo_piezas.csv`, `figuras/tiempo_piezas.png` | matplotlib |
| `comparar_heuristica.py` | Búsqueda local y voraz frente al exacto; Teorema 2.3.1 en 300 instancias; contraejemplo | `heuristica_vs_exacto.csv` | — |
| `comparar_recocido.py` | Recocido frente a la búsqueda local con reinicios al mismo presupuesto; calibración de temperaturas; contraejemplo | `recocido_vs_local.csv`, `recocido_calibracion.csv`, `figuras/recocido_contraejemplo.png` | matplotlib |
| `comparar_presupuesto.py` | Reparto uniforme, UCB1 y eliminación sucesiva con el mismo $B$, 100 semillas por $B$, con ruido | `presupuesto.csv`, `figuras/presupuesto.png` | matplotlib |
| `sensibilidad_parte2.py` | Cuánto dependen las frecuencias de `comparar_presupuesto.py` del orden de la lista (desempate) y del muestreo (instancias comunes o independientes); unos 6 min | `sensibilidad_parte2.csv` | — |
| `significancia_parte2.py` | Intervalos de Wilson y pruebas pareadas por semilla (McNemar sobre la identificación, signos sobre el arrepentimiento) entre UCB1 y el reparto uniforme y entre la eliminación sucesiva y UCB1; lee `presupuesto.csv`, menos de 1 s | `significancia_parte2.csv` | — |
| `variante_temperatura.py` | Efecto de agregar la temperatura como categoría: rondas, nodos del exacto (la temperatura con semillas distintas de las de la instancia) e identificación | `temperatura_rondas.csv`, `temperatura_backtracking.csv`, `temperatura_identificacion.csv` | — |
| `figuras/generar_curva.py` | Curva de la búsqueda por coordenadas desde el registro | `figuras/curva_busqueda.png` | matplotlib |

### 4.5 Pruebas

```
python pruebas/probar_simulador.py          # y así cada suite
```

O todas a la vez (requiere pandas para 4 de ellas):

```
for f in pruebas/probar_*.py; do python "$f" || echo "FALLÓ: $f"; done
```

Las 12 suites suman **216 pruebas**, terminan en pocos segundos y todas deben terminar en `OK`.

## 5. Validación y límites

### 5.1 Pruebas disponibles

| Suite | Pruebas | Qué verifica | Referencia del resultado esperado | Errores deliberados detectados |
|---|---|---|---|---|
| `probar_simulador.py` | 20 | Modelo, generador, contraejemplo y reducción desde 3-SAT | Casos a mano, una fórmula insatisfacible y una implementación independiente | — |
| `probar_exacto.py` | 21 | El backtracking da el óptimo, la cota es válida, cuenta de nodos, el peor caso se alcanza | Fuerza bruta; poda calculada a mano nodo por nodo | 19 de 19 |
| `probar_heuristica.py` | 25 | Búsqueda local y voraz: empates, convergencia, costo, configuraciones iniciales inválidas, Teorema 2.3.1, contraejemplo con razón $1/q$ | El exacto; casos a mano; 600 instancias con $\lvert R_i\rvert=1$ | 14 de 15 (la otra es equivalente) |
| `probar_recocido.py` | 21 | Presupuesto de distintas, reinicio, mejor vista, aceptación de Metropolis, contraejemplo | El exacto; contadores de llamadas | 16 de 17 (la otra es equivalente) |
| `probar_ruidoso.py` | 20 | Oráculo ruidoso, presupuesto, reparto uniforme y UCB1 | Casos con $p_c\in\{0,1\}$, cuentas exactas y la cota de Hoeffding | 17 de 17 |
| `probar_eliminacion.py` | 26 | Rondas, factibilidad, consumo, eliminación sucesiva, cotas y la variante de temperatura | Tabla 2.1 del enunciado, cuentas a mano y fuerza bruta | — |
| `probar_consultas_reales.py` | 17 | El adaptador: presupuesto antes de cada consulta, orden sin repetición, bloques, registro, subespacio de 243 | Un oráculo falso hecho con una instancia del simulador | — |
| `probar_busqueda.py` | 18 | El notebook de la primera entrega, ejecutando sus celdas reales | Repetición del registro real; modelos de daño con óptimo por fuerza bruta | 13 de 13 |
| `probar_busqueda_final.py` | 10 | Las celdas de `busqueda_final.ipynb`: presupuesto, misma elección que en el simulador, validación única, JSON | Los algoritmos del simulador sobre la misma instancia | — |
| `probar_busqueda_recocido.py` | 10 | Las celdas de `busqueda_recocido.ipynb`: cada configuración se consulta una vez en las 100, misma elección que `recocido_sobre`, JSON | El recocido del simulador | — |
| `probar_evaluacion.py` | 16 | Las celdas de `evaluacion.ipynb`: orden, una evaluación por configuración distinta, JSON inválidos, clonado de `main` o `entrega-final`, subida, `datos_prueba.json`, exportación del zip, validez de los JSON reales | Oráculo, `ayudas`, `torch` y `git` falsos | 13 de 13 |
| `probar_entrega.py` | 12 | `entrega.json` válido, casos inválidos con el error previsto y coherencia con el registro y los notebooks | — | — |

«Errores deliberados detectados»: se introdujeron errores en una copia del código (por ejemplo, cambiar `<` por `<=` o quitar una condición) y se contó cuántos hacen fallar alguna prueba. Una mutación «equivalente» no cambia el comportamiento, así que ninguna prueba puede detectarla. «—» indica que no se hizo ese ejercicio.

Además: la sección 6 de `evaluacion.ipynb` reprodujo en otra sesión de Colab, sin caché, la validación de la primera entrega (17.2 %, diferencia +0.0 %).

**Limitación de las pruebas de los notebooks:** usan oráculos falsos con resultado conocido. Verifican la lógica (presupuesto, elección, registro, archivos), no qué tan buena es la configuración en el oráculo real.

### 5.2 Errores conocidos

- **No reiniciar la sesión después de la celda 1** deja `transformers` a medio actualizar y la carga del modelo falla. Solución: reiniciar la sesión y ejecutar todo.
- **La cuota gratuita de GPU de Colab** puede agotarse a mitad de una corrida. Ver la §4.2.
- **Dos notebooks a la vez sobre la misma caché** pueden pisarse al guardar `oraculo_cache.json`. Correr `busqueda_final.ipynb` y `busqueda_recocido.ipynb` uno después del otro.
- **La celda 1 de `busqueda.ipynb` no detecta una instalación previa.** Con *Ejecutar todo* reinstala, lo que cuesta unos minutos; es inofensivo.
- **Lotes de distinto tamaño** pueden cambiar levemente las salidas en fp16. Por eso `lote=32` y `presupuesto=64_000_000` quedan fijos en todos los notebooks.
- **Una GPU distinta de la T4** o versiones distintas de las librerías pueden mover un resultado en 1 o 2 instancias.
- **«Generadas»** en `busqueda_final.ipynb` cuenta los pares pedidos al oráculo, incluidos los que salieron de la caché; los minutos de GPU sí reflejan el costo real.
- **Tiempos de `medir_tiempo.py`:** dependen de la máquina; lo que se compara con la teoría es la forma del crecimiento, no los segundos.

### 5.3 Supuestos

- Para buscar se usan solo las 100 instancias de `busqueda`. `oraculo.validar` se llama **una sola vez por configuración ya elegida**, y no sirve para escoger entre candidatas.
- `oraculo.py` se trata como caja negra: solo se usa su API pública y las trazas.
- La validación tiene la misma distribución que la búsqueda. El test privado trae familias de restricciones nuevas, así que su resultado puede ser distinto.
- Los parámetros libres del simulador ($\rho=30$, probabilidad por regla 0.2, 2 a 3 reglas por instancia) se calibraron para que el óptimo de la instancia base sea único y no trivial; están en `modelo.py`.
- Las configuraciones elegidas son las mejores observadas, no óptimos garantizados: con $n = 100$, configuraciones separadas por menos de unos 8 aciertos no se distinguen estadísticamente.

### 5.4 Limitaciones

- **El backtracking solo corre en el simulador** (§3.6.1).
- **Una sola corrida por algoritmo en el oráculo real.** La comparación entre algoritmos con muchas semillas está en el simulador (`comparar_presupuesto.py`, `comparar_recocido.py`).
- **Las candidatas de la Parte 2 vienen de la primera búsqueda.** Ningún algoritmo de `busqueda_final.ipynb` puede elegir fuera de las 243, y su orden pesa en los empates de la eliminación sucesiva. Construirlas costó 8 800 pares de `busqueda` (88 configuraciones × 100), unas 4.5 veces $B$, que no se cargan a $B$.
- **El presupuesto es chico frente a la dificultad.** Con brechas de 1 a 3 aciertos entre las mejores, ninguna cota de la Parte 2 da una garantía con $B=1\,944$; el resultado se juzga por la medición.
