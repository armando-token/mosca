# Megaplan de ingeniería y evaluación en Mac Mini

**Proyecto:** Mosca_Loca · **Entorno:** macOS en Mac Mini · **Orden obligatorio:** CONNECTOME-FACTORY → DROSOPHILA-WAKE → MB-GOVERNOR → comparación final.

Este documento es el contrato de trabajo para el agente que implemente y ejecute los tres prototipos. El resultado esperado es un repositorio ejecutable, tres informes con resultados reproducibles y una recomendación sustentada en métricas. Ejecuta cada bloque de principio a fin, guarda sus resultados y pasa al siguiente, aunque el anterior falle o no cumpla su hipótesis. La infraestructura compartida se implementa una sola vez. Los tres son nombres internos para las propuestas del proyecto. Busca bibliografía por circuito, autor, DOI o dataset.

## 1. Qué queremos demostrar

| Proyecto | Función que debe implementar | Pregunta que responde el experimento | Entregable mínimo |
|---|---|---|---|
| **1. CONNECTOME-FACTORY** | Extraer un circuito visual, generar recetas, evaluarlas y exportar una que ejecute un detector de aproximación. | ¿La topología FlyWire mejora la detección frente al mismo modelo recableado? ¿Cómo se compara con un detector convencional a igual entrada? | Fábrica CLI, grafo auditado, binario C99 en Mac, resultados por clip y demo de replay. |
| **2. DROSOPHILA-WAKE** | Ejecutar un reflejo visual y un detector de novedad siempre activos, y activar un modelo visual solo en episodios seleccionados. | ¿La compuerta reduce llamadas a igual cobertura útil frente a un filtro convencional? ¿El reflejo mantiene su tiempo de respuesta con el VLM ocupado? | Pipeline de eventos, reproducción audiovisual, controles de novedad, backend simulado y, si cabe, VLM local. |
| **3. MB-GOVERNOR** | Supervisar una sesión de tareas locales y distinguir ciclos sin progreso de reintentos útiles. | ¿El circuito logra menos falsas pausas, menos trabajo desperdiciado o mejor coste que un detector fuerte con igual información? ¿Cuánto aporta el cableado real? | Evaluador de trazas, ejecución local de tareas acotadas, decisión reproducible y controles causales. |

**Límite experimental.** Todo corre por software en la Mac Mini. `output=virtual_led` representa un evento en pantalla o en un log. Latencia se mide en Mac y se etiqueta por etapa. La estabilidad observada es la proporción de escenarios y repeticiones aprobados, con intervalo de incertidumbre. Una prueba sintética puede indicar si vale la pena seguir, pero carece de base para estimar la probabilidad de ganar el hackathon o anticipar el rendimiento en una placa concreta. Mantén validación física, energía de placa y transferencia a otras moscas como campos explícitamente pendientes cuando corresponda.

### Regla de avance automático

```mermaid
flowchart TD
    A[Preparar Mac y datos] --> B[Ejecutar CONNECTOME-FACTORY]
    B --> C[Emitir informe 01]
    C --> D[Ejecutar DROSOPHILA-WAKE]
    D --> E[Emitir informe 02]
    E --> F[Ejecutar MB-GOVERNOR]
    F --> G[Emitir informe 03]
    G --> H[Comparar y recomendar]
```

- Separa el **estado de ejecución** (`complete`, `partial`, `blocked`) del **veredicto técnico** (`passes`, `fails`, `inconclusive`, `untested`). Un experimento bien ejecutado puede refutar una hipótesis y quedar `complete/fails`.
- Si falla una descarga, una librería, un backend o una prueba, conserva log y artefactos, clasifica el fallo y sigue con lo independiente. Una variante con grafo sintético o VLM simulado permite probar la tubería. El informe la etiqueta y deja el criterio de FlyWire o VLM real como pendiente. Ante un error transitorio de red, haz hasta tres intentos acotados. Ante un error de datos determinista, conserva el diagnóstico y cambia a la ruta prevista.
- Ningún bloque espera una decisión humana rutinaria. El supervisor conserva checkpoints por etapa. Con `--resume` valida fingerprints, reanuda el primer artefacto ausente o inválido y reutiliza resultados correctos. Números y archivos de otra corrida se identifican por `run_id`. Solo se invalida lo que dependa del insumo cambiado.

## 2. Preparar la Mac Mini y el repositorio

### 2.1. Inventario, dependencias y perfiles

El modelo exacto, la RAM y la arquitectura de la Mac Mini se detectan en ejecución. El camino base requiere CPU, disco y compilador C. Usa Python **3.11** como versión base y fija el patch en la corrida. En macOS, inicia con `uv`, el compilador `clang` de Xcode Command Line Tools y un proyecto Python local. Si `uv` no está disponible, instala la distribución oficial o usa un entorno `venv` con dependencias versionadas; registra el método. Ejecuta desde la misma Mac Mini en la que vas a medir.

```bash
uname -m
sw_vers
sysctl -n hw.model hw.memsize hw.logicalcpu
df -h .
xcode-select -p
clang --version
uv --version
uv sync --locked --group dev
uv run --locked python -m pytest -q tests/unit tests/contracts
```

Los últimos dos comandos aplican después de crear el repositorio y confirmar `uv.lock`. Generar el lock una sola vez al implementar, validarlo con el smoke test y guardarlo. Dependencias directas propuestas: NumPy, SciPy, PyArrow, OpenCV headless, pytest; añadir scikit-learn si se utiliza el control lineal y fijar la versión. TOML/JSON, hashing, CLI y subprocesos usan stdlib. Evita dos variantes de OpenCV en un entorno. Si `clang` no está listo, corre Python y deja las puertas de C99 pendientes hasta instalarlo. El VLM va en un perfil y entorno opcionales con su propio lock y verificación del modelo.

| Perfil | Uso | Concurrencia | Volumen previsto |
|---|---|---|---|
| `smoke` | Cada cambio y arranque | Un proceso por proyecto, 1–2 hilos | Fixture pequeño, 1 semilla de control, 3–5 ejemplos por familia, VLM simulado. |
| `standard` | Primera corrida completa | Un proyecto a la vez. Empezar con 1 worker, aumentar a 2 solo si no hay presión de memoria | Suites base de este plan. Se mantienen todos los controles y el holdout. |
| `extended` | Sensibilidad y confirmación | Preservar ejecución secuencial. Varias semillas con workers acotados | Más perturbaciones, holdout fresco, CX y VLM local si están habilitados. |

- Objetivos operativos, no requisitos de compra: disponer de 5 GB libres para `standard`, y 10 GB si se activa un VLM local. No materializar todos los frames ni todos los sinapsis individuales. Procesa batches, reutiliza arrays, genera sesiones bajo demanda y conserva fixtures pequeños, métricas y casos fallidos. En Mac con ≤8 GB, batch de 32–64 mil filas Arrow inicialmente, un worker y VLM como proceso separado entre experimentos. En 16 GB o más, amplía solo tras medir RSS.
- Fija `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` y los hilos OpenCV antes de importar. Para el benchmark, usa un hilo por política, carga de fondo comparable, warm-up explícito y sin workers simultáneos. Registra si estaba activo el modo de bajo consumo o había presión de memoria.
- `doctor` escribe `env.json`: macOS, modelo, arquitectura, RAM, espacio, compilador, versiones, backend BLAS, CPU workers, versión Git, estado del árbol, lock hash, y estado de red/cache. Haz smoke con dos llamadas repetidas al mismo fixture y verifica igualdad de outputs funcionales excluyendo timestamps y tiempos.

### 2.2. Estructura y nombres de comandos

```text
mosca-loca/
  pyproject.toml  uv.lock
  configs/{base,factory,wake,governor,thresholds}.toml
  src/mosca/
    cli.py  runner.py  artifacts.py  metrics.py
    data/       fetch.py, inspect.py, normalize.py, extract.py
    graphs/     schema.py, csr.py, controls.py
    vision/     render.py, feature.py, fixtures.py, parity.py
    factory/    recipes.py, lif.py, export.py, eval.py
    wake/       encoders.py, novelty.py, scheduler.py, backends.py, compass.py
    governor/   schema.py, tasks.py, policies.py, sessions.py, eval.py
  native/{lif_kernel.c,lif_kernel.h,main.c}
  tests/{unit,contracts,integration,end_to_end,fixtures}/
  data/{raw,derived}/
  runs/<run_id>/{00_env,01_factory,02_wake,03_governor,04_compare}/
```

Los nombres CLI siguientes son una interfaz a implementar, no comandos de un paquete existente. `python -m mosca` invoca el mismo entry point. Registra opciones y ejemplos en `--help`.

```bash
uv run --locked mosca doctor --profile standard
uv run --locked mosca data fetch --sources flywire-lite
uv run --locked mosca data inspect --sources flywire-lite
RUN_ID="macmini-$(date -u +%Y%m%dT%H%M%SZ)"
uv run --locked mosca run --sequence factory,wake,governor --profile smoke --run-id "$RUN_ID-smoke"
uv run --locked mosca run --sequence factory,wake,governor --profile standard --run-id "$RUN_ID"
uv run --locked mosca compare --run-id "$RUN_ID"
```

`run` llama a `doctor` y al fetch de dependencias faltantes cuando no se ha pasado `--offline`. Al ingresar a cada etapa ejecuta su preflight y corre sus pruebas locales. Devuelve `0` si los tres paquetes de evidencia esenciales se generaron aunque haya hipótesis refutadas, `2` si existen paquetes parciales o criterios operativos bloqueados y `1` si no se puede persistir el estado común o no hay corrida válida. Escribe `pipeline_status.json` antes de salir. `stage.json` registra inputs + hashes, código, config, seeds, estado, timer, métricas disponibles y motivo de cada pendiente. Usa un lock por `run_id`, timestamps UTC y renombres atómicos. El informe interpreta evidencia previa como tal y registra qué produjo esta corrida. Para reanudar, recupera el `RUN_ID` original y repite `run` con `--resume`.

### 2.3. Descargas, integridad y extracción

| Insumo | URL verificable y camino | Cuándo se usa |
|---|---|---|
| FlyWire v783, tablas compactas de Shiu | [Repositorio](https://github.com/philshiu/Drosophila_brain_model). En el commit fijado, `Connectivity_783.parquet` y `Completeness_783.csv`. URL raw `https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/<commit>/<archivo>` | Primera descarga; conectividad, lista de nodos y validación cruzada. `Connectivity_783.parquet` ronda 100 MB. |
| Anotaciones FlyWire v783 | [README](https://github.com/flyconnectome/flywire_annotations/blob/main/README.md) y [releases](https://github.com/flyconnectome/flywire_annotations/releases). En tag/commit verificable, `supplemental_files/Supplemental_file1_neuron_annotations.tsv` | Esencial para los tres. Usar el commit fijado de la release escogida y verificar cobertura al unir. |
| Tabla de aristas por neuropilo | [Zenodo 10676866](https://zenodo.org/records/10676866), archivo `proofread_connections_783.feather` (852 MB decimales; MD5 publicado `f48f972d262323a102aed49af1396b8a`) y opcionalmente `proofread_root_ids_783.npy` | Fallback y enriquecimiento cuando la tabla compacta carezca de endpoints, conteos o metadatos necesarios. Leer por columnas/batches con PyArrow. Evitar la tabla de sinapsis individuales de 9.5 GB. |
| Metadatos espaciales y tipos | [FlyWire Codex](https://codex.flywire.ai/app/annotations), documentación de FlyWire y fuentes de los informes | Opcional para retinotopía, matching o coordenadas. Verificar si el recurso exige login. Guardar versión y compatibilidad de espacio/hemisferio. |
| Comparación entre especímenes | [MaleCNS/Janelia](https://male-cns.janelia.org/) | Solo `extended`. Requiere equivalencia de tipos documentada, revisión de cobertura y calibración declarada por espécimen si procede. |
| VLM local | [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) y candidato [SmolVLM2-500M para MLX](https://huggingface.co/mlx-community/SmolVLM2-500M-Video-Instruct-mlx) | Opcional para WAKE. Resolver commit en la ficha, verificar versión del backend, descargar solo los archivos requeridos y probar una imagen offline. |

Implementar `fetch` con caché content-addressed, descarga a `.part`, límites de tiempo y tamaño, confirmación del hash y renombre atómico. Resolver commit o tag una vez, guardar URL efectiva y commit en un manifiesto offline. En GitHub, inspeccionar si la respuesta es verdadero archivo, puntero LFS o HTML. En Zenodo validar el checksum publicado y guardar SHA-256 calculado para corrida reproducible. Hash propio acredita identidad de bytes, mientras el checksum publicado permite contraste independiente. Registrar bytes, formato, licencia/atribución de código y dataset por separado, fecha, headers útiles y permisos. Mantener separados los datos originales y los derivados. `doctor --offline` comprueba si el cache cubre la ruta seleccionada.

**Contrato canónico de datos.** `neurons.parquet`: `root_id` entero de 64 bits o string decimal, tipo anotado y normalizado, lado, evidencia, coordenadas opcionales y convención declarada. `edges.parquet`: `pre_root_id`, `post_root_id`, `syn_count` si está disponible, `weight_observed` opcional, `neuropil` opcional, `nt_label`/confianza si hay fuente, `sign_effective` (`-1, 0, +1`) y `sign_source`. Examina el esquema físico antes de mapear columnas. Si la tabla compacta usa índices internos, reconstruye la relación explícita índice↔ID con la lista correcta y valida contra filas conocidas y aristas dirigidas. Nunca asumas que los números consecutivos son los IDs. Una columna de peso de simulación conserva su propia semántica: no se traduce a conteo sin demostrar la transformación. Los IDs nunca pasan por float ni por números JSON expuestos a JavaScript; en JSON se serializan como strings. Los índices densos se asignan al exportar, no al unir.

**Pruebas de integridad:** ningún duplicado de `root_id`, extremos conocidos, recuento antes/después del join, cobertura por familia y hemisferio, política de duplicados por neuropilo, filas desconocidas, suma de sinapsis antes/después de agregación, dirección comprobada para pares publicados y recuento de aristas reales por etapa. El signo se deriva de evidencia explícita o se marca desconocido. No asumir que toda arista glutamatérgica es inhibitoria. Si hay overrides, registrar arista/grupo, literatura y motivo, y ejecutar sensibilidad con política conservadora. Cada subgrafo emite `provenance.json`, lista de tipos, nodos y aristas, artefactos de extracción, hash y una etiqueta `flywire_real`, `synthetic_surrogate` o `mixed` que explica exactamente qué parte es artificial. No mezclar las tres etiquetas al puntuar.

## 3. Protocolo de evaluación común

### 3.1. Fijar experimentos antes de mirar el holdout

1. Usa un `master_seed`, un identificador de versión por generador y semillas derivadas con SHA-256 (`master | suite | split | session | variant`) o `SeedSequence` con claves estables. Evita `hash()` de Python. Sesiones independientes deben ser regenerables con la misma revisión.
2. Agrupa por plantilla o mundo generador, objeto, fondo, trayectoria o tarea según el dominio. Genera manifiestos para `dev`, `calibration`, `holdout` y `stress`. `smoke` usa fixtures propios. Ninguna variante cercana de una misma plantilla cruza particiones. Detecta duplicados exactos mediante hash y casi duplicados mediante parámetros de escena o estructura de traza. Inspecciona balance y cobertura sin revelar labels del holdout al calibrador.
3. Congela `input_adapter`, reglas de salida, límites de búsqueda, controles, thresholds, snapshot de datos y `config_hash`. Escribe `frozen.json` antes de abrir holdout. Cualquier ajuste posterior produce una nueva revisión y necesita un holdout fresco. Si solo hubo tiempo para un holdout y se consultó para corregir, etiquétalo exploratorio.
4. Guarda resultados por unidad experimental y familia. Bootstrap pareado por sesión/mundo con 2.000 remuestreos en `standard` y 5.000 en `extended`, seed fijada. Muestra punto, IC 95 %, n, delta, denominadores y número de grupos. Usa McNemar exacto solo para un contraste binario pareado predeclarado contra un control fijo y con unidades independientes. Para las distribuciones de recableado, conserva resultados por seed y estima el contraste con agregación por unidad y bootstrap por grupo. Si se analizan muchos contrastes, etiqueta secundarios o ajusta Holm cuando se presenten como confirmatorios.
5. Correlación entre observaciones: no cuentes cada frame de un clip como un ensayo independiente, ni cada acción repetida como una tarea distinta. El IC mide la variación de los casos incluidos. Si faltan familias, la muestra es pequeña o el IC cruza el criterio de mérito, escribe `inconclusive` con n y motivo. Nunca inventes latencias, ahorros, resultados ni probabilidades.

### 3.2. Contrato de casos, predicciones y medición

`cases.jsonl` contiene `case_id`, `session_id`, `split`, `family`, `seed`, `asset_hash`, `metadata`. `labels.jsonl` separado contiene `case_id`, clase y, cuando aplique, ventanas de tiempo o instante del primer evento adjudicable. Cada política recibe entradas a través de la misma interfaz y escribe una predicción con `case_id`, `policy`, `provenance`, `seed`, `score`, `decision`, `t_in`, `t_out`, contadores de estado y código de error. Ordena eventos por marca relativa y luego por secuencia. Logs fuera del tiempo del kernel. Persiste resultados en Parquet o JSONL, agrega tablas `metrics.json` y `metrics.csv`, y genera `summary.md` con vínculos relativos a evidencia.

- Métricas comunes: tasa de suite y denominador, repeticiones estables, dependencias pendientes, latencias p50/p95/p99 con n, RSS pico, bytes propios del modelo y carga. Usa `perf_counter_ns()` y reloj monotónico. Mapea operaciones a cada unidad: frame o clip, episodio nuevo o acción de agente. No mezcles latencias de esos eventos en una sola media.
- Para benchmarks usa warm-up declarado, orden balanceado entre métodos, al menos 3 rondas, 200 operaciones para p95 cuando el coste lo permita, observa estado térmico y presión de memoria, y conserva muestras crudas. Separa inicialización, codificación, kernel, scheduler, latencia de cola y recorrido extremo a extremo. RSS de un proceso incluye librerías y buffers; el tamaño en disco o del CSR es otra medida. Normaliza unidades de RSS de la utilidad elegida en macOS y etiqueta si se midió un solo proceso o árbol de procesos. La potencia se queda `unmeasured` si no hay instrumento. CPU-segundos e invocaciones son indicadores separados.
- Ejecución repetida: 5 replays funcionales por proyecto en `standard`, 10 en `extended`. Guarda n/n, casos cambiados, huella de outputs, latencia y, si hay pérdida de datos, su causa. Un resultado `5/5` significa cinco replays observados y no una afirmación de fiabilidad general.

### 3.3. Controles para conectividad real

Implementa un recableado de doble intercambio de aristas dirigidas por estrato elegido, preservando los grados relevantes, el presupuesto de aristas y el signo cuando sea posible. Mantén roles de entrada/salida y estratos de capa. Verifica duplicados, autolazos, distribución de conteos, Jaccard de aristas y porcentaje de intercambios aceptados. Registra caminos hacia la salida y detecta grafo mudo o saturado. Para firma heterogénea, estratifica por signo y clase de entrada/salida si es defendible. Un estrato inmutable se reporta; un control degenerado deja ese contraste inconcluso. Incluye mezcla de pesos dentro de estratos y solo cuando aporte, ablar una vía manteniendo idénticos adaptador, hiperparámetros congelados y lectura. Para el control estructural principal, asigna el mismo presupuesto de calibración a ambos. Reporta aparte ablaciones evaluadas con los parámetros del modelo de referencia congelados.

## 4. Proyecto 1 — CONNECTOME-FACTORY

### 4.1. Objetivo, dependencias y extracción

Una fábrica CLI toma una receta declarativa, extrae o carga un subgrafo, lo calibra con estímulos permitidos, ejecuta controles, ordena candidatos, exporta pesos/estado inicial y compila la receta seleccionada a C99. La salida principal es una alerta de aproximación. La referencia biológica para LPLC2 y LC4 hacia Giant Fiber (DNp01) se documenta en [Ache et al.](https://pubmed.ncbi.nlm.nih.gov/30827912/) y [Klapoetke et al.](https://www.nature.com/articles/nature24626). La función simulada requiere evidencia adicional de la versión específica del grafo y del adaptador a cámara.

| Variante | Qué incluye | Condición de uso |
|---|---|---|
| `visual_fixture` | Fixture pequeño de oposición radial con roles explícitos, pesos y trayectorias controlables. | Siempre. Comprueba matemática, extractor de fixtures, exportación y métricas. |
| `visual_fafb_core` | LPLC2, LC4 y DNp01 anotados, más entradas locales y vías inhibitorias realmente disponibles y justificadas. | Imprescindible para una afirmación FlyWire. Verifica lado, no mezcles IDs de hemibrain y FAFB. Define por separado qué parte del transductor es ingeniería. |
| `visual_fafb_retino` | Añade capas T4/T5 y LPi donde se puedan anotar entradas y mapeo retinotópico con evidencia. | Preferible si las aristas y el mapa espacial están disponibles. Informa cobertura y sensibilidad al mapeo. |

Selecciona nodos por tipos normalizados, aristas dirigidas por una regla trazable y vecindarios acotados. Comprueba bilateralidad donde se use, caminos de entrada a DNp01, apoyo por sinapsis, distribución por lado y conexión entre capa sensorial, interneuronas y salida. Empieza con umbrales bajos y revisa si la poda elimina inhibición o desconecta una rama. Si faltan ubicaciones confiables, prueba un mapa de ingeniería explícito con asignaciones congeladas y control de reasignación espacial. Si ese mapa entrega puntuaciones globales de expansión a la red, no es una prueba interpretable del emergente visual. Si falta el grafo real, cierra el experimento de software con `visual_fixture`, etiqueta el bloque FlyWire como pendiente y prosigue con WAKE.

### 4.2. Generador y adaptador de visión

Implementa dos niveles para separar dinámica del modelo de artefactos de imagen:

- **Nivel A, campos analíticos:** campos `(T,H,W,2)` con proyección de un objeto aproximándose, contracción, traslación, rotación y fondo estático. Normaliza magnitud en un subconjunto de controles, incluye excentricidad, patrones parciales, velocidades múltiples, jitter, perturbación espacial y parpadeo simulado. Meta `standard`: 120 ejemplos de desarrollo, 180 de calibración y 360 de holdout, equilibrados por familias, al menos 6 grupos por familia principal.
- **Nivel B, frames renderizados:** renderiza geometría o sprites con oclusiones, texturas, ruido de sensor, cambios de iluminación, movimiento de cámara, distorsión, compresión y objetos simultáneos. Genera 120 clips de calibración, 240 de holdout y 120 de estrés. Clips de 1–2 s a 20–30 fps. Comienza en 96×96 o 160×120. Usa scripts de rendering o fixtures verificables, anotación del inicio de aproximación y separación por motor/escena de ser posible. Conserva unas pocas muestras visuales y recrea lotes desde manifiesto. Grabar clips de cámara en la Mac es opcional si hay cámara disponible. Se etiqueta `recorded` y se evalúa por separado.

Adaptador reutilizable por ambos proyectos de visión: grises, muestreo a tiempo fijo y flujo local (Lucas–Kanade por bloques o un método denso documentado en una cuadrícula de 6×6 u 8×8). Cada celda emite magnitudes de las cuatro direcciones cardinales. Si usa normalización, aprende parámetros en calibración. Los modelos reciben el mismo tensor. Define baseline de divergencia positiva más umbral usando exactamente ese tensor y un baseline alternativo como regresión logística sobre características de flujo predeclaradas, si conviene al presupuesto.

**Pruebas del adaptador:** desplazamiento conocido de un patrón, consistencia de ejes y polaridades, frame idéntico, exposición variable, pérdida/repetición de frames, entradas no finitas, resolución irregular, latencia. Para detectar fuga de la decisión, evalúa suma/máximo de magnitudes, clasificación con posiciones mezcladas y adaptación con label ciego. Si una estadística escalar sencilla ya separa aproximación, reporta ese atajo y repite con estímulos pareados por velocidad/magnitud. El test principal compara modelos con el mismo adaptador congelado. El panel de demo puede visualizar flujo, pero su lógica no emite la decisión.

### 4.3. Simulación, recetas y compilador

- **Referencia LIF.** Estado por nodo `(v, g_exc/g_inh o corriente firmada, refractory)`, delayed spikes con búfer circular si se incluyen, actualización discreta de fuga e integración, umbral, reset, lectura DNp01. El plan de configuración declara unidades, dt, retardos y regla de orden. Usa dt de 0,5 ms como candidato inicial, con sensibilidad a 0,1 y 1 ms en calibración; no infieras precisión biológica del paso. Evita introducir un recorte a memoria ultraestrecha antes de demostrar la función. Congela el umbral de salida y la ventana de lectura; mide el retraso agregado causado por esa ventana.
- **Test de dinámica:** una neurona sin input, excitación bajo/sobre umbral, secuencia excitación-inhibición, refractario, retardo, dos aristas en el mismo tick, reset repetido, saturación de entradas, pesos de ambos signos, red sin conectividad, suma fija frente a implementación ingenua. Congela el orden para Python y C. CRC/hash y endianness se verifican al cargar.
- **Fábrica determinista.** Receta indica versión del dataset, variante del grafo, presupuesto, política de signo, umbral por tipo o global, escala de pesos, dt, codificador, ventana, cuantización y seed. Ejecuta por ejemplo 12 recetas (`k ∈ {1, 3, 5, 10}` × tres escalas definidas por calibración) cuando el conteo esté verificado. Usa exactamente el mismo presupuesto de búsqueda en controles comparables. Si solo hay pesos archivados, calibra por percentil de magnitud y preserva ambas semánticas. Conserva `recipes.jsonl` y un motivo de rechazo: cobertura, silencio/saturación, umbral, RAM, paridad o dominio. Selecciona por métrica en calibración y coste como desempate; congela antes de evaluar holdout. Explora precisión Q10 inicialmente y Q9 cuando se necesite rango. Registra saturaciones y usa acumulador de 32/64 bits verificado para los peores casos. No compares float con cuantizado en un único clip.
- **Exportador.** Formato `graph_v1` con magic, versión, dtype, `n_nodes`, `n_edges`, índices y escala, `row_ptr`, `dst`, `weights`, nodos de entrada/salida, parámetros y checksum. Valida monotonía y límites; rechaza truncamientos, tamaños gigantes y versiones incompatibles. Separa datos de constantes de C. Compila `clang -std=c99 -O3 -Wall -Wextra -Werror native/main.c native/lif_kernel.c -o ...`; verifica un perfil de pruebas adicional con sanitizers si están disponibles. El binario lee stream o fixture y emite decisión y cuenta de picos por frame/clip. Usa `compile.log`, `compiler.json` y hash del export; reconstruye dos veces y compara lógica y grafo, sin exigir que builds Mach-O de distintos entornos sean binariamente idénticos.
- **Controles.** `flywire`, `rewired_by_layer` (10 seeds en `standard`), `weights_shuffled`, `inhibition_ablation`, baseline de divergencia y control de guía espacial. Enlaza controles sobre las mismas secuencias. Evalúa bajo jitter y ruido parametrizado en el modelo, sin equiparar amplitudes simuladas a fisiología sin evidencia.

### 4.4. Evals y criterios de salida

| Prueba | Qué ejecuta el agente | Evidencia y criterio inicial |
|---|---|---|
| F01 Datos | Fetch, audit, extracción y fixture | JSON de cobertura, ejemplos de aristas, hash, rutas grafo→DNp01. Cualquier fallo permite continuar solo como simulación. |
| F02 Selectividad | Nivel A y B contra controles, reportar por distractor | Recall y especificidad por clip, balanced accuracy, falsas alarmas/evento, AUPRC/AUROC si hay scores, latencia al primer alerta y casos fallidos. |
| F03 Aporte del grafo | FlyWire vs mediana del control recableado con las mismas entradas | Umbral interno de señal útil +0,10 en balanced accuracy, IC pareado por sesión con límite inferior >0. Se valida en nivel B. Si solo pasa nivel A se registra parcial. |
| F04 Baseline convencional | Divergencia/calibración comparable y control alternativo | Umbral inicial de detector usable BA ≥0,80, recall ≥0,85 y falsas alertas ≤0,15 por clip negativo en holdout B. Para competir, quedar dentro de −0,05 BA al baseline o justificar ventaja de coste con calidad no inferior bajo un margen congelado. Reportar ambos planos. |
| F05 Paridad | Python float, referencia punto fijo y C99 | Python fijo↔C decisiones idénticas en fixtures y holdout con misma configuración. Float→fijo ≥95 % de decisiones y divergencias de picos reportadas. Confirma ausencia de overflow inesperado. |
| F06 Demo y benchmark | `replay` C99, selector real/recableado/baseline y `virtual_led` | 5/5 replays funcionales, equipo, RSS, fps y p95. Meta de ensayo ≥15 fps en Mac sin guardar video en caliente. Registra medición aunque no pase. |

Los umbrales anteriores son criterios de ingeniería propuestos para esta corrida, no requisitos oficiales ni promesas de desempeño. Cambiar un umbral a partir de calibración exige anotarlo antes de congelar. Si un intervalo cruza el umbral o la muestra no cubre un escenario de riesgo, marca el resultado como inconcluso. El baseline convencional puede ganar aunque se demuestre aporte de topología. En ese caso el informe declara ambas cosas.

**Artefactos de salida:** `01_factory/{graph_manifest.json,recipes.jsonl,frozen.json,predictions.parquet,events.jsonl,control_checks.json,parity.json,benchmark.json,metrics.csv,summary.md}` y bundle del grafo/binario donde corresponda. Produce también `shared_reflex.json` con contrato, versión, modelos/fixtures y estado para WAKE. Si F01 o F05 falla, WAKE prueba su módulo con el fixture o la referencia Python sin afirmar portabilidad nativa.

## 5. Proyecto 2 — DROSOPHILA-WAKE

### 5.1. Objetivo y separación de módulos

Después de cerrar el informe 01, carga el contrato del reflejo y ejecuta dos rutas simultáneas dentro del mismo proyecto. La ruta crítica decide `REFLEX_ALERT` con tiempos locales y emite `virtual_led`. La segunda ruta puntúa novedad y genera `VLM_REQUEST` asíncrono. El benchmark prueba que saturar la segunda ruta no atasca la primera, en reloj virtual y en tiempo real en la Mac. El módulo de orientación CX corre como experimento adicional con IMU sintética y referencia independiente. Su resultado no rescata una compuerta que falla.

```mermaid
flowchart TD
    A[Frames y marcas de tiempo] --> B[Reflejo visual]
    A --> C[Puntuación de novedad]
    B --> D[Evento de alerta local]
    C --> E[Cola de activación]
    E --> F[Proceso VLM]
    F --> G[Respuesta visible y métricas]
```

- **Reflejo, contrato compartido.** Reutiliza el adaptador de visión y la mejor variante preparada en la fase 01. Fija artefacto y revisión. En las pruebas de WAKE mide una vez con el reflejo solo y otra con VLM bajo carga, con frames y timestamps idénticos. Si usas fixture, marca si cumple solo integración o también contraste en grafo real. Utiliza nuevos escenarios para este proyecto y no recalibres Factory sobre su holdout anterior.
- **Conectividad de novedad.** Extrae y audita PN→KC, APL y aristas KC→MBON-α′3 en el mismo hemisferio definido por el manifiesto. Reporta clases de PN y KC, qué hemisferio pudo recuperarse y si el compartimento y ruta de lectura se verificaron. Primero usa `mb_fixture` para depurar. Con el grafo real conserva los conteos y define qué pesos o normalización son de ingeniería. Un `top-k` por actividad puede ser una aproximación competitiva E/I. La evidencia de inhibición localizada impide tratarlo como equivalencia anatómica con APL.
- **Adaptador visual a PN.** Emplea un vector ligero, por ejemplo histograma por rejilla más información de borde y color, con dimensión declarada y coste medido. No uses IDs internos del objeto, colores que codifiquen labels ni embeddings del VLM en el camino siempre activo por defecto. Ajusta una proyección fija determinista a la dimensión de entrada. Controla robustez a fondo, rotación, iluminación y objetos parecidos. El baseline y todos los grafos reciben exactamente el mismo vector. Prueba al menos dos seeds de esta proyección y reporta sensibilidad separada de la variabilidad del grafo.
- **Novedad y habituación.** Computa KC con expansión dispersa, actividad limitada y lectura por MBON o agregación explícita. Inicializa memoria por sesión. Implementa una regla simple y congelable de familiarización sobre KC activas, con decaimiento, cotas y definición de qué evento confirma aprendizaje. Incluye un control sin actualización, otro sin limitación de actividad y otro con recableado preservador. El anfitrión del benchmark mantiene la etiqueta real aparte. Define qué cambios son aprendizaje del prototipo y referencia [Hattori et al.](https://www.sciencedirect.com/science/article/pii/S0092867417304798) y [Amin et al.](https://pubmed.ncbi.nlm.nih.gov/32955437/) para el sustento biológico.

### 5.2. Scheduler, backends y pruebas de temporización

Contrato de `WakeEvent`: `session_id`, `episode_id` local del scheduler asignado a partir de eventos observados, `frame_seq`, `ts_ns`, `novelty_score`, `policy`, hash de frame/crop, deadline y razón. El oráculo del benchmark mantiene su `truth_episode_id` en el evaluador. El scheduler no puede conocerlo. Emite `requested`, `started`, `timeout`, `succeeded`, `dropped` o `deduped` con causa. Usa cola de tamaño 1–4, tiempo de vida, cooldown, umbrales de histéresis y una regla explícita de coalescencia. No sumar al presupuesto llamadas suprimidas. Las omisiones se cuentan al estimar cobertura. Expira respuestas tardías y limpia recursos al finalizar sesión. Los eventos `REFLEX_ALERT` utilizan un camino separado de la cola VLM.

| Backend | Ejecución | Evidencia permitida |
|---|---|---|
| `stub_virtual` | Respuesta determinista y latencia virtual predefinida por seed. Inyecta timeout, error, respuesta tardía y saturación. | Lógica, reproducibilidad y llamadas que habría emitido la política bajo esas condiciones. |
| `stub_wallclock` | Proceso worker real con delays, carga sintética acotada y cancelación/terminación después de timeout. | Interacción entre colas y degradación de p95 en Mac bajo carga descrita. |
| `local_vlm` | Si hay Apple Silicon y memoria compatible, entorno separado con MLX-VLM y checkpoint verificado, inferencia local sobre frame seleccionado. | Llamadas reales, tiempos, calidad y RSS en la Mac. Usa el mismo backend de inferencia en todas las políticas comparadas. |

Para `local_vlm`, verifica un checkpoint pequeño y 3 imágenes fuera del holdout. Fija versión del backend, ID+commit del modelo, prompt breve, tamaño de imagen, límite de tokens y criterio de salida válida. Mide apropiación del worker, arranque en frío, `idle resident`, primera respuesta y llamadas calientes. Reporta descripción útil por etiqueta o campos esperados y fallos con muestras. Si el modelo descarga pero falla por memoria, registra RSS/error, intenta una vez con resolución o backend pequeño predefinido y finaliza con evaluación `stub` etiquetada. No usar API remota como requisito de la suite. Mantén el nombre `wake` para el evento de trabajo, sin equiparar worker residente con hardware en suspensión.

### 5.3. Generadores y baselines

- Construye `standard` con 18 sesiones de calibración, 36 de holdout (al menos 180 episodios novedosos repartidos entre sesiones cuando el presupuesto lo permita) y 12 de estrés. Duración virtual de 30–60 s. Conjuntos separados por identidad/clase o plantilla generadora y sesión. Si la Mac limita el tiempo, reduce duración de replay en tiempo real sin recortar los episodios del análisis virtual. Etiqueta `first_seen`, `repeat`, `similar_new`, `same_changed_view`, `background_change`, `two_new_close`, `occluded` y `lighting_only`. Balancea escenarios por tipo junto con ventanas para recibir una llamada útil. Conserva la tasa de episodios y mide cobertura por familia.
- Inyecta ráfagas, bloqueos, backpressure, jitter temporal, orden alterado, loss/dedup de frames, reinicio y salida de worker. Combina acercamiento con VLM ocupado y mide si una alerta válida se pierde o se ralentiza. Califica por separado el estímulo visual, la selección de episodio y la exactitud del VLM.
- Control periódico a misma cadencia candidata, control de distancia coseno con memoria acotada y mismo vector, expansión dispersa aleatoria con actividad equivalente, recableado por grado con al menos 10 seeds si es posible, compuerta FlyWire y ablación de habituación. Trata invocar en cada frame como límite superior de coste. El VLM no determina qué episodios cuentan como nuevos. Selecciona configuración por frente de cobertura/coste en calibración con presupuestos comparables; congela antes de holdout.

### 5.4. Complejo central, banco de orientación

Extrae etiquetas y aristas de EPG, PEN, Δ7 y socios cuando estén disponibles, identifica correspondencia de cuñas con fuente o trabaja con un mapa declarado como aproximación. La referencia de anatomía es el [conectoma del complejo central de Hulse et al.](https://elifesciences.org/articles/66039). Implementa un pequeño atractor circular, entrada de yaw sintético y corrección periódica por un punto de referencia visual. Distingue una red de anillo construida y una variante respaldada por aristas reales. La prueba base genera al menos 36 trayectorias de 30 s con sesgo, ruido, giro múltiple, cruce ±180°, pérdida de IMU, oclusión y relocalización. Compara integración de giroscopio y filtro complementario circular con la misma observación. Evalúa MAE circular, p95 angular, drift en oclusión y tiempo para volver debajo de 10°. Si el mapeo falla, conserva el benchmark sintético y desmarca toda afirmación conectómica del módulo.

### 5.5. Evals y criterios de salida

| Prueba | Qué ejecuta el agente | Evidencia y criterio inicial |
|---|---|---|
| W01 Compuerta | Holdout de eventos contra filtros y ablaciones | Cobertura útil ≥0,85 y falsas activaciones por minuto/sesión. Compara llamadas con el control coseno a cobertura equivalente. Meta ≥20 % menos llamadas con una pérdida de cobertura ≤0,05 absoluta. Reporta IC de la diferencia. Si solo gana contra siempre encendido, marca la ventaja diferencial como pendiente o refutada. |
| W02 Cableado | Grafo real vs recableado/aleatorio y rangos de actividad | Medir cambios de cobertura, falsas llamadas y memoria a presupuesto equivalente. Si la versión aleatoria iguala o mejora, atribuye el resultado al patrón de procesamiento cuando las ablaciones lo sostengan. |
| W03 Reflex bajo carga | Repetir mismos frames con VLM idle, ocupado y fallando | 0 alertas perdidas por scheduler en la batería de integración, p95 de la ruta crítica ≤1,20× su referencia sin worker, con valor absoluto y n. Una pérdida del detector en ambos modos pertenece a visión, no al scheduler. |
| W04 Fallos | Proceso lento, crash, timeout, cooldown, evento repetido, cola saturada | Salida consistente, contadores completos, sin duplicar invocaciones ni respuestas obsoletas, y cierre ordenado. |
| W05 VLM local | Smoke y un lote representativo pareado si el hardware lo permite | Conteos reales por política, latencia fría/caliente, éxito de respuesta, RSS. Dejar `untested` si solo corrió el stub. |
| W06 Orientación | EPG/PEN/Δ7 vs integración/filtro | MAE circular objetivo ≤10° y relocalización objetiva ≤2 s cuando vuelve referencia, con calidad parcial por familia y comparación contra baseline. Opcional para ranking principal. |

**Artefactos de salida:** `02_wake/{graph_manifest.json,dependency_reflex.json,session_manifest.jsonl,frozen.json,events.jsonl,wake_metrics.csv,backend_latency.json,compass_metrics.json,summary.md}`. Una vez listos los paquetes disponibles, ejecuta MB-GOVERNOR. Si falló el VLM, conserva el trace de cola y los resultados de cobertura de políticas, con su alcance explícito.

## 6. Proyecto 3 — MB-GOVERNOR

### 6.1. Objetivo y límite de ejecución

Construye un watchdog de sesiones que devuelve `CONTINUE`, `PAUSE_LOOP` o, como extensión, `REVIEW_NOVELTY`. El banco trabaja con tareas locales, deterministas y de juguete, como ordenar registros ficticios, transformar CSV pequeños o pasar una prueba de parser preparada, y con trazas reproducibles. El ejecutor usa funciones que declara previamente y genera observaciones del progreso después de cada acción. El supervisor toma decisiones sobre los registros recibidos. Release de un bloqueo, reinicio o pausa quedan registrados con el evento que motivó el cambio.

Contrato `ActionEvent`: `session_id`, `seq`, `task_family` si es observable, `action_type`, categoría de artefacto, firma de parámetros normalizados, familia de error previo, huella del estado anterior, cambio observable del último paso, `timestamp_ns`, `deadline_ns`. `DecisionEvent`: `seq`, `decision`, `reason`, `readout`, `novelty_score`, `state_epoch`, `latency_ns`. El ID sirve para enrutamiento, agrupación y auditoría. Exclúyelo del vector de entrada si identifica plantillas, seeds o resultado. La clase `stalled` y el futuro útil de la tarea viven en un oráculo independiente y no se entregan a ningún detector.

### 6.2. Implementación de políticas y subgrafo

- Reutiliza solamente descenso, normalización, manifest y rutinas de prueba compartidas. Crea una extracción de PN/KC/APL/MBON independiente de la calibración de WAKE. Señales de eventos diferentes implican otro adaptador y otro holdout. Registra si la matriz de aristas ya existe con los mismos hashes, y cambia claves de cache cuando el subgrafo o la política cambia.
- Codificador fijo sin etiquetas del oráculo: normaliza parámetros que sean observables, distingue categorías de progreso y transforma el evento a un vector de dimensión fija con proyección reproducible. Prueba colisiones, cambios semánticos frente a variaciones cosméticas, valores faltantes, datos nunca vistos y estabilidad a renombrado de sesión. Mide un control de codificador solo; si ya decide pausas, la evidencia de cableado exige comparación causal adicional.
- Define `MBPolicy` con expansión PN→KC trazable, limitación de actividad inspirada en APL y lectura MBON. La actualización de lectura usa habituación gradual y recuperación ante evidencia de progreso. Implementa AIMD o decaimiento acotado como regla de ingeniería y registra fórmula, initial state, saturación, recuperación y límites por sesión. Cada política dispone de las mismas observaciones causales y no puede ver si un paso futuro sería productivo. Introduce variantes con progreso incompleto o ruidoso para que una bandera de progreso perfecta no decida el benchmark.
- Compara contador exacto por estado, detector de ciclos de órdenes 1–k y similitud coseno con ventanas `W=8,20` y presupuesto de calibración equivalente. Añade grafo real, grafo recableado por grados (5 seeds mínimo, 10 extendido), expansión dispersa aleatoria con misma actividad, ablación APL, sin habituación y sin señal de progreso. Calibra los umbrales a un objetivo común de falsas pausas. La ventana del baseline fuerte y sus reglas no se escogen para favorecer al candidato.
- Exporta parámetros y grafo como CSR cuantizado, mide bytes fijos del grafo y crecimiento por sesión. Implementa referencia float y cuantizada local para probar coste/estabilidad; C99 se añade si la paridad aporta evidencia de portabilidad, sin bloquear el benchmark de políticas. La memoria por sesión de la compuerta incluye arrays activos, popcount si se usa, TTL, expiración y el número máximo de sesiones.

### 6.3. Dataset sintético, replay y carga

Para `standard`, objetivo de 120 tareas de calibración y 360 de holdout, con aproximadamente mitad de episodios estancados y mitad productivos, más 80 de estrés. Usa ≥6 plantillas base por familia crítica, con variaciones agrupadas. Incluye 12–24 ejecuciones completas de tareas de juguete con resultado verificable, comparadas con los replays sintéticos. Cuando la pausa cambia la trayectoria, calcula métricas de política sobre replays comunes y, por separado, resultados de intervención closed-loop con el mismo simulador del entorno y seed. Baselines y candidato arrancan del mismo estado y presupuesto.

| Familia | Casos y modo de fallo esperado |
|---|---|
| Ciclo exacto | Repetición idéntica con progreso cero, ventanas cortas y largas, reintento insensible a parámetros cosméticos. |
| Ciclo estructural | A↔B y A→B→C, alias semánticos, periodos >8, ruido de parámetros y cambio cosmético de estado. |
| Productivo | Reintento por fallo transitorio, prueba lenta, mismo tipo de acción con progreso pequeño, exploración legítima solo lectura. |
| Ambigüedad | Progreso faltante, retorno a estado anterior válido, señales demoradas por 1–3 acciones, secuencias parecidas con resultado distinto. |
| Robustez | Intercalación de sesiones, duplicados, desconexión sintética, reinicio, evento desordenado, timeout y TTL. |
| Novedad opcional | Eventos de categorías ficticias, variantes de una categoría familiar y detección de cambio real con falsos positivos medidos. |

Implementa watchdog local por función y, para medir extremo a extremo, por un proceso separado con transporte local simple. Evita que una conexión lenta o una respuesta vieja cambie una sesión. Las reglas de idempotencia por `session_id` y `seq`, y los snapshots por epoch, deben producir la misma decisión al reanudar. Para el benchmark de carga usa, por ejemplo, 1, 8 y 32 sesiones, mismo horizonte y mismas trazas para las políticas. Verifica que la expiración libera memoria. Simula pérdida de transporte con cola local y deja `error/review` registrado. Cualquier selección entre candidatos se prueba como extensión en tareas de juguete con resultados verificables, con un baseline de selección por pruebas ya aprobadas.

### 6.4. Evals y criterios de salida

| Prueba | Qué ejecuta el agente | Evidencia y criterio inicial |
|---|---|---|
| M01 Grafo y codificador | Auditoría de aristas y sanity check sin fugas | Manifiesto de componentes que son reales, más codificador y estado de adaptación. Inspección de features e ids, cobertura, sensibilidad a renombrado. |
| M02 Ciclos y falsas pausas | Replay holdout con controles y casos lentos/productivos | Recall ≥0,90 y falsas pausas ≤0,05 por episodio productivo. Reintentos productivos aceptados ≥0,95. Reporta IC pareado y curvas a umbrales comparables. |
| M03 Ventaja operativa | Candidato vs baseline fuerte seleccionado en calibración | Meta ≥20 % menos pasos desperdiciados con falsa pausa no peor en más de 0,02 absoluta, o ventaja de coste/latencia medida con calidad no inferior. Reporta todo aunque el baseline gane. |
| M04 Causalidad | Igualar grados, actividad y presupuesto de memoria para recableado y ablations | Distribuye por seeds y familias. Si el control recableado empata y las ablaciones sostienen el mecanismo, registra evidencia del mecanismo sin atribuir superioridad a las aristas exactas. |
| M05 Integración | Ejecuciones reales de juguete, fallos intercalados y replays | Tasa de tareas útiles completadas, pausas correctas, pasos y falsos positivos. Preflight con 2 sesiones alternantes. Verifica discriminación entre reintento productivo y ciclo en 5 replays. |
| M06 Coste | Float vs cuantizado y benchmarks por sesiones | Fijo↔implementación de referencia determinista exacta, float↔fijo ≥95 % de decisiones, RSS y p95 con n. Meta inicial de p95 ≤5 ms en el transporte local de Mac, con pista separada si va en proceso. |

**Artefactos de salida:** `03_governor/{graph_manifest.json,policy_config.json,frozen.json,task_manifest.jsonl,predictions.parquet,session_events.jsonl,benchmarks.json,metrics.csv,summary.md}`. Captura dos replays narrados. Uno muestra una pausa justificada y otro un reintento que culmina. Genera comparativa final sin esperar autorización rutinaria incluso si MB-GOVERNOR queda parcial.

## 7. Integración, ejecución larga y verificación de entrega

### 7.1. Orden de tickets para el implementador

| Ticket | Dependencia | Entrega verificable |
|---|---|---|
| 00 Repositorio y entorno | Ninguna | Repo, lock, CLI `doctor`, fixtures y prueba de entorno en la Mac. |
| 01 Insumos comunes | 00 | Cache auditable, joins, fixture de esquema alternativo y `provenance.json`. |
| 02 Evaluador y runner | 00 | Splits, métricas, bootstrap, registro y recuperación por checkpoint. Prueba saltando un fallo inyectado. |
| 03 Factory, modelo | 01–02 | Datos y extractor visual, controles, generadores, simulador y búsqueda de recetas con selección en calibración. |
| 04 Factory, cierre | 03 | Exportador, C99, paridad, replay, suites y `01_factory/summary.md`. El cierre de este bloque habilita WAKE incluso si es parcial. |
| 05 WAKE, compuerta | 04 | Extractor MB, encoder de imagen, filtros/controles, cola y reflejo compartido. |
| 06 WAKE, cierre | 05 | Evals virtuales y wall-clock, VLM local si viable, prueba de orientación y `02_wake/summary.md`. |
| 07 MB-GOVERNOR, políticas | 06 | Tareas/trazas, adaptador, políticas, recableado y runtime local. |
| 08 MB-GOVERNOR, cierre | 07 | Evaluación de políticas, cuantización, pruebas de sesión, replays y `03_governor/summary.md`. |
| 09 Informe comparativo | 08 | Métricas comparables, decisión, evidencia y carpeta de reproducción. |

Aplica este orden tanto a la implementación inicial como a la ejecución. El código de una fase solo bloquea la fase siguiente hasta que su primera corrida produce un estado y un informe, incluso si está parcial. Después de corregir defectos, la segunda corrida `standard` conserva la secuencia y aplica `--resume` con la versión correcta. Un resultado fallido y válido se conserva en la historia.

### 7.2. Presupuestos y modo desatendido

- Presupuestos iniciales **de corrida**, separados de horas de implementación. `smoke`: 10–20 minutos con fixtures. `standard`: reservar hasta 60 min para entorno/datos, 90 min para Factory, 90 min para WAKE, 75 min para MB-GOVERNOR y 30 min para comparar. Son techos operativos iniciales, no tiempos medidos. Compártelos como configuración por etapa, registra tiempos reales y deja `extended` fuera de la ruta crítica. Comprueba picos de disco/RAM en `smoke` para que `standard` pueda completarse en la Mac.
- Cada child escribe log, heartbeat y último caso terminado. Timeout configurable por descarga, sesión y etapa. Ante tiempo excedido, primero SIGTERM y luego terminación del proceso si no responde, guarda recuento y motivo, continúa a la etapa siguiente. Ejecuta solo un proyecto a la vez. En Mac se puede usar `caffeinate` alrededor del proceso supervisor para evitar suspensión durante la corrida activa. Ante `Ctrl-C`, guarda checkpoint; una instrucción explícita de parada interrumpe la secuencia.
- `smoke` verifica casos conocidos, una mutación que cambia la salida, reporte de `inconclusive` cuando faltan casos y un fallo inyectado durante Factory que deja avanzar los dos siguientes. Testear importación de archivos parciales, reapertura de checkpoint incompatible, labels no correlacionables con IDs, semilla estable, integridad del export y lectura de resultados corruptos.
- `standard` ejecuta suites de cada proyecto, tests de integración y los tres replays completos. Si un presupuesto corta el holdout, registra `n planificado`, `n observado`, familias ausentes y fracción del suite, sin tomar el promedio parcial como confirmación. `extended` solo amplía una pregunta concreta y el análisis registra la nueva serie por separado.

### 7.3. Qué debe producir el agente para cerrar la implementación

```text
runs/<run_id>/
  pipeline_status.json
  00_env/{env.json,inputs.lock.json,downloads.jsonl,config_snapshot/}
  01_factory/{stage.json,summary.md,metrics.csv,...}
  02_wake/{stage.json,summary.md,wake_metrics.csv,...}
  03_governor/{stage.json,summary.md,metrics.csv,...}
  04_compare/{decision.md,scorecard.json,comparison.csv,reproducer.md}
```

`reproducer.md` guarda el comando usado, commit, plataforma y hashes; pasos exactos para descargar y repetir datos, y una prueba corta de cada proyecto. Cada `summary.md` responde qué implementó, qué se corrió, qué pasó, diferencia frente a cada baseline, fallos principales, si fue uso de aristas reales y la evidencia donde se verifica. Conserva un mínimo de un caso exitoso, un caso falso positivo y un caso falso negativo por proyecto, cuando existan, con ID y replay. Si no se observó un tipo de error, indica su denominador y el límite de la muestra.

## 8. Comparación y decisión a partir de datos

### 8.1. Reglas para leer las métricas

| Indicador | Cómo calcularlo y cómo interpretarlo |
|---|---|
| Detectar aproximación | `recall=TP/(TP+FN)`, `FPR=FP/(FP+TN)`, `BA=(recall+specificity)/2` por clip. Una alerta fuera de la ventana no cuenta como acierto. Reportar por familia y carga. |
| Cobertura de WAKE | `episodios_nuevos_con_solicitud_útil / episodios_nuevos`; para VLM real, aparte `respuestas_válidas_a_tiempo / episodios_nuevos`. A igual cobertura, medir llamadas y falsos despertares por minuto. |
| Mejora de WAKE | `1 − llamadas_candidato / llamadas_baseline` sobre la misma secuencia y duración. Baseline cero → `NA` y mostrar conteos absolutos. El denominador cambia el resultado, así que muestra siempre qué baseline se usa. |
| Ciclos de MB | `episodios_estancados_pausados_en_tiempo / episodios_estancados`. Falsa pausa = sesión productiva interrumpida antes de conseguir el objetivo. Cuenta pasos desperdiciados con horizonte fijo; informa por separado casos censurados y completados. |
| Estabilidad | `replays_completos_con_el_resultado_esperado / replays_programados`. Incluye repeticiones idénticas y variantes de escenario por separado. |
| Aporte FlyWire | Mejora o pérdida frente a recableado válido manteniendo entrada, presupuesto y criterio comparables; diferencia pareada con IC. Si hay adaptación, usar igual regla y estado inicial. |

Una diferencia con IC que cruza el margen de equivalencia queda inconclusa. Para afirmar que un candidato es comparable al baseline, declara margen antes de abrir holdout y comprueba que el lado desfavorable del IC esté dentro de él. Si faltan recursos para una confirmación formal, marca el caso como evidencia exploratoria. Las pruebas de novedad, visión y detección de ciclos siguen siendo dominios diferentes, y un F1 alto de un dominio no sirve para elegir sobre el F1 de otro.

### 8.2. Selección del mejor proyecto probado

1. **Veredicto por función.** Completa una fila por proyecto con métrica primaria del holdout, valor del baseline fuerte, control recableado, tamaño, delta e IC. Incluye etiqueta de grafo, banco sintético/registrado, ruta VLM real/stub cuando corresponda, replays, p95, RSS, requisitos abiertos y tiempo real de reconstrucción o estimación explícita. Evalúa cada objetivo con sus criterios F/W/M.
2. **Puerta para recomendarlo.** Antes de recomendar un candidato para el evento exige una demo reproducible en Mac, evidencia de que aristas reales participan en la decisión o que reemplazarlas cambia un resultado relevante, y un resultado operativo defendible frente al baseline fuerte de su tarea. Si un proyecto solo usa un sustituto sintético, puede ser la mejor pista para investigar, pero queda sin calificar para esta recomendación. Registra brecha de placa en los tres.
3. **Rúbrica para candidatos que superen la puerta.** Puntúa 0–4 con evidencia para calidad operativa frente a baseline (30 %), evidencia del aporte de conectividad (25 %), estabilidad y demo repetible (20 %), reconstrucción viable (15 %), coste y latencia en Mac (10 %). Define 0 como refutado o sin evidencia suficiente, 2 como cumple el mínimo del criterio y 4 como mejora clara y repetible. `NA` se conserva en la tabla. Si una métrica falta, publica mínimo y máximo posible de la puntuación en lugar de imputar un punto medio. La suma es una ayuda de decisión, sin interpretación probabilística. Muestra cómo cambia la elección al mover ±5 puntos entre calidad, cableado y estabilidad.
4. **Resuelve empates y fallos.** Si puntuaciones alcanzables se superponen, elige provisionalmente el proyecto con evidencia repetible más directa y menos dependencias para reconstruirlo. Si el reflejo de Factory falla, verifica si WAKE depende de ese mismo fallo y si la compuerta logró su objetivo por sí sola. MB-GOVERNOR puede seguir siendo opción si aporta valor con grafo real y un baseline fuerte. Si ninguno califica, nombra el mejor candidato para continuar, qué le impide ser la entrega y una prueba concreta capaz de cambiar la decisión. Una demo visual llamativa y un rendimiento funcional se puntúan por separado.
5. **Entrega del veredicto.** Usa estados `recomendado`, `candidato provisional` o `ninguno califica` y una frase de evidencia. Adjunta tabla y limita el dictamen al entorno de ensayo. La [agenda pública del evento](https://luma.com/berkeley-1yw9) reserva cinco horas entre inicio y entrega. La compatibilidad de placa física y el tiempo de reconstrucción se mantienen como riesgos explícitos para una eventual entrega.

### 8.3. Formato de la ficha final

| Proyecto | Grafo y función demostrada | Baseline fuerte y delta | Control real vs recableado | Demo repetida | Medición Mac y dependencias | Dictamen |
|---|---|---|---|---|---|---|
| CONNECTOME-FACTORY | Completar al correr | BA/recall/FPR | ΔBA e IC | n/n | fps, p95, RSS, tiempo | Pendiente |
| DROSOPHILA-WAKE | Completar al correr | Cobertura/llamadas | Δ a igual carga e IC | n/n | p95 reflejo, p95 VLM, RSS, backend | Pendiente |
| MB-GOVERNOR | Completar al correr | Recall/falsas pausas/pasos | Δ operativo e IC | n/n | p95, RSS, sesiones/s, tiempo | Pendiente |

## 9. Referencias y decisiones de diseño

Los informes de viabilidad ensayaron circuitos sustitutos o trazas sintéticas y dejaron pruebas de FlyWire real y placa sin completar. Sus cifras sirven como motivación y puntos de contraste. El ensayo de este plan debe recrear el resultado, declarar la procedencia del grafo y medir en la Mac Mini. Los umbrales de F/W/M, tamaños planificados y pesos de la rúbrica son decisiones de ingeniería propuestas para el ensayo. Las únicas cifras que se trasladan a la conclusión son las obtenidas o identificadas inequívocamente como referencias externas.

- [Viabilidad técnica de CONNECTOME-FACTORY](https://chatgpt.com/library?file_id=libfile_dce59b99fdcc819188b4fbd79b37c3c6&account_id=personal), [viabilidad de DROSOPHILA-WAKE](https://chatgpt.com/library?file_id=libfile_432c3dd048308191bbda73e6d01706ef&account_id=personal) y [viabilidad de MB-GOVERNOR](https://chatgpt.com/library?file_id=libfile_f886a2e59cc881919d86e3553f8fadb9&account_id=personal).
- [Diseño original Neuraffica](https://chatgpt.com/library?file_id=libfile_9022984e48288191b35da6cda6396512&account_id=personal).
- [Shiu et al., código y tablas de referencia](https://github.com/philshiu/Drosophila_brain_model), [anotaciones FlyWire](https://github.com/flyconnectome/flywire_annotations) y [Zenodo FlyWire v783](https://zenodo.org/records/10676866).
- [Dasgupta et al., novedad en el cuerpo pedunculado](https://pubmed.ncbi.nlm.nih.gov/30509984/) y [documentación de sincronización de uv](https://docs.astral.sh/uv/concepts/projects/sync/).
