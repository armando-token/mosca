# Megaplan de implementación y validación de MB-GOVERNOR para flotas de almacén

**Repositorio:** `armando-token/mosca` · **Base verificada:** `3db21847405e1288cb9fd92cc264c76dfd798b9f` · **Entorno principal:** Mac Mini arm64 de 8 GiB · **Dispositivo para la demo:** Arduino UNO Q, si está disponible.

Este documento es la orden de trabajo para el agente implementador. Comienza con el evaluador del proyecto existente, prueba MB-GOVERNOR en trazas nuevas, construye el simulador de almacén y mide si agregar MB-GOVERNOR mejora una flota que ya tiene un coordinador convencional. La salida final es una recomendación reproducible con datos. Cada fase tiene un criterio de cierre y entregables que se pueden inspeccionar.

## 1. Punto de partida y preguntas que debe responder el proyecto

MB-GOVERNOR detecta secuencias improductivas y sugiere una intervención. En el almacén, su entrada es la telemetría de un robot y una vista acotada de su zona. Su salida es una recomendación de continuar, ceder o pedir un recálculo de ruta. El planificador y el árbitro del simulador conservan la decisión sobre qué movimientos se ejecutan.

| Evidencia de la corrida de referencia | Consecuencia para este plan |
|---|---|
| `mb_q10` detectó **98,4 %** de los ciclos y observó **0 falsas pausas en 169 episodios productivos**. | El detector merece una validación dirigida con una adjudicación temporal más estricta. |
| **5,3389** pasos desperdiciados por episodio frente a **3,4472** de `cosine_window_8` en las 360 trazas del holdout. | La prioridad es detectar y resolver antes, sin interrumpir progreso legítimo. |
| El recableado obtuvo mediana **0,9974** de exactitud balanceada (BA); `mb_q10` obtuvo **0,9921**. El contraste de aciertos reportado fue **−0,625 puntos porcentuales**, IC95 % **[−1,875; 0]**. | Las ablaciones respaldan componentes del mecanismo. El aporte ventajoso de las aristas específicas sigue pendiente. BA y delta de proporción de aciertos son métricas distintas. |
| `local_ipc` p95 de **0,197 ms** y **5/5** replays funcionales en Mac. | Referencia de ejecución local. La latencia de placa, tráfico de flota y estabilidad de la demo física se medirán en sus propios ensayos. |
| La tubería publicada tardó **263,078 s**. La puntuación compara esa duración con las cinco horas del evento. | Corregir el campo de reconstrucción. Cronometrar un ensayo independiente desde el punto de partida que permitan las reglas. |

Fuente de las cifras. [Informe publicado de MB-GOVERNOR](https://github.com/armando-token/mosca/blob/3db21847405e1288cb9fd92cc264c76dfd798b9f/reports/macmini-std-20261203T081129Z/03_governor/summary.md)

### Hipótesis preinscritas

| ID | Hipótesis | Qué la pondría en duda |
|---|---|---|
| H1 | Con adjudicación temporal correcta, MB-GOVERNOR puede reducir ≥20 % los pasos desperdiciados frente al mejor baseline preseleccionado, conservando el recall y las falsas pausas dentro de los límites. | Sigue detectando más tarde, la mejora desaparece en trazas nuevas o pausa acciones productivas. |
| H2 | En un almacén congestionado, agregar MB-GOVERNOR al mismo coordinador incrementa el throughput de la flota. | La mejora desaparece al medir pedidos terminados, o el detector desplaza el atasco a otra zona. |
| H3 | El grafo FlyWire real aporta algo medible frente a controles recableados sometidos al mismo codificador, memoria y política de intervención. | El recableado o la expansión aleatoria igualan o superan al grafo real. La contribución pasa a atribuirse al mecanismo compartido si las ablaciones la respaldan. |
| H4 | El motor puede ejecutar la inferencia en la UNO Q con decisiones reproducibles a partir de los mismos eventos y con un coste medible. | Fallan paridad, latencia bajo carga o recuperación después de reiniciar. |

La prueba de almacén utiliza tareas de transporte y trayectorias simuladas. La prueba física lleva el motor de inferencia a una placa que recibe telemetría simulada y devuelve recomendaciones. El alcance cubre ese producto de demostración y su reproducibilidad. La integración con sistemas de tráfico reales de almacén requeriría su propia validación de operación.

### Arquitectura

```mermaid
flowchart TD
    A[Pedidos y mapa] --> B[Coordinador de flota]
    B --> C[Árbitro de movimientos]
    C --> D[Simulador de robots]
    D --> E[Telemetría de zona]
    E --> F[MB-GOVERNOR]
    F --> G[Solicitud de recuperación]
    G --> B
```

El trabajo de planificación de rutas multiagente, o MAPF, aporta la referencia técnica para los conflictos de trayectorias. La contribución propuesta es una política de supervisión encima del coordinador, comparable con detectores convencionales. [Definiciones de MAPF](https://arxiv.org/abs/1906.08291) · [MAPF de horizonte rodante para almacenes](https://arxiv.org/abs/2005.07371)

## 2. Preparación, contratos de ejecución y entregables

### 2.1. Trabajar en el repositorio existente

1. Inspeccionar `git status --short`, `git rev-parse HEAD`, ramas y resultados disponibles. Preservar trabajo ajeno y abrir una rama de implementación, por ejemplo `mb-governor-warehouse`, desde la revisión acordada. Si el repositorio avanzó respecto a la revisión verificada, inventariar qué ya se implementó antes de editar. Registrar base y revisión de cada corrida.
2. Reutilizar `src/mosca/governor/{schema,tasks,policies,sessions,eval}.py`, `src/mosca/artifacts.py`, `src/mosca/metrics.py`, los utilitarios de grafo y `LocalIPCWatchdog`. Ubicar el nuevo simulador en `src/mosca/warehouse/`, con módulos pequeños para `scenario`, `engine`, `planner`, `telemetry`, `intervention`, `oracle` y `evaluate`. Mantener `configs/governor.toml` y `configs/thresholds.toml` como fuente de umbrales existentes. Crear `configs/warehouse.toml` para parámetros del almacén. Reusar los puntos de entrada existentes para `doctor`, descarga y evaluación original.
3. Mantener Python 3.11 y `uv.lock`. El simulador núcleo puede usar stdlib y NumPy. Un importador de mapas y una visualización local son opcionales para correr las pruebas del núcleo. Mantener separados los recursos de demo voluminosos y los tests breves que deben correr por defecto.
4. Conservar el snapshot publicado como `legacy`. Hash de código, dataset, escenarios, configuración y formato de métricas acompañan cada corrida. Reusar la caché de FlyWire verificada. Si la caché falta, reconstruir desde `data/raw/inputs.lock.json`, comprobar SHA-256 y registrar procedencia. Un fixture sintético permite continuar pruebas de software y deja H3 sin medir hasta tener aristas reales.

```bash
git status --short
git rev-parse HEAD
uv sync --locked --group dev
uv run --locked mosca doctor --profile standard
uv run --locked mosca data fetch --sources flywire-lite --offline
uv run --locked mosca data inspect --sources flywire-lite
```

Si el modo offline informa caché ausente, ejecutar `mosca data fetch --sources flywire-lite` con red una vez y repetir las verificaciones. En la Mac Mini, comenzar con un worker, un hilo de BLAS y escritura por lotes. Medir RSS y espacio libre antes de escalar. Conservar manifiestos y traces seleccionadas, y ofrecer reproducción determinista de los datos voluminosos.

### 2.2. Interfaz CLI propuesta para las fases nuevas

Los subcomandos `governor` y `warehouse` en este ejemplo son parte de la implementación solicitada. El perfil integrado `mosca run --sequence governor` sigue siendo el punto de entrada del benchmark histórico.

```bash
RUN_ID="mb-warehouse-$(date -u +%Y%m%dT%H%M%SZ)"
uv run --locked mosca governor audit --run-id "$RUN_ID"
uv run --locked mosca governor qualify --profile standard --run-id "$RUN_ID" --offline
uv run --locked mosca warehouse run --profile smoke --run-id "$RUN_ID-smoke"
uv run --locked mosca warehouse run --profile standard --run-id "$RUN_ID"
uv run --locked mosca warehouse report --run-id "$RUN_ID"
```

`run` admite `--resume` y un límite de duración por etapa. Guardar primero logs y checkpoints y marcarlos completos solo cuando incluyen todos los eventos requeridos. Reutilizar resultados si coinciden hashes de código, escenarios, configuración e insumos. Interrupciones se propagan limpiamente al worker. Un timeout de una política se registra como resultado de fallo para esa política, con suficientes datos para repetir el caso.

### 2.3. Artefactos mínimos de una corrida

| Artefacto | Contenido |
|---|---|
| `run_manifest.json` | Commit, revisión de esquema, entorno, arquitectura, dependencias, límites de cómputo, seeds, dataset/escenarios y hashes. |
| `legacy_audit.json` | Tempranas detectadas, recuentos, métricas publicadas y corregidas, muestras disponibles y limitaciones de repro. |
| `frozen.json` | Splits, seeds, candidatos, política elegida en calibración, baseline fuerte, umbrales, reglas de adjudicación, presupuesto y contraste primario. |
| `scenarios.jsonl`, `per_world.csv` | Casos, pares completos, pedidos emitidos, servidos y pendientes, colisiones realmente cometidas, coste, tiempos y métricas por mundo. |
| `episodes.parquet`, `interventions.jsonl` | Labels de auditoría, predicciones, evidencias y relación entre alerta, intervención y avance. Cualquier consumidor de política queda aislado del oráculo. |
| `controls.json`, `benchmarks.json`, `verdict.md` | Controles de grafo, recursos, diferencias con IC, adjudicación de puertas y recomendación. |
| `replays/`, `demo/` | Un atasco resuelto, una espera legítima, un caso fallido y scripts de reproducción. Si existe prueba en UNO Q, log y manifiesto de dispositivo. |

## 3. Fase A — corregir el evaluador y volver a medir la línea base

### A1. Adjudicar la pausa por tiempo y por efecto

El evaluador actual reduce cualquier `PAUSE_LOOP` a un positivo del episodio y calcula el coste a partir de `pause_step - onset + 1`. Una pausa anterior al comienzo del atasco puede contar como detección y arrojar un coste negativo. Confirmar primero cuántas veces ocurre en la corrida de referencia. [Evaluador](https://github.com/armando-token/mosca/blob/3db21847405e1288cb9fd92cc264c76dfd798b9f/src/mosca/governor/eval.py#L166-L187)

Usar una función común de adjudicación para el evaluador histórico, los ensayos con tareas locales y, cuando aplique, la adjudicación de alertas del almacén. Acepta una cronología validada, `stall_start_seq`, `horizon_exclusive_seq` y primera intervención efectiva. Conservar `scores` y `decisions` en replay cuando aporte diagnóstico. La primera pausa ejecutable determina el resultado principal. Una alerta informativa que la política de actuación rechaza queda registrada como propuesta.

| Caso | Adjudicación y coste |
|---|---|
| Episodio estancado, pausa en `stall_start_seq` | Detección válida. En la convención inclusiva del benchmark, cuesta 1 paso de estancamiento. Si en simulación se actúa antes del siguiente paso, la pérdida de ese paso se mide según el orden real de ticks. |
| Pausa posterior al comienzo y anterior al fin | Detección válida si cumple el plazo preinscrito. Coste `pause_seq - stall_start_seq + 1` con límites de horizonte. Medir también retraso en ticks sin la unidad inclusiva. |
| Pausa previa al comienzo | `premature_pause`. Cuenta como interrupción prematura y el atasco futuro queda sin detectar en el resultado principal. Para la métrica de replay asignar al atasco el horizonte de penalización de una omisión, y publicar prematuras por separado. |
| Sin pausa válida en episodio estancado | Omisión, coste máximo observado por horizonte y estado censurado. Conservar por separado el conteo de omisiones. |
| Pausa en episodio productivo | Falsa pausa. Reportar pérdida teórica hasta fin en replay y, en ejecución cerrada, trabajo efectivamente perdido y si se completó el pedido. |
| Índice fuera de rango, orden inválido o inicio faltante en un episodio etiquetado como estancado | Error de datos explícito. Guardar caso y estado `inconclusive` para los resultados afectados. |

Probar explícitamente secuencia de inicio `0`, pausa `0`, primer y último step, pause antes de inicio por uno y por varios pasos, omisión, uptime reiniciado y `seq` con huecos. Si una cadena de eventos admite saltos, convertir a índice de evento para unidades por paso y auditar ambas escalas. En el scorer, el p95 y el coste usan valores de precisión completa. El redondeo se reserva para la tabla publicada. Agregar prueba de que cada episodio contribuye exactamente una fila y de que toda métrica de coste permanece no negativa.

### A2. Recalcular la evidencia anterior

- Si existen predicciones por política y etiquetas con `onset_step`, evaluarlas primero sin volver a correr todas las etapas. Incluir `mb_q10`, ventanas coseno, detector de ciclos, controles y ablaciones. El CSV público contiene agregados. Cuando falten datos por evento, reproducir únicamente `governor` con el commit, seeds, parámetros y lock del snapshot y una carpeta de salida nueva. Auditar comparabilidad y guardar una tabla de cambios `legacy → corregido`.
- Verificar que las calibraciones que dependen de clasificación de episodios usan la misma adjudicación temporal que holdout. En el replay de decisiones ya congeladas se informa el efecto puro de corregir el scorer. Una corrida que recalibra umbrales se etiqueta como evaluación nueva, pues puede cambiar el modelo elegido.
- Actualizar `comparison`/`scorecard` con `pipeline_runtime_s`, un campo separado `timed_reconstruction_s` y `rebuild_feasible_within_5h` con estado desconocido hasta completar el ensayo. Mantener lectura de reportes anteriores y etiquetar el estimador viejo. Agregar test donde una corrida de cuatro minutos carece de medición de reconstrucción. [Código de la estimación anterior](https://github.com/armando-token/mosca/blob/3db21847405e1288cb9fd92cc264c76dfd798b9f/src/mosca/compare/scorecard.py#L1640-L1652)

### A3. Salida, criterio de cierre y recuperación

Fase A completa cuando la tabla de frontera temporal y regresiones pasa, la revisión legacy indica si hubo casos afectados y el alcance de reproducción está documentado. Si faltan artefactos completos, generar al menos una prueba reproducible del defecto y correr un `smoke` nuevo. Registrar las métricas viejas como contexto y seguir con una evaluación fresca. Cualquier cambio en las cifras seleccionadas por M02–M04 debe explicar si proviene del scorer, del ajuste de calibración o de datos nuevos.

## 4. Fase B — validar MB-GOVERNOR con trazas nuevas

### B1. Banco temporal de confirmación

Construir 120 trazas de calibración, **360 de holdout** y 80 de estrés como punto de partida. `smoke` usa 24 casos analíticos. Generar `family_id`, `template_id`, params resumidos y huella por caso; agrupar y repartir por plantilla generadora. El holdout publicado en v1 se reserva para diagnóstico. Verificar que la nueva prueba contiene grupos y trayectorias distintos. Comparar por episodio o grupo, no por evento independiente dentro de una misma traza.

| Familia | Casos que deben estar representados |
|---|---|
| Repetición exacta | Periodos 1, 2 y 3; prefijo inicialmente productivo; variaciones cosméticas en parámetros. |
| Ciclo estructural largo | Periodo 9–11 para continuidad con v1 y periodos 12–24 nuevos. Duración suficiente para observar al menos dos repeticiones en los casos confirmatorios. Volver a un estado anterior con y sin el mismo objetivo pendiente. |
| Progreso ruidoso | Distancia oscilante, eventos demorados, contador congelado, mejora pequeña legítima, avance que se deshace. Magnitud y distribución de ruido comparables entre positivos y negativos. |
| Espera productiva | Cesión de paso con tráfico que avanza, recogida lenta, reserva ajena que vence y espera programada por prioridad. |
| Cambio de contexto | Otro objetivo, liberación de un recurso, recálculo válido, cambio de zona o tarea. Verificar que la memoria anterior no penaliza al nuevo objetivo. |
| Recuperación y escala | Intercalado de 1, 8 y 32 sesiones, reinicio, TTL, mensajes fuera de orden, duplicados y un negativo con proximidad de eventos adversa. |

Guardar los pasos de comienzo y fin adjudicados, la evidencia de origen y la causa de cada episodio en el oráculo. Usar límites de ventanas comunes. Para el holdout `standard`, cubrir cada familia crítica con al menos 6 grupos cuando el generador lo permita. Diseñar casos de prueba manuales antes de generar lotes para detectar señales triviales del label. Si un solo campo revela la respuesta por construcción, corregir el generador y cambiar la versión antes de congelar.

### B2. Políticas, controles e iteraciones

- **Candidato fijo v1:** `mb_q10` del repositorio, `mb_float` para paridad. Registrar parámetros, incluidas tasa activa, habituación y recuperación por progreso. Tratar los cambios sobre v1 como candidatos de calibración.
- **Baselines convencionales:** contador exacto, temporizador de estancamiento con histéresis, ventanas coseno 8 y 20, y detector de ciclos periódicos con memoria acotada. Agregar una ventana larga o un detector de orden equivalente a los ciclos de 12–24 como baseline fuerte. En v1, `cycle_detector_k` usa `k=4`; competir contra esa sola configuración daría ventaja artificial en casos largos. Mantener las versiones históricas para un cotejo directo. [Implementación del detector actual](https://github.com/armando-token/mosca/blob/3db21847405e1288cb9fd92cc264c76dfd798b9f/src/mosca/governor/policies.py#L496-L534)
- **Controles de mecanismo:** codificador solo, `random_sparse` con tasa activa y presupuesto comparable, recableado preservador de grados y de dirección por tipo de arista, y ablaciones de habituación, señal de progreso y límite de actividad APL. Ejecutar al menos 5 recableados válidos, preferir 10 en `standard`. Guardar semillas, tasa de intercambios, aristas cambiadas y conectividad a la salida. Un control que queda desconectado o conserva casi toda la topología requiere diagnóstico y deja el contraste inconcluso si no puede repararse. Calibrar los controles con el mismo presupuesto. Las ablaciones con parámetros congelados se reportan aparte.
- **Cambios candidatos acotados:** una variante de acumulación que respete progreso neto, una de recuperación con histéresis y una de calibración de umbral por carga observable. Máximo tres familias de cambio y un presupuesto idéntico de configuraciones por política para la comparación principal. Seleccionar en calibración a falsa pausa ≤5 %, primero por coste de intervención y luego por latencia como desempate. Si hay agrupaciones de carga se definen antes del holdout. Congelar encoder, features, seeds y comparador. Cualquier mejora posterior requiere holdout fresco.
- Aplicar el mismo acceso a causalidad. `observable_delta` procede de hechos observados antes de la decisión. Probar casos donde la señal falta o es incierta. Mantener IDs de sesión, de plantilla, semillas y etiquetas fuera de los vectores de modelo, permitiendo los IDs para llevar estado y emparejar eventos. Inspeccionar mapeos PN/KC/APL/MBON, evidencia de signos, cuantización y hashes. Los pesos experimentales e inferencias de signos se documentan por separado de las aristas medidas.

### B3. Decidir con M02–M06

| Eval | Criterio para la siguiente decisión |
|---|---|
| **M02 corregido** | Recall válido ≥0,90, falsas pausas en episodios productivos ≤0,05, aceptación de reintentos productivos ≥0,95. Publicar también prematuras en prefijos, positivas censuradas, y resultados por familia. |
| **M03 corregido** | Reducción puntual ≥20 % de pasos desperdiciados contra el baseline fuerte elegido en calibración, IC95 % de la reducción con límite inferior mayor que cero, y aumento de falsas pausas ≤2 puntos porcentuales. Reportar reducción como `1 - coste_candidato / coste_baseline`. Si el baseline tiene coste cero, informar contraste absoluto y dejar la reducción relativa sin valor. |
| **M04, topología** | Conservar el criterio estricto de la puntuación publicada para trazas, **+3 pp** en acierto del episodio frente al recableado válido con límite inferior del IC95 % >0. Informar también BA y variabilidad por seed. Si hay techo en métricas, medirlo y tratar la evidencia adicional de almacén como otro experimento. |
| **M04, mecanismo** | Ablaciones con el mismo input. Cuantificar coste, recall y falsas pausas con y sin el componente. Permite atribuir efecto al componente probado y deja separado el veredicto del cableado. |
| **M05–M06** | Replays cerrados con tareas productivas y ciclos, estabilidad de sesión y frontera cuantizada. Paridad de decisiones de referencia fija de 100 % dentro de la misma convención, float↔fijo ≥95 %. Medir p95, p99 y RSS por política. Meta IPC de Mac ≤5 ms. |

Seleccionar un baseline único para el contraste primario y conservar todos los baselines fuertes en la publicación. Estimar IC95 % por bootstrap pareado de grupos, 2.000 muestras con seed fija. Para la razón, recomputar el cociente de medias en cada remuestreo con denominador válido. Registrar cuántas iteraciones fueron definidas. Probar una diferencia pareada exacta de aciertos solo para el contraste binario predeclarado y sobre unidades independientes o usando una reducción por grupo.

Separar estado de ejecución y resultado de la hipótesis. `complete/fails` bloquea la afirmación de ventaja en trazas, pero permite correr la prueba de almacén con el candidato como investigación. El resultado de almacén tiene criterios propios y se interpreta con el resultado de trazas visible.

## 5. Fase C — construir el simulador de almacén

### C1. Modelo de mundo y planificador

- **Mapa.** Rejilla 2D con celdas libres, obstáculos, estaciones, zonas de paso y destinos. Rejillas iniciales 16×16, 32×32 y 48×48 para 8, 16 y 32 robots. Validar conectividad de pares origen-destino fuera de fallos inducidos. Definir si un robot permanece en estación durante el servicio o necesita un espacio de espera. Registrar ocupación inicial. Comenzar con movimientos cardinales y `WAIT`. Las unidades son ticks con conversión declarada para calcular tiempo simulado.
- **Pedidos.** Evento exógeno `{order_id, release_tick, pickup_cell, drop_cell, pickup_ticks, drop_ticks, priority}`. Asignar mediante la misma regla congelada para todas las políticas, por ejemplo menor ETA con desempate estable. Un pedido cuenta cuando termina la descarga. Estados `queued`, `reserved`, `loaded`, `completed` y `cancelled`. El simulador guarda ledger de pedidos y pedidos pendientes al cierre. Las cancelaciones nunca cuentan como entregas. Las secuencias de pedidos y fallos se generan antes de correr cada política y son idénticas entre pares.
- **Coordinador común.** Implementar A* espacio-tiempo con reserva de vértices y aristas más un horizonte rodante, o una implementación de referencia equivalente. Usar prioridades reproducibles con envejecimiento para evitar inanición. Si una búsqueda agota presupuesto, devolver `WAIT` e informar causa. `H` de reserva, periodo de recálculo y reglas de prioridad se fijan en calibración. El comparador convencional fuerte incorpora una política de recuperación por tiempos de espera y detección de ciclos del grafo de espera. Validar que ese comparador resuelve el caso analítico de botella y obtiene su propio presupuesto de calibración.
- **Árbitro de movimiento.** Verifica posición válida, reserva vigente, ocupación, intercambio directo de aristas, permisos por zona y prioridad. Define desde el comienzo si seguir a un robot que libera la celda en el mismo tick está permitido. Rechazar movimientos ambiguos bajo la convención elegida. Resolver primero el conjunto de propuestas, luego confirmar posiciones simultáneamente y revalidar colisiones al cerrar el tick. Si una propuesta se queda sin resolver, el agente conserva su posición y los movimientos dependientes se revisan. Contar intentos rechazados aparte de conflictos realmente cometidos, que deben ser cero en todos los brazos válidos.
- **Determinismo de tick.** Entrada de pedidos y perturbaciones → planificación/acción pendiente → arbitraje → movimiento y servicio → observación → recomendación para la ventana siguiente → registro. Asegurar orden estable de robots, cruces y desempates. Seeds específicas para layout, pedidos, fallos y políticas aleatorias, derivadas con hash estable. Un cambio de velocidad de la UI no altera orden ni resultados.

Como confirmación opcional, importar mapas de [Moving AI](https://movingai.com/benchmarks/mapf/index.html) con un adaptador probado e identificar origen y permisos de redistribución por archivo. Las instancias MAPF de pares origen-destino son una base de rutas; para tráfico continuo, documentar el generador adicional de pedidos y averías. El simulador principal puede usar mapas propios versionados.

### C2. Telemetría al detector y política de recuperación

Contrato propuesto `WarehouseObservation v1`. Campos `tick`, `robot_id`, `session_epoch`, objetivo activo, zona, fase del pedido, cambio de distancia estimada, progreso de servicio, tiempo desde el último progreso, intento de movimiento, razón de bloqueo, edad de reserva y vista local acotada de vecinos. `robot_id` y `session_epoch` enrutan y aíslan estado. Evitar codificar identificadores de mapa o pedido como proxy del label. `legitimate_wait` solo puede venir de una reserva observable o fase de servicio, no de una etiqueta de evaluación.

- **Adaptador local.** Convertir observaciones a `ActionEvent` con clases `MOVE`, `WAIT_RESERVATION`, `YIELD`, `PLAN`, `PICK` y `DROP`. Aplicar el mismo límite de historial, dimensión de features y contador disponible a todas las políticas comparadas. Registrar diferencia entre reducción de distancia y progreso real. Oscilar dos celdas o pedir un recálculo sin resultado útil cuenta como movimiento sin avance. Finalizar servicio, cruzar el cuello de botella o confirmar entrega aporta progreso verificable.
- **Variante de zona.** Construir una sesión por cruce con agregados causales de los últimos ticks, por ejemplo intentos bloqueados, espera acumulada o cambios de ocupación. Comparar política por robot con política local por zona en calibración. Si se usa información de zona, sus baselines reciben los mismos campos. La coordinación central conserva los permisos y decide cuándo aplicar una recomendación. Estas variantes permiten comprobar si el valor viene de la información de varios robots o del detector.
- **Salida de política.** `CONTINUE` o `REVIEW_STALL`, con robot/zona, score, evidencia, tick de emisión y caducidad. Un controlador común traduce una alerta válida a `DEFER`, `PRIORITY_BUMP` o `REQUEST_REPLAN`, conservando comandos no modificados hasta el tick siguiente. Cuando dos políticas producen la misma alerta, la intervención es idéntica. Acotar intervenciones por robot y zona, imponer cooldown e impedir que dos robots renueven prioridad simultáneamente de forma indefinida. Si una alerta expira, registrar la causa y conservar el flujo convencional.
- **Tres estados que deben verse en los logs.** Detectado, intervención autorizada, recuperado. Un caso se recupera cuando progresa criterio independiente dentro de la ventana definida. Auditar recálculos sin recuperación y alarmas rechazadas por el árbitro. En `shadow` se generan recomendaciones con tiempos y el motor sigue ejecutando el coordinador de referencia, lo que permite comparar detección sin cambiar la trayectoria.

### C3. Oráculo operativo y casos de modelo

El oráculo etiqueta con estado completo del simulador y evolución observada. En casos prefijados usa la causa y el intervalo diseñados para validación. En mapas generalizados calcula incidentes según definiciones preinscritas y conserva el motivo. La política siempre recibe una versión causal y acotada de la observación. Etiquetar espera legítima, atasco transitorio, bloqueo mutuo persistente, oscilación, inanición y cierre exógeno imposible de resolver. Los casos de cierre imposible informan tolerancia y eficiencia; conservar su efecto sobre throughput cuando formen parte de la carga congelada.

Para la primera versión, define un arco `A → B` cuando A tiene una acción elegible para avanzar que depende de una celda o reserva controlada por B. Excluye un servicio activo y la espera con avance de la cola dentro de su plazo. Define bloqueo mutuo como un ciclo de dependencias en la misma zona sin progreso de sus miembros durante `K` ticks consecutivos. Inicializa `K=4` en los fixtures y calibra el umbral del oráculo solo con casos analíticos y mundos de calibración. Para oscilación, exige al menos dos recurrencias de la misma secuencia de celdas/prioridades con objetivo activo y progreso neto cero. Fija `start_tick` al comienzo del intervalo confirmado por el oráculo, y `confirmed_tick` al primer tick donde el intervalo satisface la regla. El plazo de una alerta se preinscribe en ticks desde `start_tick`. Si una intervención modifica la trayectoria antes de confirmar la etiqueta, usa replay para calidad de detección y el experimento cerrado para efecto operativo. Define `recovered_tick` como el primero que completa un hito previsto para ese tipo de incidente. Guardar versión y reglas del oráculo junto a las de los detectores.

| Familia | Resultado que se espera comprobar |
|---|---|
| Dos robots en cruce | Ceder alternadamente sin avanzar; desbloquear cambiando prioridad de uno. |
| Cola productiva | Los robots esperan turnos con posiciones que avanzan o con reserva válida. Intervenir aquí consume capacidad y cuenta como falsa alarma. |
| Pasillo de un carril | Conflicto en sentidos opuestos, eventual apertura de una salida alternativa y prioridad envejecida. |
| Botella bajo ráfaga | Varias entregas simultáneas compiten por una estación. Medir cola, tareas completadas y posible efecto de trasladar congestión. |
| Celda o robot bloqueado | Evento aplicado en el mismo tick a todos los brazos. Comparar recovery time con ruta factible; marcar explícitamente si el destino quedó inalcanzable. |
| Comunicación degradada | Reordenamiento, retraso y pérdida de observaciones reproducibles. El coordinador de referencia sigue aplicando la política de reservas. |
| Baja carga | Espera legítima y cero o escasos incidentes. Mide sobrecoste y cuánto se altera un sistema que ya funciona. |

## 6. Fase D — evals de flota y atribución al conectoma

### D1. Brazos experimentales

| Brazo | Qué se ejecuta | Qué pregunta responde |
|---|---|---|
| **P0** | Planificador y árbitro comunes sin supervisor adicional | Rendimiento del coordinador base y frecuencia natural de incidentes. |
| **P1** | P0 más recuperación convencional por tiempo de bloqueo y grafo de espera | Referencia fuerte del sistema de flota. |
| **P2** | P0 más el mejor detector convencional de eventos, elegido en calibración con las mismas features y límites de intervención | Control directo de la decisión propuesta por MB-GOVERNOR. |
| **P3** | P0 más MB-GOVERNOR con aristas reales | Candidato a demostrar mejora. |
| **P4** | P0 más el mismo MB-GOVERNOR con grafo recableado | Contraste de las aristas reales. Varias seeds válidas, mismas entradas, calibración, cuantización e intervención. |
| **P5** | P0 más expansión dispersa aleatoria, y ablaciones diagnósticas de P3 | Diagnóstico de qué parte del comportamiento depende de topología, habituación y señal de progreso. |

Congelar el comparador principal entre P1 y P2 por throughput y guardrails en calibración. Publicar ambos. Cabe ensayar P1+MB como prueba secundaria de despliegue incremental, siempre con un protocolo preinscrito. La evidencia principal compara políticas que comparten mapa, planificador, asignador, carga, fallos, árbitro y permisos de intervención. Si una política provoca otras trayectorias, comparar por seed/mundo emparejado. La divergencia de trayectorias es parte de la prueba de efecto.

### D2. Perfiles y generación de escenarios

| Perfil | Casos y objetivo | Recursos iniciales |
|---|---|---|
| `smoke` | Cruce, cola legítima, intercambio inválido, recuperación y caso sin rutas. 4–8 robots, cinco semillas o fixtures deterministas. | Un worker, logs completos, en minutos. |
| `standard` | 18 mundos de calibración y **≥36 mundos holdout emparejados**, estratificados por baja, media y alta carga. Un subconjunto predeclarado de **≥12 mundos de alta congestión** es el contraste primario de throughput. Incluir al menos tres topologías de mapa y 8/16/32 robots. | Un worker al principio. Ajustar duración con piloto de calibración y cortar registro de fotogramas por defecto. Horizonte fijo por familia. |
| `extended` | **≥60 mundos nuevos** para confirmar, mapas nunca vistos, 32/64 robots, fallos y carga compuesta. Agregar nuevas seeds de recableado y métricas por zona. | Ejecutar tras el informe estándar cuando la evidencia sea prometedora o el IC sea inconcluso. Medir RSS durante el escalado. |

Usar el piloto de calibración para estimar dispersión pareada, fijar tamaño final y decidir si 12 mundos primarios bastan para estimar el margen de interés. Si hace falta ampliar, definir el nuevo tamaño y universo antes de abrir el holdout. Si ya se abrió, la ampliación confirmatoria requiere mundos nuevos y una revisión preinscrita. Mantener balances por densidad de pedidos, longitud de trayecto, congestión y diversidad de cruces. `holdout` y `stress` llevan manifiestos distintos. Prever mundos donde P1 o P2 previenen casi todos los incidentes. El modelo gana valor si conserva throughput y coste en esas condiciones. Ese subconjunto debe aparecer en los resultados.

Dos vistas de cada escenario:

1. **Replay común.** Todas las políticas reciben exactamente el mismo stream causal registrado del coordinador base. Medir alertas válidas, falsas, prematuras, retraso y rendimiento del motor. Verificar una reproducción determinista por mundo y registrar el hash de los eventos recibidos.
2. **Bucle cerrado.** Cada política puede intervenir con el mismo ejecutor y presupuesto, generando su propia trayectoria. Medir pedidos, tiempo bloqueado, colas y latencia. Un pedido con el mismo `order_id` se puede seguir de extremo a extremo en todos los brazos, incluso si completó en uno solo.

### D3. Métricas y criterios de aceptación

| Tipo | Métrica y definición | Criterio propuesto antes de abrir holdout |
|---|---|---|
| **Primaria H2** | `pedidos_hora = completados / horas simuladas de ventana medida`. Mantener misma ventana y demanda emitida por mundo, y excluir warm-up con la misma regla. | P3 vs mejor convencional, **≥5 % de mejora puntual** en alta congestión y límite inferior del IC95 % pareado **>0**. Reportar conteos absolutos, pedidos no completados y valor por familia. |
| **Guardrail de calidad** | En carga baja/media, throughput; p95 desde creación hasta entrega y fracción de pedidos que exceden un plazo fijo o quedan pendientes. | Margen de no inferioridad de throughput de **−3 %** en baja/media y p95 **≤1,05×** el baseline, o dejar inconcluso cuando el IC no permita sostenerlo. Reportar supervivencia/censura o fracción de pendientes con denominadores. |
| **Detección** | Incidentes detectados a tiempo, falsas intervenciones por episodios productivos y por 1.000 ticks-robot, prematuras y demora p50/p95. | Recall ≥0,90 y falsas intervenciones en esperas legítimas ≤0,05 en el banco de detección predefinido. Reportar latencia condicionada a detectadas y omisiones por separado. |
| **Recuperación** | Tiempo hasta avance, ticks bloqueados por robot activo, incidentes persistentes, recálculos y recálculos sin recuperación. | Objetivo secundario **≥20 % menos ticks bloqueados** con throughput dentro del margen congelado. Un resultado secundario favorable puede justificar investigación, según la regla final. |
| **Integridad de simulación** | Conflictos confirmados de vértice/arista, pedidos duplicados, estados inválidos y violaciones de reserva. | **Cero** en cada brazo válido. Registrar propuestas rechazadas, incluidas las debidas a un detector. Un mundo inválido exige diagnóstico y conteo explícito. |
| **Aporte del grafo H3** | P3 vs P4/P5 a mismo presupuesto. Comparar throughput y coste de bloqueo sobre los mismos mundos. | En almacén, preinscribir **≥3 % menos ticks bloqueados** frente a mediana de recableados válidos, con límite inferior del IC95 % >0 y throughput no inferior por más de 3 %. Reportar también P5 para detectar un efecto de arquitectura común. |
| **Coste** | Tiempo CPU por 1.000 decisiones, p95/p99 de observación a decisión, RSS pico y memoria marginal por sesión, tráfico por observación. | Meta de ≤5 ms p95 local para 32 sesiones en Mac bajo probador reproducible. Registrar coste del coordinador y de inferencia por separado. Si no hay medición eléctrica se informa `unmeasured`. |

El objetivo secundario de ticks bloqueados complementa el veredicto principal de pedidos. Los márgenes cuantitativos del almacén son objetivos de diseño. Evaluar todos con el protocolo preinscrito. No desplazar el contraste principal después de ver el holdout para declarar una victoria.

### D4. Estadística, perfiles y trazabilidad

- Unidad de inferencia **mundo o bloque de escenario independiente**. Un pedido o robot dentro de un mundo no es una repetición independiente. Emparejar cada mundo entre brazos y usar bootstrap estratificado de al menos 2.000 remuestreos. Informar estimador por estrato, global ponderado según el protocolo, IC y diferencias absolutas. Publicar seed/política de cada recableado, la distribución entre seeds y la regla de agregación. Reportar cuántos mundos entran y cuáles fallaron con causa.
- Usar la misma convención de tiempo simulado para throughput. Para latencia de CPU usar reloj monotónico y warm-up por política. Medir p95 con ≥200 observaciones cuando el coste lo permita y al menos tres rondas por comparación. Mantener mismo número de hilos BLAS y misma carga. El reloj de UI y el reloj simulado se desacoplan.
- Medir colas con soporte temporal. Reportar backlog al cierre, finalización dentro del horizonte y p95 para pedidos completados junto con fracción censurada. Una mejor p95 de completados requiere que el candidato no haya dejado más casos difíciles sin terminar. Incluir un indicador de equidad, por ejemplo p95 de espera por robot/zona y máximo tiempo de inanición.
- Evaluar el mismo presupuesto de recálculos y tamaño de inputs. Cualquier variación de heurística, horizonte o planificador cambia el brazo. Registrar la cantidad de nodos expandidos, caducidad de reservas, alertas emitidas/aceptadas y errores. Si el candidato solo gana contra P0, reportar que la ventaja depende de un baseline débil y conservar P1/P2 en el dictamen.
- Presentar IC de los criterios primarios y de no inferioridad. Reportar el resto de familias como análisis explicativo, o preinscribir ajuste de Holm si se quieren conclusiones confirmatorias múltiples. Usar run ID, hash de `frozen.json` y código de resultado para vincular tablas a evidencia. Mantener `replay`, intervención y ejecución de placa como contextos de medición en cada registro.

## 7. Matriz de ingeniería, pruebas y fallos que deben quedar cubiertos

| Suite | Tests exigidos | Evidencia |
|---|---|---|
| **E01 Evaluador temporal** | Onset en 0, fin inclusivo/exclusivo, pausa prematura, pérdida censurada, índices inválidos, mismo tratamiento por política y coste nunca negativo. | Regresión y tabla legacy/corregida. |
| **E02 Datos y causalidad** | Split por grupo, invariancia a renombrar IDs, mismo stream entre políticas, labels inaccesibles al encoder, fixture hash verificable, eventos incompletos y cantidades esperadas por familia. | `data_audit.json` y tests de contrato. |
| **E03 Grafo y políticas** | CSR válido, signos/procedencia, paridad float/fijo, saturación contada, semilla estable, recableado con grados válidos, ablations y cambio de objetivo sin arrastre. | `controls.json`, tests por política y tabla de seeds. |
| **E04 Planificación y arbitraje** | Camino óptimo en mapas analíticos pequeños, reserva colisionante, intercambio, cadena de robots, mismo destino, robot detenido en una estación, espera por presupuesto y fin de ventana. | Trayectorias por tick, razón de rechazo y verificador global de invariantes. |
| **E05 Invariantes del simulador** | Por cada tick, robots en celdas transitables, ninguna ocupación doble, pedidos en un solo estado, conservación `emitidos = queued + reserved + loaded + completed + cancelled`, sin retroceso de ticks ni entregas sin recogida. | Assertions en `smoke`, reporte por semilla. Agregar verificación por propiedad con seeds reproducibles. |
| **E06 Alertas y sesiones** | Dos robots/y zonas, mismo `seq` en epochs distintos, retransmisión idempotente, respuesta tardía, mensajes fuera de orden, pérdida de conexión, restart y TTL acotado. | Logs con motivo, conteo de duplicados, finalización de workers. |
| **E07 Intervención** | Ciclo legítimo y atorado, falsa intervención, cooldown, cambio de prioridad simultáneo, límite de recálculo, deshabilitar supervisor durante tránsito y volver a coordinación base. | Comparativo shadow vs bucle cerrado y dos replays narrados. |
| **E08 Rendimiento** | 1, 8, 32 y opcionalmente 64 sesiones; sobrecarga de observaciones; CPU libre y bajo carga; medidas separadas de kernel, IPC y E2E; límite de RSS. | `benchmarks.json` con muestras y al menos tres rondas. |
| **E09 Reproducibilidad** | Misma seed, outputs funcionales iguales, reanudar después de fallo, estado obsoleto invalidado por hash, correctitud del resumen con datos ausentes. | Checksums de fixtures, artefactos y salida reanudada. |
| **E10 Demo y placa** | Replay en Mac, reinicio físico de la placa si está en alcance, fallo de conexión controlado, 10 repeticiones, verificación de que el dispositivo emite la decisión. | Log de la Mac y de la UNO Q, latencias, identificación de dispositivo y capturas. |

Conservar la suite de `pytest` existente y añadir los tests breves del almacén. Marcar suites largas con un perfil explícito y documentar su comando. Las pruebas de integración deben generar sus fixtures o usar datos pequeños versionados. Si se agrega CI al repositorio, correr los tests deterministas en Python 3.11 y medir tiempos en macOS cuando se disponga del equipo. Publicar el artefacto de resultado del smoke. La prueba de placa queda vinculada a su propio run ID y evidencia del dispositivo.

## 8. Fase E — demo reproducible y prueba en la Arduino UNO Q

### E1. Demo en Mac Mini

Crear un reproductor determinista local. Puede empezar como consola y pasar a tablero 2D con el mismo log JSONL. En la vista comparativa usa pantalla dividida, los mismos pedidos y perturbaciones, y controles de pausa, paso y reinicio. Muestra robots, cruces, colas, pedidos completados, espera acumulada y eventos de recuperación. Incluir una insignia de origen de decisión `Mac` o `UNO Q` solo cuando permita distinguir ejecuciones reales de replay. La UI lee el estado publicado por el simulador y carece de acceso a modificar el resultado de la prueba.

| Tiempo aproximado | Escena y evidencia |
|---|---|
| 0–20 s | Enseñar las dos políticas con el mismo mapa y misma secuencia de pedidos. Identificar cuál es el comparador fuerte. |
| 20–50 s | Mostrar un atasco con progreso detenido, motivo de intervención, el cambio de prioridad autorizado y el avance posterior. Mostrar también si el comparador lo resuelve y cuándo. |
| 50–70 s | Mostrar espera legítima mientras la cola avanza, con el detector respetando el turno. |
| 70–90 s | Mostrar throughput, espera e intervalo para el conjunto de mundos. Si se usa placa, mostrar timestamp y origen del mensaje. Si el resultado agregado favoreció al baseline, explicar el hallazgo mientras se mantiene el ejemplo reproducible. |

Seleccionar ejemplos por representatividad del mecanismo y mostrar el resultado agregado para evitar que un único cruce favorable cargue con toda la conclusión. Guardar los dos replays y una variante fallida donde el baseline resuelva antes. El rendimiento se mide con la visualización desacoplada. Para compartir un replay con UI, conservar una exportación HTML local u otra reproducción que lea el mismo log.

### E2. Llevar inferencia a placa

Empezar una vez que el hardware esté disponible y exista una justificación en el benchmark. La ruta primaria usa Debian en el procesador Linux de la UNO Q. La Mac ejecuta simulador y visualización. La placa carga el grafo, mantiene estado y emite la decisión de cada observación. Arduino documenta el entorno Debian, el MPU y la opción de acceso SSH para desarrollo. [Arduino UNO Q](https://docs.arduino.cc/hardware/uno-q) · [Guía Debian](https://docs.arduino.cc/tutorials/uno-q/debian-guide/)

1. **Inventario y smoke offline.** Registrar modelo, RAM, OS, arquitectura, versión de Python y disponibilidad de NumPy en el entorno nativo. Probar conexión al equipo, arranque y una consulta de fixture. Validar que el programa de inferencia arranca con los artefactos ya descargados y configura hilos y rutas. Si la placa carece de una dependencia, instalar la versión compatible y registrar el lock de entorno. El simulador y las dependencias del benchmark completo pueden permanecer en la Mac.
2. **Paquete de inferencia pequeño.** Empaquetar CSR extraído, encoder, cuantización, manifest de entradas y versión de protocolo. Derivar IDs densos con mapeo reproducible. Verificar hashes y rangos de indices, signo, escala, acumulador y saturación. Reusar `MBPolicy` en Python/NumPy como primera variante. C/C++ queda como paso de optimización si el perfil indica que el kernel domina el tiempo o si la disponibilidad de dependencias lo exige. El precedente C99 de visión en el repositorio no se trata como implementación de MB-GOVERNOR.
3. **Transporte.** Comenzar con un proceso persistente que reciba observaciones y devuelva NDJSON por canal local de desarrollo, por ejemplo SSH o conexión local autenticada al equipo. Cada mensaje lleva `protocol_version`, `seq`, `session_epoch`, `hash_del_grafo` y estado. Acotar tamaño y cola. Ante retraso o desconexión, el coordinador continúa con su política convencional, expira recomendaciones viejas y registra causa. Reusar lógica de `LocalIPCWatchdog` donde coincidan las garantías.
4. **Verificación de origen.** Registrar PID, hash de firmware o programa, hash de grafo y timestamps de la placa. Comparar replay de Mac vs placa con las mismas observaciones. Para demostrar que la decisión se emite en la placa, provocar un reinicio en una corrida controlada y observar la transición a coordinación base y recuperación. La visualización muestra la fuente real de cada decisión. LED/indicador físico es opcional y depende de las interfaces documentadas en el equipo disponible.
5. **Evals de hardware.** Paridad funcional Mac/placa en el conjunto congelado, incluidos prefijos, recuperación y desbordamiento. 10/10 replays funcionales con evidencia y diagnóstico de cualquier fallo. Mide arranque, latencia p50/p95/p99 de la inferencia local, latencia de ida/vuelta y memoria a 1, 8 y 32 sesiones. Meta propuesta **≤5 ms p95 en la placa para inferencia por evento** bajo perfil documentado. Reporta la ida/vuelta como otra cifra y verifica que llega dentro de la ventana de decisión del coordinador. Si hay medidor adecuado, medir potencia media y energía por 1.000 eventos con reposo y carga equivalentes, declarando qué equipos incluye el instrumento.

Si falta placa o el software de placa no supera paridad, registrar `hardware=untested` o `fails` con causa. Conservar la demo como simulación. Una captura de pantalla, un color de UI o una medición de la Mac acreditan esa parte del ensayo.

### E3. Reconstrucción para un evento de cinco horas

La agenda pública sitúa el inicio de programación a las 11:00 y la entrega a las 16:00. El evento exige que el conectoma influya en el modelo, que haya comparación cuantitativa y que se ejecute en un dispositivo. Antes del ensayo cronometrado, revisar el material permitido y registrar su confirmación. Si las reglas detalladas sobre trabajo previo siguen pendientes, usar un repo vacío en el ensayo como estimación conservadora. [Agenda y criterios de Neuraffica](https://luma.com/berkeley-1yw9)

| Tramo del ensayo | Fin verificable |
|---|---|
| 0–30 min | Placa accesible, archivos y herramientas permitidos identificados, fixture leído. |
| 30–120 min | Simulador mínimo, dos casos y política convencional reproducibles. |
| 120–195 min | Grafo cargado, detector integrado y recomendación emitida en el dispositivo. |
| 195–255 min | Comparativa mínima con cifras y replay repetible. |
| 255–300 min | Preparar envío, capturas y margen de diagnóstico. |

Estos tramos son presupuestos propuestos. Medir tiempo de trabajo, instalación, download, espera y recuperación, además del tiempo de cómputo. Si el ensayo usa un checkpoint o materiales que podrían no ser permitidos, anotar de dónde vienen. Solo establecer `rebuild_feasible_within_5h` cuando el punto de partida y el alcance del ensayo estén documentados y su duración real lo respalde.

## 9. Orden de implementación, decisiones y cierre

### 9.1. Tickets y dependencias

| Orden | Ticket | Cierra con |
|---:|---|---|
| 1 | Corrección del scorer y de la estimación de reconstrucción | E01 aprobado y `legacy_audit.json`. |
| 2 | Banco nuevo y evaluación de MB | M02–M06 corregidos, contraste de al menos un baseline fuerte y controles válidos. |
| 3 | Núcleo de simulador y baseline de flota | E04/E05 aprobados, mapa inicial, planner y replays deterministas de cruce y cola. |
| 4 | Adaptador y supervisor en shadow | Observaciones comunes, causalidad comprobada, eventos deduplicados y M04 trazable. |
| 5 | Evaluación de bucle cerrado | P0–P5, parámetros congelados, resultados por mundo y estimadores pareados. |
| 6 | Hardening y demo Mac | E06–E10 aplicables, visualización, caso legítimo, atasco, caso fallido y comparativa publicada. |
| 7 | Placa y ensayo de reconstrucción | Solo si corresponde según la decisión. Inferencia comprobada en la UNO Q, paridad y tiempos medidos. |
| 8 | Informe de decisión | Tabla final, reproducibilidad y recomendación. |

Empezar en la Mac Mini con la rama de trabajo y auditoría de los artefactos existentes. Tras cada cierre, registrar pruebas pasadas, código de salida y la limitación activa. Los experimentos cuyo resultado no confirma la hipótesis generan un informe igualmente. Continuar con el simulador básico si la auditoría revela un problema de datos que aún impide una comparación. Correr experimentos costosos solo después del smoke. Un segundo ciclo de ajuste exige otra muestra de confirmación y se justifica por un modo de fallo concreto.

### 9.2. Árbol de decisión

| Resultado observado | Decisión |
|---|---|
| M02/M03 corregidos pasan, H2 y H3 de almacén pasan, guardrails pasan y hardware medido | **Candidato recomendado** para demo de flota, sujeto a ensayo de reconstrucción y reglas del evento. |
| M03 falla en trazas, pero H2 y H3 de almacén pasan con guardrails | **Candidato de almacén**. Defender el resultado de flota, publicar el fallo en trazas y confirmar con mapas nuevos antes de generalizar. |
| H2 pasa y P4/P5 igualan o superan a P3 | **Supervisor útil, efecto del cableado inconcluso o refutado**. Presentar el mecanismo respaldado por las ablaciones. La candidatura que depende de la topología específica sigue provisional. |
| H2 falla y mejora un resultado secundario, por ejemplo ticks bloqueados | **Hallazgo parcial**. Cuantificar el intercambio con throughput y decidir si una prueba `extended` tiene justificación estadística. |
| P1/P2 supera a P3 en confirmación o se incumplen guardrails | **Baseline recomendado** para esos escenarios. Archivar el experimento y documentar en qué casos sí aportó MB-GOVERNOR. |
| Cualquier resultado con placa sin verificar | **Estado físico pendiente**. Mantener el veredicto reproducible de software y el alcance de simulación. |

Si el objetivo prioritario es el evento, sólo recomendar entrega con evidencia causal defendible, medición en dispositivo y una reconstrucción ensayada acorde a las reglas. Si los objetivos son investigación y comparación operativa, la respuesta puede ser un resultado negativo útil con datos reproducibles.

### 9.3. Formato de entrega del agente ejecutor

- PR o rama revisable con cambios del evaluador y del almacén, documentación de comandos y tests de regresión. El dueño del repo decide publicación o merge según su flujo habitual.
- Informe de una página con estado de H1–H4, comparación P0–P5, efecto absoluto, efecto relativo, IC, n, fallo representativo y restricciones. Adjuntar `reproducer.md` con comandos y commits. Incluir los nuevos resultados junto a los valores de la corrida original, identificando cualquier cambio de adjudicación.
- Tabla de casos por simulación y pruebas de dispositivo con fuentes: origen de eventos, política, hash de grafo, número de repeticiones, colisiones, backlog, tiempos, coste y fallo más grave. Conservar un replay de evento que la política debería ignorar y uno en que sí debe intervenir.
- Decisión final de 1–3 frases. Indicar si queda demostrado que termina más pedidos, si ayuda a resolver atascos, si se midió ventaja de topología y dónde corrió. Si la diferencia es inconclusa, especificar qué efecto podría distinguir una nueva prueba y qué información falta.

## 10. Fuentes y límites de las afirmaciones

- [MB-GOVERNOR, resultados v1](https://github.com/armando-token/mosca/blob/3db21847405e1288cb9fd92cc264c76dfd798b9f/reports/macmini-std-20261203T081129Z/03_governor/summary.md) · [Comparativa v1](https://github.com/armando-token/mosca/blob/3db21847405e1288cb9fd92cc264c76dfd798b9f/reports/macmini-std-20261203T081129Z/04_compare/decision.md) · [Umbrales en el repositorio](https://github.com/armando-token/mosca/blob/3db21847405e1288cb9fd92cc264c76dfd798b9f/configs/thresholds.toml).
- [Stern et al., definiciones y benchmarks MAPF](https://arxiv.org/abs/1906.08291) · [Li et al., MAPF para almacenes de gran escala](https://arxiv.org/abs/2005.07371) · [Moving AI MAPF Benchmarks](https://movingai.com/benchmarks/mapf/index.html).
- [Amazon Robotics, DeepFleet](https://www.aboutamazon.com/news/operations/amazon-million-robots-ai-foundation-model) documenta el problema de tráfico de flota. Los resultados de Amazon son contexto externo; el plan usa un coordinador convencional reproducible como comparador directo.
- [Arduino UNO Q](https://docs.arduino.cc/hardware/uno-q) · [FlyWire](https://flywire.ai/) · [Agenda del evento](https://luma.com/berkeley-1yw9).

Los márgenes de throughput, memoria, latencia y escala en almacén son propuestas para congelar con el protocolo. Los resultados incluidos de MB-GOVERNOR v1 provienen del snapshot publicado. El proyecto obtiene su conclusión de las nuevas corridas verificadas.
