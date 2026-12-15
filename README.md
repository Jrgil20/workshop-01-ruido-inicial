# EXP-01: Ruido Inicial, Simetría y Entrenamiento desde Cero

Protocolo técnico experimental para la evaluación sistemática de la dinámica de inicialización de pesos, ruptura de simetría y límites de convergencia en arquitecturas Transformer causales.

## 1. Ficha del Experimento

- **Identificador Único:** EXP-01

- **Concepto Central a Comprender:** Distinción analítica entre parámetros y pesos; naturaleza estocástica del modelo en paso cero como ruido calibrado versus tensores en cero; fundamentos matemáticos del flujo de gradientes mediante inicialización Xavier/Kaiming y escalado residual (1 / sqrt(2L)); y divergencia de convergencia entre un dominio formal cerrado determinista versus la masa distribucional del lenguaje natural.

- **Hardware Requerido:** 1x GPU moderna con soporte CUDA/ROCm (8 GB a 16 GB VRAM) o estación DGX Spark.

- **Duración Estimada de Ejecución:** 10 a 20 minutos en hardware especificado.

- **Dependencias:** Ninguna (punto de partida fundacional para la suite de experimentos).

## 2. Base Teórica y Preguntas que Responde

### Si inicializo una red completamente en ceros, ¿de verdad no aprende nada?

En una red neuronal estándar donde todos los pesos se inicializan exactamente en cero ($W = 0$), cada neurona dentro de una misma capa recibe idéntica activación de entrada y produce la misma salida. Al ejecutar el paso hacia atrás (backpropagation), el gradiente de la función de pérdida respecto a cada peso dentro de una matriz es exactamente el mismo. En consecuencia, durante la actualización del optimizador, todos los pesos cambian en igual magnitud y dirección. Las neuronas jamás se diferencian funcionalmente entre sí; la red colapsa a una única neurona equivalente por capa, perdiendo toda capacidad de representación distribuida e induciendo una salida degenerada y constante.

### ¿Qué pasa físicamente con los gradientes si el ruido inicial está mal escalado?

El flujo de señales a través de transformaciones matriciales apiladas depende de la varianza de la distribución inicial. Si el ruido se inicializa con una escala excesiva (por ejemplo, desviación típica $\sigma = 1.0$ en una red de múltiples capas), la varianza de las activaciones se multiplica capa a capa, empujando los valores hacia regímenes de saturación o rebasando el rango representable de punto flotante (FP16/FP32), lo cual genera desbordamiento numérico e interrupción inmediata por gradientes infinitos o no definidos (NaN). Por el contrario, si la desviación típica es minúscula (por ejemplo, $\sigma = 0.0001$), las multiplicaciones sucesivas atenúan la amplitud de la señal hacia cero en el pase hacia adelante y hacia atrás. La norma del gradiente decae exponencialmente conforme retrocede hacia las capas iniciales (desvanecimiento o vanishing gradient), impidiendo que los bloques inferiores ajusten sus representaciones.

### ¿Qué tan pequeño puede ser un Transformer para dominar un dominio formal cerrado frente a lenguaje natural?

Un dominio formal cerrado (como expresiones aritméticas de dígitos acotados o gramáticas sintácticas regulares) presenta un espacio de estados finito, bajo soporte léxico y reglas de transición deterministas. Un micro-Transformer de 5M a 15M parámetros posee capacidad de memoria y atención suficiente para aprender las transformaciones operacionales y aproximar la función generadora con exactitud superior al 90% en miles de pasos. En contraste, el lenguaje natural exhibe dependencias de largo alcance, alta dimensionalidad semántica, ambigüedad y entropía distribuida sobre vocabularios extensos. Con un corpus reducido de 5 a 10 MB, un modelo de esta escala sin preentrenamiento masivo memoriza secuencias locales (sobreajuste severo) sin generalizar la gramática ni la semántica global.

## 3. Hipótesis Falsables

- **H1 (Ruptura de Simetría):** Una red neuronal causal inicializada con la totalidad de sus pesos en 0.0 mantendrá gradientes idénticos entre neuronas de una misma capa, estancando la función de pérdida en un valor constante correspondiente a la entropía uniforme del vocabulario y generando únicamente repeticiones del token más frecuente.

- **H2 (Dinámica de Escala de Ruido):** Una inicialización gaussiana no calibrada con $\sigma = 1.0$ generará divergencia numérica inmediata o gradientes con valor NaN en las primeras 50 iteraciones. Alternativamente, una inicialización con $\sigma = 0.0001$ causará que la norma del gradiente en la Capa 1 sea al menos cuatro órdenes de magnitud inferior a la de la Capa 6, impidiendo la reducción efectiva de la pérdida.

- **H3 (Capacidad según Entropía del Dominio):** Un micro-Transformer (~5M a 15M parámetros) inicializado con varianza calibrada alcanzará una exactitud sintáctica y operacional superior al 90% en el conjunto de validación del dominio formal cerrado en menos de 20 minutos, mientras que la misma arquitectura entrenada con 5-10 MB de texto natural mostrará una brecha de sobreajuste superior al 100% entre train loss y val loss, produciendo secuencias incoherentes.

## 4. Diseño Experimental (Cuatro Variantes Controladas)

### Arquitectura Base del Modelo

- **Tipo:** Transformer Decodificador Causal (autoregresivo).

- **Parámetros:** ~5M a 15M de parámetros entrenables.

- **Hiperparámetros de Estructura:** 6 capas (n_layers = 6), dimensión oculta de 256 (d_model = 256), 4 cabezas de atención (n_heads = 4), dimensión intermedia de feed-forward de 1024 (d_ff = 1024), longitud de contexto máxima de 128 tokens.

- **Normalización:** Pre-LayerNorm.

- **Activación:** GELU.

- **Optimizador:** AdamW (learning rate = 5e-4, weight decay = 0.01, betas = (0.9, 0.95)).

- **Semilla Global:** 42.

### Sub-experimento A: Inicialización sobre Dominio Formal Cerrado

Dataset sintético compuesto por 50.000 ejemplos de expresiones aritméticas multiescalares (ejemplo: "14 + 27 = 41", "8 \* 9 = 72", "120 - 45 = 75") con tokenización a nivel de carácter. Split: 80% entrenamiento (40.000), 20% validación (10.000).

- **Corrida A1 (Cero Absoluto):** Pesos de proyecciones lineales y embeddings inicializados explícitamente en 0.0. Sesgos en 0.0.

- **Corrida A2-High (Ruido Excesivo):** Pesos inicializados mediante distribución normal centrada en 0 con desviación estándar $\sigma = 1.0$.

- **Corrida A2-Low (Ruido Atenuado):** Pesos inicializados mediante distribución normal centrada en 0 con desviación estándar $\sigma = 0.0001$.

- **Corrida A3 (Calibrada Estándar):** Inicialización estándar GPT-2: distribución normal centrada en 0 con $\sigma = 0.02$. Escalado residual aplicado a las proyecciones finales de atención y FFN con factor de división $\sqrt{2L}$ (donde $L=6$, por tanto factor $\approx 0.02 / \sqrt{12}$).

### Sub-experimento B: El Muro del Lenguaje Natural

Dataset de 5 a 10 MB de texto no estructurado en lenguaje natural extraído de literatura o artículos enciclopédicos con tokenizador BPE o tokenizador por caracteres acotado. Split: 90% entrenamiento, 10% validación estricta sin solapamiento.

- **Corrida B1 (Control Lenguaje Natural):** Exactamente la misma arquitectura y esquema de inicialización calibrada de A3, entrenada durante el mismo número de pasos sobre el corpus de lenguaje natural.

## 5. Especificación Técnica para Delegación a Agente de IA

Copiar y pegar íntegramente el siguiente bloque en el agente de ejecución:


```text
Actúa como un Ingeniero de Investigación de ML especializado en dinámicas de optimización de Transformers. Debes implementar, ejecutar y auditar el experimento EXP-01 en PyTorch bajo estrictos estándares de reproducibilidad.

INSTRUCCIONES DE EJECUCIÓN:

1. ARQUITECTURA:

\- Implementa un Transformer Causal autoregresivo desde cero usando PyTorch puro (nn.Module).

\- Dimensiones: 6 capas, d_model=256, n_heads=4, d_ff=1024, max_seq_len=128.

\- NO descargues ningún checkpoint ni uses pesos preentrenados de Hugging Face. El modelo debe instanciarse estrictamente desde configuración vacía.

2. CONDICIONES EXPERIMENTALES (Seed = 42 en todos los frameworks):

\- Corrida A1: Inicializar todos los pesos (Linear, Embedding) en 0.0 exacto. Biases en 0.0.

\- Corrida A2-High: Inicializar pesos con torch.nn.init.normal_(std=1.0).

\- Corrida A2-Low: Inicializar pesos con torch.nn.init.normal_(std=0.0001).

\- Corrida A3: Inicializar pesos con std=0.02. Aplicar escalado residual a proj_out en atención y FFN por (1.0 / math.sqrt(2 * 6)).

\- Corridas A1 a A3 se entrenan sobre un dataset formal aritmético (50.000 pares "X op Y = Z").

\- Corrida B1: Misma inicialización de A3, pero entrenada sobre un corpus de 5-10 MB de texto continuo en lenguaje natural (ej. TinyStories o extracto de Wikipedia), con split train/val estricto.

3. TELEMETRÍA A REGISTRAR POR ÉPOCA/LOG-STEP:

\- Training Loss y Validation Loss (CrossEntropyLoss).

\- Norma L2 del gradiente en la primera capa de atención (Capa 1) vs. la última capa (Capa 6).

\- Varianza de las activaciones a la salida de cada uno de los 6 bloques.

\- Tasa de acierto de tokens en validación (Exact Match en respuestas).

4. ENTREGABLES:

\- Genera un archivo results_EXP01.json con todos los logs de métricas.

\- Genera un script reproducible exp01_runner.py.

\- Genera un reporte Markdown que incluya la tabla comparativa solicitada, 5 generaciones textuales crudas en paso 0 (ruido puro) y 5 tras finalizar el entrenamiento para cada corrida, junto con la interpretación cuantitativa de gradientes.
```

## 6. Plantilla de Resultados (A Rellenar por el Agente)

| Corrida | Inicialización | Dominio | Loss Inicial | Loss Final Train | Loss Final Val | Norma Grad (Capa 1 vs Capa 6) | Exactitud Tarea (%) | Diagnóstico Observado |
|----|----|----|----|----|----|----|----|----|
| A1 | Ceros (0.0) | Formal Aritmético | Person | Person | Person | Person | Person | Person |
| A2-High | Normal (std=1.0) | Formal Aritmético | Person | Person | Person | Person | Person | Person |
| A2-Low | Normal (std=1e-4) | Formal Aritmético | Person | Person | Person | Person | Person | Person |
| A3 | Calibrada (0.02 + ResScale) | Formal Aritmético | Person | Person | Person | Person | Person | Person |
| B1 | Calibrada (0.02 + ResScale) | Lenguaje Natural | Person | Person | Person | Person | Person | Person |

### Muestras de Inferencia Registradas

#### Corrida A1 (Inicialización en Ceros)

- **Prompt de Prueba:** "45 + 12 ="

- *Paso 0 (Sin entrenar):* \<pegar_aqui_salida_agente\>

- *Final (Paso N):* \<pegar_aqui_salida_agente\>

- *Diagnóstico de simetría:* \<confirmar si genera token idéntico en bucle\>

#### Corrida A3 (Inicialización Calibrada - Dominio Formal)

- **Prompt de Prueba 1:** "128 + 64 ="

- *Paso 0 (Ruido calibrado):* \<pegar_aqui_salida_agente\>

- *Final (Paso N):* \<pegar_aqui_salida_agente\>

- **Prompt de Prueba 2:** "9 \* 7 ="

- *Final (Paso N):* \<pegar_aqui_salida_agente\>

#### Corrida B1 (Inicialización Calibrada - Lenguaje Natural)

- **Prompt de Validación No Visto 1:** "El cielo durante la tarde mostraba"

- *Paso 0 (Ruido calibrado):* \<pegar_aqui_salida_agente\>

- *Final (Paso N):* \<pegar_aqui_salida_agente\>

- **Prompt de Validación No Visto 2:** "La teoría principal sostiene que"

- *Final (Paso N):* \<pegar_aqui_salida_agente\>

## 7. Checklist de Auditoría Humana (Detección de Anomalías del Agente)

- **Verificación de Origen de Pesos:** Auditar el script de PyTorch para garantizar que no existan llamadas a métodos como .from_pretrained(), descargas implícitas del Hub de Hugging Face o checkpoints locales cacheados. Las instancias de nn.Module deben crearse únicamente mediante constructores base.

- **Integridad de Cero en Corrida A1:** Verificar que la inicialización en ceros se haya aplicado de manera exhaustiva a weight y bias de todos los submódulos (nn.Linear, nn.Embedding). Comprobar que no haya capas nn.LayerNorm inicializadas con ganancia unitaria por defecto ($1.0$) si esto rompe artificialmente la simetría estricta de gradientes en la primera retropropagación. El agente debe listar los tensores explícitamente forzados a cero.

- **Independencia de Validación en B1:** Confirmar en el código que el conjunto de validación de lenguaje natural proviene de un archivo o partición independiente y que no existe fuga de datos (data leakage) en la tokenización o selección de secuencias.

- **Registro Genuino de Gradientes:** Asegurar que las normas de gradiente se calcularon mediante param.grad.data.norm(2) antes del paso optimizer.step() y optimizer.zero_grad(), y no mediante estimaciones heurísticas.

## 8. Guía de Interpretación y Conclusiones Personales

### Detección Visual y Numérica de Patologías en Gradientes

Para evaluar la salud del entrenamiento, compara la magnitud de la norma L2 del gradiente en la primera capa respecto a la sexta capa:

- **Vanishing Gradients (Desvanecimiento):** Se manifiesta cuando el ratio entre la norma del gradiente de la Capa 1 y la Capa 6 es significativamente menor a 0.01 ($\ll 10^{-2}$). Si los gradientes de la primera capa caen hacia el piso del formato numérico, la representación de embeddings y las primeras cabezas de atención permanecen estáticas, impidiendo la extracción de patrones elementales.

- **Exploding Gradients (Explosión):** Se identifica cuando las normas crecen desproporcionadamente conforme se retropropaga la señal, o cuando la varianza de activación de la Capa 6 excede en órdenes de magnitud a la de la Capa 1. Suele culminar en valores Inf seguidos de NaN en la función de pérdida.

- **Flujo Estable:** Una red calibrada con escalado residual mantiene ratios de norma de gradiente entre capas dentro de un factor razonable (típicamente entre 0.1 y 10), garantizando un aprendizaje equilibrado en todas las profundidades.

### Criterio Práctico: Entrenamiento desde Cero vs. Modelo Base

- **Entrenar desde cero:** Es técnica y económicamente viable cuando el espacio operacional es estrictamente formal, determinista y cerrado (lenguajes de dominio específico, emulación de protocolos de comunicación binarios o cálculo formal), donde un modelo compacto puede aprender la gramática sin arrastrar el sesgo o la sobrecarga paramétrica de un LLM de propósito general.

- **Partir de un modelo Base:** Es indispensable cuando el problema involucra comprensión contextual abierta, sentido común, transferencia multitarea o dominio de lenguaje natural humano. La masa estadística requerida para captar la semántica abierta demanda miles de millones de tokens que resultan inabordables para arquitecturas pequeñas entrenadas desde cero.

### Mis Conclusiones tras Revisar los Resultados del Agente

*Rellena este bloque con tus observaciones personales tras auditar los entregables del agente:*

1.  ¿Qué valor exacto de Loss alcanzó la corrida A1 y por qué la simetría impidió la reducción del error a pesar de que el gradiente no era estrictamente cero?

2.  Al comparar A2-High con A2-Low, ¿cuál de las dos fallas resultó más perjudicial para la estabilidad del optimizador y cómo se reflejó en la gráfica de normas de gradiente?

3.  En la corrida A3, ¿qué porcentaje de precisión obtuvo el micro-Transformer en el dominio aritmético y en cuántos pasos de entrenamiento comenzó a mostrar capacidad de generalización?

4.  Contrastando A3 frente a B1, ¿qué diferencias estructurales observas en las salidas generadas y qué demuestra esto respecto a los requisitos de datos para dominar lenguaje natural?
