![Banner](./images/NovaNN%20Oficial%20Banner.png)

![version](https://img.shields.io/badge/version-5.0.0-blue)
![C23](https://img.shields.io/badge/C23-core_numerico-blue)
![C++23](https://img.shields.io/badge/C%2B%2B23-kernels_y_autograd-blueviolet)
![Rust](https://img.shields.io/badge/Rust-gestion_de_memoria-dea584)
![CMake](https://img.shields.io/badge/CMake-3.27%2B-green)
![Python](https://img.shields.io/badge/Python-3.14-brightgreen)
![Backends](https://img.shields.io/badge/backends-CPU_CUDA_HIP-lightgrey)
![license](https://img.shields.io/badge/license-MIT-blue)

# NovaNN

> **NovaNN v5.0.0 está en desarrollo activo.** Este README describe el
> proyecto, sus conceptos, cómo compilar hoy el core nativo y la API objetivo
> de la v5 en Python. El tour de código muestra la experiencia prevista de la
> v5; no afirma que cada interfaz mostrada esté ya implementada. La versión
> estable que puedes instalar hoy sigue siendo la v4.0.4, documentada en
> [v4-notes.es.md](./v4-notes.es.md). El documento completo de visión es
> [v5-pipelines.md](./v5-pipelines.md), y [v5-notes.md](./v5-notes.md)
> resume qué cambia de la v4 a la v5.

## Idiomas disponibles

- [English](README.md)
- [Español](README.es.md)

## Tabla de contenidos

- [NovaNN](#novann)
  - [Idiomas disponibles](#idiomas-disponibles)
  - [Tabla de contenidos](#tabla-de-contenidos)
  - [¿Qué es NovaNN?](#qué-es-novann)
  - [El problema: un stack fragmentado](#el-problema-un-stack-fragmentado)
  - [Pipelines que cubre NovaNN](#pipelines-que-cubre-novann)
  - [Conceptos](#conceptos)
    - [Un solo sistema de tensores, un solo runtime](#un-solo-sistema-de-tensores-un-solo-runtime)
    - [Dispositivos, dtypes y precisión](#dispositivos-dtypes-y-precisión)
    - [Pools de hilos de CPU](#pools-de-hilos-de-cpu)
    - [Memoria, streams y el core nativo](#memoria-streams-y-el-core-nativo)
    - [Serialización: el formato .nv](#serialización-el-formato-nv)
    - [Subsistemas del core en `ncore`](#subsistemas-del-core-en-ncore)
    - [Layout de paquetes previsto](#layout-de-paquetes-previsto)
  - [Tour de código: API objetivo de la v5 en Python](#tour-de-código-api-objetivo-de-la-v5-en-python)
    - [1. Configura los hilos y crea tensores](#1-configura-los-hilos-y-crea-tensores)
    - [2. Entrena una red pequeña a mano](#2-entrena-una-red-pequeña-a-mano)
    - [3. Carga un Transformer preentrenado](#3-carga-un-transformer-preentrenado)
    - [4. Guarda y carga con .nv](#4-guarda-y-carga-con-nv)
  - [Estado del entrenamiento distribuido](#estado-del-entrenamiento-distribuido)
  - [Compilación desde el código fuente](#compilación-desde-el-código-fuente)
    - [Requisitos previos](#requisitos-previos)
    - [Clona el repositorio](#clona-el-repositorio)
    - [Configuración, compilación y pruebas en Linux](#configuración-compilación-y-pruebas-en-linux)
    - [Configuración, compilación y pruebas en Windows](#configuración-compilación-y-pruebas-en-windows)
    - [Nomenclatura de presets](#nomenclatura-de-presets)
    - [Opciones útiles de los scripts](#opciones-útiles-de-los-scripts)
    - [Generación de código](#generación-de-código)
    - [Salidas y logs de compilación](#salidas-y-logs-de-compilación)
  - [Estructura del proyecto](#estructura-del-proyecto)
  - [Estado actual y roadmap](#estado-actual-y-roadmap)
  - [Estado de la instalación](#estado-de-la-instalación)
  - [Contribución](#contribución)
  - [Licencia](#licencia)
  - [Autor y mantenedor](#autor-y-mantenedor)

## ¿Qué es NovaNN?

**NovaNN** es un ecosistema de deep learning construido desde cero. Su
objetivo es ser una herramienta unificada que integra todas las capacidades
necesarias para el ciclo de vida de un modelo: definición de arquitectura,
pre-training, mid-training, post-training, cuantización, inferencia y despliegue.

El diseño de la API está inspirado en PyTorch, pero el objetivo va más allá
de un framework de tensores. NovaNN aspira a ser algo como
*torch + torchvision + transformers + datasets + PEFT + bitsandbytes + TRL*
en una sola herramienta, con un diseño moderno: C23 para el core numérico
portable, C++23 donde el core lo necesita (autograd y kernels CUDA/HIP),
Rust como dueño de la memoria, Cython como puente hacia una API limpia en
Python, y Python como interfaz final para el usuario.

NovaNN no intenta reemplazar los frameworks existentes clonando uno de
ellos. Compone las capacidades hoy repartidas entre muchas herramientas en
un solo ecosistema cuyos componentes comparten la misma abstracción de
tensor, el mismo modelo de dispositivo, el mismo sistema de memoria y el
mismo runtime de ejecución, en vez de obligar a convertir entre runtimes
incompatibles en cada paso.

## El problema: un stack fragmentado

Entrenar y servir un modelo hoy suele significar pegar muchas librerías, cada
una especializada y con sus propias convenciones:

```text
torch torchvision datasets tokenizers transformers triton
accelerate wandb peft evaluate trl bitsandbytes
```

Una librería es dueña de los tensores, otra de los datasets, otra de los
tokenizers, otra de los transformers, otra de los trainers, otra del
seguimiento de experimentos y otra de la cuantización. Ninguna se
especializa en tu workflow completo, así que tú pagas el coste de
integración: conversiones, convenciones incompatibles y pipelines montados
con piezas que nunca fueron diseñadas para trabajar juntas.

NovaNN es la respuesta a esa fragmentación: el mismo conjunto de
capacidades, integrado en una sola herramienta, desde la preparación de
datos hasta el despliegue.

| Stack fragmentado actual | Área objetivo NovaNN |
| --- | --- |
| `torch` | Tensores, `nn`, `optim` sobre el core nativo |
| `torchvision`, `datasets` | `utils.data`: datasets, `DataLoader`, transforms, streaming |
| `tokenizers` | `transforms` y `AutoTokenizer` |
| `transformers` | `transformers`: configuraciones, modelos preentrenados, generación |
| `accelerate` | `trainers`: `Trainer`, `TrainingConfig`, colocación en dispositivos, callbacks; el SFT vive en su propio módulo, `nova.sft` |
| `wandb` | Seguimiento de experimentos (`nova.experiment`): runs, parámetros, métricas, artefactos |
| `peft` | `peft`: LoRA, QLoRA, adaptadores |
| `evaluate` | `metrics` y workflows de `evaluate()` sobre modelos |
| `trl` | `trl` (Transformers Reinforcement Learning): DPO, GRPO y otros trainers de reinforcement learning |
| `bitsandbytes` | `quant`: formatos de cuantización y workflows de calibración |

Esta tabla describe la cobertura prevista del ecosistema. No afirma que cada
fila esté ya implementada, consulta:
[Estado actual y roadmap](#estado-actual-y-roadmap).

## Pipelines que cubre NovaNN

NovaNN está diseñado para cubrir pipelines de entrenamiento a lo largo de
todo el ciclo de vida del modelo:

- **pre-training**: entrenamiento de un modelo base para que aprenda
  capacidades generales a gran escala.
- **mid-training**: la etapa intermedia entre el pre-training y el
  post-training, donde un modelo base sigue entrenando con datos
  específicos o curados antes de la especialización final.
- **post-training**: adaptación de un modelo ya entrenado a comportamientos
  concretos, como seguir instrucciones y alinearse con preferencias,
  mediante workflows como SFT, DPO y el fine-tuning eficiente en
  parámetros.

Alrededor de esas etapas, NovaNN también cubre los pipelines de datos
(datasets, tokenización, preprocesado y batching), la optimización de
modelos (precisión mixta y cuantización), la evaluación, los checkpoints, la
inferencia y la generación, y el despliegue. Entrenar es un paso entre
muchos, no toda la historia: esa es la diferencia conceptual frente a la v4,
que terminaba cuando un clasificador pequeño acababa de entrenar en CPU.

## Conceptos

### Un solo sistema de tensores, un solo runtime

Todos los componentes de alto nivel deberían operar sobre la misma
abstracción de tensor de NovaNN. Pasar de capas de redes neuronales a
modelos Transformer, a la cuantización y a la inferencia no debería exigir
conversiones entre runtimes de tensores incompatibles. La ejecución en CPU,
CUDA/HIP comparte convenciones coherentes de dispositivo, memoria,
stream, dispatch y gestión de errores, y los paquetes de alto nivel delegan
la ejecución en el runtime nativo en vez de implementar sus propios sistemas
de gestión de dispositivos.

### Dispositivos, dtypes y precisión

La colocación en el dispositivo y la precisión numérica son partes de
primera clase de la API de tensores. Un tensor declara dónde vive (`cpu`,
`cuda`, `hip`) y cómo se representan sus valores (float32, float16,
bfloat16, variantes float8, float4, enteros y tipos cuantizados). El mismo
código de alto nivel apunta a los backends que soportan la compilación y el
hardware seleccionados, y las combinaciones dispositivo/dtype no soportadas
deberían fallar claramente en vez de cambiar en silencio el rendimiento o la
semántica numérica.

### Pools de hilos de CPU

La concurrencia en CPU se gestiona de forma centralizada mediante tres
pools del runtime:

- **Compute**: operaciones numéricas y kernels de tensores en CPU.
- **Autograd**: ejecución de nodos independientes del grafo de
  diferenciación.
- **DTLoader**: carga y preparación de datos.

La política de hilos es de proceso completo y debe establecerse una sola
vez, antes de construir componentes que puedan inicializar los pools, en
especial los `DataLoader`. `None` solicita la estratificación automática del
presupuesto de hilos disponibles entre los pools; omitir un pool lo deja en
su valor por defecto de un hilo. En la API objetivo de la v5 en Python, el
`num_workers` de un `DataLoader` participa en el mismo ciclo de vida de
configuración: si él establece la configuración primero, una llamada
posterior a `set_num_threads` incompatible es rechazada.

### Memoria, streams y el core nativo

Rust es dueño de la memoria. Toda asignación y liberación de buffers pasa
por el crate `ncore_memory`: el core en C/C++ reserva, retiene, libera y
redimensiona buffers, y Rust gestiona el heap de CPU y los pools de GPU tras
un puente en C++ hacia las APIs de runtime de CUDA/HIP. Cada dispositivo GPU
es dueño de un único engine stream, reutilizado por asignaciones,
transferencias y lanzamientos de kernels, para que un pipeline mantenga su
orden sin bloquear al anfitrión. En la API objetivo de la v5 en Python, los
errores nativos vuelven a Python como excepciones normales a través del
puente Cython: las funciones en C reportan un `novaStatus_t`, y Cython
valida los argumentos y traduce el estado.

### Serialización: el formato .nv

El formato de serialización propio de NovaNN usa la extensión `.nv`. Se
implementará en Rust, en el mismo crate dueño de la memoria, y estará
diseñado en el espíritu de safetensors: una cabecera pequeña de metadatos
que describe cada tensor (nombre, dtype, shape y offset de almacenamiento)
seguida de los buffers crudos de los tensores, para que un archivo pueda
cargarse mapeando sus tensores sin ejecutar código desde él. El formato es
propio de NovaNN: lo define, lo versiona y es dueño de él este proyecto, no
es un archivo `.pt` basado en pickle. En la v5, `nova.save` y `nova.load` (y
los artefactos de modelo escritos con `save_pretrained`) usan archivos
`.nv`. Esto es diseño objetivo para la v5.0.0 y aún no está implementado.

### Subsistemas del core en `ncore`

El core nativo bajo `ncore/` gestiona el ciclo de vida completo del tensor:

| Subsistema | Responsabilidad |
| --- | --- |
| Tensor / storage | Tensores N-dimensionales con shape, strides, dtype y dispositivo sobre storage con conteo de referencias propiedad de Rust |
| Device | Detección y selección de dispositivos CPU, CUDA, HIP y meta |
| Dtype | 22 tipos, incluidos los de baja precisión FP4, FP8 (E4M3/E5M2/E8M0), FP16 y BF16 con conversiones soft-float |
| Dispatch | Selección de la implementación correcta del kernel por dtype y backend |
| Copy | Transferencias entre dispositivos (CPU a GPU y viceversa, peer copies) |
| Repr | Renderizado de tensor a texto con truncado por dimensión y metadatos de dtype, shape y dispositivo, reportado vía `novaStatus_t` |
| Threading | Pools de hilos estratificados (compute, autograd, dtloader) con modos manual y automático |
| Launch heuristics (kernels nativos) | Dimensionado de grid/bloque GPU por patrón de ejecución (element-wise, reducción, layout, scan, sort, GEMM, gather/scatter, fused), resuelto con `resolveLaunchConfig()` |
| Autograd | Motor de diferenciación automática en modo inverso (C++23; ver estado actual) |

### Layout de paquetes previsto

El paquete público en Python debería mantenerse descubrible y consistente,
para que el usuario pueda pasar de un pequeño experimento con tensores a un
modelo de lenguaje preentrenado sin aprender un modelo de programación nuevo
en cada paso:

| Paquete | Responsabilidad prevista |
| --- | --- |
| `nova.nn` | Módulos, capas, pérdidas, operaciones funcionales |
| `nova.optim` | Optimizadores y schedulers de learning rate |
| `nova.utils.data` | Datasets, `DataLoader`, transforms, streaming |
| `nova.transforms` | Tokenizers y utilidades de preprocesado |
| `nova.transformers` | Configuraciones de modelo, modelos preentrenados, generación |
| `nova.quant` | Cuantización, calibración, conversión de precisión |
| `nova.peft` | LoRA, QLoRA y adaptadores |
| `nova.trainers` | Abstracciones generales de entrenamiento |
| `nova.callbacks` | Callbacks de entrenamiento: progreso, checkpoints, early stopping |
| `nova.experiment` | Seguimiento de experimentos: runs, parámetros, métricas, artefactos |
| `nova.sft` | Fine-tuning supervisado: `SFTConfig`, `SFTTrainer`, empaquetado de secuencias |
| `nova.trl` | Transformers Reinforcement Learning: DPO, GRPO y otros workflows de reinforcement learning y preferencias |
| `nova.metrics` | Métricas de evaluación |
| `nova.inference` | Runtimes de generación e inferencia |
| `nova.serve` | Interfaces de serving y despliegue de modelos |
| `nova.hub` | Descubrimiento y publicación de modelos y artefactos |
| `nova.distributed` | Diseño de ejecución distribuida (declarado, fuera del alcance de implementación de la v5) |

## Tour de código: API objetivo de la v5 en Python

Este README es una carta de presentación, así que muestra solo cuatro
extractos cortos. Los **pipelines de código completos** (pipelines de
datos, `Trainer`, LoRA, SFT, DPO, GRPO, cuantización, inferencia,
seguimiento de experimentos y el diseño distribuido) viven en
[v5-pipelines.md](./v5-pipelines.md), un pipeline por área. Los ejemplos
siguientes son extractos cortos secuenciales e ilustrativos, cada uno
enlazado con su pipeline completo más abajo.

### 1. Configura los hilos y crea tensores

```python
import nova

nova.set_num_threads(compute=None, autograd=None, dtloader=None)
device = nova.device("cuda:0")

features = nova.randn(128, 32, dtype=nova.float32, device=device)
weights = nova.randn(32, 16, dtype=nova.float32, device=device)
predictions = nova.matmul(features, weights)
print(predictions.shape, predictions.dtype, predictions.device)
```

La política de hilos va primero, antes de construir ningún `DataLoader`:
`None` solicita la distribución automática entre los pools compute,
autograd y dtloader.

*Pipeline completo: [Pipeline 01](./v5-pipelines.md#pipeline-01-configure-the-runtime-and-create-tensors)*

### 2. Entrena una red pequeña a mano

```python
import nova
import nova.nn as nn
from nova.optim import AdamW
from nova.utils.data import DataLoader, TensorDataset

model = nn.Sequential(
    nn.Linear(32, 256),
    nn.GELU(),
    nn.Dropout(0.15),
    nn.Linear(256, 5),
).to(device=nova.device("cuda"))

loader = DataLoader(
    TensorDataset(nova.randn(4096, 32), nova.randint(0, 5, (4096,))),
    batch_size=64,
    shuffle=True,
    num_workers=4,
)
criterion = nn.CrossEntropyLoss()
optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

for batch_features, batch_labels in loader:
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(batch_features.cuda()), batch_labels.cuda())
    loss.backward()
    optimizer.step()
```

La ruta de bajo nivel sigue siendo explícita: módulos, optimizador, tu
propio loop. Elige `num_workers` de forma coherente con la política
DTLoader establecida en el ejemplo 1.

*Pipeline completo: [Pipeline 02](./v5-pipelines.md#pipeline-02-build-and-train-a-neural-network)*

### 3. Carga un Transformer preentrenado

```python
import nova
from nova.transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("organization/model-name")
model = AutoModelForCausalLM.from_pretrained(
    "organization/model-name", dtype=nova.bfloat16, device_map="auto"
)

batch = tokenizer(["Explain how automatic differentiation works."],
                  padding=True, truncation=True, return_tensors="nova").to(model.device)
loss = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
             labels=batch.input_ids).loss
loss.backward()
```

*Pipeline completo: [Pipeline 05](./v5-pipelines.md#pipeline-05-load-and-fine-tune-a-pretrained-transformer)*

### 4. Guarda y carga con .nv

Los archivos usan el formato propio de NovaNN, `.nv` (implementado en Rust,
en el espíritu de safetensors), en vez de la extensión `.pt` de PyTorch:

```python
import nova
import nova.nn as nn

model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)

nova.save(model, "model.nv")
nova.save(model.state_dict(), "model_weights.nv")

loaded_model = nova.load("model.nv")

new_model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)
new_model.load_state_dict(nova.load("model_weights.nv"))
```

*Pipeline completo: [Pipeline 11](./v5-pipelines.md#pipeline-11-save-and-load-with-nv)*

Los demás pipelines cubren datos (Pipeline 03), `Trainer` (Pipeline 04),
LoRA (Pipeline 06), SFT/DPO/GRPO (Pipeline 07), cuantización e inferencia
(Pipelines 08–09), seguimiento de experimentos y el diseño distribuido
(Pipeline 10), y están completos en [v5-pipelines.md](./v5-pipelines.md).

## Estado del entrenamiento distribuido

El entrenamiento distribuido forma parte del diseño declarado: el usuario
debería poder elegir una estrategia de paralelismo mientras el runtime
gestiona grupos de procesos, asignación de dispositivos, comunicación y
sincronización. **No se implementa durante la v5**, porque actualmente no
hay hardware disponible para probar implementaciones distribuidas reales.
Cuando ese hardware exista, el diseño podrá implementarse y validarse. La
configuración ilustrativa vive en [v5-pipelines.md](./v5-pipelines.md)
(Pipeline 10) como material de diseño, no como un ejemplo ejecutable para la
v5.0.0.

## Compilación desde el código fuente

El core nativo se compila hoy con presets de CMake y los scripts auxiliares
de `scripts/`. Esta sección describe el proceso de build real y actual de
`ncore/`; el tour de Python anterior describe hacia dónde va el proyecto.

### Requisitos previos

| Herramienta | Requisito | Notas |
| --- | --- | --- |
| Git | Con soporte de submódulos | `thirdParty/vcpkg` está pineado por commit |
| CMake | ≥ 3.27 | Los presets se definen en `CMakePresets.json` |
| Ninja | Requerido | Generador usado por los presets y los scripts |
| GCC / G++ | ≥ 15.0 (Linux) | Los presets CUDA compilan el código de host con GCC/G++ |
| Clang | ≥ 20.1 (Linux y Windows, incluido `clang-cl` + `lld-link`) | Los presets HIP fuerzan Clang y desactivan LTO; `cl.exe` de MSVC no es un compilador del proyecto, solo el host de nvcc para CUDA en Windows vía `CUDA_HOST_COMPILER` |
| Rust | Toolchain estable | Compila el crate del asignador `ncore_memory` en `ncore/memory/` |
| Python + `uv` | Python ≥ 3.12, con `uv` | `.python-version` pinea 3.14.4; la configuración ejecuta `uv run` para listar las salidas de codegen, así que `uv` es necesario incluso para una compilación puramente en C++ |
| CUDA (opcional) | Toolkit para los presets CUDA | Excluyente con HIP en tiempo de configuración |
| HIP (opcional) | ROCm, solo Linux | No disponible en Windows: las GPU de consumo RDNA 2/3 y CDNA carecen de soporte oficial de driver en Windows |

vcpkg **no se instala a mano**. Llega como el submódulo pineado en
`thirdParty/vcpkg`, y `scripts/lib/vcpkg-env.sh` (o su contraparte en
PowerShell) lo inicializa y lo bootstrapea bajo demanda, así que un clon
simple también funciona.

### Clona el repositorio

```bash
git clone --recurse-submodules https://github.com/JOSE-MDG/NovaNN.git
cd NovaNN
```

### Configuración, compilación y pruebas en Linux

```bash
# 1. Configura un preset de pruebas en build/cpu-test-release-linux/
bash scripts/build-presets.sh cpu-test-release-linux

# 2. Compílalo, usando por ejemplo todos los núcleos disponibles
bash scripts/compile-presets.sh -j $(nproc) cpu-test-release-linux

# 3. Ejecuta su suite de pruebas
bash scripts/run-tests.sh cpu-test-release-linux
```

Pasa argumentos extra a ctest tras un `--` literal:

```bash
bash scripts/run-tests.sh cpu-test-release-linux -- -V
bash scripts/run-tests.sh hip -- -R 'BitPatternIdentity.*' -V
```

### Configuración, compilación y pruebas en Windows

```powershell
pwsh .\scripts\build-presets.ps1 cpu-test-release-windows
pwsh .\scripts\compile-presets.ps1 -j $env:NUMBER_OF_PROCESSORS cpu-test-release-windows
pwsh .\scripts\run-tests.ps1 --force-stop-on-failure cpu-test-release-windows
```

Consejo: configurar los presets `cuda-*` en Windows requiere la variable de
entorno `CUDA_HOST_COMPILER` apuntando al `cl.exe` de MSVC; en caso
contrario, esos presets se omiten.

### Nomenclatura de presets

Los presets visibles siguen el patrón
`<backend>[-<sanitizer>][-test]-<config>-<os]`:

| Componente | Valores | Notas |
| --- | --- | --- |
| `<backend>` | `cpu`, `cuda`, `hip` | Los presets `hip` son solo Linux |
| `<sanitizer>` | `asan`, `ubsan` | Opcional; los presets UBSan son solo Linux |
| `-test` | (opcional) | Opcional; activa GoogleTest + CTest (`BUILD_TESTING=ON`) |
| `<config>` | `release`, `debug` | Define `CMAKE_BUILD_TYPE` |
| `-os` | `linux`, `windows` | Linux usa GCC/G++; Windows usa clang-cl + lld-link. Los presets HIP fuerzan Clang y desactivan LTO |

Ejemplos: `cpu-release-linux`, `cpu-asan-test-debug-linux`,
`cuda-test-release-windows`, `hip-ubsan-test-debug-linux`. Enuméralos todos
con `cmake --list-presets`, o encadena configuración y compilación (más el
paso de pruebas para los presets workflow `-test-`) en un solo comando con
`cmake --workflow --preset <preset>`.

### Opciones útiles de los scripts

| Script | Propósito | Opciones útiles |
| --- | --- | --- |
| `scripts/build-presets.sh` / `.ps1` | Configurar los presets que coincidan | `-l` listar, `-c` continuar tras fallos (por defecto: parar al primer fallo) |
| `scripts/compile-presets.sh` / `.ps1` | Compilar los presets ya configurados | `-j N` jobs, `-C Release\|Debug`, `-c` continuar, `-l` listar |
| `scripts/run-tests.sh` / `.ps1` | Ejecutar los presets `*-test-*` con ctest | `--force-stop-on-failure`, `-l` listar, args extra a ctest tras `--` |
| `scripts/update-vcpkg.sh` / `.ps1` | Inicializar o bumpear el submódulo vcpkg (mantenedores) | `-r` seguir el remoto |
| `clean.sh` / `.ps1` | Limpiar un árbol de build, los logs, o todo `build/` | `--target`, `-n` dry run, `-y` omitir confirmación |

Los filtros coinciden con un prefijo de backend (`cpu`, `cuda`, `hip`) o con
un nombre de preset exacto; `compile-presets` acepta varios filtros, los
demás scripts aceptan uno. Código de salida: `0` éxito, `1` fallo, `2` error
de uso. Ejecuta cualquier script con `--help` para ver todas sus opciones.

### Generación de código

Los archivos cuyo banner dice "DO NOT EDIT THIS FILE – GENERATED CODE" (por ejemplo
`ncore/native/cpu/dtype/DTypeCasting.c`) los produce el pipeline bajo
`tools/codegen/`. Edita allí la plantilla Jinja y las reglas JSON, y luego
regenera:

```bash
uv run tools/codegen/generate.py gen --all --keep-going --run-formatters
```

Toda la tooling de Python en este repositorio pasa por `uv`.

### Salidas y logs de compilación

Cada preset compila fuera del árbol fuente en `build/<preset-name>/`. Los
scripts auxiliares imprimen una línea de resumen por preset y escriben la
salida completa en `build/logs/<preset>.log` (las pruebas en
`build/logs/tests/`). Un preset de pruebas sin tests registrados es un
error, no un aprobado silencioso.

## Estructura del proyecto

```text
NovaNN/
├── ncore/
│   ├── include/           # Headers públicos en C y C++ header-only
│   ├── src/               # Core C23, autograd C++23 y dtypes
│   ├── native/            # Backends CPU, CUDA, HIP y kernels de dispatch
│   ├── memory/            # Asignador Rust (ncore_memory) y puente GPU en C++
│   └── tests/             # Suites GoogleTest registradas con CTest
├── cmake/                 # Módulos CMake: detección, flags, setup CPU/CUDA/HIP
├── scripts/               # Auxiliares de presets (sh y ps1)
├── tools/codegen/         # Plantillas, reglas y generador de fuentes generadas
├── nova/                  # Paquete Python heredado v4.0.4 (Python + NumPy)
├── tests/                 # Suite pytest heredada de la v4
├── examples/              # Scripts de ejemplo
└── benchmarks/            # Benchmarks de rendimiento
```

¿Dónde va cada cosa? Los tipos y operaciones nuevos del core van en
`ncore/include/` y `ncore/src/`; los kernels nuevos de backend en
`ncore/native/` con su test en `ncore/tests/`; las primitivas de memoria
nuevas en `ncore/memory/`; las tablas generadas nuevas como plantilla y
regla bajo `tools/codegen/`. Los cambios en `nova/` y `tests/` son
mantenimiento heredado de la v4.

## Estado actual y roadmap

La v4.0.4 sigue siendo la versión estable en PyPI. La v5 sustituye el backend
NumPy por un core nativo que se está construyendo a su lado, backend a
backend, y tomará el relevo por completo cuando esté listo. El paquete
Python en `nova/` sigue siendo código v4 hoy.

| Área | Hoy en el árbol | Objetivo para la v5.0.0 |
| --- | --- | --- |
| Core runtime | Tensor, storage, device, dtype, repr, threading y dispatch implementados en `ncore` | Exposición a Python mediante bindings Cython |
| Memoria | Asignador Rust (`ncore_memory`) con heap de CPU y pools GPU | Mismo modelo de propiedad tras la API en Python |
| Backend CPU | Casting de dtypes con SIMD (detección SSE4.2 a AVX10.2/AMX), layout contiguo; operaciones aritméticas pendientes | Kernels aritméticos en la misma ruta de dispatch |
| Backend CUDA | Detección de dispositivo, asignador GPU, transferencias host/dispositivo, kernels base y launch heuristics | Cobertura completa de kernels para las operaciones de la API |
| Backend HIP | Misma infraestructura base que CUDA, solo Linux | Igual |
| Autograd | Motor en pausa, sin implementación | Motor inverso en C++23 tras `backward()` |
| API en Python | v4.0.4 en `nova/` (Python + NumPy) | La objetivo mostrada en el tour de código |
| Placeholders | cuDNN, MIOpen, oneDNN: sin implementación | Fuera del alcance inicial |

| Backend | Flag de build | Notas |
| --- | --- | --- |
| CPU | Por defecto | Siempre disponible |
| CUDA | `-DUSE_CUDA=ON` (Windows/Linux) | Excluyente con HIP |
| HIP | `-DUSE_HIP=ON` (solo Linux) | Configurar HIP en Windows es un error en tiempo de configuración |

El roadmap pasa por una alpha del core nativo (runtimes, backends, tipos,
memoria), una beta con bindings y autograd (API nativa en Python y
operaciones matemáticas), y la v5.0.0 completa con transformers,
cuantización, adaptadores, trainers y soporte de hub. La CI está activa en
`.github/workflows/`: `ci.yml` es el gate requerido para cada PR hacia `dev`
o `main`, y `branch-policy.yml` exige que los PR hacia `main` vengan de
`dev`. La CD aún no está implementada.

## Estado de la instalación

NovaNN v5.0.0 aún no está publicada. La versión que puedes instalar hoy es
la estable v4.0.4:

```bash
pip install novann
```

Consulta [v4-notes.es.md](./v4-notes.es.md) para sus instrucciones completas
de instalación, requisitos del sistema y solución de problemas. Cuando la
implementación de la v5 esté completa, la versión del paquete se bumpeará a
5.0.0 y se publicará en PyPI como una release nueva; la release 4.0.4 ya
publicada no se modifica con esta transición. Hasta entonces, compilar la
v5 significa compilar el core nativo desde el código fuente como se describe
en [Compilación desde el código fuente](#compilación-desde-el-código-fuente).

## Contribución

Para contribuir, sigue la [Guía de contribución](./CONTRIBUTING.es.md):
haz fork, clona con submódulos, crea una rama con `feat/`, `fix/`, `infra/`, `ci/`, etc,
y abre los pull requests contra `dev` (los PR directos a `main` son
rechazados). Humanos y agentes de IA siguen las mismas reglas, documentadas
en [AGENTS.md](./AGENTS.md). Las specs de funcionalidad se escriben antes de
implementar, los archivos generados se regeneran desde plantillas, y los
commits siguen Conventional Commits (con el workflow de borradores en
`commits.md` descrito en la guía).

## Licencia

Este proyecto está bajo la **licencia MIT**. Consulta el archivo
[LICENCE](./LICENCE) para más detalles.

## Autor y mantenedor

**Juan José**, Machine Learning Engineer

- GitHub: [https://github.com/JOSE-MDG](https://github.com/JOSE-MDG)
- Email: josepemlengineer@gmail.com

**Sobre el proyecto:** NovaNN nació como un proyecto educativo para entender
cómo funcionan por dentro los frameworks modernos de deep learning,
implementado desde cero. La v5 mantiene ese espíritu y lo hace crecer hasta
convertirlo en un único ecosistema para el ciclo de vida completo del
modelo, desde el pre-training hasta el despliegue.

**Agradecimientos:**

- Inspirado en PyTorch y otros frameworks de deep learning
- La comunidad open source por las herramientas y el conocimiento compartido
- Los papers de investigación que son la base de las implementaciones
