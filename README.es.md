![Banner](./images/NovaNN%20Oficial%20Banner.png)

![version](https://img.shields.io/badge/version-5.0.0-blue)
![C23](https://img.shields.io/badge/C23-core_numerico-blue)
![C++23](https://img.shields.io/badge/C%2B%2B23-kernels_y_autograd-blueviolet)
![Rust](https://img.shields.io/badge/Rust-gestion_de_memoria-dea584)
![CMake](https://img.shields.io/badge/CMake-3.27%2B-green)
![Python](https://img.shields.io/badge/Python-3.12%2B-brightgreen)
![Backends](https://img.shields.io/badge/backends-CPU_CUDA_HIP-lightgrey)
![license](https://img.shields.io/badge/license-MIT-blue)

# NovaNN

> **NovaNN v5.0.0 está en desarrollo activo.** Este README es la vista general
> del proyecto. La versión estable disponible hoy es la v4.0.4, documentada en
> [v4-notes.es.md](./v4-notes.es.md). [v5-notes.md](./v5-notes.md) resume qué
> cambia de la v4 a la v5 y [v5-pipelines.md](./v5-pipelines.md) reúne los
> flujos de código objetivo de la v5. Ambos documentos están por ahora solo en
> inglés. Los ejemplos son ilustrativos y aún no todas las interfaces están
> implementadas.

## Idiomas disponibles

- [English](README.md)
- [Español](README.es.md)

## Tabla de contenidos

- [NovaNN](#novann)
  - [Idiomas disponibles](#idiomas-disponibles)
  - [Tabla de contenidos](#tabla-de-contenidos)
  - [Qué es NovaNN](#qué-es-novann)
  - [Ciclo de vida del modelo](#ciclo-de-vida-del-modelo)
  - [Estructura de paquetes prevista](#estructura-de-paquetes-prevista)
  - [Conceptos clave](#conceptos-clave)
    - [Un solo sistema de tensores](#un-solo-sistema-de-tensores)
    - [Dispositivos, dtypes y precisión](#dispositivos-dtypes-y-precisión)
    - [Hilos de CPU](#hilos-de-cpu)
    - [Serialización: el formato .nv](#serialización-el-formato-nv)
  - [Ejemplo rápido](#ejemplo-rápido)
  - [Estado del proyecto](#estado-del-proyecto)
  - [Instalación](#instalación)
  - [Compilación desde el código fuente](#compilación-desde-el-código-fuente)
  - [Contribución](#contribución)
  - [Licencia](#licencia)
  - [Autor y mantenedor](#autor-y-mantenedor)

## Qué es NovaNN

**NovaNN** es un ecosistema de aprendizaje profundo construido desde cero. Su
objetivo es ser una única herramienta para todo el ciclo de vida de un modelo:
preparación de datos, preentrenamiento, entrenamiento intermedio,
postentrenamiento, cuantización, inferencia y despliegue.

La API está inspirada en PyTorch, pero el alcance va más allá de un framework de
tensores. NovaNN aspira a reunir las capacidades que normalmente están
repartidas entre librerías como PyTorch, torchvision, Transformers, Datasets,
PEFT, bitsandbytes y TRL. Sus componentes comparten una abstracción de tensor,
un modelo de dispositivo, un sistema de memoria y un entorno de ejecución, de
modo que pasar de un pequeño programa con tensores a un modelo de lenguaje
preentrenado no obliga a convertir entre entornos incompatibles.

NovaNN no intenta reemplazar los frameworks existentes clonando ninguno de
ellos. Construye las piezas necesarias para el flujo completo sobre una base
común. El núcleo nativo está escrito en C23, C++23 y Rust, se expone a Python a
través de Cython y usa Python como interfaz final para el usuario.

## Ciclo de vida del modelo

NovaNN está diseñado alrededor de las etapas del desarrollo de un modelo:

- **Preentrenamiento**: entrenar un modelo base con datos a gran escala.
- **Entrenamiento intermedio**: continuar el entrenamiento de un modelo base con
  datos específicos o curados antes de la especialización final.
- **Postentrenamiento**: adaptar un modelo entrenado a un comportamiento
  concreto, por ejemplo con SFT, DPO y ajuste fino eficiente en parámetros
  (PEFT).

Alrededor de esas etapas, NovaNN también cubre flujos de datos (conjuntos de
datos, tokenización, preprocesado y agrupación en lotes), optimización de
modelos (precisión mixta y cuantización), evaluación, puntos de control,
inferencia y generación, y despliegue. Entrenar es un paso del ciclo de vida, no
toda la historia. Esa es la principal diferencia conceptual frente a la v4, que
terminaba cuando un clasificador pequeño acababa de entrenar en CPU.

## Estructura de paquetes prevista

| Paquete | Responsabilidad prevista |
| --- | --- |
| `nova.nn` | Módulos, capas, pérdidas y operaciones funcionales |
| `nova.optim` | Optimizadores y planificadores de tasa de aprendizaje |
| `nova.utils.data` | Datasets, `DataLoader`, lotes y streaming |
| `nova.transforms` | Transformaciones y preprocesado de datos |
| `nova.transformers` | Configs, tokenizadores, modelos y generación |
| `nova.quant` | Cuantización, calibración y conversión de precisión |
| `nova.peft` | LoRA, QLoRA y adaptadores |
| `nova.trainers` | Abstracciones generales de entrenamiento |
| `nova.callbacks` | Progreso, puntos de control y parada temprana |
| `nova.experiment` | Ejecuciones, parámetros, métricas y artefactos |
| `nova.sft` | Fine-tuning: `SFTConfig`, `SFTTrainer`, empaquetado |
| `nova.trl` | Flujos de preferencias y aprendizaje por refuerzo: DPO y GRPO |
| `nova.metrics` | Métricas de evaluación |
| `nova.inference` | Entornos de generación e inferencia |
| `nova.serve` | Interfaces de servicio y despliegue de modelos |
| `nova.hub` | Descubrimiento y publicación de modelos y artefactos |
| `nova.distributed` | Diseño distribuido (fuera del alcance de la v5) |

## Conceptos clave

### Un solo sistema de tensores

Todos los componentes de alto nivel operan sobre la misma abstracción de tensor
de NovaNN. Pasar de capas a modelos Transformer, cuantización e inferencia no
exige conversiones entre entornos de tensores incompatibles. CPU, CUDA y HIP
comparten la misma semántica de tensores, dispositivos y memoria, con un manejo
de errores coherente.

### Dispositivos, dtypes y precisión

La colocación en el dispositivo y la precisión numérica forman parte de la API
de tensores. Un tensor declara dónde vive (`cpu`, `cuda`, `hip`) y cómo se
representan sus valores (float32, float16, bfloat16, variantes de float8,
float4, enteros y tipos cuantizados). El mismo código de alto nivel apunta a
los backends soportados por la compilación y el hardware, y las combinaciones de
dispositivo o dtype no soportadas fallan de forma clara en vez de cambiar en
silencio el rendimiento o la semántica numérica.

### Hilos de CPU

La concurrencia en CPU se gestiona de forma centralizada mediante tres grupos
de hilos del entorno de ejecución: **compute** para operaciones numéricas y
kernels de tensores en CPU, **autograd** para nodos independientes del grafo de
diferenciación y **dtloader** para carga y preparación de datos.

La política de hilos es de proceso completo y se establece una sola vez, antes
de construir componentes que puedan inicializar los grupos, especialmente los
`DataLoader`. Pasar `None` solicita la distribución automática del presupuesto
de hilos disponible entre los grupos; omitir un grupo lo deja en su valor por
defecto de un hilo. El `num_workers` de un `DataLoader` participa en el mismo
ciclo de vida de configuración: si el `DataLoader` establece la configuración
primero, una llamada posterior a `set_num_threads` incompatible es rechazada.

### Serialización: el formato .nv

El formato de serialización previsto para NovaNN usa la extensión `.nv`. Está
diseñado en el espíritu de safetensors: una cabecera pequeña de metadatos que
describe cada tensor (nombre, dtype, forma y desplazamiento de almacenamiento)
seguida de los búferes crudos, para que un archivo pueda cargarse sin ejecutar
código desde él. El formato está versionado y pertenece a NovaNN, a diferencia
de los archivos `.pt` basados en pickle.

El formato `.nv` almacena tensores, no clases de modelo ejecutables. Los
artefactos de modelo combinan configuración y pesos mediante `save_pretrained` y
APIs auxiliares. Esto es diseño objetivo para la v5.0.0 y aún no está
implementado.

## Ejemplo rápido

La siguiente es una ilustración breve de la API objetivo de la v5, no un
programa ejecutable de la v4:

```python
import nova

device = nova.device("cuda:0")
features = nova.randn(128, 32, dtype=nova.float32, device=device)
weights = nova.randn(32, 16, dtype=nova.float32, device=device)

predictions = nova.matmul(features, weights)
print(predictions.shape, predictions.dtype, predictions.device)
```

El conjunto completo de flujos de código objetivo está en
[v5-pipelines.md](./v5-pipelines.md) (en inglés). Cubre carga de datos,
entrenamiento, Transformers, LoRA, SFT, optimización de preferencias,
cuantización, inferencia, seguimiento de experimentos y el diseño distribuido.

## Estado del proyecto

La v4.0.4 sigue siendo la versión estable en PyPI y el paquete Python en
`nova/` todavía es código de la v4. La v5 se está construyendo como un núcleo
nativo junto a ella y sustituirá el backend NumPy cuando esté lista.

El trabajo avanza en tres fases: el núcleo nativo, los bindings de Python y el
autograd, y el ecosistema completo de la v5.0.0 (Transformers, cuantización,
adaptadores, trainers y soporte de hub). Consulta
[v5-notes.md](./v5-notes.md) (en inglés) para las diferencias de alto nivel.

El entrenamiento distribuido forma parte del diseño declarado, pero no se
implementa durante la v5 porque no hay hardware disponible para validar una
ejecución distribuida real. Su configuración ilustrativa se conserva en
[v5-pipelines.md](./v5-pipelines.md) (en inglés) como material de diseño.

## Instalación

NovaNN v5.0.0 aún no está publicada. La versión disponible hoy en PyPI es la
v4.0.4 estable:

```bash
pip install novann
```

Consulta [v4-notes.es.md](./v4-notes.es.md) para ver las instrucciones de
instalación, los requisitos del sistema y la solución de problemas. Cuando la
v5 esté lista se publicará como una versión nueva sin modificar la v4.0.4
existente.

## Compilación desde el código fuente

El núcleo nativo se compila con presets de CMake y los scripts auxiliares de
`scripts/`. Un ejemplo corto en Linux:

```bash
git clone --recurse-submodules https://github.com/JOSE-MDG/NovaNN.git
cd NovaNN
bash scripts/build-presets.sh cpu-test-release-linux
bash scripts/compile-presets.sh -j $(nproc) cpu-test-release-linux
bash scripts/run-tests.sh cpu-test-release-linux
```

Consulta [CONTRIBUTING.es.md](./CONTRIBUTING.es.md) para ver los requisitos
previos, las instrucciones de Windows, la nomenclatura de presets, la generación
de código, los logs de compilación y el flujo completo de contribución.
`bash scripts/build-presets.sh --help` y el resto de scripts también documentan sus
opciones.

## Contribución

Para contribuir, sigue la [Guía de contribución](./CONTRIBUTING.es.md) para la
preparación del entorno, la nomenclatura de ramas, los commits y el proceso de
pull requests. Los pull requests directos a `main` son rechazados.

## Licencia

Este proyecto está bajo la **licencia MIT**. Consulta el archivo
[LICENCE](./LICENCE) para más detalles.

## Autor y mantenedor

**Juan José**, Ingeniero de Aprendizaje Automático

- <img src="https://cdn.simpleicons.org/github/808080" alt="" width="16"> GitHub: [JOSE-MDG](https://github.com/JOSE-MDG)
- <img src="https://cdn.simpleicons.org/gmail/EA4335" alt="" width="16"> Email: [josepemlengineer@gmail.com](mailto:josepemlengineer@gmail.com)

**Sobre el proyecto:** NovaNN nació como un proyecto educativo para entender
cómo funcionan por dentro los frameworks modernos de aprendizaje profundo,
implementado desde cero. La v5 mantiene ese espíritu y lo hace crecer hasta
convertirlo en un único ecosistema para todo el ciclo de vida del modelo, desde
el preentrenamiento hasta el despliegue.

**Agradecimientos:**

- Inspirado en PyTorch y otros frameworks de aprendizaje profundo
- La comunidad open source por las herramientas y el conocimiento compartido
- Los papers de investigación que son la base de las implementaciones
