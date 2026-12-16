![Banner](./images/NovaNN%20Oficial%20Banner.png)

![version](https://img.shields.io/badge/version-4.0.4-blue)
![python](https://img.shields.io/badge/python-3.12%2B-brightgreen)
![license](https://img.shields.io/badge/license-MIT-blue)
![tests](https://img.shields.io/badge/tests-pytest-orange)
![v5](https://img.shields.io/badge/v5.0.0-desarrollo%20activo-orange)

# NovaNN v4

> **Documentación de NovaNN v4 (estable, heredada).** Este documento describe
> la v4.0.4, la versión estable actual publicada en PyPI. Para el plan de la
> v5.0.0, consulta [README.es.md](./README.es.md), [v5-notes.md](./v5-notes.md)
> y [v5-pipelines.md](./v5-pipelines.md) (en inglés). Para contribuir, consulta
> [CONTRIBUTING.es.md](./CONTRIBUTING.es.md).

## Idiomas disponibles

- [English](v4-notes.md)
- [Español](v4-notes.es.md)

## Tabla de contenidos

- [Idiomas disponibles](#idiomas-disponibles)
- [Tabla de contenidos](#tabla-de-contenidos)
- [Qué es NovaNN](#qué-es-novann)
- [Filosofía del proyecto](#filosofía-del-proyecto)
- [Backend numérico](#backend-numérico)
- [Objetivo educativo y técnico](#objetivo-educativo-y-técnico)
- [Introducción](#introducción)
   - [Organización del proyecto](#organización-del-proyecto)
- [Inicio rápido](#inicio-rápido)
   - [1. Autograd y grafos](#1-autograd-y-grafos)
   - [2. Entrenamiento de red neuronal](#2-entrenamiento-de-red-neuronal)
   - [3. Arquitecturas CNN](#3-arquitecturas-cnn)
   - [4. Congelar capas](#4-congelar-capas)
   - [5. Ajuste fino diferenciado](#5-ajuste-fino-diferenciado)
   - [6. Guardado y carga de modelos](#6-guardado-y-carga-de-modelos)
- [Tecnologías utilizadas](#tecnologías-utilizadas)
- [Instalación](#instalación)
   - [Opción 1: Instalar desde PyPI](#opción-1-instalar-desde-pypi)
      - [Verificar la instalación](#verificar-la-instalación)
      - [Requisitos del sistema](#requisitos-del-sistema)
   - [Opción 2: Desde el código fuente](#opción-2-desde-el-código-fuente)
      - [1. Clonar el repositorio](#1-clonar-el-repositorio)
      - [2. Instalar dependencias](#2-instalar-dependencias)
      - [3. Ejecutar ejemplos](#3-ejecutar-ejemplos)
   - [Desinstalación](#desinstalación)
   - [Solución de problemas](#solución-de-problemas)
      - [Error de versión de Python](#error-de-versión-de-python)
      - [Módulo no encontrado](#módulo-no-encontrado)
      - [Conflictos de dependencias](#conflictos-de-dependencias)
- [Testing](#testing)
   - [Ejecutar todos los tests](#ejecutar-todos-los-tests)
- [Contribución](#contribución)
- [Licencia](#licencia)
- [Autor y Mantenedor](#autor-y-mantenedor)

## Qué es NovaNN

**NovaNN** es un framework de
**[aprendizaje profundo](https://www.ibm.com/think/topics/deep-learning)**
desarrollado desde cero en **Python**, diseñado para construir, entrenar y
evaluar redes neuronales de forma modular, clara y extensible.

El objetivo principal de NovaNN no es competir con frameworks industriales,
sino **entender, implementar y demostrar** cómo funcionan internamente
frameworks modernos como
**[PyTorch](https://docs.pytorch.org/docs/stable/index.html)** o
**[TensorFlow](https://www.tensorflow.org/api_docs)**, poniendo especial
énfasis en la arquitectura de **PyTorch**, que sirvió como inspiración
principal.

NovaNN permite definir modelos neuronales completos, gestionar el
entrenamiento y realizar backpropagation automático mediante un **motor de
autograd dinámico**, construido explícitamente sin depender de un motor
externo de aprendizaje profundo.

## Filosofía del proyecto

NovaNN nace con una idea clara:

> _No usar la magia de los frameworks existentes, sino construirla._

Cada componente del framework está diseñado para ser **legible, trazable y
testeable**, priorizando la comprensión profunda de:

- Cómo se construyen los grafos computacionales
- Cómo fluye el gradiente durante el backward
- Cómo se estructuran frameworks escalables de ML
- Cómo se diseñan APIs limpias y extensibles

## Backend numérico

NovaNN utiliza **NumPy** como backend principal para el cálculo numérico,
aprovechando:

- Operaciones vectorizadas eficientes
- Manipulación explícita de tensores
- Control total sobre las operaciones matemáticas

Esto permite centrarse en la **lógica del aprendizaje profundo** (autograd,
capas, optimización, entrenamiento) sin abstraer en exceso el comportamiento
interno del sistema.

## Objetivo educativo y técnico

NovaNN está pensado para personas que quieran **entender cómo funcionan
internamente los frameworks de aprendizaje profundo**, más allá de
utilizarlos. Se centra en:

- Fundamentos de **machine learning y aprendizaje profundo**
- **Matemáticas** (álgebra lineal, cálculo, optimización)
- **Autograd y backpropagation**
- **Diseño de sistemas y arquitectura de software**
- **Testing unitario y validación numérica**
- **Diseño modular y extensible**
- **Preprocesamiento de datos y entrenamiento de modelos**

Es una herramienta de aprendizaje avanzada y una demostración técnica, no un
sustituto de frameworks de producción como PyTorch o TensorFlow.

## Introducción

**NovaNN** adopta una **organización modular** inspirada en frameworks
modernos de aprendizaje profundo, con responsabilidades separadas entre
datos, modelos, entrenamiento y utilidades.

### Organización del proyecto

- **`examples/`**: scripts ejecutables que cubren clasificación binaria,
  clasificación multiclase, regresión y redes convolucionales.
- **[`nova/`](./nova/README.es.md)**: el núcleo completo del framework, con
  tensores, motor de autograd, operaciones matemáticas, módulos de redes
  neuronales, optimizadores, métricas, serialización y utilidades internas.
  Cada submódulo tiene su propia documentación.
- **[`benchmarks/`](./benchmarks/README.es.md)**: scripts para evaluar el
  rendimiento de NovaNN y compararlo con otros frameworks, principalmente
  PyTorch. Cubren operaciones elementales y reducciones, coste del autograd,
  entrenamiento en CPU de modelos pequeños, uso de memoria y sobrecoste
  computacional. El directorio no forma parte del entorno de ejecución del
  framework y está destinado al análisis de rendimiento, la validación técnica
  y los estudios comparativos.

## Inicio rápido

Construye y entrena modelos con una sintaxis que ya conoces. NovaNN se parece
a PyTorch, pero se ejecuta en su propio motor.

### 1. Autograd y grafos

Experimenta con el motor de diferenciación automática de NovaNN. Crea
tensores, realiza operaciones y observa cómo fluyen los gradientes.

```python
import nova
import nova.nn as nn

# Crear tensores con seguimiento de gradientes
x = nova.tensor([[0.5, -0.2]], requires_grad=True)
w = nova.tensor([[1.0], [0.5]], requires_grad=True)
b = nova.tensor([0.1], requires_grad=True)

# Forward pass manual
y = x @ w + b
loss = (y ** 2).sum()

# Backward pass automático
loss.backward()

print(f"Loss: {loss.item()}")         # Loss: 0.25
print(f"Gradiente de x: {x.grad}")    # Gradientes calculados automáticamente
print(f"Gradiente de w: {w.grad}")
print(f"Gradiente de b: {b.grad}")

# O usando capas nn.Module
model = nn.Linear(2, 1)
output = model(x)
output.backward()
```

### 2. Entrenamiento de red neuronal

Entrena un clasificador binario simple con todas las utilidades del
framework.

```python
import nova
import nova.nn as nn
import nova.optim as optim
from nova.nn import functional as F

# Definir el modelo
class BinaryClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = F.sigmoid(self.fc3(x))
        return x

# Crear modelo y optimizador
model = BinaryClassifier()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.BCELoss()

# Datos de ejemplo
X_train = nova.randn(100, 10)  # 100 muestras, 10 características
y_train = nova.randint(0, 2, (100, 1))

# Loop de entrenamiento
for epoch in range(50):
    # Forward pass
    predictions = model(X_train)
    loss = criterion(predictions, y_train)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Época {epoch+1}/50, Loss: {loss.item():.4f}")
```

### 3. Arquitecturas CNN

NovaNN admite módulos complejos como convoluciones 2D, normalización por
lotes y capas diferidas (lazy).

```python
import nova
import nova.nn as nn
import nova.nn.functional as F

class ConvNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # Bloque convolucional 1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32, momentum=0.1)

        # Bloque convolucional 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64, momentum=0.1)

        # Bloque convolucional 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128, momentum=0.1)

        self.pool = nn.MaxPool2d(2, 2)

        # Capas fully connected (lazy para inferir dimensiones automáticamente)
        self.fc1 = nn.LazyLinear(256, bias=False)
        self.bn4 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, num_classes)

        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # Feature extraction
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 32x32 -> 16x16
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 16x16 -> 8x8
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # 8x8 -> 4x4

        # Flatten
        x = x.view(x.size(0), -1)

        # Classification head
        x = F.relu(self.bn4(self.fc1(x)))
        x = self.dropout(x)
        x = self.fc2(x)

        return x

# Crear modelo y procesar imágenes
model = ConvNet(num_classes=10)
batch_images = nova.rand(8, 3, 32, 32)  # Batch de 8 imágenes RGB 32x32
logits = model(batch_images)

print(f"Salida: {logits.shape}")  # Shape: (8, 10)
```

### 4. Congelar capas

Congela los parámetros de un backbone para entrenar solo una nueva cabeza de
clasificación. El ejemplo inicializa el backbone de forma aleatoria; en un
flujo real de transfer learning, carga pesos preentrenados en el backbone
antes de congelarlo.

```python
import nova
import nova.nn as nn
import nova.optim as optim
from nova.nn import functional as F

# Backbone ilustrativo; en un flujo real carga aquí pesos preentrenados
class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        return x

# Modelo completo con backbone congelado
class TransferLearningModel(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = FeatureExtractor()

        # Nueva cabeza de clasificación (entrenable)
        self.classifier = nn.Sequential(
            nn.LazyLinear(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Crear modelo
model = TransferLearningModel(num_classes=5)

# Congelar las capas del backbone
for param in model.backbone.parameters():
    param.requires_grad = False

# Solo entrenar el clasificador
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.001
)

# Verificar qué parámetros son entrenables
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Parámetros entrenables: {trainable}/{total}")
```

### 5. Ajuste fino diferenciado

Usa tasas de aprendizaje distintas para las capas iniciales y una nueva
cabeza de salida. Aquí las capas se inicializan desde cero por brevedad; en
un flujo de fine-tuning partirían de pesos cargados.

```python
import nova
import nova.nn as nn
import nova.optim as optim
from nova.nn import functional as F

class FineTuneModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Capas iniciales
        self.base_layers = nn.Sequential(
            nn.Linear(100, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # Capas intermedias
        self.mid_layers = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU()
        )

        # Cabeza de clasificación (nueva)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        x = self.base_layers(x)
        x = self.mid_layers(x)
        x = self.head(x)
        return x

model = FineTuneModel()

# Configurar learning rates diferenciados por grupo de capas
optimizer = optim.Adam([
    {'params': list(model.base_layers.parameters()), 'lr': 1e-5},  # bajo
    {'params': list(model.mid_layers.parameters()), 'lr': 1e-4},  # medio
    {'params': list(model.head.parameters()), 'lr': 1e-3},  # alto
])

# Datos de ejemplo
X = nova.randn(32, 100)
y = nova.randint(0, 10, (32,))

# Entrenamiento
for epoch in range(100):
    logits = model(X)
    loss = F.cross_entropy(logits, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Época {epoch+1}: Loss = {loss.item():.4f}")
```

### 6. Guardado y carga de modelos

Serializa tus modelos entrenados para reutilizarlos más tarde.

```python
import nova
import nova.nn as nn

# Entrenar modelo
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
)

# Guardar modelo completo
nova.save(model, 'model.pt')

# Guardar solo los parámetros (state_dict)
nova.save(model.state_dict(), 'model_weights.pt')

# Cargar modelo completo
loaded_model = nova.load('model.pt')

# Cargar solo parámetros en un modelo nuevo
new_model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
)
new_model.load_state_dict(nova.load('model_weights.pt'))
```

## Tecnologías utilizadas

El paquete v4 está construido con Python y las dependencias declaradas en
`pyproject.toml`:

- **Lenguaje**: Python >= 3.12, < 4.0.0
- **Gestión de dependencias**: `uv` con `uv.lock`
- **Librerías de ejecución**:
   - `numpy`: operaciones numéricas y arrays multidimensionales
   - `pandas`: manejo y análisis de datos tabulares
   - `matplotlib`: visualización de gráficos y resultados
   - `scikit-learn`: utilidades de machine learning clásico
   - `pyarrow`: backend eficiente para DataFrames
   - `pyyaml`: manejo de archivos YAML
   - `requests`: peticiones HTTP
   - `openpyxl`: soporte para archivos Excel
   - `tqdm`: barras de progreso
   - `jinja2`: renderizado de plantillas
   - `typer`: interfaces de línea de comandos
- **Herramientas de desarrollo** (grupo de dependencias `dev`):
   - `pytest`: tests unitarios
   - `pytest-cov`: cobertura de tests
   - `ruff`: linting y formateo
- **Dependencias de benchmarks** (grupo de dependencias `benchmark`):
   - `torch`
   - `torchvision`

## Instalación

NovaNN v4.0.4 está disponible en [PyPI](https://pypi.org/).

### Opción 1: Instalar desde PyPI

Esta es la opción recomendada para la mayoría de usuarios:

```bash
pip install novann
```

#### Verificar la instalación

```python
import nova
print(nova.__version__)  # Debería mostrar: 4.0.4
```

#### Requisitos del sistema

- **Python**: >= 3.12, < 4.0.0
- **Sistema operativo**: Windows, Linux, macOS

### Opción 2: Desde el código fuente

Usa [uv](https://docs.astral.sh/uv/) para gestionar el entorno de Python. El
repositorio también contiene el núcleo nativo de la v5 en desarrollo; el
paquete Python de la v4 está en `nova/`.

#### 1. Clonar el repositorio

```bash
git clone https://github.com/JOSE-MDG/NovaNN.git
cd NovaNN
```

#### 2. Instalar dependencias

```bash
uv sync --frozen
```

Esto crea `.venv` e instala las dependencias de ejecución y desarrollo desde
`uv.lock`. Para incluir las dependencias de benchmarks, ejecuta
`uv sync --frozen --group benchmark`.

#### 3. Ejecutar ejemplos

Usa `uv run` para ejecutar comandos dentro del entorno del proyecto:

```bash
uv run python examples/binary_classification.py
uv run python examples/multiclass_classification.py
uv run python examples/conv_example.py
uv run python examples/regression.py
```

Si instalaste NovaNN desde PyPI, crea y ejecuta tus propios scripts con
`python mi_red_neuronal.py`.

### Desinstalación

```bash
# Si se instaló desde PyPI con pip
pip uninstall novann

# Si se instaló desde el código fuente con uv
rm -rf .venv
```

En Windows PowerShell, elimina el entorno con
`Remove-Item -Recurse -Force .venv`.

### Solución de problemas

#### Error de versión de Python

Si aparece "Python version not compatible", NovaNN requiere Python
`>= 3.12, < 4.0.0`. Verifica tu versión:

```bash
python --version
```

Si usas `uv`, crea el entorno con un intérprete compatible, por ejemplo
`uv venv --python 3.12`.

#### Módulo no encontrado

Si aparece "Module nova not found" y instalaste desde el código fuente,
ejecuta los comandos con `uv run` o activa `.venv` primero. Si instalaste
desde PyPI, asegúrate de usar el entorno de Python donde se instaló NovaNN.

#### Conflictos de dependencias

Si tienes conflictos con NumPy u otras dependencias, intenta:

```bash
pip install --upgrade pip
pip install novann --no-cache-dir
```

## Testing

El directorio [`tests/`](./tests/) contiene la suite de pytest del paquete
v4. Consulta [Tests unitarios](./tests/README.es.md) para más detalles.

### Ejecutar todos los tests

```bash
# Todos los tests
uv run --frozen pytest -q tests

# Tests con salida detallada
uv run --frozen pytest -q tests -v

# Tests con cobertura
uv run --frozen pytest -q tests --cov

# Tests con informe HTML de cobertura
uv run --frozen pytest -q tests --cov --cov-report=html
```

## Contribución

Consulta la [Guía de contribución](./CONTRIBUTING.es.md) para saber cómo
contribuir a **NovaNN**.

## Licencia

Este proyecto está bajo la **Licencia MIT**. Consulta el archivo
[LICENCE](./LICENCE) para más detalles.

La licencia permite usar, copiar, modificar, distribuir y hacer uso comercial
del proyecto, siempre que se incluya el aviso de copyright original. El
software se proporciona sin garantía y los autores no son responsables de
daños.

## Autor y Mantenedor

**Juan José**, Ingeniero de Machine Learning

- GitHub: [https://github.com/JOSE-MDG](https://github.com/JOSE-MDG)
- Email: josepemlengineer@gmail.com

**Sobre el proyecto:** NovaNN nació como un proyecto educativo para entender
cómo funcionan por dentro los frameworks modernos de aprendizaje profundo. La
v4 es la versión estable basada en NumPy; la v5 continúa ese objetivo y lo
amplía hasta un ecosistema completo para el ciclo de vida del modelo.

**Agradecimientos:**

- Inspirado en PyTorch y otros frameworks de aprendizaje profundo
- Comunidad de open source por herramientas y conocimientos compartidos
- Papers de investigación que fundamentan las implementaciones
