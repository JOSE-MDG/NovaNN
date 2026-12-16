![Banner](./images/NovaNN%20Oficial%20Banner.png)

![version](https://img.shields.io/badge/version-4.0.4-blue)
![python](https://img.shields.io/badge/python-3.12%2B-brightgreen)
![license](https://img.shields.io/badge/license-MIT-blue)
![tests](https://img.shields.io/badge/tests-pytest-orange)
![v5](https://img.shields.io/badge/v5.0.0-active%20development-orange)

# NovaNN v4

> **NovaNN v4 documentation (stable, legacy).** The docs below describe
> v4.0.4, the current stable release published on PyPI. For the v5.0.0 plan,
> see [README.md](./README.md), [v5-notes.md](./v5-notes.md), and
> [v5-pipelines.md](./v5-pipelines.md). For contribution instructions, see
> [CONTRIBUTING.md](./CONTRIBUTING.md).

## Available Languages

- [English](v4-notes.md)
- [Español](v4-notes.es.md)

## Table of Contents

- [Available Languages](#available-languages)
- [Table of Contents](#table-of-contents)
- [What is NovaNN](#what-is-novann)
- [Project Philosophy](#project-philosophy)
- [Numerical Backend](#numerical-backend)
- [Educational and Technical Goal](#educational-and-technical-goal)
- [Introduction](#introduction)
   - [Project Organization](#project-organization)
- [Quick Start](#quick-start)
   - [1. Autograd and Graphs](#1-autograd-and-graphs)
   - [2. Neural Network Training](#2-neural-network-training)
   - [3. CNN Architectures](#3-cnn-architectures)
   - [4. Freezing Layers](#4-freezing-layers)
   - [5. Differential Learning Rates](#5-differential-learning-rates)
   - [6. Model Saving and Loading](#6-model-saving-and-loading)
- [Technologies Used](#technologies-used)
- [Installation](#installation)
   - [Option 1: Install from PyPI](#option-1-install-from-pypi)
      - [Verify installation](#verify-installation)
      - [System requirements](#system-requirements)
   - [Option 2: Install from Source](#option-2-install-from-source)
      - [1. Clone the repository](#1-clone-the-repository)
      - [2. Install dependencies with uv](#2-install-dependencies-with-uv)
      - [3. Run examples](#3-run-examples)
   - [Uninstallation](#uninstallation)
   - [Troubleshooting](#troubleshooting)
      - [Python version error](#python-version-error)
      - [Module not found](#module-not-found)
      - [Dependency conflicts](#dependency-conflicts)
- [Testing](#testing)
   - [Run All Tests](#run-all-tests)
- [Contribution](#contribution)
- [License](#license)
- [Author and Maintainer](#author-and-maintainer)

## What is NovaNN

**NovaNN** is a
**[Deep Learning](https://www.ibm.com/think/topics/deep-learning)** framework
developed from scratch in **Python**, designed to build, train, and evaluate
neural networks in a modular, clear, and extensible way.

The main goal of NovaNN is not to compete with industrial frameworks, but to
**understand, implement, and demonstrate** how modern frameworks like
**[PyTorch](https://docs.pytorch.org/docs/stable/index.html)** or
**[TensorFlow](https://www.tensorflow.org/api_docs)** work internally, with
special emphasis on the architecture of **PyTorch**, which served as the main
inspiration.

NovaNN allows defining complete neural models, managing training, and
performing automatic backpropagation through a **dynamic autograd engine**,
all built explicitly without relying on an external deep learning engine.

## Project Philosophy

NovaNN was born with a clear idea:

> _Don't use the magic of existing frameworks, but build it._

Every component of the framework is designed to be **readable, traceable, and
testable**, prioritizing deep understanding of:

- How computational graphs are built
- How gradients flow during backward
- How scalable ML frameworks are structured
- How clean and extensible APIs are designed

## Numerical Backend

NovaNN uses **NumPy** as the main backend for numerical computation,
leveraging:

- Efficient vectorized operations
- Explicit tensor manipulation
- Complete control over mathematical operations

This allows focusing on the **logic of Deep Learning** (autograd, layers,
optimization, training) without overly abstracting the internal system
behavior.

## Educational and Technical Goal

NovaNN is intended for people who want to **understand how deep learning
frameworks work internally**, beyond just using them. It emphasizes:

- **Machine learning and deep learning** fundamentals
- **Mathematics** (linear algebra, calculus, optimization)
- **Autograd and backpropagation**
- **System design and software architecture**
- **Unit testing and numerical validation**
- **Modular and extensible design**
- **Data preprocessing and model training**

It is an advanced learning tool and a technical demonstration, not a
replacement for production frameworks such as PyTorch or TensorFlow.

## Introduction

**NovaNN** adopts a **modular organization** inspired by modern deep learning
frameworks, with responsibilities separated between data, models, training,
and utilities.

### Project Organization

- **`examples/`**: runnable scripts covering binary classification,
  multiclass classification, regression, and convolutional networks.
- **[`nova/`](./nova/README.md)**: the complete core of the framework,
  including tensors, the autograd engine, mathematical operations, neural
  network modules, optimizers, metrics, serialization, and internal
  utilities. Each submodule has its own documentation.
- **[`benchmarks/`](./benchmarks/README.md)**: scripts for evaluating
  NovaNN's performance and comparing it with other frameworks, mainly
  PyTorch. They cover elementary operations and reductions, autograd cost,
  small-model CPU training, memory usage, and computational overhead. The
  directory is not part of the framework runtime and is intended for
  performance analysis, technical validation, and comparative studies.

## Quick Start

Build and train models with a syntax you already know. NovaNN looks like
PyTorch, but runs on its own engine.

### 1. Autograd and Graphs

Experiment with NovaNN's automatic differentiation engine. Create tensors,
perform operations, and observe how gradients flow.

```python
import nova
import nova.nn as nn

# Create tensors with gradient tracking
x = nova.tensor([[0.5, -0.2]], requires_grad=True)
w = nova.tensor([[1.0], [0.5]], requires_grad=True)
b = nova.tensor([0.1], requires_grad=True)

# Manual forward pass
y = x @ w + b
loss = (y ** 2).sum()

# Automatic backward pass
loss.backward()

print(f"Loss: {loss.item()}")          # Loss: 0.25
print(f"Gradient of x: {x.grad}")    # Automatically calculated gradients
print(f"Gradient of w: {w.grad}")
print(f"Gradient of b: {b.grad}")

# Or using nn.Module layers
model = nn.Linear(2, 1)
output = model(x)
output.backward()
```

### 2. Neural Network Training

Train a simple binary classifier with all the framework's functionalities.

```python
import nova
import nova.nn as nn
import nova.optim as optim
from nova.nn import functional as F

# Define the model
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

# Create model and optimizer
model = BinaryClassifier()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.BCELoss()

# Example data
X_train = nova.randn(100, 10)  # 100 samples, 10 features
y_train = nova.randint(0, 2, (100, 1))

# Training loop
for epoch in range(50):
    # Forward pass
    predictions = model(X_train)
    loss = criterion(predictions, y_train)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/50, Loss: {loss.item():.4f}")
```

### 3. CNN Architectures

NovaNN supports complex modules like 2D convolutions, batch normalization,
and lazy layers.

```python
import nova
import nova.nn as nn
import nova.nn.functional as F

class ConvNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # Convolutional block 1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32, momentum=0.1)

        # Convolutional block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64, momentum=0.1)

        # Convolutional block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128, momentum=0.1)

        self.pool = nn.MaxPool2d(2, 2)

        # Fully connected layers (lazy to automatically infer dimensions)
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

# Create model and process images
model = ConvNet(num_classes=10)
batch_images = nova.rand(8, 3, 32, 32)  # Batch of 8 RGB 32x32 images
logits = model(batch_images)

print(f"Output: {logits.shape}")  # Shape: (8, 10)
```

### 4. Freezing Layers

Freeze a backbone's parameters so only a new classification head is trained.
The example initializes the backbone randomly; in a real transfer-learning
workflow, load pretrained weights into the backbone before freezing it.

```python
import nova
import nova.nn as nn
import nova.optim as optim
from nova.nn import functional as F

# Illustrative backbone; load pretrained weights here in a real workflow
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

# Complete model with a frozen backbone
class TransferLearningModel(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = FeatureExtractor()

        # New classification head (trainable)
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

# Create model
model = TransferLearningModel(num_classes=5)

# Freeze feature extractor layers
for param in model.backbone.parameters():
    param.requires_grad = False

# Only train the classifier
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.001
)

# Verify which parameters are trainable
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable parameters: {trainable}/{total}")
```

### 5. Differential Learning Rates

Use different learning rates for earlier layers and a new output head. The
layers are initialized from scratch here for brevity; in a fine-tuning
workflow, they would start from loaded weights.

```python
import nova
import nova.nn as nn
import nova.optim as optim
from nova.nn import functional as F

class FineTuneModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Earlier layers
        self.base_layers = nn.Sequential(
            nn.Linear(100, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # Middle layers
        self.mid_layers = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU()
        )

        # Classification head (new)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        x = self.base_layers(x)
        x = self.mid_layers(x)
        x = self.head(x)
        return x

model = FineTuneModel()

# Configure differential learning rates per layer group
optimizer = optim.Adam([
    {'params': list(model.base_layers.parameters()), 'lr': 1e-5},  # low
    {'params': list(model.mid_layers.parameters()), 'lr': 1e-4},  # mid
    {'params': list(model.head.parameters()), 'lr': 1e-3},  # high
])

# Example data
X = nova.randn(32, 100)
y = nova.randint(0, 10, (32,))

# Training
for epoch in range(100):
    logits = model(X)
    loss = F.cross_entropy(logits, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")
```

### 6. Model Saving and Loading

Serialize your trained models to reuse them later.

```python
import nova
import nova.nn as nn

# Train model
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
)

# Save complete model
nova.save(model, 'model.pt')

# Save only parameters (state_dict)
nova.save(model.state_dict(), 'model_weights.pt')

# Load complete model
loaded_model = nova.load('model.pt')

# Load only parameters into a new model
new_model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
)
new_model.load_state_dict(nova.load('model_weights.pt'))
```

## Technologies Used

The v4 package is built with Python and the dependencies declared in
`pyproject.toml`:

- **Language**: Python >= 3.12, < 4.0.0
- **Dependency management**: `uv` with `uv.lock`
- **Runtime libraries**:
   - `numpy`: numerical operations and multidimensional arrays
   - `pandas`: tabular data handling and analysis
   - `matplotlib`: plots and result visualization
   - `scikit-learn`: classical machine learning utilities
   - `pyarrow`: efficient DataFrame backend
   - `pyyaml`: YAML file handling
   - `requests`: HTTP requests
   - `openpyxl`: Excel file support
   - `tqdm`: progress bars
   - `jinja2`: template rendering
   - `typer`: command-line interfaces
- **Development tools** (the `dev` dependency group):
   - `pytest`: unit testing
   - `pytest-cov`: test coverage
   - `ruff`: linting and formatting
- **Benchmark dependencies** (the `benchmark` dependency group):
   - `torch`
   - `torchvision`

## Installation

NovaNN v4.0.4 is available on [PyPI](https://pypi.org/).

### Option 1: Install from PyPI

This is the recommended option for most users:

```bash
pip install novann
```

#### Verify installation

```python
import nova
print(nova.__version__)  # Should display: 4.0.4
```

#### System requirements

- **Python**: >= 3.12, < 4.0.0
- **Operating system**: Windows, Linux, macOS

### Option 2: Install from Source

Use [uv](https://docs.astral.sh/uv/) to manage the Python environment. The
repository also contains the in-development v5 native core; the v4 Python
package lives in `nova/`.

#### 1. Clone the repository

```bash
git clone https://github.com/JOSE-MDG/NovaNN.git
cd NovaNN
```

#### 2. Install dependencies with uv

```bash
uv sync --frozen
```

This creates `.venv` and installs the runtime and development dependencies
from `uv.lock`. To include benchmark dependencies, run
`uv sync --frozen --group benchmark` instead.

#### 3. Run examples

Use `uv run` to execute commands inside the project environment:

```bash
uv run python examples/binary_classification.py
uv run python examples/multiclass_classification.py
uv run python examples/conv_example.py
uv run python examples/regression.py
```

If you installed NovaNN from PyPI, write and run your own scripts with
`python my_neural_network.py`.

### Uninstallation

```bash
# If installed from PyPI with pip
pip uninstall novann

# If installed from source with uv
rm -rf .venv
```

On Windows PowerShell, remove the environment with
`Remove-Item -Recurse -Force .venv`.

### Troubleshooting

#### Python version error

If you see "Python version not compatible", NovaNN requires Python
`>= 3.12, < 4.0.0`. Check your version:

```bash
python --version
```

If you use `uv`, create the environment with a supported interpreter, for
example `uv venv --python 3.12`.

#### Module not found

If you see "Module nova not found" and installed from source, run commands
through `uv run` or activate `.venv` first. If installed from PyPI, make sure
you are using the Python environment where NovaNN was installed.

#### Dependency conflicts

If you have NumPy or dependency conflicts, try:

```bash
pip install --upgrade pip
pip install novann --no-cache-dir
```

## Testing

The [`tests/`](./tests/) directory contains the pytest suite for the v4
package. See [Unit Tests](./tests/README.md) for details.

### Run All Tests

```bash
# All tests
uv run --frozen pytest -q tests

# Verbose tests
uv run --frozen pytest -q tests -v

# Tests with coverage
uv run --frozen pytest -q tests --cov

# Tests with an HTML coverage report
uv run --frozen pytest -q tests --cov --cov-report=html
```

## Contribution

See the [Contribution Guide](./CONTRIBUTING.md) for how to contribute to
**NovaNN**.

## License

This project is under the **MIT License**. See the [LICENCE](./LICENCE) file
for more details.

The license allows use, copying, modification, distribution, and commercial
use, provided the original copyright notice is included. The software is
provided without warranty, and the authors are not responsible for damages.

## Author and Maintainer

**Juan José**, Machine Learning Engineer

- GitHub: [https://github.com/JOSE-MDG](https://github.com/JOSE-MDG)
- Email: josepemlengineer@gmail.com

**About the project:** NovaNN began as an educational project to understand
how modern deep learning frameworks work internally. v4 is the stable
NumPy-based release; v5 continues that goal while expanding into a full
model-lifecycle ecosystem.

**Acknowledgments:**

- Inspired by PyTorch and other deep learning frameworks
- Open source community for shared tools and knowledge
- Research papers that form the basis of implementations
