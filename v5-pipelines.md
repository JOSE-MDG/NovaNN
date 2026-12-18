# NovaNN v5: Code pipelines

> **Illustrative target API.** This document collects the target v5 code
> pipelines, one per area. The snippets are design illustrations, not a
> statement that these interfaces are already implemented. They are also not a
> single runnable script: later sections reuse names such as `model`,
> `tokenizer`, `reference_model`, `dataset`, and `train_dataset` from earlier
> sections. See [README.md](./README.md) for the project overview and concepts.
>
> Pipeline 10 is design material only. Distributed training is out of the v5
> implementation scope because there is no hardware available to test real
> distributed execution.

## Table of Contents

- [NovaNN v5: Code pipelines](#novann-v5-code-pipelines)
   - [Table of Contents](#table-of-contents)
   - [Pipeline 01: Runtime and tensors](#pipeline-01-runtime-and-tensors)
   - [Pipeline 02: Train a neural network](#pipeline-02-train-a-neural-network)
   - [Pipeline 03: Data pipeline](#pipeline-03-data-pipeline)
   - [Pipeline 04: High-level Trainer](#pipeline-04-high-level-trainer)
   - [Pipeline 05: Pretrained Transformer](#pipeline-05-pretrained-transformer)
   - [Pipeline 06: LoRA fine-tuning](#pipeline-06-lora-fine-tuning)
   - [Pipeline 07: Post-training](#pipeline-07-post-training)
   - [Pipeline 08: Quantize and evaluate](#pipeline-08-quantize-and-evaluate)
   - [Pipeline 09: Inference](#pipeline-09-inference)
   - [Pipeline 10: Multi-GPU design](#pipeline-10-multi-gpu-design)
   - [Pipeline 11: Save and load .nv](#pipeline-11-save-and-load-nv)
   - [Pipeline 12: Experiment tracking](#pipeline-12-experiment-tracking)

## Pipeline 01: Runtime and tensors

```python
import nova

# Establish the process-wide thread policy once, before constructing any
# DataLoader. None distributes the available threads automatically across
# each pool. For a manual policy, call set_num_threads once instead:
#
#   nova.set_num_threads(compute=14, autograd=4, dtloader=6)
#
nova.set_num_threads(
    compute=None,
    autograd=None,
    dtloader=None,
)
print(nova.get_thread_config())

# Inspect the execution environment.
print(nova.__version__)
print(nova.cuda.is_available())
print(nova.hip.is_available())

# Select an execution device explicitly.
device = nova.device("cuda:0")

# Create tensors with an explicit dtype and device.
features = nova.randn(
    128,
    32,
    dtype=nova.float32,
    device=device,
)

weights = nova.randn(
    32,
    16,
    dtype=nova.float32,
    device=device,
)

# Execute a tensor operation.
predictions = nova.matmul(features, weights)

print("Shape:", predictions.shape)
print("Dtype:", predictions.dtype)
print("Device:", predictions.device)
```

## Pipeline 02: Train a neural network

```python
import nova
import nova.nn as nn

from nova.optim import AdamW
from nova.utils.data import DataLoader, TensorDataset

class Classifier(nn.Module):
    def __init__(self, input_features: int, num_classes: int):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, inputs):
        return self.network(inputs)


# Prepare a small synthetic classification problem.
features = nova.randn(4096, 32)
labels = nova.randint(0, 5, (4096,))

dataset = TensorDataset(features, labels)
loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4,
)

device = nova.device("cuda:0")
model = Classifier(input_features=32, num_classes=5).to(device=device)

criterion = nn.CrossEntropyLoss()
optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

for epoch in range(10):
    model.train()
    running_loss = 0.0

    for batch_features, batch_labels in loader:
        batch_features = batch_features.to(device)
        batch_labels = batch_labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(batch_features)
        loss = criterion(logits, batch_labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch + 1}: loss={running_loss / len(loader):.4f}")
```

## Pipeline 03: Data pipeline

```python
import nova
from nova.utils.data import Dataset, DataLoader
from nova.transforms import Compose, Normalize, RandomCrop, RandomFlip

# Run after the process-wide thread setup from Pipeline 01.
nova.manual_seed(42)

# Load a dataset through a unified dataset interface.
dataset = Dataset.from_folder(
    root="./datasets/images",
    image_column="image",
    label_column="label",
)

splits = dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = splits["train"]
validation_dataset = splits["validation"]

# Random augmentation belongs to training data only.
train_transforms = Compose([
    RandomCrop(size=(224, 224)),
    RandomFlip(probability=0.5),
    Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

eval_transforms = Compose([
    Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

train_dataset = train_dataset.map(
    lambda sample: {
        **sample,
        "image": train_transforms(sample["image"]),
    }
)

validation_dataset = validation_dataset.map(
    lambda sample: {
        **sample,
        "image": eval_transforms(sample["image"]),
    }
)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
)
```

## Pipeline 04: High-level Trainer

```python
from nova.trainers import Trainer, TrainingConfig
from nova.optim import AdamW
from nova.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ProgressLogger,
)

config = TrainingConfig(
    epochs=20,
    per_device_train_batch_size=128,
    device="cuda:0",
    precision="bf16",
    gradient_accumulation_steps=1,
    gradient_clip_norm=1.0,
    validation_interval="epoch",
    seed=42,
    output_dir="./runs/image-classifier",
)

optimizer = AdamW(
    model.parameters(),
    lr=2e-4,
    weight_decay=0.01,
)

trainer = Trainer(
    model=model,
    config=config,
    optimizer=optimizer,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    callbacks=[
        ProgressLogger(),
        ModelCheckpoint(
            directory="./runs/image-classifier/checkpoints",
            save_best=True,
            monitor="eval_loss",
        ),
        EarlyStopping(
            monitor="eval_loss",
            patience=4,
        ),
    ],
)

result = trainer.train()

print("Best validation loss:", result.best_metric)
print("Checkpoint:", result.best_checkpoint)
```

## Pipeline 05: Pretrained Transformer

```python
import nova
from nova.transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "organization/model-name"

tokenizer = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=nova.bfloat16,
    device_map="auto",
)

batch = tokenizer(
    [
        "Explain how automatic differentiation works.",
        "Describe the role of GPU memory in model training.",
    ],
    padding=True,
    truncation=True,
    max_length=1024,
    return_tensors="nova",
)

batch = batch.to(model.device)

outputs = model(
    input_ids=batch.input_ids,
    attention_mask=batch.attention_mask,
    labels=batch.input_ids,
)

loss = outputs.loss
loss.backward()

print("Training loss:", loss.item())
```

## Pipeline 06: LoRA fine-tuning

```python
import nova
from nova.transformers import AutoModelForCausalLM, AutoTokenizer
from nova.peft import LoRAConfig, attach_adapter
from nova.trainers import Trainer, TrainingConfig
from nova.optim import AdamW

model_id = "organization/base-language-model"

tokenizer = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=nova.bfloat16,
    device_map="auto",
)

lora_config = LoRAConfig(
    rank=16,
    alpha=32,
    dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    trainable_bias="none",
)

model = attach_adapter(
    model,
    config=lora_config,
    adapter_name="domain-adaptation",
)

# Only adapter parameters should be optimized in this experiment.
trainable_parameters = [
    parameter
    for parameter in model.parameters()
    if parameter.requires_grad
]

optimizer = AdamW(trainable_parameters, lr=2e-4)

trainer = Trainer(
    model=model,
    config=TrainingConfig(
        epochs=3,
        per_device_train_batch_size=4,
        device="cuda",
        precision="bf16",
        output_dir="./runs/domain-adaptation",
    ),
    optimizer=optimizer,
    train_dataset=train_dataset,
)

trainer.train()

model.save_adapter(
    "./artifacts/domain-adaptation-lora",
    adapter_name="domain-adaptation",
)
```

## Pipeline 07: Post-training

### Supervised fine-tuning

```python
from nova.sft import SFTConfig, SFTTrainer

sft_config = SFTConfig(
    output_dir="./runs/assistant-sft",
    epochs=2,
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    max_sequence_length=2048,
    packing=True,
    precision="bf16",
)

sft_trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    config=sft_config,
    train_dataset=instruction_dataset,
    eval_dataset=validation_dataset,
)

sft_trainer.train()
sft_trainer.save_model("./artifacts/assistant-sft")
```

### Direct preference optimization

```python
from nova.trl import DPOConfig, DPOTrainer

# reference_model is a frozen copy of the base model used by DPO.
dpo_config = DPOConfig(
    output_dir="./runs/assistant-dpo",
    learning_rate=5e-7,
    beta=0.1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    max_prompt_length=1024,
    max_completion_length=1024,
    precision="bf16",
)

dpo_trainer = DPOTrainer(
    model=model,
    reference_model=reference_model,
    tokenizer=tokenizer,
    config=dpo_config,
    train_dataset=preference_dataset,
)

dpo_trainer.train()
```

### Reinforcement learning

```python
from nova.trl import GRPOConfig, GRPOTrainer

grpo_config = GRPOConfig(
    output_dir="./runs/assistant-grpo",
    learning_rate=1e-6,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    max_prompt_length=1024,
    max_completion_length=512,
    num_generations=8,
    precision="bf16",
)

grpo_trainer = GRPOTrainer(
    model=model,
    tokenizer=tokenizer,
    config=grpo_config,
    train_dataset=prompt_dataset,
)
grpo_trainer.train()
```

## Pipeline 08: Quantize and evaluate

```python
from nova.quant import QuantizationConfig, quantize
from nova.metrics import Perplexity, ModelSize, Latency

quantization_config = QuantizationConfig(
    format="fp8",
    scheme="per_block",
    calibration_dataset=calibration_dataset,
    calibration_samples=512,
)

quantized_model = quantize(
    model,
    config=quantization_config,
)

quantized_model.save_pretrained("./artifacts/assistant-fp8")

# Compare the original and optimized models.
benchmark_metrics = [
    Perplexity(),
    ModelSize(),
    Latency(warmup_steps=10, measurement_steps=100),
]
baseline_report = model.evaluate(
    dataset=benchmark_dataset,
    metrics=benchmark_metrics,
)
quantized_report = quantized_model.evaluate(
    dataset=benchmark_dataset,
    metrics=benchmark_metrics,
)

print("Baseline:", baseline_report)
print("Quantized:", quantized_report)
```

## Pipeline 09: Inference

```python
from nova.transformers import AutoTokenizer
from nova.inference import InferenceEngine, GenerationConfig

artifact = "./artifacts/assistant-fp8"

tokenizer = AutoTokenizer.from_pretrained(artifact)

engine = InferenceEngine.from_pretrained(
    artifact,
    device="cuda",
    dtype="auto",
    kv_cache="auto",
)

generation_config = GenerationConfig(
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.9,
    top_k=50,
    repetition_penalty=1.05,
    do_sample=True,
)

prompt = "Explain the difference between data and tensor parallelism."

inputs = tokenizer(prompt, return_tensors="nova")

result = engine.generate(
    inputs,
    config=generation_config,
)

print(tokenizer.decode(result[0], skip_special_tokens=True))
```

## Pipeline 10: Multi-GPU design

```python
from nova.distributed import DistributedConfig, Parallelism
from nova.trainers import Trainer, TrainingConfig

distributed_config = DistributedConfig(
    backend="nccl",
    parallelism=Parallelism(
        data_parallel_size=4,
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
    ),
    gradient_as_bucket_view=True,
)

trainer = Trainer(
    model=model,
    config=TrainingConfig(
        epochs=3,
        precision="bf16",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
    ),
    train_dataset=dataset,
    distributed=distributed_config,
)

trainer.train()
```

## Pipeline 11: Save and load .nv

The `.nv` format stores tensors and metadata. Model artifacts combine
configuration and weights through `save_pretrained` and related helpers.

```python
import nova
import nova.nn as nn

model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)

nova.save(model.state_dict(), "model_weights.nv")

new_model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)
new_model.load_state_dict(nova.load("model_weights.nv"))
```

## Pipeline 12: Experiment tracking

```python
from nova.experiment import Experiment
from nova.optim import AdamW
from nova.trainers import Trainer, TrainingConfig

experiment = Experiment.create(
    name="language-model-pretraining",
    project="research",
    output_dir="./experiments",
)

with experiment.start_run(
    name="baseline-bf16",
    tags=["pretraining", "baseline"],
) as run:
    run.log_parameters({
        "learning_rate": 3e-4,
        "sequence_length": 2048,
        "precision": "bf16",
        "global_batch_size": 256,
    })

    optimizer = AdamW(model.parameters(), lr=3e-4)
    trainer = Trainer(
        model=model,
        config=TrainingConfig(
            epochs=3,
            per_device_train_batch_size=8,
            precision="bf16",
            output_dir="./experiments/baseline-bf16",
        ),
        optimizer=optimizer,
        train_dataset=dataset,
    )

    result = trainer.train()

    run.log_metrics({"best_metric": result.best_metric})
    run.log_artifact("./artifacts/final-model")
```
