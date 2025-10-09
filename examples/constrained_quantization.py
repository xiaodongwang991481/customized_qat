"""
Quantization example with precise control over which MNIST samples influence scale
estimation, QAT tuning, and evaluation.

Workflow:
    1. (Optional) fine-tune a ResNet18 on a small subset of MNIST.
    2. Prepare the model for QAT and run explicit passes over a chosen subset to
       determine quantization scales.
    3. Perform QAT on another subset while respecting the locked scales.
    4. Convert to a quantized model and evaluate on a held-out subset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms
from torch.ao.quantization import fuse_modules
from torch.backends import quantized as tq

from customized_qat import (
    ConvNodeConstraint,
    NodeConstraint,
    QuantizationConstraintSet,
    TensorConstraint,
    convert_qat_model_with_constraints,
    prepare_model_for_constrained_qat,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Size of the subsets used at each stage.
PRETRAIN_SUBSET_SIZE = 100
SCALE_SUBSET_SIZE = 100
QAT_SUBSET_SIZE = 100
EVAL_SUBSET_SIZE = 100


def load_resnet18_for_mnist(checkpoint: Optional[Path] = None) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.eval()
    fuse_resnet_modules(model)

    if checkpoint is not None and checkpoint.exists():
        state_dict = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state_dict)
        print(f"Loaded pretrained MNIST weights from {checkpoint}")

    return model


def fuse_resnet_modules(model: nn.Module) -> None:
    fuse_modules(model, ["conv1", "bn1", "relu"], inplace=True)
    for layer_name in ["layer1", "layer2", "layer3", "layer4"]:
        layer = getattr(model, layer_name)
        for block_idx, block in enumerate(layer):
            base = f"{layer_name}.{block_idx}"
            fuse_modules(model, [f"{base}.conv1", f"{base}.bn1", f"{base}.relu"], inplace=True)
            fuse_modules(model, [f"{base}.conv2", f"{base}.bn2"], inplace=True)
            if hasattr(block, "downsample") and block.downsample:
                fuse_modules(model, [f"{base}.downsample.0", f"{base}.downsample.1"], inplace=True)


def build_mnist_datasets(root: Path) -> tuple[Dataset, Dataset]:
    transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
        ]
    )
    train_dataset = datasets.MNIST(str(root), train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(str(root), train=False, download=True, transform=transform)
    return train_dataset, test_dataset


def make_subset_loader(
    dataset: Dataset,
    size: int,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[: size].tolist()
    subset = Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )


def fit_float_model(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    epochs: int = 1,
    lr: float = 1e-3,
) -> None:
    model.to(DEVICE)
    model.train()

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        for images, labels in dataloader:
            images = images.to(DEVICE)
            targets = F.one_hot(labels, num_classes=10).float().to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        print(f"[Pretrain] Epoch {epoch + 1}, loss={loss.item():.4f}")

    model.eval()
    model.cpu()


def build_constraints() -> QuantizationConstraintSet:
    conv_constraint = ConvNodeConstraint()
    conv_constraint.updateActivationConstraint(outputs=[TensorConstraint(max_scale=0.25)])

    classifier_constraint = NodeConstraint()
    classifier_constraint.updateActivationConstraint(outputs=[TensorConstraint(step=1e-3)])

    return QuantizationConstraintSet(
        default_tensor_constraint=TensorConstraint(
            power_of_two=True,
            symmetric=True,
            min_scale=1e-4,
            max_scale=1.0,
        ),
        tensor_constraint_by_node_type={
            nn.Conv2d: {
                "inputs": [],
                "weights": [
                    TensorConstraint(
                        power_of_two=True,
                        min_scale=1e-4,
                        max_scale=1.0,
                    )
                ],
                "outputs": [],
            }
        },
        tensor_constraint_by_node_name={
            "fc": {
                "inputs": [],
                "weights": [],
                "outputs": [TensorConstraint(step=1e-3)],
            }
        },
        node_constraint_by_node_type={nn.Conv2d: conv_constraint},
        node_constraint_by_node_name={"fc": classifier_constraint},
    )


def run_scale_collection(model: nn.Module, dataloader: DataLoader) -> None:
    model.eval()
    device = next(model.parameters(), torch.zeros(1)).device
    with torch.inference_mode():
        for images, _ in dataloader:
            images = images.to(device)
            model(images)


def run_qat_training(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    epochs: int = 1,
    lr: float = 5e-4,
) -> None:
    model.train()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    device = next(model.parameters(), torch.zeros(1)).device

    for epoch in range(epochs):
        for images, labels in dataloader:
            images = images.to(device)
            targets = F.one_hot(labels, num_classes=10).float()
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        print(f"[QAT] Epoch {epoch + 1}, loss={loss.item():.4f}")


def evaluate_quantized(model: nn.Module, dataloader: DataLoader) -> float:
    model.eval()
    device = torch.device("cpu")
    model.to(device)
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            predicted = logits.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.numel()
    return 100.0 * correct / max(total, 1)


def configure_quantized_backend() -> str:
    supported = tq.supported_engines
    if not supported:
        raise RuntimeError("No quantized backend available. Ensure PyTorch was built with QNNPACK or FBGEMM.")
    preferred_order = ("fbgemm", "qnnpack")
    for backend in preferred_order:
        if backend in supported:
            tq.engine = backend
            print(f"Using quantized backend: {backend}")
            return backend
    # Fall back to the first supported engine.
    tq.engine = supported[0]
    print(f"Using quantized backend: {supported[0]}")
    return supported[0]


def main(
    *,
    subset_sizes: Sequence[int] = (
        PRETRAIN_SUBSET_SIZE,
        SCALE_SUBSET_SIZE,
        QAT_SUBSET_SIZE,
        EVAL_SUBSET_SIZE,
    ),
) -> None:
    pretrain_size, scale_size, qat_size, eval_size = subset_sizes

    # Ensure we have a working quantized backend before preparing the model.
    backend = configure_quantized_backend()

    data_root = Path("./data")
    train_dataset, test_dataset = build_mnist_datasets(data_root)

    train_loader_pretrain = make_subset_loader(
        train_dataset, pretrain_size, batch_size=32, shuffle=True, seed=0
    )
    train_loader_scale = make_subset_loader(
        train_dataset, scale_size, batch_size=32, shuffle=False, seed=1
    )
    train_loader_qat = make_subset_loader(
        train_dataset, qat_size, batch_size=32, shuffle=True, seed=2
    )
    test_loader_eval = make_subset_loader(
        test_dataset, eval_size, batch_size=64, shuffle=False, seed=3
    )

    checkpoint_path = Path("./resnet18_mnist.pth")
    model = load_resnet18_for_mnist(checkpoint_path)
    model.train()

    if not checkpoint_path.exists() and pretrain_size > 0:
        print("Fine-tuning the base model on a subset of MNIST...")
        fit_float_model(model, train_loader_pretrain, epochs=1)
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Saved fine-tuned weights to {checkpoint_path}")

    example_images, _ = next(
        iter(make_subset_loader(train_dataset, 1, batch_size=1, shuffle=False, seed=42))
    )
    constraints = build_constraints()
    prepared = prepare_model_for_constrained_qat(
        model,
        example_images,
        constraints=constraints,
        constraint_application_order="top_down",
        backend=backend,
    )

    print(f"Collecting scales using {scale_size} training samples...")
    run_scale_collection(prepared, train_loader_scale)

    print(f"Running QAT on {qat_size} training samples...")
    run_qat_training(prepared, train_loader_qat, epochs=1)

    quantized = convert_qat_model_with_constraints(
        prepared,
        constraints=constraints,
        constraint_application_order="top_down",
    )

    constraints.updateConstraints(order="top_down")

    quantized.to(torch.device("cpu"))
    accuracy = evaluate_quantized(quantized, test_loader_eval)
    print(f"Quantized model accuracy on MNIST subset: {accuracy:.2f}%")


if __name__ == "__main__":
    main()
