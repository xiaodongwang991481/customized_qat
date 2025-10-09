"""
ResNet18 MNIST Example for Customized QAT

This example demonstrates the complete QAT workflow with EXPLICIT loops in main().
All loops are written directly in main() to show exactly what's happening.

The QAT API ONLY handles:
- Quantization parameter setup
- Constraint enforcement

Everything else (training, evaluation, data loading) is user's responsibility.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import argparse
import os

# Import customized_qat
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from customized_qat import (
    TensorConstraint,
    ConvNodeConstraint,
    AddNodeConstraint,
    ModelConstraint,
    QuantizationEngine,
)


class BasicBlock(nn.Module):
    """Basic ResNet block for ResNet18."""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet18(nn.Module):
    """ResNet18 for MNIST (28x28 images, 10 classes)."""

    def __init__(self, num_classes=10):
        super(ResNet18, self).__init__()
        self.in_channels = 64

        # MNIST is 28x28, so we use smaller initial conv
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # ResNet layers
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def main(args):
    # =================================================================
    # Setup
    # =================================================================
    device = torch.device('cuda' if torch.cuda.is_available() and args.use_cuda else 'cpu')
    print(f"Using device: {device}")

    # Prepare MNIST data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST(args.data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(args.data_dir, train=False, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Create model
    model = ResNet18(num_classes=10)
    criterion = nn.CrossEntropyLoss()

    # =================================================================
    # Float Model Training (Optional)
    # =================================================================
    if args.train_float:
        print("\n" + "="*70)
        print("TRAINING FLOAT MODEL")
        print("="*70)

        model.to(device)
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.float_epochs)

        # Training loop - EXPLICIT, user has full control
        for epoch in range(args.float_epochs):
            model.train()
            train_loss = 0
            correct = 0
            total = 0

            for batch_idx, (inputs, targets) in enumerate(train_loader):
                if args.max_train_batches and batch_idx >= args.max_train_batches:
                    break

                inputs, targets = inputs.to(device), targets.to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

                if batch_idx % 100 == 0:
                    print(f'Epoch {epoch+1}/{args.float_epochs} | Batch {batch_idx:3d} | '
                          f'Loss: {train_loss/(batch_idx+1):.3f} | Acc: {100.*correct/total:.2f}%')

            scheduler.step()

            # Evaluation loop - EXPLICIT
            model.eval()
            test_loss = 0
            correct = 0
            total = 0

            with torch.no_grad():
                for batch_idx, (inputs, targets) in enumerate(test_loader):
                    if args.max_eval_batches and batch_idx >= args.max_eval_batches:
                        break

                    inputs, targets = inputs.to(device), targets.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)

                    test_loss += loss.item()
                    _, predicted = outputs.max(1)
                    total += targets.size(0)
                    correct += predicted.eq(targets).sum().item()

            print(f'Epoch {epoch+1}: Test Loss: {test_loss/len(test_loader):.3f} | '
                  f'Test Acc: {100.*correct/total:.2f}%\n')

        # Save float model
        torch.save(model.state_dict(), os.path.join(args.output_dir, 'resnet18_mnist_float.pth'))
        print(f"Float model saved to {args.output_dir}/resnet18_mnist_float.pth")

    # Load pretrained float model
    elif os.path.exists(os.path.join(args.output_dir, 'resnet18_mnist_float.pth')):
        print("\nLoading pretrained float model...")
        model.load_state_dict(torch.load(os.path.join(args.output_dir, 'resnet18_mnist_float.pth')))
        model.to(device)

    # =================================================================
    # Evaluate Float Model
    # =================================================================
    print("\n" + "="*70)
    print("EVALUATING FLOAT MODEL")
    print("="*70)

    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    # Evaluation loop - EXPLICIT
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            if args.max_eval_batches and batch_idx >= args.max_eval_batches:
                break

            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    float_accuracy = correct / total
    float_loss = test_loss / max(batch_idx + 1, 1) if args.max_eval_batches else test_loss / len(test_loader)
    print(f"Float Model - Loss: {float_loss:.4f}, Accuracy: {float_accuracy*100:.2f}%")

    # =================================================================
    # Setup Quantization (QAT API)
    # =================================================================
    print("\n" + "="*70)
    print("SETUP QUANTIZATION CONSTRAINTS")
    print("="*70)

    # Configure quantization constraints
    default_constraint = TensorConstraint(
        symmetric=True,
        power_of_2=True,  # Force power-of-2 scales for hardware
        datatype="int8",
        quant_bits=8
    )
    print(f"Default constraint: {default_constraint.quant_bits}-bit, symmetric={default_constraint.symmetric}, power_of_2={default_constraint.power_of_2}")

    model_constraint = ModelConstraint(default_tensor_constraint=default_constraint)

    # Add hardware-specific constraints
    conv_constraint = ConvNodeConstraint(node_type="Conv2d", min_shift=0, max_shift=16)
    model_constraint.add_node_type_constraint("Conv2d", conv_constraint)
    print(f"Conv constraint: shift range [{conv_constraint.min_shift}, {conv_constraint.max_shift}]")

    add_constraint = AddNodeConstraint(node_type="Add", max_scale_diff=1.0)
    model_constraint.add_node_type_constraint("Add", add_constraint)
    print(f"Add constraint: max scale diff = {add_constraint.max_scale_diff}")

    # Initialize quantization engine (QAT API)
    qat_engine = QuantizationEngine(model, model_constraint)
    qat_engine.prepare()
    print("Quantization engine prepared")

    # =================================================================
    # Calibration (QAT API + User Loop)
    # =================================================================
    print("\n" + "="*70)
    print("CALIBRATION")
    print("="*70)
    print(f"Collecting statistics from {args.calib_batches} batches...")

    # Calibration loop - EXPLICIT, user controls how many batches
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        if batch_idx >= args.calib_batches:
            break

        inputs = inputs.to(device)

        # QAT API: Collect activation statistics
        qat_engine.collect_stats(inputs)

        if (batch_idx + 1) % 5 == 0:
            print(f"  Processed {batch_idx + 1}/{args.calib_batches} batches")

    # QAT API: Compute quantization parameters from collected stats
    qat_engine.finalize_calibration()

    # QAT API: Apply constraints to ensure all parameters meet requirements
    qat_engine.apply_constraints()

    # Print quantization parameters
    quant_params = qat_engine.get_quantization_params()
    print(f"\nCalibrated {len(quant_params)} tensors")
    print("\nSample quantization parameters:")
    for name, params in list(quant_params.items())[:5]:
        print(f"  {name}:")
        print(f"    scale={params['scale']:.6f}, zero_point={params['zero_point']:.2f}")
    print("  ...")

    # =================================================================
    # QAT Training (User Loop + QAT API for constraints)
    # =================================================================
    if args.qat_epochs > 0:
        print("\n" + "="*70)
        print(f"QAT TRAINING ({args.qat_epochs} epochs)")
        print("="*70)

        optimizer = optim.SGD(qat_engine.model.parameters(), lr=args.qat_lr,
                            momentum=0.9, weight_decay=5e-4)

        # QAT training loop - EXPLICIT, user has full control
        for epoch in range(args.qat_epochs):
            qat_engine.model.train()
            train_loss = 0
            correct = 0
            total = 0

            # Training loop
            for batch_idx, (inputs, targets) in enumerate(train_loader):
                if args.max_train_batches and batch_idx >= args.max_train_batches:
                    break

                inputs, targets = inputs.to(device), targets.to(device)

                optimizer.zero_grad()
                outputs = qat_engine.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

                if batch_idx % 100 == 0:
                    print(f'Epoch {epoch+1}/{args.qat_epochs} | Batch {batch_idx:3d} | '
                          f'Loss: {train_loss/(batch_idx+1):.3f} | Acc: {100.*correct/total:.2f}%')

            # QAT API: Re-apply constraints after each epoch
            qat_engine.apply_constraints()

            # Validation loop - EXPLICIT
            qat_engine.model.eval()
            val_loss = 0
            correct = 0
            total = 0

            with torch.no_grad():
                for batch_idx, (inputs, targets) in enumerate(test_loader):
                    if args.max_eval_batches and batch_idx >= args.max_eval_batches:
                        break

                    inputs, targets = inputs.to(device), targets.to(device)
                    outputs = qat_engine.model(inputs)
                    loss = criterion(outputs, targets)

                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    total += targets.size(0)
                    correct += predicted.eq(targets).sum().item()

            avg_val_loss = val_loss / max(batch_idx + 1, 1) if args.max_eval_batches else val_loss / len(test_loader)
            print(f'Epoch {epoch+1}: Val Loss: {avg_val_loss:.4f}, '
                  f'Val Acc: {100.*correct/total:.2f}%\n')

        print("QAT training complete!")

    # =================================================================
    # Evaluate Quantized Model
    # =================================================================
    print("\n" + "="*70)
    print("EVALUATING QUANTIZED MODEL")
    print("="*70)

    qat_engine.model.eval()
    test_loss = 0
    correct = 0
    total = 0

    # Evaluation loop - EXPLICIT
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            if args.max_eval_batches and batch_idx >= args.max_eval_batches:
                break

            inputs, targets = inputs.to(device), targets.to(device)
            outputs = qat_engine.model(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    quant_accuracy = correct / total
    quant_loss = test_loss / max(batch_idx + 1, 1) if args.max_eval_batches else test_loss / len(test_loader)
    print(f"Quantized Model - Loss: {quant_loss:.4f}, Accuracy: {quant_accuracy*100:.2f}%")

    # =================================================================
    # Comparison
    # =================================================================
    print("\n" + "="*70)
    print("FINAL COMPARISON")
    print("="*70)
    print(f"Float Model Accuracy:     {float_accuracy*100:.2f}%")
    print(f"Quantized Model Accuracy: {quant_accuracy*100:.2f}%")
    print(f"Accuracy Drop:            {(float_accuracy - quant_accuracy)*100:.2f}%")

    # =================================================================
    # Save Results
    # =================================================================
    print("\n" + "="*70)
    print("SAVING RESULTS")
    print("="*70)

    torch.save(qat_engine.model.state_dict(),
              os.path.join(args.output_dir, 'resnet18_mnist_quantized.pth'))
    print(f"✓ Quantized model: {args.output_dir}/resnet18_mnist_quantized.pth")

    # QAT API: Save quantization parameters
    torch.save(qat_engine.get_quantized_state_dict(),
              os.path.join(args.output_dir, 'quantization_params.pth'))
    print(f"✓ Quantization params: {args.output_dir}/quantization_params.pth")

    print("\n" + "="*70)
    print("DONE!")
    print("="*70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='ResNet18 MNIST Quantization Example',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--data-dir', type=str, default='./data',
                       help='MNIST data directory')
    parser.add_argument('--output-dir', type=str, default='./outputs',
                       help='Output directory for saved models')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size for training and evaluation')
    parser.add_argument('--train-float', action='store_true',
                       help='Train float model from scratch')
    parser.add_argument('--float-epochs', type=int, default=10,
                       help='Number of epochs for float model training')
    parser.add_argument('--lr', type=float, default=0.01,
                       help='Learning rate for float model training')
    parser.add_argument('--calib-batches', type=int, default=10,
                       help='Number of batches for calibration')
    parser.add_argument('--qat-epochs', type=int, default=0,
                       help='Number of QAT training epochs (0 = skip QAT)')
    parser.add_argument('--qat-lr', type=float, default=0.001,
                       help='Learning rate for QAT training')
    parser.add_argument('--max-train-batches', type=int, default=None,
                       help='Max batches per epoch for quick demo (None = full epoch)')
    parser.add_argument('--max-eval-batches', type=int, default=None,
                       help='Max batches for evaluation (None = full dataset)')
    parser.add_argument('--quick-demo', action='store_true',
                       help='Quick demo mode: --max-train-batches=100 --max-eval-batches=20 --qat-epochs=2')
    parser.add_argument('--use-cuda', action='store_true',
                       help='Use CUDA if available')

    args = parser.parse_args()

    # Quick demo mode
    if args.quick_demo:
        print("🚀 Quick Demo Mode Enabled")
        args.max_train_batches = 100
        args.max_eval_batches = 20
        args.qat_epochs = 2 if args.qat_epochs == 0 else args.qat_epochs
        print(f"  - Max train batches: {args.max_train_batches}")
        print(f"  - Max eval batches: {args.max_eval_batches}")
        print(f"  - QAT epochs: {args.qat_epochs}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    main(args)
