# Examples

This directory contains working examples demonstrating the Customized QAT API.

## ResNet18 MNIST Example

A complete example showing quantization of ResNet18 on MNIST dataset.

### Quick Demo Mode (Recommended for First Time)

Run a quick demo in ~2-3 minutes (uses only 100 batches per epoch):

```bash
python resnet18_mnist.py --quick-demo
```

This automatically sets:
- `--max-train-batches=100` (only 100 batches per epoch)
- `--max-eval-batches=20` (only 20 batches for evaluation)
- `--qat-epochs=2` (2 QAT epochs)

### Standard Usage

#### 1. Calibration Only (No Training)

Just run calibration and see quantization parameters:

```bash
python resnet18_mnist.py --calib-batches 10
```

**Default behavior:**
- ✅ Does NOT train float model (assumes you have one or will use random weights for demo)
- ✅ Runs calibration with 10 batches
- ✅ Applies constraints
- ✅ Shows quantization parameters
- ✅ Skips QAT training (`--qat-epochs=0` by default)

Output shows:
- Quantization parameters (scales and zero-points)
- Constraint violations and adjustments

#### 2. Full QAT Workflow

Run calibration + QAT training:

```bash
python resnet18_mnist.py --qat-epochs 5 --calib-batches 20
```

This will:
1. Load or use untrained ResNet18
2. Calibrate from 20 batches
3. Run 5 QAT training epochs
4. Compare float vs quantized accuracy

#### 3. Train Float Model First

Train a float model from scratch, then quantize it:

```bash
# Train float model (takes ~10 minutes)
python resnet18_mnist.py --train-float --float-epochs 10

# Then run QAT (uses saved float model)
python resnet18_mnist.py --qat-epochs 5
```

### Advanced Options

#### Control Training Speed

Limit batches for faster iteration:

```bash
# Use only 50 batches per training epoch and 10 for evaluation
python resnet18_mnist.py \
    --max-train-batches 50 \
    --max-eval-batches 10 \
    --qat-epochs 3
```

#### GPU Acceleration

```bash
python resnet18_mnist.py --quick-demo --use-cuda
```

#### Full Training (Production Quality)

Train full float model and comprehensive QAT:

```bash
# Step 1: Train float model completely
python resnet18_mnist.py \
    --train-float \
    --float-epochs 20 \
    --lr 0.01

# Step 2: Run full QAT
python resnet18_mnist.py \
    --qat-epochs 10 \
    --calib-batches 50 \
    --qat-lr 0.0001
```

#### Export to ONNX

Export the quantized model to ONNX format for deployment:

```bash
# Run QAT and export to ONNX
python resnet18_mnist.py --quick-demo --export-onnx
```

This will create `outputs/resnet18_mnist_quantized.onnx` with:
- ONNX opset version 13
- Dynamic batch size support
- Quantization operations preserved
- Input shape: [batch_size, 1, 28, 28]
- Output shape: [batch_size, 10]

The exported ONNX model can be deployed to:
- **ONNX Runtime** for efficient inference
- **TensorRT** for NVIDIA GPU acceleration
- **OpenVINO** for Intel hardware optimization
- **Mobile frameworks** (CoreML, NNAPI, etc.)

**Note:** The ONNX export includes the fake quantization operations. For true integer-only inference, you may need additional quantization-aware conversion tools specific to your deployment target.

### Command-Line Options

```
--data-dir          MNIST data directory (default: ./data)
--output-dir        Output directory for models (default: ./outputs)
--batch-size        Batch size (default: 128)

Float Model Training:
--train-float       Train float model from scratch
--float-epochs      Number of float training epochs (default: 10)
--lr                Float training learning rate (default: 0.01)

Calibration:
--calib-batches     Number of calibration batches (default: 10)

QAT Training:
--qat-epochs        Number of QAT epochs (default: 0, i.e., skip QAT)
--qat-lr            QAT learning rate (default: 0.001)

Speed Control:
--max-train-batches Max batches per training epoch (default: None = full epoch)
--max-eval-batches  Max batches for evaluation (default: None = full dataset)
--quick-demo        Quick demo mode (sets the above automatically)

Export:
--export-onnx       Export quantized model to ONNX format

Hardware:
--use-cuda          Use CUDA if available
```

## Expected Output

### Quick Demo Output

```
Using device: cpu

======================================================================
EVALUATING FLOAT MODEL
======================================================================
Float Model - Loss: 2.3026, Accuracy: 9.77%

======================================================================
SETUP QUANTIZATION CONSTRAINTS
======================================================================
Default constraint: 8-bit, symmetric=True, power_of_2=True
Conv constraint: shift range [0, 16]
Add constraint: max scale diff = 1.0
Quantization engine prepared

======================================================================
CALIBRATION
======================================================================
Collecting statistics from 10 batches...
  Processed 5/10 batches
  Processed 10/10 batches
Finalizing calibration from X activation tensors...
Calibrated Y tensors

Sample quantization parameters:
  conv1.weight:
    scale=0.015625, zero_point=0.00
  layer1.0.conv1.weight:
    scale=0.031250, zero_point=0.00
  ...

======================================================================
QAT TRAINING (2 epochs)
======================================================================
Epoch 1/2 | Batch   0 | Loss: 2.302 | Acc: 10.94%
Epoch 1/2 | Batch 100 | Loss: 2.295 | Acc: 11.23%
Epoch 1: Val Loss: 2.2879, Val Acc: 12.34%

Epoch 2/2 | Batch   0 | Loss: 2.285 | Acc: 12.50%
Epoch 2/2 | Batch 100 | Loss: 2.270 | Acc: 13.45%
Epoch 2: Val Loss: 2.2567, Val Acc: 15.23%

QAT training complete!

======================================================================
EVALUATING QUANTIZED MODEL
======================================================================
Quantized Model - Loss: 2.2567, Accuracy: 15.23%

======================================================================
FINAL COMPARISON
======================================================================
Float Model Accuracy:     9.77%
Quantized Model Accuracy: 15.23%
Accuracy Drop:            -5.46%

======================================================================
SAVING RESULTS
======================================================================
✓ Quantized model: ./outputs/resnet18_mnist_quantized.pth
✓ Quantization params: ./outputs/quantization_params.pth

======================================================================
EXPORTING TO ONNX
======================================================================
✓ ONNX model exported: ./outputs/resnet18_mnist_quantized.onnx
✓ ONNX model verified successfully
  - Input shape: torch.Size([1, 1, 28, 28])
  - Opset version: 13
  - Dynamic batch size: enabled

======================================================================
DONE!
======================================================================
```

**Note:** The ONNX export section only appears when using `--export-onnx` flag.

## Interactive Jupyter Notebook

For an interactive walkthrough with visualizations:

```bash
jupyter notebook interactive_qat_demo.ipynb
```

Or in Docker:

```bash
docker exec -it customized-qat-dev jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
# Open http://localhost:8888
```

## What This Example Demonstrates

### 1. Explicit Dataset Loops

All loops are written directly in `main()`:

```python
# Calibration - user controls the loop
for batch_idx, (inputs, targets) in enumerate(train_loader):
    if batch_idx >= calib_batches:
        break
    engine.collect_stats(inputs)  # API only collects stats
```

### 2. QAT API Usage

API is ONLY used for quantization setup:

```python
# Setup
engine = QuantizationEngine(model, model_constraint)
engine.prepare()

# Calibration
engine.collect_stats(inputs)        # Collect statistics
engine.finalize_calibration()       # Compute parameters
engine.apply_constraints()          # Enforce constraints

# QAT Training
engine.apply_constraints()          # Re-apply after each epoch
```

### 3. Hardware-Aware Constraints

Shows how to configure constraints for target hardware:

```python
# Power-of-2 scales (for shift operations)
TensorConstraint(power_of_2=True)

# Conv shift range (hardware MAC units)
ConvNodeConstraint(min_shift=0, max_shift=16)

# Add scale alignment (for element-wise ops)
AddNodeConstraint(max_scale_diff=1.0)
```

## Troubleshooting

### Out of Memory

Use smaller batch sizes or limit batches:

```bash
python resnet18_mnist.py \
    --batch-size 64 \
    --max-train-batches 50 \
    --qat-epochs 2
```

### Slow Execution

Use quick demo mode or reduce epochs:

```bash
python resnet18_mnist.py --quick-demo
```

### CUDA Errors

Run on CPU:

```bash
python resnet18_mnist.py --quick-demo
# (don't use --use-cuda)
```

## Next Steps

After running the example:

1. **Modify constraints** in the code to match your hardware
2. **Try different models** by replacing ResNet18
3. **Experiment with calibration** batches (more = better accuracy)
4. **Adjust QAT epochs** for better convergence
5. **Read the code** - all loops are explicit and easy to understand!

## Files Generated

After running, you'll find in `./outputs/`:

- `resnet18_mnist_float.pth` - Float model weights (if trained)
- `resnet18_mnist_quantized.pth` - Quantized model weights
- `quantization_params.pth` - Quantization parameters (scales, zero-points)

## Questions?

- See [../README.md](../README.md) for API documentation
- Check [../docs/UML_DIAGRAMS.md](../docs/UML_DIAGRAMS.md) for architecture diagrams
- Review [../API_DESIGN.md](../API_DESIGN.md) for design philosophy
