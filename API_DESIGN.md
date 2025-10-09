# Customized QAT API Design Philosophy

## Core Principle

**The API focuses ONLY on quantization parameter setup and constraint enforcement.**

Training, evaluation, data preprocessing, and other ML operations are left to the user for maximum flexibility and control.

## What the API Does

✅ Configure quantization constraints (per-tensor, per-node)
✅ Collect activation statistics for calibration
✅ Compute quantization parameters (scale, zero_point)
✅ Enforce hardware-aware constraints
✅ Manage quantization state (save/load parameters)

## What the API Does NOT Do

❌ Training loops
❌ Evaluation loops
❌ Data preprocessing
❌ Dataset iteration
❌ Optimizer configuration
❌ Loss computation

## User Responsibilities

Users have **full control** over:

1. **Data Handling**
   ```python
   for batch in dataloader:
       inputs, targets = batch
       # User's preprocessing logic here
       outputs = model(inputs)
   ```

2. **Training Logic**
   ```python
   for epoch in range(epochs):
       for batch in train_loader:
           inputs, targets = batch
           optimizer.zero_grad()
           outputs = model(inputs)
           loss = criterion(outputs, targets)
           loss.backward()
           optimizer.step()
       # QAT API: Re-apply constraints
       engine.apply_constraints()
   ```

3. **Evaluation Logic**
   ```python
   model.eval()
   for batch in test_loader:
       inputs, targets = batch
       with torch.no_grad():
           outputs = model(inputs)
           # User's metric computation
   ```

## API Usage Pattern

### 1. Setup Constraints

```python
from customized_qat import TensorConstraint, ModelConstraint, ConvNodeConstraint

# Configure constraints
default_constraint = TensorConstraint(
    symmetric=True,
    power_of_2=True,
    quant_bits=8
)

model_constraint = ModelConstraint(default_tensor_constraint=default_constraint)

# Add node constraints
conv_constraint = ConvNodeConstraint(min_shift=0, max_shift=16)
model_constraint.add_node_type_constraint("Conv2d", conv_constraint)
```

### 2. Prepare Model

```python
from customized_qat import QuantizationEngine

engine = QuantizationEngine(model, model_constraint)
engine.prepare()
```

### 3. Calibration (User Controls Loop)

```python
# User's calibration loop
for batch_idx, (inputs, _) in enumerate(calibration_loader):
    if batch_idx >= num_calib_batches:
        break
    inputs = inputs.to(device)
    # API: Collect statistics
    engine.collect_stats(inputs)

# API: Compute quantization parameters
engine.finalize_calibration()

# API: Enforce constraints
engine.apply_constraints()
```

### 4. QAT Training (User Controls Loop)

```python
optimizer = optim.SGD(engine.model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

# User's training loop
for epoch in range(num_epochs):
    engine.model.train()

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = engine.model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

    # API: Re-apply constraints after epoch
    engine.apply_constraints()

    # User's evaluation logic
    engine.model.eval()
    for inputs, targets in val_loader:
        # ... user's evaluation code ...
```

### 5. Save/Load Quantization Parameters

```python
# Save
quant_state = engine.get_quantized_state_dict()
torch.save(quant_state, 'quantization_params.pth')

# Load
engine.load_quantized_state_dict(torch.load('quantization_params.pth'))
```

## Benefits of This Design

### 1. Maximum Flexibility

Users can:
- Use any data augmentation
- Apply custom preprocessing
- Use any optimizer or learning rate schedule
- Implement custom loss functions
- Add regularization or other training tricks
- Use any evaluation metrics

### 2. Easy Integration

The API integrates seamlessly with existing training code:

```python
# Before QAT
for inputs, targets in loader:
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    # ...

# With QAT (minimal change)
for inputs, targets in loader:
    outputs = engine.model(inputs)  # Use engine.model
    loss = criterion(outputs, targets)
    # ...
```

### 3. No Hidden Magic

- All loops are visible
- Users see exactly what's happening
- Easy to debug and customize
- Clear separation of concerns

### 4. Framework Agnostic Training

The quantization API doesn't depend on:
- PyTorch Lightning
- Ignite
- fastai
- Custom training frameworks

Users can use their preferred training framework.

## Comparison with Other APIs

### Traditional (Encapsulated)

```python
# Everything hidden in one function
qat_train(model, train_loader, val_loader, epochs=10)
# ❌ No control over loop
# ❌ Can't customize preprocessing
# ❌ Hard to integrate custom logic
```

### Our Design (Explicit)

```python
# User writes the loop
for epoch in range(epochs):
    for batch in train_loader:
        # ✅ Full control
        # ✅ Custom preprocessing
        # ✅ Easy to add logic
        outputs = engine.model(inputs)
```

## Example: Custom Data Augmentation

With our design, adding custom augmentation is trivial:

```python
for epoch in range(epochs):
    for inputs, targets in train_loader:
        # User's custom augmentation
        if epoch > 5:
            inputs = apply_mixup(inputs, targets)

        # Standard training
        outputs = engine.model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

    # QAT API only manages constraints
    engine.apply_constraints()
```

## Example: Custom Evaluation

Users can implement any evaluation logic:

```python
def my_custom_evaluation(model, loader):
    model.eval()
    predictions = []
    ground_truth = []

    for inputs, targets in loader:
        with torch.no_grad():
            outputs = model(inputs)
            predictions.extend(outputs.argmax(1).tolist())
            ground_truth.extend(targets.tolist())

    # Custom metrics
    from sklearn.metrics import classification_report
    print(classification_report(ground_truth, predictions))

# Use it
my_custom_evaluation(engine.model, test_loader)
```

## Summary

**QAT API Scope:**
- Quantization parameter management
- Constraint enforcement
- State management

**User Scope:**
- Data loading and preprocessing
- Training loops
- Evaluation loops
- Optimizer and loss selection
- All ML engineering decisions

This clean separation makes the API:
- Simple to understand
- Easy to integrate
- Highly flexible
- Framework agnostic
- Production ready

---

**Remember:** The API is a tool for quantization, not a training framework!
