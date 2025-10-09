# ResNet18 MNIST Example - Detailed Workflow

This document provides detailed workflow diagrams for the ResNet18 MNIST example.

## Complete Example Workflow

```mermaid
flowchart TD
    Start([Start Example]) --> ParseArgs[Parse Command Line Arguments]
    ParseArgs --> Setup[Setup: Device, Data, Model]

    Setup --> CheckTrain{--train-float<br/>flag?}

    %% Float Training Branch
    CheckTrain -->|Yes| FloatTrain[Float Model Training]
    FloatTrain --> FloatEpochLoop{For each<br/>float epoch}
    FloatEpochLoop -->|Continue| TrainBatch[Train on batches]
    TrainBatch --> TrainInner["for inputs, targets in train_loader:<br/>    optimizer.zero_grad()<br/>    outputs = model(inputs)<br/>    loss.backward()<br/>    optimizer.step()"]
    TrainInner --> EvalBatch[Evaluate on test set]
    EvalBatch --> EvalInner["for inputs, targets in test_loader:<br/>    outputs = model(inputs)<br/>    compute accuracy"]
    EvalInner --> FloatEpochLoop
    FloatEpochLoop -->|Done| SaveFloat[Save Float Model]
    SaveFloat --> EvalFloat

    CheckTrain -->|No| LoadFloat{Float model<br/>exists?}
    LoadFloat -->|Yes| LoadModel[Load Pretrained Model]
    LoadFloat -->|No| EvalFloat
    LoadModel --> EvalFloat

    %% Evaluate Float Model
    EvalFloat[Evaluate Float Model]
    EvalFloat --> EvalFloatLoop["for inputs, targets in test_loader:<br/>    outputs = model(inputs)<br/>    compute metrics"]
    EvalFloatLoop --> StoreFloat[Store float_accuracy]

    %% Setup Quantization
    StoreFloat --> SetupQuant[Setup Quantization]
    SetupQuant --> CreateConstraints["default_constraint = TensorConstraint(<br/>    symmetric=True,<br/>    power_of_2=True,<br/>    quant_bits=8<br/>)"]
    CreateConstraints --> AddNodeConstraints["model_constraint.add_node_type_constraint(<br/>    'Conv2d', ConvNodeConstraint(0, 16)<br/>)"]
    AddNodeConstraints --> InitEngine["engine = QuantizationEngine(<br/>    model, model_constraint<br/>)"]
    InitEngine --> PrepEngine["engine.prepare()"]

    %% Calibration
    PrepEngine --> Calib[Calibration Phase]
    Calib --> CalibLoop["for batch_idx, (inputs, _) in enumerate(train_loader):<br/>    if batch_idx >= calib_batches: break<br/>    engine.collect_stats(inputs)"]
    CalibLoop --> Finalize["engine.finalize_calibration()"]
    Finalize --> ApplyConst1["engine.apply_constraints()"]
    ApplyConst1 --> PrintParams[Print Quantization Parameters]

    %% QAT Training
    PrintParams --> CheckQAT{qat_epochs > 0?}
    CheckQAT -->|Yes| QATTrain[QAT Training]
    QATTrain --> QATEpochLoop{For each<br/>QAT epoch}
    QATEpochLoop -->|Continue| QATBatch["for inputs, targets in train_loader:<br/>    optimizer.zero_grad()<br/>    outputs = engine.model(inputs)<br/>    loss.backward()<br/>    optimizer.step()"]
    QATBatch --> ApplyConst2["engine.apply_constraints()"]
    ApplyConst2 --> QATEval["for inputs, targets in test_loader:<br/>    outputs = engine.model(inputs)<br/>    compute metrics"]
    QATEval --> QATEpochLoop
    QATEpochLoop -->|Done| EvalQuant

    CheckQAT -->|No| EvalQuant

    %% Evaluate Quantized Model
    EvalQuant[Evaluate Quantized Model]
    EvalQuant --> EvalQuantLoop["for inputs, targets in test_loader:<br/>    outputs = engine.model(inputs)<br/>    compute metrics"]
    EvalQuantLoop --> StoreQuant[Store quant_accuracy]

    %% Comparison and Save
    StoreQuant --> Compare[Print Comparison]
    Compare --> SaveResults[Save Quantized Model & Params]
    SaveResults --> End([End])

    style Start fill:#90EE90
    style End fill:#FFB6C1
    style FloatTrain fill:#E6E6FA
    style Calib fill:#87CEEB
    style QATTrain fill:#FFA07A
    style EvalQuant fill:#98FB98
    style CheckTrain fill:#FFE4B5
    style CheckQAT fill:#FFE4B5
```

## Detailed Calibration Workflow

```mermaid
flowchart TD
    Start([Start Calibration]) --> Init[Initialize calibration loop]
    Init --> UserLoop["User Loop:<br/>for batch_idx, (inputs, targets) in enumerate(train_loader):"]

    UserLoop --> CheckBatch{batch_idx >=<br/>calib_batches?}
    CheckBatch -->|Yes| EndLoop[Break loop]
    CheckBatch -->|No| MoveDevice["inputs = inputs.to(device)"]

    MoveDevice --> APICall["🔵 API: engine.collect_stats(inputs)"]

    APICall --> APIInternal1[Register forward hooks on layers]
    APIInternal1 --> APIInternal2[Run model.forward inputs]
    APIInternal2 --> APIInternal3[Hooks capture activations]
    APIInternal3 --> APIInternal4[Store activations in calibration_stats]
    APIInternal4 --> APIInternal5[Remove hooks]
    APIInternal5 --> UserLoop

    EndLoop --> Finalize["🔵 API: engine.finalize_calibration()"]
    Finalize --> Concat[Concatenate all collected tensors]
    Concat --> ForEach{For each<br/>tensor}

    ForEach -->|Next| CalcMinMax[Calculate min/max values]
    CalcMinMax --> CheckSym{Symmetric?}

    CheckSym -->|Yes| CalcSym["scale = abs_max / 127<br/>zero_point = 0"]
    CheckSym -->|No| CalcAsym["scale = (max-min) / 255<br/>zero_point = qmin - min/scale"]

    CalcSym --> CheckPow2
    CalcAsym --> CheckPow2{Power of 2?}

    CheckPow2 -->|Yes| AdjustPow2["scale = 2^round(log2(scale))"]
    CheckPow2 -->|No| StoreQuant["quantizers[name] = FakeQuantize()<br/>quantizers[name].scale = scale<br/>quantizers[name].zero_point = zp"]

    AdjustPow2 --> StoreQuant
    StoreQuant --> ForEach

    ForEach -->|Done| ApplyConst["🔵 API: engine.apply_constraints()"]
    ApplyConst --> NodeLoop{For each node}

    NodeLoop -->|Next| GetConst[Get node constraints]
    GetConst --> BuildInfo[Build node_info with scales]
    BuildInfo --> ValidateConst{constraint.validate<br/>(node_info)?}

    ValidateConst -->|Pass| NodeLoop
    ValidateConst -->|Fail| AdjustConst[constraint.apply node_info]
    AdjustConst --> UpdateParams[Update quantizer parameters]
    UpdateParams --> NodeLoop

    NodeLoop -->|Done| End([Calibration Complete])

    style Start fill:#90EE90
    style End fill:#FFB6C1
    style APICall fill:#87CEEB
    style Finalize fill:#87CEEB
    style ApplyConst fill:#87CEEB
    style CheckSym fill:#FFE4B5
    style CheckPow2 fill:#FFE4B5
    style ValidateConst fill:#FFE4B5
```

## Detailed QAT Training Workflow

```mermaid
flowchart TD
    Start([Start QAT Training]) --> SetupOpt["Setup:<br/>optimizer = SGD(engine.model.parameters())<br/>criterion = CrossEntropyLoss()"]

    SetupOpt --> EpochLoop{For each<br/>QAT epoch}

    EpochLoop -->|Continue| SetTrain["engine.model.train()"]
    SetTrain --> InitMetrics["train_loss = 0<br/>correct = 0<br/>total = 0"]

    InitMetrics --> BatchLoop["User Loop:<br/>for batch_idx, (inputs, targets) in enumerate(train_loader):"]

    BatchLoop --> MoveDevice["inputs, targets = inputs.to(device), targets.to(device)"]
    MoveDevice --> ZeroGrad["optimizer.zero_grad()"]
    ZeroGrad --> Forward["outputs = engine.model(inputs)"]

    Forward --> FakeQuant[Fake Quantization Applied]
    FakeQuant --> FQDetail["For each layer:<br/>    x_q = round(x / scale + zp)<br/>    x_q = clamp(x_q, qmin, qmax)<br/>    x_dq = (x_q - zp) * scale"]
    FQDetail --> CalcLoss["loss = criterion(outputs, targets)"]

    CalcLoss --> Backward["loss.backward()"]
    Backward --> OptimizerStep["optimizer.step()"]
    OptimizerStep --> UpdateMetrics["Update train_loss, correct, total"]
    UpdateMetrics --> PrintProgress{batch_idx % 100 == 0?}

    PrintProgress -->|Yes| Print[Print training progress]
    PrintProgress -->|No| BatchLoop
    Print --> BatchLoop

    BatchLoop -->|Done batches| ApplyConst["🔵 API: engine.apply_constraints()"]

    ApplyConst --> ConstDetail["For each node:<br/>    Get constraints<br/>    Validate parameters<br/>    Adjust if needed<br/>    Update quantizers"]

    ConstDetail --> SetEval["engine.model.eval()"]
    SetEval --> InitValMetrics["val_loss = 0<br/>correct = 0<br/>total = 0"]

    InitValMetrics --> ValLoop["User Loop:<br/>for inputs, targets in test_loader:"]
    ValLoop --> ValDevice["inputs, targets = inputs.to(device), targets.to(device)"]
    ValDevice --> NoGrad["with torch.no_grad():"]
    NoGrad --> ValForward["outputs = engine.model(inputs)"]
    ValForward --> ValLoss["loss = criterion(outputs, targets)"]
    ValLoss --> ValMetrics["Update val_loss, correct, total"]
    ValMetrics --> ValLoop

    ValLoop -->|Done| PrintEpoch[Print epoch results]
    PrintEpoch --> EpochLoop

    EpochLoop -->|Done epochs| End([QAT Training Complete])

    style Start fill:#90EE90
    style End fill:#FFB6C1
    style ApplyConst fill:#87CEEB
    style FakeQuant fill:#FFA07A
    style ConstDetail fill:#87CEEB
    style PrintProgress fill:#FFE4B5
```

## Data Flow Through Example

```mermaid
graph LR
    subgraph Input
        MNIST[MNIST Dataset]
        Args[Command Args]
    end

    subgraph Float Phase
        FloatModel[ResNet18<br/>Float Model]
        FloatTrain[Training Loop]
        FloatEval[Evaluation]
        FloatAcc[Float Accuracy<br/>~99%]
    end

    subgraph QAT Setup
        Constraints[Quantization<br/>Constraints]
        Engine[Quantization<br/>Engine]
    end

    subgraph Calibration
        CalibData[Calibration<br/>Batches]
        Stats[Activation<br/>Statistics]
        Params[Quant<br/>Parameters]
    end

    subgraph QAT Phase
        QATModel[Quantized<br/>Model]
        QATTrain[QAT Loop]
        ConstApply[Constraint<br/>Application]
        QATEval[Evaluation]
        QuantAcc[Quantized Acc<br/>~98%]
    end

    subgraph Output
        SavedModel[Saved<br/>quantized.pth]
        SavedParams[Saved<br/>params.pth]
        Comparison[Accuracy<br/>Comparison]
    end

    MNIST --> FloatTrain
    Args --> FloatTrain
    FloatTrain --> FloatModel
    FloatModel --> FloatEval
    FloatEval --> FloatAcc

    FloatModel --> Engine
    Args --> Constraints
    Constraints --> Engine

    MNIST --> CalibData
    CalibData --> Engine
    Engine --> Stats
    Stats --> Params

    Params --> QATModel
    MNIST --> QATTrain
    QATTrain --> QATModel
    QATModel --> ConstApply
    ConstApply --> QATModel
    QATModel --> QATEval
    QATEval --> QuantAcc

    QATModel --> SavedModel
    Params --> SavedParams
    FloatAcc --> Comparison
    QuantAcc --> Comparison

    style MNIST fill:#90EE90
    style Engine fill:#87CEEB
    style ConstApply fill:#87CEEB
    style Comparison fill:#FFB6C1
```

## Key Workflow Insights

### 1. User Control Points
- **Data Loading**: User iterates with `for inputs, targets in loader:`
- **Training**: User writes `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`
- **Evaluation**: User computes metrics in their own loop
- **Calibration**: User decides how many batches with `if batch_idx >= calib_batches: break`

### 2. API Responsibility Points
- **Parameter Setup**: `engine.prepare()`
- **Stat Collection**: `engine.collect_stats(inputs)`
- **Parameter Computation**: `engine.finalize_calibration()`
- **Constraint Enforcement**: `engine.apply_constraints()`

### 3. Critical Interactions
- After **each QAT epoch**: `engine.apply_constraints()` is called
- During **forward pass**: `FakeQuantize` modules apply quantization
- During **calibration**: Hooks automatically capture activations

### 4. Workflow Phases

| Phase | User Actions | API Actions |
|-------|-------------|-------------|
| **Setup** | Load data, create model | - |
| **Float Training** | Full training loop | - |
| **Calibration** | Iterate batches, call API | Collect stats, compute parameters |
| **QAT Training** | Full training loop | Apply constraints, fake quantization |
| **Evaluation** | Compute metrics | - |

### 5. Loop Nesting

```
main()
├── Float Training (Optional)
│   └── for epoch in range(float_epochs):              ← User loop
│       └── for inputs, targets in train_loader:       ← User loop
│           └── ... training code ...                  ← User code
│
├── Calibration
│   └── for batch_idx, (inputs, _) in enumerate(...):  ← User loop
│       └── engine.collect_stats(inputs)               ← API call
│
└── QAT Training
    └── for epoch in range(qat_epochs):                ← User loop
        ├── for inputs, targets in train_loader:       ← User loop
        │   └── ... training code ...                  ← User code
        └── engine.apply_constraints()                 ← API call
```

## Viewing Instructions

1. **GitHub**: These Mermaid diagrams render automatically
2. **VS Code**: Install "Markdown Preview Mermaid Support" extension
3. **Online**: Copy to https://mermaid.live for interactive viewing
4. **Export**: Use mermaid-cli to export as PNG/SVG

## Diagram Legend

- 🔵 **Blue boxes**: API function calls
- 🟢 **Green start/end**: Workflow boundaries
- 🟡 **Yellow diamonds**: Decision points
- 🟣 **Purple boxes**: Major workflow sections
- **Light blue boxes**: API internal operations
- **Orange boxes**: Fake quantization operations
