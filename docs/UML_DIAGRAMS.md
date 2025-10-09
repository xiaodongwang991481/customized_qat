# UML Diagrams for Customized QAT

This document contains UML diagrams to help understand the code structure and workflows.

## 1. Class Diagram - Constraint System

```mermaid
classDiagram
    class TensorConstraint {
        +bool symmetric
        +bool power_of_2
        +str datatype
        +int quant_bits
        +float max_scale
        +float min_scale
        +float max_bias
        +float min_bias
        +validate_scale(scale) bool
        +validate_bias(bias) bool
        +get_quant_range() tuple
        +adjust_scale_to_power_of_2(scale) float
    }

    class NodeConstraint {
        +str node_type
        +str node_name
        +validate(node_info) bool
        +apply(node_info) dict
    }

    class ConvNodeConstraint {
        +int min_shift
        +int max_shift
        +validate(node_info) bool
        +apply(node_info) dict
    }

    class AddNodeConstraint {
        +float max_scale_diff
        +validate(node_info) bool
        +apply(node_info) dict
    }

    class ModelConstraint {
        +TensorConstraint default_tensor_constraint
        +dict tensor_constraints
        +list node_constraints
        +dict node_type_constraints
        +get_tensor_constraint(name) TensorConstraint
        +get_node_constraints(type, name) list
        +add_tensor_constraint(name, constraint)
        +add_node_constraint(constraint)
        +add_node_type_constraint(type, constraint)
    }

    NodeConstraint <|-- ConvNodeConstraint : inherits
    NodeConstraint <|-- AddNodeConstraint : inherits
    ModelConstraint o-- TensorConstraint : contains
    ModelConstraint o-- NodeConstraint : contains
```

## 2. Class Diagram - Quantization Engine

```mermaid
classDiagram
    class FakeQuantize {
        +TensorConstraint constraint
        +Tensor scale
        +Tensor zero_point
        +bool enabled
        +forward(x) Tensor
        +update_params(scale, zero_point)
        +calibrate(x)
    }

    class QuantizationEngine {
        +Module model
        +ModelConstraint model_constraint
        +dict quantizers
        +dict calibration_stats
        +Module original_model
        -bool _is_prepared
        +prepare(inplace)
        +collect_stats(inputs)
        +finalize_calibration()
        +get_quantization_params() dict
        +apply_constraints()
        +set_quant_mode(enabled)
        +get_quantized_state_dict() dict
        +load_quantized_state_dict(state_dict)
        -_add_weight_quantizers()
        -_build_node_info(name, module, params) dict
        -_update_from_node_info(name, node_info)
    }

    class Module {
        <<PyTorch>>
    }

    QuantizationEngine o-- ModelConstraint : uses
    QuantizationEngine o-- FakeQuantize : manages
    QuantizationEngine o-- Module : wraps
    FakeQuantize --|> Module : inherits
    FakeQuantize o-- TensorConstraint : uses
```

## 3. Sequence Diagram - Complete QAT Workflow

```mermaid
sequenceDiagram
    participant User
    participant Model as nn.Module
    participant MC as ModelConstraint
    participant Engine as QuantizationEngine
    participant FQ as FakeQuantize

    %% Setup Phase
    Note over User,FQ: Setup Phase
    User->>MC: Create constraints
    MC-->>User: constraint configured
    User->>Engine: QuantizationEngine(model, constraint)
    Engine->>Engine: prepare()
    Engine->>FQ: Create quantizers
    FQ-->>Engine: quantizers ready

    %% Calibration Phase
    Note over User,FQ: Calibration Phase
    loop For each calibration batch
        User->>User: inputs = next(dataloader)
        User->>Engine: collect_stats(inputs)
        Engine->>Model: forward(inputs)
        Model-->>Engine: activations
        Engine->>Engine: Store statistics
    end

    User->>Engine: finalize_calibration()
    Engine->>FQ: calibrate() for each tensor
    FQ->>FQ: Compute scale & zero_point
    FQ-->>Engine: Parameters set

    User->>Engine: apply_constraints()
    Engine->>MC: Get constraints
    MC-->>Engine: constraints
    Engine->>Engine: Adjust parameters
    Engine->>FQ: update_params()

    %% QAT Training Phase
    Note over User,FQ: QAT Training Phase
    loop For each epoch
        loop For each training batch
            User->>User: inputs, targets = next(dataloader)
            User->>Model: outputs = model(inputs)
            Model->>FQ: Fake quantization
            FQ-->>Model: Quantized activations
            Model-->>User: outputs
            User->>User: loss.backward()
            User->>User: optimizer.step()
        end
        User->>Engine: apply_constraints()
        Engine->>FQ: update_params()
    end

    %% Evaluation Phase
    Note over User,FQ: Evaluation Phase
    loop For each test batch
        User->>Model: outputs = model(inputs)
        Model-->>User: predictions
        User->>User: Compute metrics
    end
```

## 4. Activity Diagram - Calibration Process

```mermaid
flowchart TD
    Start([Start Calibration]) --> PrepEngine[Prepare Engine]
    PrepEngine --> InitStats[Initialize calibration_stats dict]

    InitStats --> LoopBatch{More calibration<br/>batches?}
    LoopBatch -->|Yes| LoadBatch[Load batch from dataloader]
    LoadBatch --> MoveDevice[Move inputs to device]
    MoveDevice --> RegisterHooks[Register forward hooks<br/>on Conv/Linear/ReLU]
    RegisterHooks --> Forward[model.forward inputs]
    Forward --> CollectAct[Hooks collect activation tensors]
    CollectAct --> RemoveHooks[Remove hooks]
    RemoveHooks --> StoreStats[Store tensors in calibration_stats]
    StoreStats --> LoopBatch

    LoopBatch -->|No| Finalize[finalize_calibration]
    Finalize --> ConcatStats[Concatenate all collected tensors<br/>for each layer]
    ConcatStats --> ComputeParams[Compute scale & zero_point<br/>for each tensor]

    ComputeParams --> CheckSymmetric{Symmetric<br/>quantization?}
    CheckSymmetric -->|Yes| CalcSymmetric[scale = abs_max / 127<br/>zero_point = 0]
    CheckSymmetric -->|No| CalcAsymmetric[scale = range / 255<br/>zero_point = -min/scale]

    CalcSymmetric --> CheckPower2
    CalcAsymmetric --> CheckPower2{Power-of-2<br/>constraint?}
    CheckPower2 -->|Yes| AdjustPower2[Adjust scale to<br/>nearest power of 2]
    CheckPower2 -->|No| StoreParams
    AdjustPower2 --> StoreParams[Store in quantizers dict]

    StoreParams --> MoreTensors{More tensors<br/>to calibrate?}
    MoreTensors -->|Yes| ComputeParams
    MoreTensors -->|No| CalibrateWeights[Calibrate weight tensors]

    CalibrateWeights --> ClearStats[Clear calibration_stats<br/>to free memory]
    ClearStats --> End([End Calibration])

    style Start fill:#90EE90
    style End fill:#FFB6C1
    style Finalize fill:#87CEEB
    style CheckSymmetric fill:#FFE4B5
    style CheckPower2 fill:#FFE4B5
```

## 5. Activity Diagram - Constraint Application

```mermaid
flowchart TD
    Start([Start apply_constraints]) --> GetParams[Get current quantization parameters]
    GetParams --> IterNodes{Iterate all<br/>model nodes}

    IterNodes -->|Next node| GetNodeType[Get node type & name]
    GetNodeType --> GetConstraints[Get applicable constraints<br/>from ModelConstraint]

    GetConstraints --> HasConstraints{Has<br/>constraints?}
    HasConstraints -->|No| IterNodes
    HasConstraints -->|Yes| IterConstraints{Iterate<br/>constraints}

    IterConstraints -->|Next constraint| BuildInfo[Build node_info dict<br/>with input/weight/output scales]
    BuildInfo --> ValidateConstraint{Constraint<br/>validate?}

    ValidateConstraint -->|Pass| IterConstraints
    ValidateConstraint -->|Fail| ApplyConstraint[constraint.apply node_info]

    ApplyConstraint --> AdjustParams[Adjust scales to meet constraint]

    AdjustParams --> CheckConvShift{Conv node?<br/>Check shift range}
    CheckConvShift -->|Out of range| AdjustOutput[Adjust output_scale to<br/>meet shift constraint]
    CheckConvShift -->|OK| CheckAddScale

    AdjustOutput --> CheckAddScale{Add node?<br/>Check scale diff}
    CheckAddScale -->|Too large| AdjustInputs[Adjust input scales to<br/>geometric mean]
    CheckAddScale -->|OK| UpdateQuantizers

    AdjustInputs --> UpdateQuantizers[Update quantizer parameters<br/>with adjusted values]
    UpdateQuantizers --> IterConstraints

    IterConstraints -->|Done| IterNodes
    IterNodes -->|Done| End([End apply_constraints])

    style Start fill:#90EE90
    style End fill:#FFB6C1
    style ValidateConstraint fill:#FFE4B5
    style CheckConvShift fill:#FFE4B5
    style CheckAddScale fill:#FFE4B5
```

## 6. Component Diagram - System Architecture

```mermaid
graph TB
    subgraph "User Code"
        UserScript[Training Script<br/>resnet18_mnist.py]
        UserLoop1[Data Loading Loop]
        UserLoop2[Training Loop]
        UserLoop3[Evaluation Loop]
    end

    subgraph "Customized QAT API"
        subgraph "Constraints Module"
            TC[TensorConstraint]
            NC[NodeConstraint]
            MC[ModelConstraint]
        end

        subgraph "Quantizer Module"
            FQ[FakeQuantize]
            Engine[QuantizationEngine]
        end

        subgraph "Ops Fusion Module"
            Fuse[fuse_model]
            Optimize[optimize_graph_with_fx]
            Prepare[prepare_model_for_quantization]
        end
    end

    subgraph "PyTorch Framework"
        PTModel[nn.Module]
        PTOptim[optim.Optimizer]
        PTData[DataLoader]
        PTQuant[torch.quantization]
        PTFX[torch.fx]
    end

    UserScript --> UserLoop1
    UserScript --> UserLoop2
    UserScript --> UserLoop3

    UserLoop1 --> PTData
    UserLoop2 --> Engine
    UserLoop2 --> PTOptim
    UserLoop3 --> Engine

    Engine --> MC
    Engine --> FQ
    Engine --> PTModel
    FQ --> TC
    MC --> TC
    MC --> NC

    Prepare --> Fuse
    Prepare --> Optimize
    Fuse --> PTQuant
    Optimize --> PTFX

    style UserScript fill:#90EE90
    style Engine fill:#87CEEB
    style MC fill:#FFE4B5
    style PTModel fill:#FFB6C1
```

## 7. State Diagram - QuantizationEngine States

```mermaid
stateDiagram-v2
    [*] --> Created: __init__()

    Created --> Prepared: prepare()
    Prepared --> Prepared: prepare() called again<br/>(no-op)

    Prepared --> Calibrating: collect_stats()
    Calibrating --> Calibrating: collect_stats()<br/>(accumulate)
    Calibrating --> Calibrated: finalize_calibration()

    Calibrated --> ConstraintsApplied: apply_constraints()

    ConstraintsApplied --> Training: User training loop
    Training --> Training: forward/backward passes
    Training --> ConstraintsApplied: apply_constraints()<br/>(after epoch)

    Training --> Evaluation: model.eval()
    Evaluation --> Training: model.train()

    ConstraintsApplied --> Saved: get_quantized_state_dict()
    Saved --> ConstraintsApplied: load_quantized_state_dict()

    note right of Created
        Engine initialized with
        model and constraints
    end note

    note right of Calibrating
        Collecting activation
        statistics from data
    end note

    note right of Calibrated
        Quantization parameters
        computed from statistics
    end note

    note right of Training
        User controls training loop
        Engine only manages constraints
    end note
```

## 8. Data Flow Diagram - Quantization Parameter Flow

```mermaid
flowchart LR
    subgraph Input
        RawData[Raw Model<br/>Weights & Activations]
        UserConstraints[User-Defined<br/>Constraints]
    end

    subgraph Calibration
        Stats[Activation<br/>Statistics]
        MinMax[Min/Max<br/>Values]
        CalcScale[Calculate<br/>Scale]
        CalcZP[Calculate<br/>Zero Point]
    end

    subgraph Constraints
        TensorC[Tensor<br/>Constraints]
        NodeC[Node<br/>Constraints]
        Validate[Validate<br/>Parameters]
        Adjust[Adjust<br/>Parameters]
    end

    subgraph Quantizers
        ScaleBuffer[Scale<br/>Buffer]
        ZPBuffer[Zero Point<br/>Buffer]
        FakeQ[Fake<br/>Quantization]
    end

    subgraph Output
        QuantModel[Quantized<br/>Model]
        StateDict[Quantization<br/>State Dict]
    end

    RawData --> Stats
    Stats --> MinMax
    MinMax --> CalcScale
    MinMax --> CalcZP

    UserConstraints --> TensorC
    UserConstraints --> NodeC

    CalcScale --> Validate
    CalcZP --> Validate
    TensorC --> Validate

    Validate -->|Invalid| Adjust
    Validate -->|Valid| ScaleBuffer
    Adjust --> ScaleBuffer

    Validate --> ZPBuffer
    Adjust --> ZPBuffer

    NodeC --> Adjust

    ScaleBuffer --> FakeQ
    ZPBuffer --> FakeQ

    FakeQ --> QuantModel
    ScaleBuffer --> StateDict
    ZPBuffer --> StateDict

    style RawData fill:#90EE90
    style UserConstraints fill:#90EE90
    style QuantModel fill:#FFB6C1
    style StateDict fill:#FFB6C1
    style Validate fill:#FFE4B5
    style Adjust fill:#87CEEB
```

## 9. Use Case Diagram - User Interactions

```mermaid
flowchart TD
    User((User))

    subgraph QAT_API["Customized QAT API"]
        UC1[Configure Constraints]
        UC2[Prepare Model]
        UC3[Calibrate Parameters]
        UC4[Apply Constraints]
        UC5[Save/Load State]
    end

    subgraph User_Tasks["User Responsibilities"]
        UC6[Load Data]
        UC7[Train Model]
        UC8[Evaluate Model]
        UC9[Preprocess Data]
        UC10[Define Loss/Optimizer]
    end

    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4
    User --> UC5

    User --> UC6
    User --> UC7
    User --> UC8
    User --> UC9
    User --> UC10

    UC1 -.-> UC2
    UC2 -.-> UC3
    UC3 -.-> UC4
    UC7 -.-> UC4

    UC6 -.-> UC7
    UC9 -.-> UC7
    UC10 -.-> UC7
    UC7 -.-> UC8

    style QAT_API fill:#87CEEB
    style User_Tasks fill:#90EE90
    style User fill:#FFB6C1
```

## 10. Package Diagram - Module Dependencies

```mermaid
graph TB
    subgraph customized_qat
        subgraph constraints.py
            TC_mod[TensorConstraint]
            NC_mod[NodeConstraint]
            MC_mod[ModelConstraint]
        end

        subgraph quantizer.py
            FQ_mod[FakeQuantize]
            Engine_mod[QuantizationEngine]
        end

        subgraph ops_fusion.py
            Fuse_mod[fuse_model]
            Opt_mod[optimize_graph_with_fx]
        end

        subgraph __init__.py
            API[Public API]
        end
    end

    subgraph examples
        Example[resnet18_mnist.py]
    end

    subgraph tests
        Test1[test_constraints.py]
        Test2[test_quantizer.py]
        Test3[test_ops_fusion.py]
    end

    Engine_mod --> MC_mod
    Engine_mod --> FQ_mod
    FQ_mod --> TC_mod
    MC_mod --> TC_mod
    MC_mod --> NC_mod

    API --> TC_mod
    API --> NC_mod
    API --> MC_mod
    API --> FQ_mod
    API --> Engine_mod
    API --> Fuse_mod
    API --> Opt_mod

    Example --> API
    Test1 --> constraints.py
    Test2 --> quantizer.py
    Test3 --> ops_fusion.py

    quantizer.py -.-> torch
    ops_fusion.py -.-> torch.quantization
    ops_fusion.py -.-> torch.fx

    style API fill:#FFB6C1
    style Example fill:#90EE90
    style torch fill:#FFE4B5
```

## Diagram Descriptions

### 1. Class Diagram - Constraint System
Shows the inheritance and composition relationships between constraint classes.

### 2. Class Diagram - Quantization Engine
Shows the core quantization components and their relationships.

### 3. Sequence Diagram - Complete QAT Workflow
Shows the interaction between components during the full QAT workflow.

### 4. Activity Diagram - Calibration Process
Shows the detailed steps during calibration including branching logic.

### 5. Activity Diagram - Constraint Application
Shows how constraints are validated and applied to quantization parameters.

### 6. Component Diagram - System Architecture
Shows the high-level architecture and component dependencies.

### 7. State Diagram - QuantizationEngine States
Shows the different states of the quantization engine during its lifecycle.

### 8. Data Flow Diagram - Quantization Parameter Flow
Shows how data flows from raw activations to final quantized parameters.

### 9. Use Case Diagram - User Interactions
Shows what the API provides vs. what users must implement themselves.

### 10. Package Diagram - Module Dependencies
Shows the package structure and import dependencies.

## How to View These Diagrams

These diagrams use Mermaid syntax and can be viewed in:
- GitHub (renders Mermaid automatically)
- VS Code (with Mermaid extension)
- Online Mermaid editors (https://mermaid.live)
- Documentation generators that support Mermaid

## Key Insights from the Diagrams

1. **Clean Separation**: The diagrams clearly show the separation between API responsibilities (quantization) and user responsibilities (training/evaluation).

2. **Constraint Flow**: The constraint application process is iterative and adjusts parameters to meet hardware requirements.

3. **State Management**: The engine goes through well-defined states, making it easy to understand where you are in the workflow.

4. **Data Flow**: Raw activations → statistics → parameters → constraints → final quantized values.

5. **User Control**: The sequence diagram shows that users control all loops, with the API only providing quantization services.
