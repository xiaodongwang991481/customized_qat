# Customized QAT Documentation

This directory contains comprehensive documentation and UML diagrams for the Customized QAT package.

## Documentation Files

### [UML_DIAGRAMS.md](./UML_DIAGRAMS.md)
Comprehensive UML diagrams showing the architecture and design:

1. **Class Diagram - Constraint System**: Shows inheritance and composition of constraint classes
2. **Class Diagram - Quantization Engine**: Shows core quantization components
3. **Sequence Diagram - Complete QAT Workflow**: Shows interaction between components
4. **Activity Diagram - Calibration Process**: Detailed calibration flow with branching logic
5. **Activity Diagram - Constraint Application**: How constraints are validated and applied
6. **Component Diagram - System Architecture**: High-level architecture overview
7. **State Diagram - QuantizationEngine States**: Lifecycle states of the engine
8. **Data Flow Diagram - Quantization Parameter Flow**: How data flows through the system
9. **Use Case Diagram - User Interactions**: What API provides vs. user responsibilities
10. **Package Diagram - Module Dependencies**: Package structure and imports

### [EXAMPLE_WORKFLOW.md](./EXAMPLE_WORKFLOW.md)
Detailed workflow diagrams for the ResNet18 MNIST example:

1. **Complete Example Workflow**: End-to-end flow from start to finish
2. **Detailed Calibration Workflow**: Step-by-step calibration process
3. **Detailed QAT Training Workflow**: Step-by-step QAT training
4. **Data Flow Through Example**: How data flows through different phases
5. **Loop Nesting Visualization**: Shows user loop control
6. **Key Workflow Insights**: Tables and explanations

## Quick Reference

### For Understanding the Architecture
→ Start with [UML_DIAGRAMS.md - Component Diagram](#6-component-diagram---system-architecture)

### For Understanding the API
→ See [UML_DIAGRAMS.md - Use Case Diagram](#9-use-case-diagram---user-interactions)

### For Understanding the Workflow
→ Check [EXAMPLE_WORKFLOW.md - Complete Example Workflow](#complete-example-workflow)

### For Understanding Calibration
→ Read [EXAMPLE_WORKFLOW.md - Detailed Calibration Workflow](#detailed-calibration-workflow)

### For Understanding QAT Training
→ Read [EXAMPLE_WORKFLOW.md - Detailed QAT Training Workflow](#detailed-qat-training-workflow)

## Diagram Types Used

### Mermaid Diagrams
All diagrams use Mermaid syntax, which can be viewed in:
- ✅ GitHub (automatic rendering)
- ✅ VS Code (with Mermaid extension)
- ✅ Online editors (https://mermaid.live)
- ✅ Documentation generators

### Supported Diagram Types
- **Class Diagrams**: Show object-oriented structure
- **Sequence Diagrams**: Show object interactions over time
- **Activity Diagrams**: Show workflows and decision logic
- **State Diagrams**: Show state transitions
- **Flowcharts**: Show process flows
- **Component Diagrams**: Show system architecture
- **Data Flow Diagrams**: Show information flow

## Color Coding

Throughout the diagrams, we use consistent color coding:

- 🟢 **Green**: Start/End points, Input data, User responsibilities
- 🔵 **Blue**: API function calls, QAT engine operations
- 🟡 **Yellow**: Decision points, Conditional branches
- 🟣 **Purple**: Major workflow phases
- 🔴 **Red/Pink**: Output, Results, End states
- 🟠 **Orange**: Fake quantization operations

## Key Concepts Illustrated

### 1. Separation of Concerns
The diagrams clearly show:
- **API Scope**: Quantization parameter management and constraints
- **User Scope**: Training loops, data loading, evaluation

### 2. Data Flow
Visualizes how data transforms through the pipeline:
```
Raw Activations → Statistics → Quantization Parameters → Constraints → Final Quantized Model
```

### 3. Control Flow
Shows who controls what:
- **User**: All training/evaluation loops
- **API**: Quantization parameter setup and constraint enforcement

### 4. State Management
The QuantizationEngine goes through well-defined states:
```
Created → Prepared → Calibrating → Calibrated → ConstraintsApplied → Training/Evaluation
```

## How to Use These Diagrams

### For Learning
1. Start with the **Component Diagram** to understand the overall architecture
2. Read the **Use Case Diagram** to understand responsibilities
3. Follow the **Complete Example Workflow** to see it in action
4. Dive into **Sequence Diagrams** for detailed interactions

### For Development
1. Use **Class Diagrams** to understand inheritance and composition
2. Reference **Activity Diagrams** when implementing features
3. Check **Data Flow Diagrams** when debugging
4. Validate against **State Diagrams** for state management

### For Documentation
1. Include diagrams in presentations
2. Reference in code comments
3. Use in design reviews
4. Share with new team members

## Exporting Diagrams

### To PNG/SVG
```bash
# Install mermaid-cli
npm install -g @mermaid-js/mermaid-cli

# Export diagram
mmdc -i UML_DIAGRAMS.md -o diagrams/ -e png
```

### To PDF
```bash
# Using pandoc
pandoc UML_DIAGRAMS.md -o diagrams.pdf
```

### Interactive Viewing
1. Go to https://mermaid.live
2. Copy any diagram code
3. View/edit/export interactively

## Contributing

When adding new diagrams:
1. Follow the existing color coding scheme
2. Add clear titles and descriptions
3. Include the diagram in the table of contents
4. Update this README

## Related Documentation

- [Main README](../README.md) - Project overview and quick start
- [API_DESIGN.md](../API_DESIGN.md) - API design philosophy
- [QUICKSTART.md](../QUICKSTART.md) - 5-minute quick start
- [Examples](../examples/) - Working code examples

## Questions?

If the diagrams are unclear:
1. Check the **Diagram Descriptions** section
2. Read the accompanying text explanations
3. Look at the actual code in [customized_qat/](../customized_qat/)
4. Run the [examples](../examples/) to see it in action
