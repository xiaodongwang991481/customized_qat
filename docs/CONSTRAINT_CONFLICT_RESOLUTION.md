# Constraint Conflict Resolution

## Problem: Adjacent Node Conflicts

When applying node constraints, modifying one node's tensor scales can create conflicts with adjacent nodes' constraints.

### Example Scenario

Consider this network structure:
```
Conv1 → ReLU → Conv2 → Add → Conv3
                  ↑      ↑
              Branch    |
                  ↓─────┘
```

**Constraint Conflicts:**

1. **Conv1-Conv2 Conflict**:
   - Conv1's output scale = Conv2's input scale
   - Conv1 constraint adjusts output_scale to satisfy shift range [0, 16]
   - Conv2 constraint may need different input_scale for its own shift range

2. **Add Node Conflict**:
   - Add requires `|log2(input1_scale) - log2(input2_scale)| ≤ 1`
   - Conv2's output scale (input1) gets adjusted by Conv2 constraint
   - Branch path's output scale (input2) gets adjusted by its own constraints
   - These adjustments may violate Add's scale alignment requirement

3. **Shared Tensor Conflict**:
   - Multiple nodes may share the same tensor as input/output
   - Each node's constraint may require different scale values for that tensor

## Current Implementation Issues

### Current Constraint Application (quantizer.py:256-278)

```python
def apply_constraints(self):
    """Apply model constraints to adjust quantization parameters."""
    params = self.get_quantization_params()

    # Apply node constraints
    for name, module in self.model.named_modules():
        node_type = module.__class__.__name__
        constraints = self.model_constraint.get_node_constraints(node_type, name)

        for constraint in constraints:
            # Build node_info from current params
            node_info = self._build_node_info(name, module, params)

            # Apply constraint
            adjusted_info = constraint.apply(node_info)

            # Update quantizers with adjusted params
            self._update_from_node_info(name, adjusted_info)
```

**Problems:**
1. ❌ Single-pass application - no iteration to resolve conflicts
2. ❌ Last constraint wins - later nodes overwrite earlier adjustments
3. ❌ No conflict detection or resolution
4. ❌ No shared tensor tracking

### Example: Conv Constraint (constraints.py:179-205)

```python
def apply(self, node_info: Dict[str, Any]) -> Dict[str, Any]:
    """Apply constraint by adjusting output_scale if needed."""
    input_scale = node_info.get('input_scale')
    weight_scale = node_info.get('weight_scale')
    output_scale = node_info.get('output_scale')

    shift = np.log2(input_scale) + np.log2(weight_scale) - np.log2(output_scale)

    # Adjust output_scale if shift is out of range
    if shift < self.min_shift:
        # Need to decrease output_scale
        target_shift = self.min_shift
        node_info['output_scale'] = (input_scale * weight_scale) / (2 ** target_shift)
    elif shift > self.max_shift:
        # Need to increase output_scale
        target_shift = self.max_shift
        node_info['output_scale'] = (input_scale * weight_scale) / (2 ** target_shift)

    return node_info
```

**Problem:** Only adjusts output_scale, but Conv2's output_scale is Conv3's input_scale!

### Example: Add Constraint (constraints.py:248-269)

```python
def apply(self, node_info: Dict[str, Any]) -> Dict[str, Any]:
    """Apply constraint by adjusting scales if needed."""
    input1_scale = node_info.get('input1_scale')
    input2_scale = node_info.get('input2_scale')

    scale_diff = abs(np.log2(input1_scale) - np.log2(input2_scale))

    if scale_diff > self.max_scale_diff:
        # Adjust to use the geometric mean of the two scales
        avg_scale = np.sqrt(input1_scale * input2_scale)
        node_info['input1_scale'] = avg_scale
        node_info['input2_scale'] = avg_scale

    return node_info
```

**Problem:** Changes both inputs, but these are outputs from previous nodes!

## Solution: Iterative Constraint Resolution

### Approach 1: Multi-Pass Iterative Resolution

```python
def apply_constraints(self, max_iterations=10, tolerance=1e-6):
    """
    Apply model constraints iteratively until convergence.

    Args:
        max_iterations: Maximum number of constraint application passes
        tolerance: Convergence threshold for scale changes
    """
    # Build computation graph first
    graph = self._build_computation_graph()

    for iteration in range(max_iterations):
        params_before = self.get_quantization_params()
        max_change = 0.0

        # Apply node constraints
        for name, module in self.model.named_modules():
            node_type = module.__class__.__name__
            constraints = self.model_constraint.get_node_constraints(node_type, name)

            for constraint in constraints:
                # Build node_info from current params
                node_info = self._build_node_info(name, module, params_before)

                # Apply constraint
                adjusted_info = constraint.apply(node_info)

                # Track propagation to adjacent nodes
                affected_tensors = self._update_from_node_info(name, adjusted_info)

                # Propagate changes through graph
                for tensor_name in affected_tensors:
                    self._propagate_scale_change(tensor_name, graph)

        # Check convergence
        params_after = self.get_quantization_params()
        for name in params_before:
            if name in params_after:
                scale_before = params_before[name]['scale']
                scale_after = params_after[name]['scale']
                change = abs(scale_after - scale_before) / (scale_before + 1e-10)
                max_change = max(max_change, change)

        print(f"  Iteration {iteration+1}: max_change={max_change:.6f}")

        if max_change < tolerance:
            print(f"  Converged after {iteration+1} iterations")
            break
    else:
        print(f"  Warning: Did not converge after {max_iterations} iterations")

def _build_computation_graph(self):
    """Build graph of tensor dependencies."""
    graph = {
        'nodes': {},  # node_name -> {inputs: [], outputs: []}
        'tensors': {}  # tensor_name -> {producer: node, consumers: [nodes]}
    }

    for name, module in self.model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.ReLU)):
            graph['nodes'][name] = {
                'inputs': [f"{name}.input"],
                'outputs': [name],
                'type': module.__class__.__name__
            }

    return graph

def _propagate_scale_change(self, tensor_name, graph):
    """Propagate scale changes to connected nodes."""
    if tensor_name not in graph['tensors']:
        return

    tensor_info = graph['tensors'][tensor_name]

    # If this tensor is an output, it affects downstream consumers
    for consumer_node in tensor_info.get('consumers', []):
        # Re-apply constraints for consumer node
        self._reapply_node_constraints(consumer_node)

    # If this tensor is an input, it may affect the producer
    producer_node = tensor_info.get('producer')
    if producer_node:
        self._reapply_node_constraints(producer_node)
```

### Approach 2: Constraint Priority and Ordering

```python
def apply_constraints_with_priority(self):
    """
    Apply constraints in priority order to minimize conflicts.

    Priority order (highest to lowest):
    1. Weight quantization (fixed, cannot change easily)
    2. Conv node constraints (hardware requirements)
    3. Add node constraints (can adjust branch scales)
    4. Activation constraints (most flexible)
    """

    # Phase 1: Fix weight scales (highest priority)
    self._apply_weight_constraints()

    # Phase 2: Apply Conv constraints (adjust output scales)
    self._apply_conv_constraints()

    # Phase 3: Resolve Add node conflicts (adjust branch scales)
    self._apply_add_constraints_with_backprop()

    # Phase 4: Final activation constraint pass
    self._apply_activation_constraints()

def _apply_add_constraints_with_backprop(self):
    """
    Apply Add constraints by adjusting upstream scales if needed.
    """
    for name, module in self.model.named_modules():
        if isinstance(module, nn.Add) or module.__class__.__name__ == 'Add':
            input1_scale = self._get_tensor_scale(f"{name}.input1")
            input2_scale = self._get_tensor_scale(f"{name}.input2")

            scale_diff = abs(np.log2(input1_scale) - np.log2(input2_scale))

            if scale_diff > self.add_constraint.max_scale_diff:
                # Find which branch is more flexible
                # (e.g., shorter path, fewer downstream dependencies)
                branch1_flexibility = self._compute_branch_flexibility(name, "input1")
                branch2_flexibility = self._compute_branch_flexibility(name, "input2")

                if branch1_flexibility > branch2_flexibility:
                    # Adjust branch1 to match branch2
                    self._adjust_branch_scale(name, "input1", input2_scale)
                else:
                    # Adjust branch2 to match branch1
                    self._adjust_branch_scale(name, "input2", input1_scale)
```

### Approach 3: Optimization-Based Resolution

```python
def apply_constraints_optimization(self):
    """
    Solve constraint conflicts as an optimization problem.

    Minimize: ||scales - initial_scales||^2
    Subject to:
        - min_shift ≤ log2(in) + log2(w) - log2(out) ≤ max_shift  (Conv)
        - |log2(in1) - log2(in2)| ≤ max_diff  (Add)
        - scale is power of 2 (if required)
    """
    import scipy.optimize as opt

    # Collect all tensor scales as optimization variables
    scale_vars = []
    scale_names = []
    initial_scales = []

    params = self.get_quantization_params()
    for name, param in params.items():
        scale_vars.append(np.log2(param['scale']))  # Optimize in log space
        scale_names.append(name)
        initial_scales.append(np.log2(param['scale']))

    # Build constraint functions
    constraints_list = []

    for name, module in self.model.named_modules():
        if isinstance(module, nn.Conv2d):
            # Conv shift constraint
            constraints_list.append({
                'type': 'ineq',
                'fun': lambda x, n=name: self._conv_shift_upper(x, n)
            })
            constraints_list.append({
                'type': 'ineq',
                'fun': lambda x, n=name: self._conv_shift_lower(x, n)
            })

    # Objective: minimize deviation from initial scales
    def objective(x):
        return np.sum((x - initial_scales) ** 2)

    # Solve optimization problem
    result = opt.minimize(
        objective,
        x0=initial_scales,
        method='SLSQP',
        constraints=constraints_list
    )

    if result.success:
        # Update scales with optimized values
        for i, name in enumerate(scale_names):
            new_scale = 2 ** result.x[i]
            self._set_tensor_scale(name, new_scale)
    else:
        print("Warning: Optimization failed to converge")
```

## Recommended Implementation

For the current codebase, I recommend **Approach 1: Iterative Resolution** because:

1. ✅ Relatively simple to implement
2. ✅ Handles most common cases
3. ✅ Provides convergence guarantees
4. ✅ Easy to debug and understand

### Implementation Steps

1. **Add computation graph building** to track tensor dependencies
2. **Implement multi-pass iteration** with convergence checking
3. **Add conflict logging** to help users understand adjustments
4. **Add max_iterations parameter** to user API

### Example Output with Conflict Resolution

```
======================================================================
APPLYING CONSTRAINTS (Iterative)
======================================================================
  Iteration 1: max_change=0.123456
    - Conv1: adjusted output_scale from 0.0625 to 0.03125 (2^-5 to 2^-6)
    - Conv2: adjusted output_scale from 0.125 to 0.0625 (2^-3 to 2^-4)
    - Add1: adjusted input scales to align (conflict detected with Conv2)
  Iteration 2: max_change=0.045678
    - Conv2: re-adjusted for Add1 requirement
  Iteration 3: max_change=0.000012
  Converged after 3 iterations
✓ All constraints satisfied
```

## Current Workaround

Until iterative resolution is implemented, users should:

1. **Call `apply_constraints()` multiple times** in their code:
   ```python
   for _ in range(5):  # Multiple passes
       qat_engine.apply_constraints()
   ```

2. **Manually check and adjust** conflicting scales

3. **Use looser constraints** if convergence is difficult

4. **Prioritize hardware constraints** (Conv) over flexibility constraints (Add)

## References

- **QAT Best Practices**: ResNet quantization typically needs 3-5 constraint iterations
- **Hardware Requirements**: Conv shift range [0, 16] is standard for most accelerators
- **Scale Alignment**: Add operations typically allow ±1 bit difference (2x scale ratio)
