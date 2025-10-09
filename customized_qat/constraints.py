from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Sequence, Type, Union

import torch
from torch import nn


@dataclass(frozen=True)
class TensorConstraint:
    """
    Captures quantization requirements for a single tensor.

    The constraint can enforce scale limits, power-of-two behaviour, symmetric
    zero-points, and preferred quantized data types.
    """

    power_of_two: Optional[bool] = None
    symmetric: Optional[bool] = None
    min_scale: Optional[float] = None
    max_scale: Optional[float] = None
    allowed_scales: Optional[Sequence[float]] = None
    step: Optional[float] = None
    quantized_datatype: Optional[str] = None
    epsilon: Optional[float] = 1e-12

    def apply(
        self,
        scale: torch.Tensor,
        zero_point: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Apply the constraint to ``scale`` (and optionally ``zero_point``).
        Returns adjusted copies while keeping the original tensors untouched.
        """

        adjusted_scale = self.apply_scale(scale)
        adjusted_zero = (
            self.apply_zero_point(zero_point) if zero_point is not None else None
        )
        return adjusted_scale, adjusted_zero

    def apply_scale(self, scale: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(scale):
            raise TypeError(
                f"Expected scale to be a torch.Tensor, got {type(scale).__name__}"
            )

        result = scale.clone()

        if self.epsilon is not None:
            result = torch.clamp(result, min=self.epsilon)

        if self.power_of_two:
            log2 = torch.log2(result)
            result = torch.pow(2.0, torch.round(log2))

        if self.step is not None and self.step > 0:
            step_tensor = torch.tensor(
                self.step, dtype=result.dtype, device=result.device
            )
            result = torch.round(result / step_tensor) * step_tensor

        if self.allowed_scales:
            allowed = torch.as_tensor(
                list(self.allowed_scales), dtype=result.dtype, device=result.device
            )
            if allowed.numel() == 0:
                raise ValueError("allowed_scales must contain at least one value")
            diffs = torch.abs(result.unsqueeze(-1) - allowed)
            indices = torch.argmin(diffs, dim=-1)
            result = allowed.index_select(0, indices.reshape(-1)).reshape(result.shape)

        if self.min_scale is not None:
            min_tensor = torch.tensor(
                float(self.min_scale), dtype=result.dtype, device=result.device
            )
            result = torch.maximum(result, min_tensor)

        if self.max_scale is not None:
            max_tensor = torch.tensor(
                float(self.max_scale), dtype=result.dtype, device=result.device
            )
            result = torch.minimum(result, max_tensor)

        if self.epsilon is not None:
            eps_tensor = torch.tensor(
                float(self.epsilon), dtype=result.dtype, device=result.device
            )
            result = torch.maximum(result, eps_tensor)

        return result

    def apply_zero_point(
        self, zero_point: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if zero_point is None:
            return None
        if not torch.is_tensor(zero_point):
            raise TypeError(
                f"Expected zero_point to be a torch.Tensor, got {type(zero_point).__name__}"
            )

        result = zero_point.clone()
        if self.symmetric:
            result.zero_()
        return result

    def merged_with(self, other: "TensorConstraint") -> "TensorConstraint":
        if other is None:
            return copy.deepcopy(self)

        def merge_bool(name: str, current: Optional[bool], incoming: Optional[bool]) -> Optional[bool]:
            if incoming is None:
                return current
            if current is None:
                return incoming
            if current == incoming:
                return current
            raise ValueError(f"Incompatible boolean constraint '{name}': {current} vs {incoming}")

        def merge_min(current: Optional[float], incoming: Optional[float]) -> Optional[float]:
            if current is None:
                return incoming
            if incoming is None:
                return current
            return max(current, incoming)

        def merge_max(current: Optional[float], incoming: Optional[float]) -> Optional[float]:
            if current is None:
                return incoming
            if incoming is None:
                return current
            return min(current, incoming)

        def merge_allowed(
            current: Optional[Sequence[float]],
            incoming: Optional[Sequence[float]],
        ) -> Optional[Sequence[float]]:
            if current is None:
                return copy.deepcopy(incoming) if incoming is not None else None
            if incoming is None:
                return copy.deepcopy(current)
            current_set = set(current)
            incoming_set = set(incoming)
            intersection = sorted(current_set & incoming_set)
            if not intersection:
                raise ValueError("No overlapping values between allowed scale constraints.")
            return intersection

        def merge_step(current: Optional[float], incoming: Optional[float]) -> Optional[float]:
            if current is None:
                return incoming
            if incoming is None:
                return current
            if math.isclose(current, incoming, rel_tol=1e-9, abs_tol=1e-12):
                return max(current, incoming)
            raise ValueError(f"Incompatible step constraints: {current} vs {incoming}")

        def merge_dtype(current: Optional[str], incoming: Optional[str]) -> Optional[str]:
            if incoming is None:
                return current
            if current is None or current == incoming:
                return incoming
            raise ValueError(f"Incompatible quantized datatypes: {current} vs {incoming}")

        merged = TensorConstraint(
            power_of_two=merge_bool("power_of_two", self.power_of_two, other.power_of_two),
            symmetric=merge_bool("symmetric", self.symmetric, other.symmetric),
            min_scale=merge_min(self.min_scale, other.min_scale),
            max_scale=merge_max(self.max_scale, other.max_scale),
            allowed_scales=merge_allowed(self.allowed_scales, other.allowed_scales),
            step=merge_step(self.step, other.step),
            quantized_datatype=merge_dtype(self.quantized_datatype, other.quantized_datatype),
            epsilon=min(
                [value for value in (self.epsilon, other.epsilon) if value is not None],
                default=None,
            ),
        )

        if (
            merged.min_scale is not None
            and merged.max_scale is not None
            and merged.min_scale > merged.max_scale
        ):
            raise ValueError(
                f"Incompatible min/max scale constraints: min={merged.min_scale}, max={merged.max_scale}"
            )

        return merged


@dataclass
class NodeConstraint:
    """
    Bundles tensor-level constraints for a graph node/module. Constraints can be
    updated in-place via :meth:`updateActivationConstraint`.
    """

    input_constraints: Dict[int, TensorConstraint] = field(default_factory=dict)
    weight_constraints: Dict[int, TensorConstraint] = field(default_factory=dict)
    output_constraints: Dict[int, TensorConstraint] = field(default_factory=dict)

    def updateActivationConstraint(
        self,
        inputs: Optional[Sequence[Optional[TensorConstraint]]] = None,
        weights: Optional[Sequence[Optional[TensorConstraint]]] = None,
        outputs: Optional[Sequence[Optional[TensorConstraint]]] = None,
    ) -> None:
        """
        Merge the provided per-tensor constraints into the existing collections.

        The ``inputs`` / ``weights`` / ``outputs`` sequences are interpreted as
        lists indexed from zero. ``None`` entries are ignored.
        """

        if inputs is not None:
            self._update_collection(self.input_constraints, inputs)
        if weights is not None:
            self._update_collection(self.weight_constraints, weights)
        if outputs is not None:
            self._update_collection(self.output_constraints, outputs)

    @staticmethod
    def _update_collection(
        target: Dict[int, TensorConstraint],
        constraints: Sequence[Optional[TensorConstraint]],
    ) -> None:
        for index, constraint in enumerate(constraints):
            if constraint is None:
                continue
            if index in target:
                target[index] = target[index].merged_with(constraint)
            else:
                target[index] = copy.deepcopy(constraint)

    def resolve_for_tensor(self, tensor_ids: Iterable[str]) -> Optional[TensorConstraint]:
        """
        Resolve a tensor constraint for any of the provided identifiers. Supported
        identifier formats include ``input[0]``, ``input:0``, ``weight``, and ``output``.
        """

        for tensor_id in tensor_ids:
            family, index = self._parse_tensor_id(tensor_id)
            if family is None:
                continue

            if family == "input":
                constraint = self._resolve_from_collection(self.input_constraints, index)
            elif family == "weight":
                constraint = self._resolve_from_collection(self.weight_constraints, index)
            elif family == "output":
                constraint = self._resolve_from_collection(self.output_constraints, index)
            else:
                constraint = None

            if constraint is not None:
                return constraint

        return None

    @staticmethod
    def _resolve_from_collection(
        collection: Dict[int, TensorConstraint], index: Optional[int]
    ) -> Optional[TensorConstraint]:
        if not collection:
            return None

        if index is None:
            # Fall back to the first indexed entry when no index is specified.
            index = 0

        constraint = collection.get(index)
        if constraint is not None:
            return constraint

        return None

    @staticmethod
    def _parse_tensor_id(tensor_id: str) -> tuple[Optional[str], Optional[int]]:
        tensor_id = tensor_id.strip()
        lowered = tensor_id.lower()

        if lowered in {"tensor", "tensor[0]", "tensor:0"}:
            return "output", 0

        families = ("input", "output", "weight")
        for family in families:
            if lowered == family:
                return family, None

            prefix = f"{family}["
            alt_prefix = f"{family}:"
            if lowered.startswith(prefix) and lowered.endswith("]"):
                index_str = lowered[len(prefix) : -1]
            elif lowered.startswith(alt_prefix):
                index_str = lowered[len(alt_prefix) :]
            else:
                continue

            if index_str.isdigit():
                return family, int(index_str)

        # Unable to parse the identifier.
        return None, None

    def is_empty(self) -> bool:
        return (
            len(self.input_constraints) == 0
            and len(self.weight_constraints) == 0
            and len(self.output_constraints) == 0
        )

    def merged_with(self, other: "NodeConstraint") -> "NodeConstraint":
        if other is None:
            return copy.deepcopy(self)

        merged = NodeConstraint()
        merged.input_constraints = {
            idx: copy.deepcopy(constraint)
            for idx, constraint in self.input_constraints.items()
        }
        merged.weight_constraints = {
            idx: copy.deepcopy(constraint)
            for idx, constraint in self.weight_constraints.items()
        }
        merged.output_constraints = {
            idx: copy.deepcopy(constraint)
            for idx, constraint in self.output_constraints.items()
        }

        def _merge(target: Dict[int, TensorConstraint], source: Dict[int, TensorConstraint]):
            for index, constraint in source.items():
                if index in target:
                    target[index] = target[index].merged_with(constraint)
                else:
                    target[index] = copy.deepcopy(constraint)

        _merge(merged.input_constraints, other.input_constraints)
        _merge(merged.weight_constraints, other.weight_constraints)
        _merge(merged.output_constraints, other.output_constraints)

        return merged

    def after_apply(
        self,
        module: nn.Module,
        *,
        input_observer: Optional[nn.Module] = None,
        weight_observer: Optional[nn.Module] = None,
        output_observer: Optional[nn.Module] = None,
    ) -> None:
        """
        Hook invoked after tensor constraints have been applied to module observers.
        Subclasses can override to implement custom interactions across tensors.
        """
        return

    def update_constraints(self, order: str = "top_down") -> None:
        """
        Optional hook that runs when :meth:`QuantizationConstraintSet.updateConstraints`
        is invoked. Subclasses can use ``order`` to decide merge direction.
        """
        return

    @staticmethod
    def _extract_observer_scale(observer: Optional[nn.Module]) -> Optional[torch.Tensor]:
        if observer is None:
            return None
        if hasattr(observer, "scale"):
            value = getattr(observer, "scale")
        else:
            return None

        if torch.is_tensor(value):
            return value
        if isinstance(value, nn.Parameter):
            return value.data
        return None

    @staticmethod
    def _copy_into_observer(observer: Optional[nn.Module], new_scale: torch.Tensor) -> None:
        if observer is None:
            return
        if not hasattr(observer, "scale"):
            return

        target = getattr(observer, "scale")
        if torch.is_tensor(target):
            with torch.no_grad():
                target.copy_(new_scale.to(target.device, dtype=target.dtype))
        elif isinstance(target, nn.Parameter):
            with torch.no_grad():
                target.data.copy_(new_scale.to(target.device, dtype=target.dtype))


@dataclass
class ConvNodeConstraint(NodeConstraint):
    """
    Constraint specialised for convolution-like nodes ensuring the log-domain window
    log2(input) + log2(weight) - log2(output) remains within ``[log_window_min, log_window_max]``.
    """

    log_window_min: float = 0.0
    log_window_max: float = 16.0

    def after_apply(
        self,
        module: nn.Module,
        *,
        input_observer: Optional[nn.Module] = None,
        weight_observer: Optional[nn.Module] = None,
        output_observer: Optional[nn.Module] = None,
    ) -> None:
        in_scale = self._extract_observer_scale(input_observer)
        weight_scale = self._extract_observer_scale(weight_observer)
        out_scale = self._extract_observer_scale(output_observer)

        if in_scale is None or weight_scale is None or out_scale is None:
            return

        # Ensure positive scales before taking logarithms.
        epsilon = 1e-12
        in_clamped = torch.clamp(in_scale, min=epsilon)
        weight_clamped = torch.clamp(weight_scale, min=epsilon)
        out_clamped = torch.clamp(out_scale, min=epsilon)

        log_window = torch.log2(in_clamped) + torch.log2(weight_clamped) - torch.log2(
            out_clamped
        )
        clamped_window = torch.clamp(
            log_window, min=self.log_window_min, max=self.log_window_max
        )

        if torch.allclose(log_window, clamped_window, atol=1e-6):
            return

        # Derive new output scale so that the window sits inside the allowed interval.
        desired_log_out = torch.log2(in_clamped) + torch.log2(weight_clamped) - clamped_window
        desired_out_scale = torch.pow(2.0, desired_log_out)

        adjusted_out_scale = desired_out_scale.clone()
        for constraint in self.output_constraints.values():
            adjusted_out_scale = constraint.apply_scale(adjusted_out_scale)

        # Update internal tensor constraints so subsequent re-applications retain the scale.
        min_scale = float(torch.min(adjusted_out_scale).item())
        max_scale = float(torch.max(adjusted_out_scale).item())
        self.updateActivationConstraint(
            outputs=[TensorConstraint(min_scale=min_scale, max_scale=max_scale)]
        )

        self._copy_into_observer(output_observer, adjusted_out_scale)

TensorConstraintMapping = Dict[str, Sequence[Optional[TensorConstraint]]]


@dataclass
class QuantizationConstraintSet:
    """
    Represents a collection of constraints keyed by node selectors.

    Resolution order:
        1. ``default_node_constraint``
        2. ``default_tensor_constraint``
        3. ``node_constraint_by_node_type`` (multiple matches merge in insertion order)
        4. ``tensor_constraint_by_node_type``
        5. ``node_constraint_by_node_name``
        6. ``tensor_constraint_by_node_name``

    This allows node-name constraints to override node-type, which override defaults.
    """

    default_tensor_constraint: Optional[
        Union[TensorConstraint, TensorConstraintMapping]
    ] = None
    tensor_constraint_by_node_type: Dict[
        Type[nn.Module], TensorConstraintMapping
    ] = field(default_factory=dict)
    tensor_constraint_by_node_name: Dict[str, TensorConstraintMapping] = field(
        default_factory=dict
    )
    node_constraint_by_node_type: Dict[Type[nn.Module], NodeConstraint] = field(
        default_factory=dict
    )
    node_constraint_by_node_name: Dict[str, NodeConstraint] = field(
        default_factory=dict
    )
    default_node_constraint: Optional[NodeConstraint] = None

    def clone(self) -> "QuantizationConstraintSet":
        return QuantizationConstraintSet(
            default_tensor_constraint=copy.deepcopy(self.default_tensor_constraint),
            tensor_constraint_by_node_type=copy.deepcopy(
                self.tensor_constraint_by_node_type
            ),
            tensor_constraint_by_node_name=copy.deepcopy(
                self.tensor_constraint_by_node_name
            ),
            node_constraint_by_node_type=copy.deepcopy(
                self.node_constraint_by_node_type
            ),
            node_constraint_by_node_name=copy.deepcopy(
                self.node_constraint_by_node_name
            ),
            default_node_constraint=copy.deepcopy(self.default_node_constraint),
        )

    def add_for_module_type(
        self, module_type: Type[nn.Module], constraint: NodeConstraint, overwrite=False
    ) -> None:
        target = self.node_constraint_by_node_type
        if (
            not overwrite
            and module_type in target
            and not target[module_type].is_empty()
        ):
            target[module_type] = target[module_type].merged_with(constraint)
        else:
            target[module_type] = constraint

    def add_for_module_name(
        self, module_name: str, constraint: NodeConstraint, overwrite=False
    ) -> None:
        target = self.node_constraint_by_node_name
        if (
            not overwrite
            and module_name in target
            and not target[module_name].is_empty()
        ):
            target[module_name] = target[module_name].merged_with(constraint)
        else:
            target[module_name] = constraint

    def resolve(
        self, module_name: str, module: nn.Module
    ) -> Optional[NodeConstraint]:
        """Resolve the applicable constraint for a module."""

        ordered_constraints: list[NodeConstraint] = []

        if self.default_node_constraint is not None:
            ordered_constraints.append(self.default_node_constraint)

        default_tensor_node = self._node_constraint_from_tensor_entry(
            self.default_tensor_constraint
        )
        if default_tensor_node is not None and not default_tensor_node.is_empty():
            ordered_constraints.append(default_tensor_node)

        for module_type, constraint in self.node_constraint_by_node_type.items():
            if isinstance(module, module_type):
                ordered_constraints.append(constraint)

        for module_type, tensor_map in self.tensor_constraint_by_node_type.items():
            if isinstance(module, module_type):
                tensor_node = self._node_constraint_from_tensor_entry(tensor_map)
                if tensor_node is not None and not tensor_node.is_empty():
                    ordered_constraints.append(tensor_node)

        if module_name in self.node_constraint_by_node_name:
            ordered_constraints.append(self.node_constraint_by_node_name[module_name])

        if module_name in self.tensor_constraint_by_node_name:
            tensor_node = self._node_constraint_from_tensor_entry(
                self.tensor_constraint_by_node_name[module_name]
            )
            if tensor_node is not None and not tensor_node.is_empty():
                ordered_constraints.append(tensor_node)

        if not ordered_constraints:
            return None

        resolved = NodeConstraint()
        for constraint in ordered_constraints:
            if constraint is None or constraint.is_empty():
                continue
            resolved = resolved.merged_with(constraint)

        return resolved if not resolved.is_empty() else None

    def updateConstraints(self, order: str = "top_down") -> None:
        """
        Invoke ``update_constraints`` on all registered node constraints.

        Args:
            order: Direction hint (``"top_down"`` or ``"bottom_up"``) forwarded to
                each constraint.
        """

        order_normalized = order.lower()
        if order_normalized not in {"top_down", "bottom_up"}:
            raise ValueError("order must be 'top_down' or 'bottom_up'")

        visited: set[int] = set()

        def _visit(constraint: Optional[NodeConstraint]) -> None:
            if constraint is None:
                return
            ident = id(constraint)
            if ident in visited:
                return
            visited.add(ident)
            constraint.update_constraints(order=order_normalized)

        _visit(self.default_node_constraint)
        for constraint in self.node_constraint_by_node_type.values():
            _visit(constraint)
        for constraint in self.node_constraint_by_node_name.values():
            _visit(constraint)

    @staticmethod
    def _normalise_tensor_sequence(
        value: Optional[Union[TensorConstraint, Sequence[Optional[TensorConstraint]]]]
    ) -> Optional[list[Optional[TensorConstraint]]]:
        if value is None:
            return None
        if isinstance(value, TensorConstraint):
            return [value]
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            normalised: list[Optional[TensorConstraint]] = []
            for item in value:
                if item is None or isinstance(item, TensorConstraint):
                    normalised.append(copy.deepcopy(item) if item is not None else None)
                else:
                    raise TypeError(
                        f"Expected TensorConstraint or None, got {type(item).__name__}"
                    )
            return normalised
        raise TypeError(
            "Tensor constraints must be TensorConstraint instances or sequences thereof."
        )

    def _node_constraint_from_tensor_entry(
        self,
        entry: Optional[
            Union[TensorConstraint, TensorConstraintMapping]
        ],
    ) -> Optional[NodeConstraint]:
        if entry is None:
            return None

        if isinstance(entry, TensorConstraint):
            node = NodeConstraint()
            node.updateActivationConstraint(
                inputs=[entry], weights=[entry], outputs=[entry]
            )
            return node

        if isinstance(entry, dict):
            node = NodeConstraint()
            inputs = self._normalise_tensor_sequence(entry.get("inputs"))
            weights = self._normalise_tensor_sequence(entry.get("weights"))
            outputs = self._normalise_tensor_sequence(entry.get("outputs"))
            node.updateActivationConstraint(
                inputs=inputs,
                weights=weights,
                outputs=outputs,
            )
            return node

        raise TypeError(
            "Tensor constraint entries must be TensorConstraint instances or dicts "
            "with 'inputs'/'weights'/'outputs' keys."
        )
