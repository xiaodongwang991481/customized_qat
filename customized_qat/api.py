from __future__ import annotations

import copy
import logging
import types
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple, Union

import torch
from torch import nn
from torch.ao.quantization import QConfigMapping, get_default_qat_qconfig_mapping
from torch.ao.quantization.fake_quantize import FakeQuantize
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from torch.fx import GraphModule

from .constraints import NodeConstraint, QuantizationConstraintSet, TensorConstraint

logger = logging.getLogger(__name__)

ExampleInputs = Union[torch.Tensor, Tuple[Any, ...], Dict[str, Any]]

# Attributes that typically store activation observers/fake quantizers.
_OUTPUT_OBSERVER_ATTRS: Sequence[str] = (
    "activation_post_process",
    "activation_post_process0",
    "activation_post_process_0",
    "output_activation_post_process",
    "activation_fake_quant",
    "output_fake_quant",
)

# Attributes that may store input observers/fake quantizers.
_INPUT_OBSERVER_ATTRS: Sequence[str] = (
    "activation_pre_process",
    "activation_pre_process0",
    "activation_pre_process_0",
    "input_activation_post_process",
    "input_fake_quant",
    "pre_activation_fake_quant",
)

# Attributes that typically store weight fake-quant modules.
_WEIGHT_OBSERVER_ATTRS: Sequence[str] = (
    "weight_fake_quant",
    "weight_fake_quantizer",
)


def _normalize_example_inputs(example_inputs: ExampleInputs) -> ExampleInputs:
    if isinstance(example_inputs, dict):
        return example_inputs
    if isinstance(example_inputs, tuple):
        return example_inputs
    return (example_inputs,)


def _ensure_patch_for_observer(observer: nn.Module) -> None:
    """
    Wraps the observer's calculate_qparams so that all registered scale
    constraints are enforced every time new qparams are computed.
    """
    if hasattr(observer, "_customized_qat_original_calculate_qparams"):
        return

    if not hasattr(observer, "calculate_qparams"):
        raise AttributeError(
            f"Observer of type {type(observer).__qualname__} does not "
            "define calculate_qparams."
        )

    # Keep a reference to the original implementation so we can restore or wrap it.
    original = observer.calculate_qparams

    def patched(self, *args, **kwargs):
        scale, zero_point = original(*args, **kwargs)
        constraints = getattr(
            self, "_customized_qat_tensor_constraints", {}
        )  # type: ignore[attr-defined]
        # Apply all registered constraints sequentially so later registrations win.
        for constraint in constraints.values():
            scale, zero_point = constraint.apply(scale, zero_point)
        return scale, zero_point

    observer._customized_qat_original_calculate_qparams = original  # type: ignore[attr-defined]
    observer.calculate_qparams = types.MethodType(patched, observer)  # type: ignore[assignment]
    observer._customized_qat_tensor_constraints = {}  # type: ignore[attr-defined]


def _apply_tensor_constraint_now(module: nn.Module, constraint: TensorConstraint) -> None:
    """
    Applies the constraint to any existing scale / zero-point buffers on the module so
    previously computed quantization parameters honour it immediately.
    """
    scale_attrs = ("scale", "weight_scale")
    zero_point_attrs = ("zero_point", "weight_zero_point")

    for attr in scale_attrs:
        if hasattr(module, attr):
            tensor = getattr(module, attr)
            if torch.is_tensor(tensor):
                adjusted = constraint.apply_scale(tensor.detach())
                with torch.no_grad():
                    tensor.copy_(adjusted.to(tensor.device, dtype=tensor.dtype))

    for attr in zero_point_attrs:
        if hasattr(module, attr):
            tensor = getattr(module, attr)
            if torch.is_tensor(tensor):
                adjusted = constraint.apply_zero_point(tensor.detach())
                with torch.no_grad():
                    tensor.copy_(adjusted.to(tensor.device, dtype=tensor.dtype))


def _register_tensor_constraint(
    observer: nn.Module,
    constraint: TensorConstraint,
    key: str,
) -> None:
    _ensure_patch_for_observer(observer)
    constraints: Dict[str, TensorConstraint] = getattr(
        observer, "_customized_qat_tensor_constraints"
    )
    # Preserve insertion order while allowing overrides.
    if key in constraints:
        del constraints[key]
    # Newer constraints are appended, guaranteeing the constraint map iterates
    # in application order from broad to specific.
    constraints[key] = constraint
    _apply_tensor_constraint_now(observer, constraint)

    if constraint.quantized_datatype and hasattr(observer, "dtype"):
        try:
            observer.dtype = getattr(torch, constraint.quantized_datatype)
        except AttributeError:
            logger.warning(
                "Observer %s does not recognise dtype '%s'",
                key,
                constraint.quantized_datatype,
            )


def _iter_observers_from_attribute(module: nn.Module, attr_name: str) -> Iterable[nn.Module]:
    """
    Returns an iterator over observer-like modules stored under the provided attribute.
    Handles direct modules, ModuleList, and nested tuples/lists.
    """
    if not hasattr(module, attr_name):
        return []

    attr_value = getattr(module, attr_name)
    if attr_value is None:
        return []

    def _flatten(value):
        if isinstance(value, nn.Module):
            yield value
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from _flatten(item)

    return list(_flatten(attr_value))


def _normalize_order(order: str) -> str:
    order_normalized = order.lower()
    if order_normalized not in {"top_down", "bottom_up"}:
        raise ValueError("constraint application order must be 'top_down' or 'bottom_up'")
    return order_normalized


class _ConstraintApplier:
    def __init__(self, constraints: QuantizationConstraintSet, *, order: str = "top_down"):
        self.constraints = constraints
        self.order = _normalize_order(order)

    def apply(self, model: nn.Module) -> None:
        modules = list(model.named_modules())
        if self.order == "bottom_up":
            modules = list(reversed(modules))

        for module_name, module in modules:
            node_constraint = self.constraints.resolve(module_name, module)
            if node_constraint is None:
                continue

            self._apply_to_module(module_name, module, node_constraint)

    def _apply_to_module(
        self, module_name: str, module: nn.Module, constraint: NodeConstraint
    ) -> None:
        applied_any = False

        if isinstance(module, FakeQuantize):
            tensor_constraint = constraint.resolve_for_tensor(
                ["tensor", "output[0]", "output"]
            )
            if tensor_constraint:
                self._apply_constraint_to_observer(
                    module, tensor_constraint, f"{module_name}:tensor"
                )
                applied_any = True

        applied_any |= self._apply_grouped_constraints(
            module_name,
            module,
            constraint,
            attribute_names=_INPUT_OBSERVER_ATTRS,
            base_key="input",
        )
        applied_any |= self._apply_grouped_constraints(
            module_name,
            module,
            constraint,
            attribute_names=_OUTPUT_OBSERVER_ATTRS,
            base_key="output",
        )
        applied_any |= self._apply_grouped_constraints(
            module_name,
            module,
            constraint,
            attribute_names=_WEIGHT_OBSERVER_ATTRS,
            base_key="weight",
        )

        if not applied_any:
            logger.debug(
                "No quantization observers found for module '%s' to satisfy constraint %s",
                module_name,
                constraint,
            )
        else:
            self._invoke_constraint_hook(module, constraint)

    def _apply_grouped_constraints(
        self,
        module_name: str,
        module: nn.Module,
        constraint: NodeConstraint,
        *,
        attribute_names: Sequence[str],
        base_key: str,
    ) -> bool:
        applied_any = False
        for attr in attribute_names:
            observers = list(_iter_observers_from_attribute(module, attr))
            for index, observer in enumerate(observers):
                tensor_constraint = constraint.resolve_for_tensor(
                    self._candidate_tensor_ids(base_key, index)
                )
                if tensor_constraint is None:
                    continue
                applied_any = True
                self._apply_constraint_to_observer(
                    observer,
                    tensor_constraint,
                    f"{module_name}:{base_key}[{index}]",
                )
        return applied_any

    @staticmethod
    def _candidate_tensor_ids(base_key: str, index: int) -> Sequence[str]:
        candidates = [
            f"{base_key}[{index}]",
            f"{base_key}:{index}",
        ]
        candidates.append(base_key)
        return candidates

    @staticmethod
    def _apply_constraint_to_observer(
        observer: nn.Module, constraint: TensorConstraint, key: str
    ) -> None:
        if not hasattr(observer, "calculate_qparams"):
            logger.warning(
                "Unable to apply constraint to %s because it lacks calculate_qparams",
                key,
            )
            return
        _register_tensor_constraint(observer, constraint, key)

    @staticmethod
    def _first_observer(module: nn.Module, attr_names: Sequence[str]) -> Optional[nn.Module]:
        for attr in attr_names:
            for observer in _iter_observers_from_attribute(module, attr):
                return observer
        return None

    def _invoke_constraint_hook(self, module: nn.Module, constraint: NodeConstraint) -> None:
        if not hasattr(constraint, "after_apply"):
            return

        input_observer = self._first_observer(module, _INPUT_OBSERVER_ATTRS)
        weight_observer = self._first_observer(module, _WEIGHT_OBSERVER_ATTRS)
        output_observer = self._first_observer(module, _OUTPUT_OBSERVER_ATTRS)

        constraint.after_apply(
            module,
            input_observer=input_observer,
            weight_observer=weight_observer,
            output_observer=output_observer,
        )


def prepare_model_for_constrained_qat(
    float_model: nn.Module,
    example_inputs: ExampleInputs,
    constraints: Optional[QuantizationConstraintSet] = None,
    *,
    backend: str = "fbgemm",
    qconfig_mapping: Optional[QConfigMapping] = None,
    backend_config: Optional[Any] = None,
    prepare_kwargs: Optional[Dict[str, Any]] = None,
    constraint_application_order: str = "top_down",
) -> GraphModule:
    """
    Prepare a floating-point model for QAT while attaching custom scale constraints.

    Args:
        float_model: The floating-point ``nn.Module`` to be quantized.
        example_inputs: Sample inputs used to trace the model via FX.
        constraints: Constraint set describing scale limitations per module.
        backend: Backend name passed to PyTorch's default QAT qconfig mapping.
        qconfig_mapping: Optional custom ``QConfigMapping``. If omitted a default QAT
            mapping for the selected backend is used.
        backend_config: Optional backend configuration forwarded to ``prepare_fx``.
        prepare_kwargs: Additional keyword arguments forwarded to ``prepare_fx``.
        constraint_application_order: Direction to walk the module hierarchy when applying
            node constraints (``"top_down"`` or ``"bottom_up"``).

    Returns:
        Prepared ``GraphModule`` ready for QAT.
    """

    if prepare_kwargs is None:
        prepare_kwargs = {}

    # Operate on a defensive copy so the caller's original model remains untouched.
    model_copy = copy.deepcopy(float_model)
    model_copy.train(float_model.training)
    inputs = _normalize_example_inputs(example_inputs)

    if qconfig_mapping is None:
        # Match PyTorch's default QAT behaviour when no explicit mapping is provided.
        qconfig_mapping = get_default_qat_qconfig_mapping(backend)

    prepared = prepare_fx(
        model_copy,
        qconfig_mapping,
        inputs,
        backend_config=backend_config,
        **prepare_kwargs,
    )

    if constraints is not None:
        _ConstraintApplier(
            constraints, order=constraint_application_order
        ).apply(prepared)

    return prepared


def apply_constraints_to_prepared_model(
    prepared_model: nn.Module,
    constraints: QuantizationConstraintSet,
    *,
    application_order: str = "top_down",
) -> None:
    """
    Applies a constraint set to an already prepared model in-place.
    Useful when the preparation happened outside of this module.
    """

    _ConstraintApplier(constraints, order=application_order).apply(prepared_model)


def convert_qat_model_with_constraints(
    prepared_qat_model: nn.Module,
    *,
    constraints: Optional[QuantizationConstraintSet] = None,
    backend_config: Optional[Any] = None,
    convert_kwargs: Optional[Dict[str, Any]] = None,
    constraint_application_order: str = "top_down",
) -> nn.Module:
    """
    Convert a QAT-prepared model to a quantized model, re-applying constraints
    to ensure the most recent quantization parameters honour them.
    """

    if convert_kwargs is None:
        convert_kwargs = {}

    if constraints is not None:
        # Constraints must be re-applied because prepare_fx may re-create or reset observers.
        _ConstraintApplier(
            constraints, order=constraint_application_order
        ).apply(prepared_qat_model)

    quantized_model = convert_fx(
        prepared_qat_model,
        backend_config=backend_config,
        **convert_kwargs,
    )

    return quantized_model


def quantize_model_with_constraints(
    float_model: nn.Module,
    example_inputs: ExampleInputs,
    constraints: Optional[QuantizationConstraintSet] = None,
    *,
    backend: str = "fbgemm",
    qconfig_mapping: Optional[QConfigMapping] = None,
    backend_config: Optional[Any] = None,
    prepare_kwargs: Optional[Dict[str, Any]] = None,
    convert_kwargs: Optional[Dict[str, Any]] = None,
    calibrate_fn: Optional[Callable[[nn.Module], None]] = None,
    constraint_application_order: str = "top_down",
) -> nn.Module:
    """
    High level helper that prepares, optionally calibrates, and converts a
    floating-point model to a quantized model honouring the provided constraints.

    Args:
        float_model: Floating-point model to convert.
        example_inputs: Sample inputs for FX tracing.
        constraints: Scale constraint collection.
        backend: Backend passed to default QAT qconfig mapping.
        qconfig_mapping: Optional explicit qconfig mapping.
        backend_config: Optional backend configuration.
        prepare_kwargs: Extra kwargs for ``prepare_fx``.
        convert_kwargs: Extra kwargs for ``convert_fx``.
        calibrate_fn: Optional callable invoked with the prepared model prior to
            conversion. This can run calibration or fine-tuning passes.
        constraint_application_order: Direction to traverse the module tree when applying
            constraints (``"top_down"`` or ``"bottom_up"``).

    Returns:
        Quantized PyTorch module.
    """

    if convert_kwargs is None:
        convert_kwargs = {}

    prepared = prepare_model_for_constrained_qat(
        float_model,
        example_inputs,
        constraints=constraints,
        backend=backend,
        qconfig_mapping=qconfig_mapping,
        backend_config=backend_config,
        prepare_kwargs=prepare_kwargs,
        constraint_application_order=constraint_application_order,
    )

    if calibrate_fn is not None:
        # Allow users to perform calibration/fine-tuning before the final convert step.
        calibrate_fn(prepared)

    quantized = convert_qat_model_with_constraints(
        prepared,
        constraints=constraints,
        backend_config=backend_config,
        convert_kwargs=convert_kwargs,
        constraint_application_order=constraint_application_order,
    )

    return quantized
