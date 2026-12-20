import math
from dataclasses import dataclass
from types import MappingProxyType

METRIC_TYPES = {
    'phase_time': 'number',
    'avg_wait': 'number',
    'green_occupancy': 'number',
    'red_occupancy': 'number',
    'ns_occupancy': 'number',
    'ew_occupancy': 'number',
    'ns_green': 'boolean',
    'emergency_on_green': 'boolean',
    'emergency_on_red': 'boolean',
}


def _problem(step, junction_id, metrics):
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        return f'step must be an int >= 0, got {step!r}'
    if not isinstance(junction_id, str) or not junction_id:
        return f'junction_id must be a non-empty string, got {junction_id!r}'
    missing = [name for name in METRIC_TYPES if name not in metrics]
    if missing:
        return f'metrics is missing: {", ".join(missing)}'
    unknown = [name for name in metrics if name not in METRIC_TYPES]
    if unknown:
        return f'metrics has unknown names: {", ".join(unknown)}'
    for name, kind in METRIC_TYPES.items():
        value = metrics[name]
        if kind == 'boolean' and not isinstance(value, bool):
            return f'{name} must be True or False, got {value!r}'
        if kind == 'number':
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return f'{name} must be a finite number, got {value!r}'
    return None


@dataclass(frozen=True)
class TelemetryRecord:
    """What one junction looked like at one step. Nothing in it can change after creation.

    metrics is a read-only view over a private copy of the nine metric values.

    Requires: step is a non-bool int >= 0; junction_id is a non-empty str;
              metrics is a mapping with exactly the keys in METRIC_TYPES and valid finite/bool values.
    Effects: none (defensively copies metrics into a MappingProxyType).
    Returns: an immutable TelemetryRecord instance.
    Raises: ValueError if any field or metric fails validation.
    """
    step: int
    junction_id: str
    metrics: object

    def __post_init__(self):
        """Requires: self.step, self.junction_id, and self.metrics were set on construction.
        Effects: validates all invariants and replaces self.metrics with MappingProxyType(dict(self.metrics)).
        Returns: None.
        Raises: ValueError if _problem(self.step, self.junction_id, self.metrics) reports an invalid field.
        """
        problem = _problem(self.step, self.junction_id, self.metrics)
        if problem:
            raise ValueError(problem)
        object.__setattr__(self, 'metrics', MappingProxyType(dict(self.metrics)))
