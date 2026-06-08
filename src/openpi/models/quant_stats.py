import functools
import json
import os

import jax
import jax.numpy as jnp
import numpy as np


_RECORDS: dict[str, dict[str, object]] = {}
_COUNTS: dict[str, int] = {}
_TRACED_COMPONENTS: set[str] = set()


def _write(component: str, before_rms, after_rms, before_max, after_max, mse) -> None:
    path = os.environ.get("VLA_QUANT_CHANNEL_STATS")
    if not path:
        return
    step = _COUNTS.get(component, 0)
    _COUNTS[component] = step + 1
    if step >= int(os.environ.get("VLA_QUANT_MAX_STEPS", "12")):
        return
    _RECORDS[f"{component}__step{step}"] = {
        "component": component,
        "step": step,
        "channel_rms_before": np.asarray(before_rms, dtype=np.float32).reshape(-1).tolist(),
        "channel_rms_after": np.asarray(after_rms, dtype=np.float32).reshape(-1).tolist(),
        "channel_max_abs_before": np.asarray(before_max, dtype=np.float32).reshape(-1).tolist(),
        "channel_max_abs_after": np.asarray(after_max, dtype=np.float32).reshape(-1).tolist(),
        "channel_quantization_mse": np.asarray(mse, dtype=np.float32).reshape(-1).tolist(),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump({"records": list(_RECORDS.values())}, stream)


def maybe_log(component: str, original, quantized) -> None:
    if not os.environ.get("VLA_QUANT_CHANNEL_STATS"):
        return
    if component in _TRACED_COMPONENTS:
        return
    _TRACED_COMPONENTS.add(component)
    reduce_axes = tuple(range(original.ndim - 1))
    original_f = original.astype(jnp.float32)
    quantized_f = quantized.astype(jnp.float32)
    jax.debug.callback(
        functools.partial(_write, component),
        jnp.sqrt(jnp.mean(jnp.square(original_f), axis=reduce_axes)),
        jnp.sqrt(jnp.mean(jnp.square(quantized_f), axis=reduce_axes)),
        jnp.max(jnp.abs(original_f), axis=reduce_axes),
        jnp.max(jnp.abs(quantized_f), axis=reduce_axes),
        jnp.mean(jnp.square(original_f - quantized_f), axis=reduce_axes),
    )
