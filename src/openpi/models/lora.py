import math
import os
import re

import flax.linen as nn
import flax.struct as struct
import jax
import jax.numpy as jnp
import numpy as np

import openpi.shared.array_typing as at
import openpi.models.quant_stats as quant_stats

_VLA_QUANT_DUMPS: dict[str, np.ndarray] = {}
_VLA_QUANT_CALLS: dict[str, int] = {}


def _vla_uniform_quantize(x, bits: int):
    if bits <= 0:
        return x
    qmax = (2 ** (bits - 1)) - 1
    scale = jnp.maximum(jnp.max(jnp.abs(x.astype(jnp.float32))) / max(qmax, 1), jnp.asarray(1e-8, dtype=jnp.float32))
    q = jnp.clip(jnp.round(x.astype(jnp.float32) / scale), -qmax, qmax)
    return (q * scale).astype(x.dtype)


def _vla_wht(x):
    n = x.shape[-1]
    if n & (n - 1):
        return x
    y = x.astype(jnp.float32)
    width = 1
    while width < n:
        y = y.reshape(*y.shape[:-1], n // (2 * width), 2, width)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = jnp.concatenate([a + b, a - b], axis=-1).reshape(*x.shape[:-1], n)
        width *= 2
    return y / jnp.sqrt(jnp.asarray(n, dtype=jnp.float32))


def _vla_itq3s_weight_reconstruct(w):
    y = _vla_wht(w)
    scale = jnp.maximum((2.0 / 3.0) * jnp.mean(jnp.abs(y.astype(jnp.float32))), 1e-8)
    q = jnp.where(y > scale / 2, 1.0, jnp.where(y < -scale / 2, -1.0, 0.0))
    return _vla_wht(q * scale).astype(w.dtype)


def _vla_maybe_quantvla_dot(x, w, *, enabled: bool, component: str):
    if (
        not enabled
        or os.environ.get("VLA_QUANT_MODE") != "quantvla_itq3s"
        or int(os.environ.get("VLA_QUANT_LIVE_BITS", "0")) <= 0
    ):
        return x, w
    act_bits = int(os.environ.get("VLA_QUANT_ACT_BITS", "8"))
    weight_bits = int(os.environ.get("VLA_QUANT_WEIGHT_BITS", "3"))
    xq = _vla_uniform_quantize(x, act_bits)
    if weight_bits <= 0:
        wq = w
    elif weight_bits == 3:
        wq = _vla_itq3s_weight_reconstruct(w)
    else:
        wq = _vla_uniform_quantize(w, weight_bits)
    quant_stats.maybe_log(f"{component}_activation", x, xq)
    quant_stats.maybe_log(f"{component}_weight", w, wq)
    return xq, wq


def _vla_log(component: str, x, x_quant=None) -> None:
    dump_path = os.environ.get("VLA_QUANT_DUMP_NPZ")
    if not dump_path:
        return

    def _callback(orig, quant=None):
        step = _VLA_QUANT_CALLS.get(component, 0)
        _VLA_QUANT_CALLS[component] = step + 1
        if step >= int(os.environ.get("VLA_QUANT_MAX_STEPS", "12")):
            return
        max_values = int(os.environ.get("VLA_QUANT_MAX_VALUES", "65536"))
        tensors = [(component, orig)]
        if quant is not None:
            tensors.append((f"{component}_quant", quant))
        for name, value in tensors:
            flat = np.asarray(value, dtype=np.float32).reshape(-1)
            if flat.size > max_values:
                stride = max(1, flat.size // max_values)
                flat = flat[::stride][:max_values]
            _VLA_QUANT_DUMPS[f"{name}__step{step}"] = flat
        os.makedirs(os.path.dirname(dump_path), exist_ok=True)
        np.savez_compressed(dump_path, **_VLA_QUANT_DUMPS)

    if x_quant is None:
        jax.debug.callback(lambda orig: _callback(orig, None), x)
    else:
        jax.debug.callback(_callback, x, x_quant)


@struct.dataclass
class LoRAConfig:
    """Configuration for LoRA."""

    # LoRA rank.
    rank: int
    # LoRA scaling factor.
    alpha: float = 1.0
    # Initialization function for LoRA parameters.
    init_fn: nn.initializers.Initializer = nn.initializers.normal(stddev=0.01)
    # Enable rank-stabilized LoRA: https://arxiv.org/pdf/2312.03732
    rslora: bool = False
    # Axes in the weight to apply LoRA to. Should typically be the last two axes.
    axes: tuple[int, int] = (-2, -1)
    # Axis label which is used by LoRA in einsum equations. Must not be present in the original equation.
    label: str = "L"

    @property
    def scaling_value(self) -> float:
        return self.alpha / math.sqrt(self.rank) if self.rslora else self.alpha / self.rank


class Einsum(nn.Module):
    """Einsum with LoRA support. Can be used as a drop-in replacement for the Gemma Einsum."""

    # Shape of the weight.
    shape: tuple[int, ...]
    # Initialization function for the weight.
    init_fn: nn.initializers.Initializer = nn.initializers.zeros
    # If not None, apply LoRA to the weight.
    lora_config: LoRAConfig | None = None

    def setup(self):
        self.w = self.param("w", self.init_fn, self.shape)

        if config := self.lora_config:
            # Setup LoRA parameters.
            shape_a, shape_b = list(self.shape), list(self.shape)
            shape_a[config.axes[1]] = config.rank
            shape_b[config.axes[0]] = config.rank
            self.w_a = self.param("lora_a", config.init_fn, shape_a)
            self.w_b = self.param("lora_b", config.init_fn, shape_b)

    @nn.compact
    def __call__(self, eqn: str, x):
        dtype = x.dtype  # original dtype, could be half-precision
        result = jnp.einsum(eqn, x, self.w.astype(dtype))

        if config := self.lora_config:
            eqn_a, eqn_b = self._make_lora_eqns(eqn)
            lora = jnp.einsum(eqn_a, x, self.w_a.astype(dtype))
            lora = jnp.einsum(eqn_b, lora, self.w_b.astype(dtype))
            result = result + lora * config.scaling_value

        return result

    def _make_lora_eqns(self, eqn: str) -> tuple[str, str]:
        if "L" in eqn:
            raise ValueError(f"L already in eqn: {eqn}")
        if not (m := re.match("(.*),(.*)->(.*)", eqn)):
            raise ValueError(f"Unsupported einsum eqn: {eqn}")
        lhs, rhs, out = m.groups()

        assert self.lora_config is not None
        a_label, b_label = (rhs[x] for x in self.lora_config.axes)
        label = self.lora_config.label

        a_rhs = rhs.replace(b_label, label)
        a_out = out.replace(b_label, label)
        eqn_a = f"{lhs},{a_rhs}->{a_out}"

        b_rhs = rhs.replace(a_label, label)
        eqn_b = f"{a_out},{b_rhs}->{out}"

        return eqn_a, eqn_b


class FeedForward(nn.Module):
    """Feed forward module."""

    features: int
    hidden_dim: int
    # If not None, apply LoRA to the weight.
    lora_config: LoRAConfig | None = None
    quantize: bool = False

    def setup(self):
        self.w_gating = self.param(
            "gating_einsum",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
            (2, self.features, self.hidden_dim),
        )
        self.w_linear = self.param(
            "linear",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1),
            (self.hidden_dim, self.features),
        )
        self.w_gating_lora = None
        self.w_linear_lora = None
        if self.lora_config:
            # Setup LoRA parameters.
            # TODO: follow up with a simplified init_fn api.
            self.w_gating_lora = (
                self.param("gating_einsum_lora_a", self.lora_config.init_fn, (2, self.features, self.lora_config.rank)),
                self.param(
                    "gating_einsum_lora_b", self.lora_config.init_fn, (2, self.lora_config.rank, self.hidden_dim)
                ),
            )
            self.w_linear_lora = (
                self.param("linear_lora_a", self.lora_config.init_fn, (self.hidden_dim, self.lora_config.rank)),
                self.param("linear_lora_b", self.lora_config.init_fn, (self.lora_config.rank, self.features)),
            )

    @nn.compact
    def __call__(self, x):
        dtype = x.dtype  # original dtype, could be half-precision
        x_dot, w_gate0 = _vla_maybe_quantvla_dot(
            x, self.w_gating[0], enabled=self.quantize, component="pi05_mlp_gate0"
        )
        ff_gate = self._dot(
            x_dot,
            w_gate0,
            None if self.w_gating_lora is None else (self.w_gating_lora[0][0], self.w_gating_lora[1][0]),
        )
        gate_value = nn.gelu(ff_gate)

        x_dot, w_gate1 = _vla_maybe_quantvla_dot(
            x, self.w_gating[1], enabled=self.quantize, component="pi05_mlp_gate1"
        )
        ff1 = self._dot(
            x_dot,
            w_gate1,
            None if self.w_gating_lora is None else (self.w_gating_lora[0][1], self.w_gating_lora[1][1]),
        )
        activations = gate_value * ff1

        activations_dot, w_linear = _vla_maybe_quantvla_dot(
            activations, self.w_linear, enabled=self.quantize, component="pi05_mlp_output"
        )
        outputs = self._dot(activations_dot, w_linear, self.w_linear_lora)
        if (
            self.quantize
            and os.environ.get("VLA_QUANT_MODE") == "quantvla_itq3s"
            and int(os.environ.get("VLA_QUANT_LIVE_BITS", "0")) > 0
        ):
            _vla_log("pi05_mlp", x, outputs)
        assert outputs.dtype == dtype
        return outputs

    def _dot(self, x: at.Array, w: at.Array, lora_weights: tuple[at.Array, at.Array] | None) -> at.Array:
        base = jnp.dot(x, w.astype(x.dtype))
        if lora_weights is None:
            return base
        return base + jnp.dot(jnp.dot(x, lora_weights[0].astype(x.dtype)), lora_weights[1].astype(x.dtype))
