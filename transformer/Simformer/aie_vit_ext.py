"""hls4ml extension layers for the AIE4ML ViT flow.

This module registers two custom Keras layers so an ordinary (batched, 4-D)
Vision-Transformer definition can be parsed by hls4ml and lowered by the AIE
backend:

  * ``QMatMul``        — a batched token-token matmul (Q·Kᵀ and attn·V). Parsed
                         into an hls4ml ``BatchedMatMul`` layer that the AIE
                         backend decomposes into per-head rank-2 matmuls.
  * ``TakeClassToken`` — slices token 0 out of a ``(batch, N, D)`` sequence for
                         the classifier head. Parsed into an hls4ml
                         ``ClassTokenSlice`` layer that the AIE backend lowers to
                         a slice (view) op.

Usage::

    from aie_vit_ext import QMatMul, TakeClassToken, register_aie_vit_extensions
    register_aie_vit_extensions()          # call once, before config/convert
    ...build model with QMatMul / TakeClassToken...

The Keras layers are deliberately identical in behaviour to the ones previously
inlined in ``vit_qkeras.py`` so existing checkpoints keep loading.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras.layers import Layer as KerasLayer

import hls4ml
from hls4ml.model.attributes import Attribute
from hls4ml.model.layers import Layer as HLSLayer
from hls4ml.model.layers import register_layer
from hls4ml.converters.keras_v2_to_hls import parse_default_keras_layer


# --------------------------------------------------------------------------- #
# Keras layers (used when building the model)
# --------------------------------------------------------------------------- #
class QMatMul(KerasLayer):
    """Batched matmul of two token tensors, with an optional 1/sqrt(d) scale.

    Inputs are a list ``[a, b]`` shaped ``(batch, heads, N, d)``. ``transpose_b``
    gives the Q·Kᵀ score matrix.
    """

    def __init__(self, transpose_b=False, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.transpose_b = bool(transpose_b)
        self.scale = float(scale)

    def call(self, inputs):
        a, b = inputs
        out = tf.matmul(a, b, transpose_b=self.transpose_b)
        if self.scale != 1.0:
            out = out * self.scale
        return out

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"transpose_b": self.transpose_b, "scale": self.scale})
        return cfg


class TakeClassToken(KerasLayer):
    """Slice out token 0 (the class token) for the classification head."""

    def call(self, x):
        return x[:, 0]


# --------------------------------------------------------------------------- #
# hls4ml IR layers (what the parsers emit; the AIE frontend reads these)
# --------------------------------------------------------------------------- #
class BatchedMatMul(HLSLayer):
    """Runtime matmul of two activation tensors (rank >= 2, optionally batched)."""

    _expected_attributes = [
        Attribute('transpose_b', value_type=bool, default=False),
        Attribute('scale', value_type=float, default=1.0),
    ]

    def initialize(self):
        assert len(self.inputs) == 2, 'BatchedMatMul expects exactly two inputs'
        inp1 = self.get_input_variable(self.inputs[0])
        inp2 = self.get_input_variable(self.inputs[1])
        if self.get_attr('transpose_b'):
            # (..., M, K) x (..., N, K)^T -> (..., M, N)
            shape = list(inp1.shape[:-1]) + [inp2.shape[-2]]
        else:
            # (..., M, K) x (..., K, N) -> (..., M, N)
            shape = list(inp1.shape[:-1]) + [inp2.shape[-1]]
        self.add_output_variable(shape)


class ClassTokenSlice(HLSLayer):
    """Take a single token (index 0) along the sequence axis: (N, D) -> (1, D)."""

    def initialize(self):
        inp = self.get_input_variable()
        # keep rank 2 so the downstream classifier Dense still sees a matrix
        self.add_output_variable([1, inp.shape[-1]])


# --------------------------------------------------------------------------- #
# Keras -> hls4ml parse handlers
# --------------------------------------------------------------------------- #
def parse_qmatmul_layer(keras_layer, input_names, input_shapes, data_reader):
    layer = parse_default_keras_layer(keras_layer, input_names)
    layer['class_name'] = 'BatchedMatMul'
    cfg = keras_layer['config']
    layer['transpose_b'] = bool(cfg.get('transpose_b', False))
    layer['scale'] = float(cfg.get('scale', 1.0))

    a, b = input_shapes[0], input_shapes[1]
    if layer['transpose_b']:
        out = [a[0]] + list(a[1:-1]) + [b[-2]]
    else:
        out = [a[0]] + list(a[1:-1]) + [b[-1]]
    return layer, out


def parse_take_class_token_layer(keras_layer, input_names, input_shapes, data_reader):
    layer = parse_default_keras_layer(keras_layer, input_names)
    layer['class_name'] = 'ClassTokenSlice'
    a = input_shapes[0]                       # [batch, N, D]
    out = [a[0], 1, a[-1]]                     # [batch, 1, D]
    return layer, out


_REGISTERED = False


def register_aie_vit_extensions():
    """Register the QMatMul / TakeClassToken parsers + IR layers (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    hls4ml.converters.register_keras_v2_layer_handler('QMatMul', parse_qmatmul_layer)
    hls4ml.converters.register_keras_v2_layer_handler('TakeClassToken', parse_take_class_token_layer)
    register_layer('BatchedMatMul', BatchedMatMul)
    register_layer('ClassTokenSlice', ClassTokenSlice)
    _REGISTERED = True


# Custom-object dict for tf.keras.models.load_model(...)
CUSTOM_OBJECTS = {'QMatMul': QMatMul, 'TakeClassToken': TakeClassToken}
