import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import tf2onnx
import onnx

import hls4ml


np.random.seed(42)
tf.random.set_seed(42)

SEQ_LEN     = 16
D_MODEL     = 64
NUM_HEADS   = 4
OUT_FEATURES = 64


class QuantizedMultiHeadAttention(layers.Layer):
    """
    Multi-head self-attention where Q/K/V projections and the
    output projection use QDense (quantized weights/biases).
    The attention weights are also quantized after softmax.
    """

    def __init__(self, d_model, num_heads, bits=8, **kwargs):
        super().__init__(**kwargs)
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_head    = d_model // num_heads
        self.d_model   = d_model

        kq = quantized_bits(bits, 0, alpha=1)
        bq = quantized_bits(bits, 2, alpha=1)

        self.q_proj   = QDense(d_model, kernel_quantizer=kq, bias_quantizer=bq, name="q_proj")
        self.k_proj   = QDense(d_model, kernel_quantizer=kq, bias_quantizer=bq, name="k_proj")
        self.v_proj   = QDense(d_model, kernel_quantizer=kq, bias_quantizer=bq, name="v_proj")
        self.out_proj = QDense(d_model, kernel_quantizer=kq, bias_quantizer=bq, name="out_proj")

        # Quantize attention weights (post-softmax) and output
        self.attn_quant = QActivation(quantized_bits(bits, 2), name="attn_weight_quant")
        self.out_quant  = QActivation(quantized_bits(bits, 2), name="mha_out_quant")

    def call(self, x):
        B = tf.shape(x)[0]
        S = tf.shape(x)[1]

        Q = self.q_proj(x)   # (B, S, D_MODEL)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # Split into heads: (B, S, D_MODEL) -> (B, num_heads, S, d_head)
        def split_heads(t):
            t = tf.reshape(t, (B, S, self.num_heads, self.d_head))
            return tf.transpose(t, [0, 2, 1, 3])

        Q = split_heads(Q)
        K = split_heads(K)
        V = split_heads(V)

        # Scaled dot-product attention
        scale  = tf.math.sqrt(tf.cast(self.d_head, tf.float32))
        scores = tf.matmul(Q, K, transpose_b=True) / scale  # (B, H, S, S)
        weights = tf.nn.softmax(scores, axis=-1)
        weights = self.attn_quant(weights)                   # quantize attention weights

        context = tf.matmul(weights, V)                      # (B, H, S, d_head)
        context = tf.transpose(context, [0, 2, 1, 3])        # (B, S, H, d_head)
        context = tf.reshape(context, (B, S, self.d_model))  # (B, S, D_MODEL)

        out = self.out_proj(context)
        out = self.out_quant(out)
        return out


def build_qkeras_model(seq_len=SEQ_LEN, d_model=D_MODEL,
                       num_heads=NUM_HEADS, out_features=OUT_FEATURES):
    bits = 8

    inputs = tf.keras.Input(shape=(seq_len, d_model), name="inp")

    # Quantize inputs
    x = QActivation(quantized_bits(bits, 2), name="input_quant")(inputs)

    # Quantized multi-head self-attention
    x = QuantizedMultiHeadAttention(d_model, num_heads, bits=bits, name="qmha")(x)

    # Pool across sequence dimension
    x = layers.GlobalAveragePooling1D(name="gap")(x)

    # Feed-forward head (quantized)
    x = QDense(256,
               kernel_quantizer=quantized_bits(bits, 0, alpha=1),
               bias_quantizer=quantized_bits(bits, 2, alpha=1),
               name="qfc1")(x)
    x = QActivation(quantized_relu(bits, 0), name="qrelu1")(x)

    x = QDense(out_features,
               kernel_quantizer=quantized_bits(bits, 0, alpha=1),
               bias_quantizer=quantized_bits(bits, 2, alpha=1),
               name="qfc2")(x)
    outputs = QActivation(quantized_bits(bits, 2), name="output_quant")(x)

    return Model(inputs, outputs, name="qkeras_mha_model")


BATCH    = 8
ITERS    = 10
PLATFORM = 'xilinx_vek280_base_202520_1'

model = build_qkeras_model()
model.compile(optimizer=Adam(1e-3), loss="mse")
model.summary()

# Export model to ONNX for visualization (e.g. with Netron)
_input_spec = (tf.TensorSpec((None, SEQ_LEN, D_MODEL), tf.float32, name='input'),)
onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=_input_spec, opset=13)
onnx.save(onnx_model, 'qkeras_mha_model.onnx')
print('ONNX model saved to qkeras_mha_model.onnx  (open with Netron to visualize)')

# HLS config
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')

# Set output precision for the final linear layer
cfg['LayerName']['qfc2']['Precision']        = 'fixed<8,3,TRN,WRAP,0>'
cfg.setdefault('LayerName', {}).setdefault('qfc2_linear', {})
cfg['LayerName'].setdefault('qfc2_linear', {})['Precision'] = 'fixed<8,3,TRN,WRAP,0>'

print('Layer precision summary:')
for name, layer_cfg in cfg.get('LayerName', {}).items():
    print(f"  {name}: {layer_cfg.get('Precision', {})}")

# NOTE: hls4ml AIE backend support for MultiHeadAttention is experimental.
# Uncomment the block below once your hls4ml version supports it.
#
# BATCH    = 8
# ITERS    = 10
# PLATFORM = 'xilinx_vek280_base_202520_1'
#
aie_model = hls4ml.converters.convert_from_keras_model(
    model,
    hls_config=cfg,
    output_dir='proj_aie_mha',
    backend='aie',
    project_name='proj_aie_mha',
    batch_size=BATCH,
    iterations=ITERS,
    part=PLATFORM,
)
aie_model.write()
# aie_model.compile()
# aie_model.build()
#
# x     = np.random.random((BATCH, SEQ_LEN, D_MODEL)).astype(np.float32)
# y_aie = aie_model.predict(x, simulator='aie')[:BATCH]
