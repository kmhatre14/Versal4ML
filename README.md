<p align="center">
  <img src="https://github.com/dimdano/aie4ml/blob/main/docs/aie4ml_logo_big.png" alt="aie4ml" width="600"/>
</p>

[![License](https://img.shields.io/badge/License-Apache_2.0-red.svg)](https://opensource.org/licenses/Apache-2.0)

# Versal4ML

**Versal4ML** is an end-to-end compiler that deploys a neural network on a heterogeneous **AMD Versal** device:
the **AI Engine (AIE) array** and the **programmable logic (PL)**. From one Keras or ONNX description it deploys a
complete design that builds with **AMD Vitis** and runs on the board.


Versal4ML builds on two open-source compilers:

- [`aie4ml`](https://github.com/dimdano/aie4ml), which compiles neural networks for the AIE array. Versal4ML extends
  it with the decomposition of multi-head attention and with a path to hardware.
- [`hls4ml`](https://github.com/fastmachinelearning/hls4ml), which provides the PL operators. Versal4ML integrates it
  so that single operators, subgraphs or whole models can be moved to the PL.

The decision to place each operator on the AIE array or on the PL is the user's choice.

## Three implementation styles

| Style | What runs where | How to select it |
| --- | --- | --- |
| AIE-only | every operator on the AIE array | `target='hardware'`, no layer marked for the PL |
| Hybrid AIE+PL | you choose per layer | `target='hardware'` and `run_on = 'pl'` on the chosen layers |
| PL-only | the whole model as one PL kernel | `target='pl'` |


## What Versal4ML generates

For one model and one configuration, the Versal4ML project contains:

- **AIE kernels and graph** for the operators placed on the AIE array.
- **PL kernels** (HLS, from hls4ml) for the operators placed on the PL.
- **Integration kernels**:
  - model I/O kernels that move data between DRAM and the design;
  - AIE-PL interface kernels that carry data between the AIE array and the PL kernels.
- **A host application** (XRT) and the **system configuration** (stream connections, clocks).
- **A Makefile** that runs the whole flow: AIE compile, HLS, link, host build and packaging.
- **Timing instrumentation** in the PL that measures latency and throughput on the board.


## Current support

- **Models:** multilayer perceptrons and transformer encoders (multi-head attention, layer normalization, MLP block,
  residual connections).
- **On the AIE array:** Dense, matrix products, element-wise Add, quantized LayerNorm, quantized Softmax (a calibrated
  surrogate), and the data-movement operators.
- **On the PL:** Dense, Softmax and LayerNorm as single operators, a group of consecutive layers, or the whole model.
- **Frontends:** Keras / QKeras through hls4ml, and ONNX. The placement of layers on the PL is set in the hls4ml
  configuration.
- **Data type:** 8-bit integer tensors; the model has to be quantized (for example with QKeras).
- **Devices:** the hardware flow is developed and tested on the **VEK280** (AIE-ML, `xilinx_vek280_base_202520_1`).

## Prerequisites

- AMD Vitis 2025.2 and a valid AIE tools license.
- Python 3.10+.
- Optional: [`hls4ml`](https://github.com/fastmachinelearning/hls4ml) if using the hls4ml frontend integration.

## Frontend Compatibility

The ONNX path is the recommended route for operator-level compiler development and for models that already express quantized tensors and Q/DQ boundaries explicitly. The hls4ml path is intended for MLP-style pipelines at the moment.

## Installation

```bash
pip install aie4ml
```

For the ONNX frontend (recommended path), also install ONNX and onnxruntime:

```bash
pip install onnx
```

Install hls4ml only if you need the hls4ml frontend/backend integration:

```bash
pip install hls4ml
```

## Documentation & Tutorials

Documentation and usage: [https://github.com/dimdano/aie4ml](https://github.com/dimdano/aie4ml)

Tutorial 1: [`tutorials/tutorial_1.ipynb`](tutorials/tutorial_1.ipynb)
Tutorial 2: [`tutorials/tutorial_2.ipynb`](tutorials/tutorial_2.ipynb)

General `hls4ml` concepts: [https://fastmachinelearning.org/hls4ml](https://fastmachinelearning.org/hls4ml)


## Maintainer

`aie4ml` is developed and maintained by [Dimitrios Danopoulos](https://github.com/dimdano).

## Citation

If `aie4ml` contributes to your research, please cite the corresponding publications:

```bibtex
@INPROCEEDINGS{11552717,
  author={Danopoulos, Dimitrios and Lupi, Enrico and Sun, Chang and Dittmeier, Sebastian and Kagan, Michael and Loncar, Vladimir and Pierini, Maurizio},
  booktitle={2026 IEEE 34th Annual International Symposium on Field-Programmable Custom Computing Machines (FCCM)},
  title={AIE4ML: An End-to-End Framework for Compiling Neural Networks for the Next Generation of AMD AI Engines},
  year={2026},
  volume={},
  number={},
  pages={176-184},
  keywords={Tiles;Modeling;Arrays;Kernel;Memory;Information rates;Throughput;System-on-chip;Loading;Engines;ai engines;hls4ml;aie4ml;versal;acceleration;inference},
  doi={10.1109/FCCM68464.2026.00035}}
```

```bibtex
@misc{danopoulos2026tamingexponentialfastsoftmax,
      title={Taming the Exponential: A Fast Softmax Surrogate for Integer-Native Edge Inference},
      author={Dimitrios Danopoulos and Enrico Lupi and Michael Kagan and Maurizio Pierini},
      year={2026},
      eprint={2604.02292},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2604.02292},
}
```
