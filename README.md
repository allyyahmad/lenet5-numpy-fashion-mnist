# LeNet-5 from Scratch in NumPy — Fashion-MNIST

![tests](https://github.com/allyyahmad/lenet5-numpy-fashion-mnist/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Fashion--MNIST-informational)
![License](https://img.shields.io/badge/License-MIT-green)

This is a convolutional neural network built **without any deep-learning framework**. Convolution, pooling, backpropagation, dropout, and the SGD and Adam optimisers are all implemented in NumPy, in a single readable module: [`numpy_cnn.py`](numpy_cnn.py). Every layer is **verified against numerical gradients** by a test suite that runs on each push.

**Test accuracy: 91.1%** on Fashion-MNIST with the classic 61,706-parameter LeNet-5 architecture.

<p align="center">
  <img src="assets/feature_maps.png" alt="Learned first-layer filters and feature maps on a test image" width="100%">
</p>

## Results

5,000 training images are held out for validation, and the 10,000-image test set is used once, at the end.

| Model | Parameters | Epochs | Val accuracy | **Test accuracy** |
|---|---|---|---|---|
| MLP 784 → 256 → 128 → 10 (baseline) | 235,146 | 10 | 89.54% | 89.01% |
| LeNet-5 classic (tanh + average pooling) | 61,706 | 8 | 89.88% | 89.31% |
| LeNet-5 modern (ReLU + max pooling) | 61,706 | 8 | 89.70% | 89.47% |
| **LeNet-5 modern + data augmentation** | **61,706** | **30** | **91.12%** | **91.14%** |

<p align="center">
  <img src="assets/learning_curves.png" alt="Validation accuracy and loss per epoch for all four models" width="95%">
</p>

- **LeNet-5 beats an MLP with almost 4× as many parameters.** Weight sharing and local receptive fields build in the spatial structure that the MLP has to learn.
- **Without augmentation, every model overfits at about 89.5–90% within 5–8 epochs.** Random flips and 2-pixel shifts, plus a longer step-decay schedule, add another 1.7 points.
- **Classic vs modern LeNet-5 is a tie at equal budget.** The convolutional structure matters more than the choice of activation or pooling.

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion matrix and per-class accuracy" width="100%">
</p>

**Shirt is the hard class (73.8%).** It is confused with T-shirt/top, pullover and coat. Trousers, bags, sandals and ankle boots are 97–99% correct. Many of the model's most confident mistakes are genuinely ambiguous:

<p align="center">
  <img src="assets/misclassified.png" alt="The model's most confident mistakes on the test set" width="100%">
</p>

## Implementation

| Component | How it works |
|---|---|
| `Conv2D` | **im2col**: `sliding_window_view` turns every 5×5 receptive field into a matrix row, so the forward pass is one matrix multiplication. The backward pass computes `dW = gᵀ·cols` and scatters input gradients back with 25 vectorised adds (col2im). |
| `MaxPool2D` / `AvgPool2D` | 2×2 blocks via reshape. Max pooling stores each block's argmax and routes the gradient only there. |
| `Dense`, `ReLU`, `Tanh`, `Dropout`, `Flatten` | Standard layers with cached forward values. Inverted dropout. |
| Loss | Numerically stable softmax + cross-entropy with the combined gradient `(p − y)/N` |
| Optimisers | SGD with momentum; Adam with bias correction and optional decoupled weight decay |
| Augmentation | Random horizontal flip + random shift of up to 2 px, applied per mini-batch |
| Initialisation | He initialisation, `N(0, 2/fan_in)` |

**Making it fast enough to train on a CPU.** The first version needed about 4 minutes per epoch. Profiling led to three fixes:
1. **Skip the input gradient of the first convolution.** The image doesn't need a gradient, and this step was 64% of the run time.
2. **Run in float32 throughout.** The tests use float64.
3. **Lay out the col2im buffer contiguously** before scattering.

With these, an epoch over 55,000 images takes about 30–70 s on a laptop CPU.

### Verification

[`tests/test_numpy_cnn.py`](tests/test_numpy_cnn.py) has 18 tests:
- Forward passes of the convolution (with and without padding) and of max pooling are checked against **naive loop implementations**.
- Every layer's input and parameter gradients are checked against **central-difference numerical gradients** (relative error < 1e-6).
- The full LeNet-5 is gradient-checked end to end, in both its classic and modern form.

The notebook repeats the full-network check; the maximum relative error is 1e-8.

```bash
pytest tests -v
```

## What changed from the first version

The original notebook was unfinished and never trained a model. Its bugs:
- **Softmax divided by `sum(z)` instead of `sum(exp(z))`.**
- **The convolution overwrote its accumulated sum with the bias** (`=` instead of `+=`).
- **The backward pass had mismatched shapes.**
- **Max pooling was an empty function.**

The rewrite moves the layers into a tested, vectorised module, then trains, compares and analyses four models in a fully executed notebook.

## Project structure

```
├── numpy_cnn.py                       # Layers, loss, optimisers, training loop, LeNet-5 and MLP builders
├── tests/test_numpy_cnn.py            # Forward checks vs naive loops + numerical gradient checks
├── lenet5_fashion_mnist.ipynb         # Data → gradient check → MLP baseline → LeNet-5 variants → evaluation → feature maps
├── lenet5_fashion_mnist_weights.npz   # Trained weights of the final model (91.14% test accuracy)
├── assets/                            # Figures used in this README
├── data/                              # Fashion-MNIST CSVs go here (not committed)
└── .github/workflows/tests.yml        # CI: runs the test suite on every push
```

## Getting started

```bash
git clone https://github.com/allyyahmad/lenet5-numpy-fashion-mnist.git
cd lenet5-numpy-fashion-mnist
pip install -r requirements.txt
pytest tests                       # verify the implementation (a few seconds)
kaggle datasets download -d zalando-research/fashionmnist -p data --unzip
```

Alternatively, download `fashion-mnist_train.csv` and `fashion-mnist_test.csv` from [Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist) into `data/`. The full notebook trains four models and takes about 35–50 minutes on a CPU.

To use the trained model without retraining:

```python
import numpy as np
from numpy_cnn import lenet5

model = lenet5()
weights = np.load("lenet5_fashion_mnist_weights.npz")
state = [{} for _ in model.parametric]
for key, value in weights.items():
    layer, name = key.split("_")
    state[int(layer)][name] = value
model.set_state(state)
predictions = model.predict(images)   # images: float32 array of shape (N, 1, 28, 28), scaled to [0, 1]
```

## Related

- [MNIST neural network from scratch](https://github.com/allyyahmad/mnist-neural-network-from-scratch): the fully-connected NumPy network this project builds on.

## License

[MIT](LICENSE). Fashion-MNIST is © Zalando SE and is also MIT-licensed.

**Reference:** Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition", *Proceedings of the IEEE*, 1998.
