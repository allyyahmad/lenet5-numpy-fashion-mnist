"""Correctness tests: forward passes vs naive loops, backward passes vs numerical gradients."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from numpy_cnn import (AvgPool2D, Conv2D, Dense, Dropout, MaxPool2D, ReLU, Sequential, Tanh,  # noqa: E402
                       lenet5, softmax, softmax_cross_entropy)

RNG = np.random.default_rng(0)


def numerical_grad(f, x, eps=1e-6):
    """Central-difference gradient of scalar function f with respect to array x (modified in place)."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def rel_error(a, b):
    return np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b)))


def check_layer(layer, x):
    """Compare analytic input and parameter gradients of a layer with numerical ones."""
    upstream = RNG.normal(size=layer.forward(x).shape)
    loss = lambda: np.sum(layer.forward(x) * upstream)
    layer.forward(x)
    dx = layer.backward(upstream)
    assert rel_error(dx, numerical_grad(loss, x)) < 1e-6
    for k, p in layer.params.items():
        layer.forward(x)
        layer.backward(upstream)
        analytic = layer.grads[k].copy()
        assert rel_error(analytic, numerical_grad(loss, p)) < 1e-6, k


def naive_conv(x, W, b, pad):
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    n, _, h, w = xp.shape
    f, _, k, _ = W.shape
    out = np.zeros((n, f, h - k + 1, w - k + 1))
    for i in range(n):
        for o in range(f):
            for r in range(h - k + 1):
                for c in range(w - k + 1):
                    out[i, o, r, c] = np.sum(xp[i, :, r:r + k, c:c + k] * W[o]) + b[o]
    return out


@pytest.mark.parametrize("pad", [0, 2])
def test_conv_forward_matches_naive(pad):
    layer = Conv2D(3, 4, 3, padding=pad, rng=RNG)
    layer.params["b"] = RNG.normal(size=4)
    x = RNG.normal(size=(2, 3, 6, 6))
    np.testing.assert_allclose(layer.forward(x), naive_conv(x, layer.params["W"], layer.params["b"], pad), atol=1e-12)


def test_maxpool_forward_matches_naive():
    x = RNG.normal(size=(2, 3, 6, 8))
    expected = np.array([[[[x[n, c, 2 * i:2 * i + 2, 2 * j:2 * j + 2].max() for j in range(4)] for i in range(3)]
                          for c in range(3)] for n in range(2)])
    np.testing.assert_allclose(MaxPool2D().forward(x), expected)


@pytest.mark.parametrize("pad", [0, 1, 2])
def test_conv_gradients(pad):
    check_layer(Conv2D(2, 3, 3, padding=pad, rng=RNG), RNG.normal(size=(2, 2, 5, 5)))


@pytest.mark.parametrize("layer_cls", [MaxPool2D, AvgPool2D])
def test_pool_gradients(layer_cls):
    check_layer(layer_cls(), RNG.normal(size=(2, 3, 4, 6)))


@pytest.mark.parametrize("layer", [Dense(5, 4, rng=RNG), ReLU(), Tanh()])
def test_elementwise_and_dense_gradients(layer):
    x = RNG.normal(size=(3, 5)) + 0.1  # keep ReLU inputs away from the kink at 0
    check_layer(layer, x)


def test_softmax_cross_entropy_gradient():
    logits, y = RNG.normal(size=(4, 10)), np.array([1, 3, 0, 9])
    _, d = softmax_cross_entropy(logits, y)
    num = numerical_grad(lambda: softmax_cross_entropy(logits, y)[0], logits)
    assert rel_error(d, num) < 1e-6
    np.testing.assert_allclose(softmax(logits).sum(axis=1), 1.0)


def test_dropout_is_identity_at_inference():
    x = RNG.normal(size=(4, 8))
    np.testing.assert_array_equal(Dropout(0.5, rng=RNG).forward(x, training=False), x)


@pytest.mark.parametrize("activation,pooling", [("relu", "max"), ("tanh", "avg")])
def test_full_lenet5_gradient(activation, pooling):
    """End-to-end check on the actual architecture (28x28 input, 2 images)."""
    model = lenet5(activation=activation, pooling=pooling, seed=1, dtype=np.float64)
    x, y = RNG.normal(size=(2, 1, 28, 28)), np.array([3, 7])
    loss_fn = lambda: softmax_cross_entropy(model.forward(x), y)[0]
    _, grad = softmax_cross_entropy(model.forward(x), y)
    model.backward(grad)
    for layer in model.parametric:
        for k, p in layer.params.items():
            analytic = layer.grads[k].copy()
            # check a random subset of entries to keep the test fast
            idx = [tuple(RNG.integers(0, s) for s in p.shape) for _ in range(15)]
            for i in idx:
                old = p[i]
                p[i] = old + 1e-6
                fp = loss_fn()
                p[i] = old - 1e-6
                fm = loss_fn()
                p[i] = old
                num = (fp - fm) / 2e-6
                assert abs(num - analytic[i]) <= 1e-6 + 1e-4 * abs(num), (type(layer).__name__, k, i)


def test_first_conv_can_skip_input_gradient():
    layer = Conv2D(1, 2, 3, rng=RNG, input_grad=False)
    x = RNG.normal(size=(2, 1, 5, 5))
    assert layer.backward(np.ones_like(layer.forward(x))) is None
    assert layer.grads["W"].shape == layer.params["W"].shape


def test_float32_model_stays_float32():
    model = lenet5(seed=0, dtype=np.float32)
    logits = model.forward(RNG.random((3, 1, 28, 28)).astype(np.float32))
    assert logits.dtype == np.float32


def test_lenet5_parameter_count():
    assert lenet5().n_params() == 61_706
