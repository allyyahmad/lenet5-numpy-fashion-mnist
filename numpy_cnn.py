"""A small convolutional-network library written in pure NumPy.

Every layer implements ``forward(x, training)`` and ``backward(grad)``.
Layers with weights expose them in ``params`` and their gradients in ``grads``
(dicts with the same keys), which is all the optimisers need.

Convolution is vectorised with im2col: each receptive field becomes one row of a
matrix, so the convolution becomes a single matrix multiplication.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# --------------------------------------------------------------------------- layers
class Layer:
    params: dict
    grads: dict

    def __init__(self):
        self.params, self.grads = {}, {}

    def forward(self, x, training=True):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError


class Conv2D(Layer):
    """2-D convolution, stride 1, zero padding. Input/output layout: (N, C, H, W)."""

    def __init__(self, in_channels, out_channels, kernel_size, padding=0, rng=None, dtype=np.float64,
                 input_grad=True):
        super().__init__()
        rng = rng or np.random.default_rng()
        fan_in = in_channels * kernel_size * kernel_size
        shape = (out_channels, in_channels, kernel_size, kernel_size)
        self.params["W"] = rng.normal(0, np.sqrt(2.0 / fan_in), shape).astype(dtype)
        self.params["b"] = np.zeros(out_channels, dtype=dtype)
        self.k, self.pad = kernel_size, padding
        # The first layer's input is the image itself, whose gradient is never needed; skipping
        # it removes the most expensive step of the backward pass.
        self.input_grad = input_grad

    def forward(self, x, training=True):
        p, k = self.pad, self.k
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p))) if p else x
        n, c, h, w = xp.shape
        ho, wo = h - k + 1, w - k + 1
        # (N, C, Ho, Wo, k, k) -> (N*Ho*Wo, C*k*k)
        windows = sliding_window_view(xp, (k, k), axis=(2, 3))
        cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c * k * k)
        W = self.params["W"]
        out = cols @ W.reshape(W.shape[0], -1).T + self.params["b"]
        self.cache = (cols, xp.shape, ho, wo)
        return out.reshape(n, ho, wo, -1).transpose(0, 3, 1, 2)

    def backward(self, grad):
        cols, xp_shape, ho, wo = self.cache
        n, c, _, _ = xp_shape
        W, k, p = self.params["W"], self.k, self.pad
        f = W.shape[0]
        g = grad.transpose(0, 2, 3, 1).reshape(-1, f)  # (N*Ho*Wo, F)
        self.grads["W"] = (g.T @ cols).reshape(W.shape)
        self.grads["b"] = g.sum(axis=0)
        if not self.input_grad:
            return None
        # col2im: (N*Ho*Wo, C*k*k) -> contiguous (k, k, N, C, Ho, Wo), then scatter each kernel offset back
        dcols = np.ascontiguousarray((g @ W.reshape(f, -1)).reshape(n, ho, wo, c, k, k).transpose(4, 5, 0, 3, 1, 2))
        dxp = np.zeros(xp_shape, dtype=grad.dtype)
        for i in range(k):
            for j in range(k):
                dxp[:, :, i:i + ho, j:j + wo] += dcols[i, j]
        return dxp[:, :, p:-p, p:-p] if p else dxp


class MaxPool2D(Layer):
    """Non-overlapping 2x2 max pooling (stride 2)."""

    def forward(self, x, training=True):
        n, c, h, w = x.shape
        blocks = x.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // 2, w // 2, 4)
        self.idx = blocks.argmax(axis=-1)
        self.shape = x.shape
        return np.take_along_axis(blocks, self.idx[..., None], axis=-1)[..., 0]

    def backward(self, grad):
        n, c, h, w = self.shape
        d = np.zeros((n, c, h // 2, w // 2, 4), dtype=grad.dtype)
        np.put_along_axis(d, self.idx[..., None], grad[..., None], axis=-1)
        return d.reshape(n, c, h // 2, w // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)


class AvgPool2D(Layer):
    """Non-overlapping 2x2 average pooling (stride 2), as in the original LeNet-5."""

    def forward(self, x, training=True):
        n, c, h, w = x.shape
        self.shape = x.shape
        return x.reshape(n, c, h // 2, 2, w // 2, 2).mean(axis=(3, 5))

    def backward(self, grad):
        return np.repeat(np.repeat(grad, 2, axis=2), 2, axis=3) / 4.0


class ReLU(Layer):
    def forward(self, x, training=True):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask


class Tanh(Layer):
    def forward(self, x, training=True):
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad):
        return grad * (1.0 - self.out ** 2)


class Flatten(Layer):
    def forward(self, x, training=True):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, grad):
        return grad.reshape(self.shape)


class Dense(Layer):
    def __init__(self, in_features, out_features, rng=None, dtype=np.float64):
        super().__init__()
        rng = rng or np.random.default_rng()
        self.params["W"] = rng.normal(0, np.sqrt(2.0 / in_features), (in_features, out_features)).astype(dtype)
        self.params["b"] = np.zeros(out_features, dtype=dtype)

    def forward(self, x, training=True):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad):
        self.grads["W"] = self.x.T @ grad
        self.grads["b"] = grad.sum(axis=0)
        return grad @ self.params["W"].T


class Dropout(Layer):
    def __init__(self, rate, rng=None):
        super().__init__()
        self.rate, self.rng = rate, rng or np.random.default_rng()

    def forward(self, x, training=True):
        if not training or self.rate == 0:
            self.mask = None
            return x
        self.mask = ((self.rng.random(x.shape) >= self.rate) / (1.0 - self.rate)).astype(x.dtype)
        return x * self.mask

    def backward(self, grad):
        return grad if self.mask is None else grad * self.mask


# --------------------------------------------------------------------------- loss
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def softmax_cross_entropy(logits, y):
    """Mean cross-entropy for integer labels ``y``; returns (loss, dlogits)."""
    probs = softmax(logits)
    n = logits.shape[0]
    loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())
    d = probs.copy()
    d[np.arange(n), y] -= 1.0
    return loss, (d / n).astype(logits.dtype)


# --------------------------------------------------------------------------- model
class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x, training=True):
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
            if grad is None:  # first layer skipped its input gradient
                break
        return grad

    @property
    def parametric(self):
        return [layer for layer in self.layers if layer.params]

    def n_params(self):
        return sum(v.size for layer in self.parametric for v in layer.params.values())

    def predict_logits(self, x, batch_size=1000):
        return np.concatenate([self.forward(x[i:i + batch_size], training=False)
                               for i in range(0, len(x), batch_size)])

    def predict(self, x, batch_size=1000):
        return self.predict_logits(x, batch_size).argmax(axis=1)

    def get_state(self):
        return [{k: v.copy() for k, v in layer.params.items()} for layer in self.parametric]

    def set_state(self, state):
        for layer, p in zip(self.parametric, state):
            for k, v in p.items():
                layer.params[k][...] = v


# --------------------------------------------------------------------------- optimisers
class SGD:
    def __init__(self, model, lr=0.01, momentum=0.9):
        self.model, self.lr, self.momentum = model, lr, momentum
        self.v = [{k: np.zeros_like(v) for k, v in l.params.items()} for l in model.parametric]

    def step(self):
        for layer, v in zip(self.model.parametric, self.v):
            for k in layer.params:
                v[k] = self.momentum * v[k] - self.lr * layer.grads[k]
                layer.params[k] += v[k]


class Adam:
    def __init__(self, model, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.model, self.lr, self.b1, self.b2, self.eps, self.wd = model, lr, beta1, beta2, eps, weight_decay
        self.m = [{k: np.zeros_like(v) for k, v in l.params.items()} for l in model.parametric]
        self.v = [{k: np.zeros_like(v) for k, v in l.params.items()} for l in model.parametric]
        self.t = 0

    def step(self):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for layer, m, v in zip(self.model.parametric, self.m, self.v):
            for k, p in layer.params.items():
                g = layer.grads[k]
                if self.wd and k == "W":  # decoupled weight decay (AdamW) on weights only
                    p -= self.lr * self.wd * p
                m[k] = self.b1 * m[k] + (1 - self.b1) * g
                v[k] = self.b2 * v[k] + (1 - self.b2) * g * g
                p -= self.lr * (m[k] / c1) / (np.sqrt(v[k] / c2) + self.eps)


# --------------------------------------------------------------------------- training
def train_epoch(model, optimizer, x, y, batch_size=64, rng=None, augment=None):
    """One pass over (x, y) in shuffled mini-batches; returns (mean loss, accuracy)."""
    rng = rng or np.random.default_rng()
    order = rng.permutation(len(x))
    total_loss, correct = 0.0, 0
    for start in range(0, len(x), batch_size):
        idx = order[start:start + batch_size]
        xb, yb = x[idx], y[idx]
        if augment is not None:
            xb = augment(xb, rng)
        logits = model.forward(xb, training=True)
        loss, grad = softmax_cross_entropy(logits, yb)
        model.backward(grad)
        optimizer.step()
        total_loss += loss * len(idx)
        correct += (logits.argmax(axis=1) == yb).sum()
    return total_loss / len(x), correct / len(x)


def evaluate(model, x, y, batch_size=1000):
    logits = model.predict_logits(x, batch_size)
    loss, _ = softmax_cross_entropy(logits, y)
    return loss, (logits.argmax(axis=1) == y).mean()


def random_shift_flip(xb, rng, max_shift=2):
    """Light augmentation for (N, 1, 28, 28) images: random horizontal flip + shift of up to ``max_shift`` px."""
    out = xb.copy()
    flip = rng.random(len(xb)) < 0.5
    out[flip] = out[flip, :, :, ::-1]
    padded = np.pad(out, ((0, 0), (0, 0), (max_shift, max_shift), (max_shift, max_shift)))
    dy, dx = rng.integers(0, 2 * max_shift + 1, size=(2, len(xb)))
    h, w = xb.shape[2:]
    for i in range(len(xb)):
        out[i] = padded[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w]
    return out


# --------------------------------------------------------------------------- architectures
def lenet5(activation="relu", pooling="max", dropout=0.0, seed=0, dtype=np.float32):
    """LeNet-5 for 28x28 inputs (C1 uses padding 2, giving the classic 32x32 geometry).

    C1 conv 6@5x5 -> S2 pool -> C3 conv 16@5x5 -> S4 pool -> C5 dense 120 -> F6 dense 84 -> 10
    """
    rng = np.random.default_rng(seed)
    act = {"relu": ReLU, "tanh": Tanh}[activation]
    pool = {"max": MaxPool2D, "avg": AvgPool2D}[pooling]
    layers = [
        Conv2D(1, 6, 5, padding=2, rng=rng, dtype=dtype, input_grad=False), act(), pool(),  # 6 x 14 x 14
        Conv2D(6, 16, 5, rng=rng, dtype=dtype), act(), pool(),                           # 16 x 5 x 5
        Flatten(),
        Dense(16 * 5 * 5, 120, rng=rng, dtype=dtype), act(),
    ]
    if dropout:
        layers.append(Dropout(dropout, rng=rng))
    layers += [Dense(120, 84, rng=rng, dtype=dtype), act()]
    if dropout:
        layers.append(Dropout(dropout, rng=rng))
    layers.append(Dense(84, 10, rng=rng, dtype=dtype))
    return Sequential(layers)


def mlp(hidden=(256, 128), seed=0, dtype=np.float32):
    """Fully-connected baseline operating on flattened 28x28 images."""
    rng = np.random.default_rng(seed)
    layers, prev = [Flatten()], 784
    for h in hidden:
        layers += [Dense(prev, h, rng=rng, dtype=dtype), ReLU()]
        prev = h
    layers.append(Dense(prev, 10, rng=rng, dtype=dtype))
    return Sequential(layers)
