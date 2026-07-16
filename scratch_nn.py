"""
scratch_nn.py
=============
A feedforward neural network implemented from absolute scratch using only NumPy.

Every piece of the math is written out explicitly:
    - forward propagation
    - backpropagation (manual chain rule, layer by layer)
    - mini-batch gradient descent
    - numerical gradient checking (to prove the analytic gradients are correct)

No TensorFlow, no PyTorch, no autograd of any kind.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Activation functions and their derivatives
# ---------------------------------------------------------------------------

def sigmoid(z):
    z = np.clip(z, -500, 500)  # avoid overflow
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(a):
    # 'a' is the already-computed activation sigmoid(z)
    return a * (1.0 - a)


def relu(z):
    return np.maximum(0, z)


def relu_prime(a):
    # derivative w.r.t. pre-activation, approximated from the activation itself
    return (a > 0).astype(a.dtype)


def tanh(z):
    return np.tanh(z)


def tanh_prime(a):
    return 1.0 - a ** 2


def linear(z):
    return z


def linear_prime(a):
    return np.ones_like(a)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)  # numerical stability
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_prime),
    "relu": (relu, relu_prime),
    "tanh": (tanh, tanh_prime),
    "linear": (linear, linear_prime),
    "softmax": (softmax, None),  # softmax derivative folded into the loss
}


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def mse_loss(y_pred, y_true):
    return np.mean(np.sum((y_pred - y_true) ** 2, axis=1)) / 2.0


def mse_grad(y_pred, y_true):
    return (y_pred - y_true) / y_pred.shape[0]


def cross_entropy_loss(y_pred, y_true):
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))


def cross_entropy_softmax_grad(y_pred, y_true):
    # When the last layer is softmax + cross entropy, the combined
    # gradient simplifies beautifully to (y_pred - y_true) / N
    return (y_pred - y_true) / y_pred.shape[0]


LOSSES = {
    "mse": (mse_loss, mse_grad),
    "cross_entropy": (cross_entropy_loss, cross_entropy_softmax_grad),
}


# ---------------------------------------------------------------------------
# Neural network
# ---------------------------------------------------------------------------

class NeuralNetwork:
    """
    A configurable fully-connected feedforward network.

    layer_sizes: e.g. [input_dim, hidden1, hidden2, ..., output_dim]
    activations: list of activation names, one per layer transition
                 (length == len(layer_sizes) - 1)
    loss: "mse" or "cross_entropy" (use cross_entropy with a final 'softmax' activation)
    """

    def __init__(self, layer_sizes, activations, loss="cross_entropy", seed=42):
        assert len(activations) == len(layer_sizes) - 1, \
            "Need exactly one activation per layer transition"

        self.layer_sizes = layer_sizes
        self.activation_names = activations
        self.loss_name = loss
        self.loss_fn, self.loss_grad_fn = LOSSES[loss]

        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            # He/Xavier-ish initialization depending on activation
            if activations[i] == "relu":
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(1.0 / fan_in)
            W = rng.normal(0, scale, size=(fan_in, fan_out))
            b = np.zeros((1, fan_out))
            self.weights.append(W)
            self.biases.append(b)

        # caches populated during forward(), used by backward()
        self._z_cache = []
        self._a_cache = []

    # ------------------------------------------------------------------
    # Forward propagation
    # ------------------------------------------------------------------
    def forward(self, X):
        """Run X through the network. Returns final activations.
        Also caches every layer's z (pre-activation) and a (post-activation)
        for use in backprop and for visualization."""
        self._z_cache = []
        self._a_cache = [X]
        a = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            act_fn, _ = ACTIVATIONS[self.activation_names[i]]
            a = act_fn(z)
            self._z_cache.append(z)
            self._a_cache.append(a)
        return a

    # ------------------------------------------------------------------
    # Backpropagation
    # ------------------------------------------------------------------
    def backward(self, y_true):
        """
        Compute dL/dW and dL/db for every layer using manual backprop.
        Must be called immediately after forward().
        Returns (grads_W, grads_b) lists, ordered input->output.
        """
        n_layers = len(self.weights)
        grads_W = [None] * n_layers
        grads_b = [None] * n_layers

        y_pred = self._a_cache[-1]

        # delta at the output layer
        last_act = self.activation_names[-1]
        if last_act == "softmax" and self.loss_name == "cross_entropy":
            # combined softmax + cross-entropy gradient
            delta = self.loss_grad_fn(y_pred, y_true)
        else:
            dL_da = self.loss_grad_fn(y_pred, y_true)
            _, act_prime = ACTIVATIONS[last_act]
            delta = dL_da * act_prime(y_pred)

        for layer in reversed(range(n_layers)):
            a_prev = self._a_cache[layer]  # activation feeding INTO this layer
            grads_W[layer] = a_prev.T @ delta
            grads_b[layer] = np.sum(delta, axis=0, keepdims=True)

            if layer > 0:
                # propagate delta backwards through this layer's weights
                da_prev = delta @ self.weights[layer].T
                prev_act = self.activation_names[layer - 1]
                _, act_prime = ACTIVATIONS[prev_act]
                a_prev_val = self._a_cache[layer]  # == activation of layer-1 output
                delta = da_prev * act_prime(a_prev_val)

        return grads_W, grads_b

    # ------------------------------------------------------------------
    # Parameter update (vanilla mini-batch gradient descent)
    # ------------------------------------------------------------------
    def update(self, grads_W, grads_b, lr):
        for i in range(len(self.weights)):
            self.weights[i] -= lr * grads_W[i]
            self.biases[i] -= lr * grads_b[i]

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def train(self, X, y, epochs=200, lr=0.1, batch_size=32, verbose=False,
              on_epoch_end=None):
        """
        Full-batch or mini-batch gradient descent.
        on_epoch_end(epoch, loss) is an optional callback, handy for
        live-updating a GUI loss curve.
        """
        n = X.shape[0]
        history = []
        for epoch in range(epochs):
            perm = np.random.permutation(n)
            X_shuf, y_shuf = X[perm], y[perm]
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                end = start + batch_size
                xb, yb = X_shuf[start:end], y_shuf[start:end]
                y_pred = self.forward(xb)
                loss = self.loss_fn(y_pred, yb)
                grads_W, grads_b = self.backward(yb)
                self.update(grads_W, grads_b, lr)
                epoch_loss += loss
                n_batches += 1
            epoch_loss /= max(n_batches, 1)
            history.append(epoch_loss)
            if verbose and epoch % max(1, epochs // 10) == 0:
                print(f"epoch {epoch:4d}  loss={epoch_loss:.5f}")
            if on_epoch_end is not None:
                on_epoch_end(epoch, epoch_loss)
        return history

    def predict(self, X):
        return self.forward(X)

    # ------------------------------------------------------------------
    # Introspection helpers for visualization
    # ------------------------------------------------------------------
    def get_activation_snapshot(self, X):
        """Run one forward pass and return every layer's activations,
        useful for drawing 'the network lighting up' in a GUI."""
        self.forward(X)
        return [a.copy() for a in self._a_cache]

    # ------------------------------------------------------------------
    # Flatten / unflatten parameters (needed for numerical grad checking)
    # ------------------------------------------------------------------
    def _get_params_flat(self):
        return np.concatenate(
            [W.ravel() for W in self.weights] + [b.ravel() for b in self.biases]
        )

    def _set_params_flat(self, flat):
        idx = 0
        for i, W in enumerate(self.weights):
            size = W.size
            self.weights[i] = flat[idx:idx + size].reshape(W.shape)
            idx += size
        for i, b in enumerate(self.biases):
            size = b.size
            self.biases[i] = flat[idx:idx + size].reshape(b.shape)
            idx += size


# ---------------------------------------------------------------------------
# Numerical gradient checking
# ---------------------------------------------------------------------------

def gradient_check(net: NeuralNetwork, X, y, epsilon=1e-5, n_checks=30, seed=0):
    """
    Verifies backprop is correct by comparing the analytic gradient against
    a numerical (finite-difference) approximation:

        dL/dtheta ~= (L(theta + eps) - L(theta - eps)) / (2 * eps)

    Returns the max relative error found. Anything below ~1e-5 (float64)
    means backprop is implemented correctly.

    Note: with ReLU activations, a parameter whose pre-activation value
    happens to sit extremely close to the z=0 kink can produce a spuriously
    large relative error, since ReLU isn't differentiable exactly at 0 and
    the finite-difference probe can straddle the kink. This is expected
    numerical behavior, not a backprop bug -- it disappears with a smooth
    activation (sigmoid/tanh) or a larger batch of check points.
    """
    rng = np.random.default_rng(seed)

    # analytic gradients
    y_pred = net.forward(X)
    grads_W, grads_b = net.backward(y)
    analytic = np.concatenate(
        [g.ravel() for g in grads_W] + [g.ravel() for g in grads_b]
    )

    theta = net._get_params_flat()
    n_params = theta.shape[0]
    check_indices = rng.choice(n_params, size=min(n_checks, n_params), replace=False)

    numeric = np.zeros_like(check_indices, dtype=float)
    max_rel_error = 0.0

    for k, idx in enumerate(check_indices):
        original = theta[idx]

        theta[idx] = original + epsilon
        net._set_params_flat(theta)
        loss_plus = net.loss_fn(net.forward(X), y)

        theta[idx] = original - epsilon
        net._set_params_flat(theta)
        loss_minus = net.loss_fn(net.forward(X), y)

        theta[idx] = original
        net._set_params_flat(theta)

        grad_num = (loss_plus - loss_minus) / (2 * epsilon)
        grad_analytic = analytic[idx]

        denom = max(abs(grad_num) + abs(grad_analytic), 1e-8)
        rel_error = abs(grad_num - grad_analytic) / denom
        max_rel_error = max(max_rel_error, rel_error)

    return max_rel_error


if __name__ == "__main__":
    # quick self-test: XOR problem
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[1, 0], [0, 1], [0, 1], [1, 0]], dtype=float)  # one-hot: [XOR=0, XOR=1]

    # tanh is used here (instead of relu) purely so the gradient-check demo
    # below isn't muddied by the ReLU-kink caveat described in gradient_check()
    net = NeuralNetwork([2, 8, 2], activations=["tanh", "softmax"], loss="cross_entropy")

    err = gradient_check(net, X, y)
    print(f"Max relative gradient error before training: {err:.2e}")

    history = net.train(X, y, epochs=2000, lr=0.5, batch_size=4, verbose=True)

    preds = net.predict(X)
    print("Predictions (prob of class 1 = XOR true):")
    print(np.round(preds, 3))
