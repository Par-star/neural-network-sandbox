# Neural Network Sandbox (built from scratch, in Python)

A from-scratch feedforward neural network — no TensorFlow, no PyTorch,
no autograd — with an interactive GUI for drawing shapes and watching
the network classify them in real time.

This is the Python port of the JavaScript sandbox: same idea, same
from-first-principles approach, now with NumPy doing the linear algebra
and Tkinter/Matplotlib doing the visuals.

## What's inside

| File | Purpose |
|---|---|
| `scratch_nn.py` | The neural network itself: forward propagation, manual backpropagation, mini-batch gradient descent, and numerical gradient checking — all hand-derived, no autograd. |
| `shape_generator.py` | Procedurally generates a synthetic dataset of circles, squares, triangles, and crosses (no external dataset needed). |
| `sandbox_app.py` | The Tkinter desktop GUI: draw a shape, train the network, and watch its neurons "light up" as it classifies your drawing, alongside a live loss curve. |
| `streamlit_app.py` | The same experience as a browser-based web app (uses `streamlit-drawable-canvas` for drawing). |

## Setup

Two frontends are included, sharing the same `scratch_nn.py` /
`shape_generator.py` engine — pick whichever you prefer:

**Web (Streamlit) — recommended, no extra OS packages needed:**
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Opens in your browser at `http://localhost:8501`.

**Desktop (Tkinter):**
```bash
pip install -r requirements.txt
python sandbox_app.py
```
(`tkinter` ships with most standard Python installs. On Linux, if it's
missing, install it via your package manager, e.g. `sudo apt install
python3-tk`.)

## How to use it

1. **Rebuild network** — set hidden layer sizes (e.g. `32,16`), activation
   (`relu`/`sigmoid`/`tanh`), learning rate, and epochs, then click to
   initialize a fresh network with random weights.
2. **Train on synthetic shapes** — generates a fresh batch of synthetic
   circle/square/triangle/cross images and trains the network on them,
   with the loss curve updating live.
3. **Run gradient check** — numerically verifies that the hand-written
   backpropagation math is correct, by comparing analytic gradients
   against finite-difference approximations. A max relative error under
   ~1e-4 confirms the implementation is correct.
4. **Draw a shape** on the canvas, then click **Classify drawing** to see
   the network's prediction and a live diagram of every layer's
   activations (neuron color intensity = activation strength).

## Why this project exists

The goal, same as the JS original, was to open up the "black box" — every
line of the forward pass, every derivative in backprop, and every weight
update is visible and inspectable, and the gradient-checking step proves
the math is actually correct rather than just "seeming to work."

## A note on the gradient check and ReLU

ReLU has a kink at `z = 0` where it isn't differentiable. If a weight's
pre-activation value happens to sit extremely close to that kink, the
finite-difference numerical gradient can disagree with the analytic one
even though backprop is correct — it's a known artifact of checking ReLU
this way, not a bug. Switching to `sigmoid` or `tanh` for the check gives
a cleaner picture end-to-end.
