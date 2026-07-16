"""
streamlit_app.py
================
Streamlit (web) frontend for the from-scratch neural network sandbox.

Same engine as the Tkinter version (scratch_nn.py + shape_generator.py) —
just a browser-based UI instead of a desktop window, using
streamlit-drawable-canvas for the hand-drawing widget.

Run:
    streamlit run streamlit_app.py
"""

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from streamlit_drawable_canvas import st_canvas

from scratch_nn import NeuralNetwork, gradient_check
from shape_generator import generate_dataset, GRID, SHAPES

st.set_page_config(page_title="Neural Network Sandbox", layout="wide")

# ---------------------------------------------------------------------------
# Session state — the network and training history persist across reruns
# ---------------------------------------------------------------------------
if "net" not in st.session_state:
    st.session_state.net = None
if "loss_history" not in st.session_state:
    st.session_state.loss_history = []
if "layer_sizes" not in st.session_state:
    st.session_state.layer_sizes = None
if "last_activations" not in st.session_state:
    st.session_state.last_activations = None
if "train_acc" not in st.session_state:
    st.session_state.train_acc = None

st.title("🧠 Neural Network Sandbox — built from scratch")
st.caption(
    "Every forward pass, backprop derivative, and gradient update is hand-written "
    "NumPy — no PyTorch/TensorFlow/autograd. Draw a shape and watch the network "
    "classify it, neuron by neuron."
)

col_config, col_draw, col_viz = st.columns([1, 1.1, 1.3])

# ---------------------------------------------------------------------------
# Left column: architecture + training controls
# ---------------------------------------------------------------------------
with col_config:
    st.subheader("Architecture")
    hidden_str = st.text_input("Hidden layers (comma-separated)", value="32,16")
    activation = st.selectbox("Activation", ["relu", "sigmoid", "tanh"], index=0)
    lr = st.number_input("Learning rate", value=0.3, min_value=0.001, max_value=5.0, step=0.05)
    epochs = st.number_input("Epochs", value=150, min_value=1, max_value=2000, step=10)
    samples_per_class = st.number_input("Samples per shape", value=150, min_value=10, max_value=1000, step=10)

    if st.button("🔧 Rebuild network", use_container_width=True):
        try:
            hidden = [int(x.strip()) for x in hidden_str.split(",") if x.strip()]
        except ValueError:
            st.error("Hidden layers must be comma-separated integers.")
            hidden = None
        if hidden is not None:
            layer_sizes = [GRID * GRID] + hidden + [len(SHAPES)]
            activations = [activation] * len(hidden) + ["softmax"]
            st.session_state.net = NeuralNetwork(layer_sizes, activations, loss="cross_entropy")
            st.session_state.layer_sizes = layer_sizes
            st.session_state.loss_history = []
            st.session_state.last_activations = None
            st.session_state.train_acc = None
            st.success(f"Network rebuilt: {layer_sizes}")

    if st.button("🏋️ Train on synthetic shapes", use_container_width=True):
        if st.session_state.net is None:
            st.warning("Rebuild the network first.")
        else:
            with st.spinner("Generating synthetic shapes and training..."):
                X, y, _ = generate_dataset(
                    n_per_class=int(samples_per_class), seed=np.random.randint(0, 10_000)
                )
                history = st.session_state.net.train(
                    X, y, epochs=int(epochs), lr=float(lr), batch_size=32
                )
                st.session_state.loss_history = history
                preds = st.session_state.net.predict(X)
                acc = (np.argmax(preds, axis=1) == np.argmax(y, axis=1)).mean()
                st.session_state.train_acc = acc
            st.success(f"Training complete — train accuracy: {acc*100:.1f}%")

    if st.button("🔬 Run gradient check", use_container_width=True):
        if st.session_state.net is None:
            st.warning("Rebuild the network first.")
        else:
            X, y, _ = generate_dataset(n_per_class=4, seed=1)
            err = gradient_check(st.session_state.net, X, y, n_checks=40)
            st.info(
                f"Max relative error (analytic vs. numerical gradient): **{err:.3e}**\n\n"
                f"Below ~1e-4 confirms backprop is implemented correctly. "
                f"(ReLU's kink at 0 can occasionally cause a spurious larger value — "
                f"try `sigmoid`/`tanh` for a cleaner check.)"
            )

    if st.session_state.train_acc is not None:
        st.metric("Last train accuracy", f"{st.session_state.train_acc*100:.1f}%")

# ---------------------------------------------------------------------------
# Middle column: drawing canvas
# ---------------------------------------------------------------------------
with col_draw:
    st.subheader("Draw a shape")
    st.caption("circle · square · triangle · cross")
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 1)",
        stroke_width=12,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="draw_canvas",
    )

    classify_clicked = st.button("🔍 Classify drawing", use_container_width=True)

    if st.session_state.loss_history:
        st.subheader("Training loss")
        fig, ax = plt.subplots(figsize=(4.2, 2.6))
        ax.plot(st.session_state.loss_history, color="#2255aa")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ---------------------------------------------------------------------------
# Classification logic
# ---------------------------------------------------------------------------
def canvas_to_grid(image_data):
    """Downsamples the 280x280 RGBA canvas to a GRIDxGRID grayscale array
    matching the format the synthetic training data uses."""
    rgba = np.array(image_data, dtype=np.float32)
    alpha = rgba[:, :, 3] / 255.0          # drawn strokes are opaque; blank canvas is transparent
    gray = rgba[:, :, 0] / 255.0           # strokes are pure white, so R channel = intensity
    intensity = gray * alpha

    h, w = intensity.shape
    cell_h, cell_w = h // GRID, w // GRID
    small = np.zeros((GRID, GRID), dtype=np.float32)
    for i in range(GRID):
        for j in range(GRID):
            block = intensity[i * cell_h:(i + 1) * cell_h, j * cell_w:(j + 1) * cell_w]
            small[i, j] = block.mean()
    if small.max() > 0:
        small = small / small.max()
    return small


if classify_clicked:
    if st.session_state.net is None:
        st.warning("Rebuild (and ideally train) the network first.")
    elif canvas_result.image_data is None or canvas_result.image_data[:, :, 3].sum() == 0:
        st.warning("Draw a shape first.")
    else:
        grid = canvas_to_grid(canvas_result.image_data)
        X = grid.flatten().reshape(1, -1)
        activations = st.session_state.net.get_activation_snapshot(X)
        st.session_state.last_activations = activations

        probs = activations[-1][0]
        pred_idx = int(np.argmax(probs))
        with col_draw:
            st.success(f"**Prediction: {SHAPES[pred_idx].upper()}**  ({probs[pred_idx]*100:.1f}% confidence)")
            bar_fig, bar_ax = plt.subplots(figsize=(4.2, 2))
            bar_ax.bar(SHAPES, probs, color="#4477aa")
            bar_ax.set_ylim(0, 1)
            bar_fig.tight_layout()
            st.pyplot(bar_fig)
            plt.close(bar_fig)

# ---------------------------------------------------------------------------
# Right column: network activation diagram
# ---------------------------------------------------------------------------
with col_viz:
    st.subheader("Network activations")
    layer_sizes = st.session_state.layer_sizes
    if layer_sizes is None:
        st.info("Rebuild the network to see its structure here.")
    else:
        activations_snapshot = st.session_state.last_activations
        max_shown = 14
        n_layers = len(layer_sizes)
        xs = np.linspace(0.05, 0.95, n_layers)

        fig, ax = plt.subplots(figsize=(5.6, 5.6))
        ax.axis("off")

        positions = []
        shown_counts = []
        for li, size in enumerate(layer_sizes):
            shown = min(size, max_shown)
            shown_counts.append(shown)
            ys = np.linspace(0.9, 0.1, shown) if shown > 1 else [0.5]
            positions.append([(xs[li], y) for y in ys])

        for li in range(n_layers - 1):
            for (x0, y0) in positions[li]:
                for (x1, y1) in positions[li + 1]:
                    ax.plot([x0, x1], [y0, y1], color="#cccccc", linewidth=0.4, zorder=1)

        for li, layer_positions in enumerate(positions):
            if activations_snapshot is not None:
                acts = activations_snapshot[li][0]
                sample_idx = np.linspace(0, len(acts) - 1, shown_counts[li]).astype(int)
                values = acts[sample_idx]
                vmax = max(values.max(), 1e-6)
                colors = plt.cm.plasma(values / vmax)
            else:
                colors = ["#4477aa"] * shown_counts[li]

            for (x, y), c in zip(layer_positions, colors):
                ax.scatter(x, y, s=260, color=c, edgecolors="black", linewidths=0.6, zorder=2)

            label = "input" if li == 0 else ("output" if li == n_layers - 1 else f"hidden {li}")
            ax.text(xs[li], 1.0, f"{label}\n(n={layer_sizes[li]})", ha="center", va="bottom", fontsize=9)

        if activations_snapshot is not None:
            for i, (x, y) in enumerate(positions[-1]):
                if i < len(SHAPES):
                    ax.text(x + 0.03, y, SHAPES[i], fontsize=8, va="center")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "Neuron color = activation strength for your last classified drawing. "
        "Only a capped number of neurons per layer are shown for readability."
    )
