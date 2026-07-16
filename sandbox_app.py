"""
sandbox_app.py
==============
Interactive neural network sandbox — the Python/Tkinter counterpart to the
JavaScript version.

Features:
    - Draw a shape (circle / square / triangle / cross) by hand on a canvas
    - Train a from-scratch NumPy neural network (scratch_nn.py) on a synthetic
      shape dataset (shape_generator.py)
    - Watch the network light up neuron-by-neuron as it classifies your drawing
    - Live loss curve while training
    - Configure architecture (hidden layer sizes), activation function,
      learning rate, and epochs
    - One-click numerical gradient check to prove backprop is correct

Run:
    python sandbox_app.py
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from scratch_nn import NeuralNetwork, gradient_check
from shape_generator import generate_dataset, GRID, SHAPES

CANVAS_PIXELS = 280          # on-screen canvas size
CELL = CANVAS_PIXELS // GRID  # size of one drawing "pixel"


class NeuralSandbox:
    def __init__(self, root):
        self.root = root
        root.title("Neural Network Sandbox — built from scratch")
        root.geometry("1180x760")

        self.net = None
        self.loss_history = []
        self.drawing_grid = np.zeros((GRID, GRID))

        self._build_layout()
        self._build_network()  # default network so the app is usable immediately

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build_layout(self):
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        left.pack(side="left", fill="y", padx=(0, 10))

        mid = ttk.Frame(main)
        mid.pack(side="left", fill="both", expand=True, padx=(0, 10))

        right = ttk.Frame(main)
        right.pack(side="left", fill="both", expand=True)

        self._build_controls(left)
        self._build_drawing_area(mid)
        self._build_visualization(right)

    def _build_controls(self, parent):
        ttk.Label(parent, text="Architecture", font=("Helvetica", 13, "bold")).pack(anchor="w")

        ttk.Label(parent, text="Hidden layers (comma-separated)").pack(anchor="w", pady=(8, 0))
        self.hidden_var = tk.StringVar(value="32,16")
        ttk.Entry(parent, textvariable=self.hidden_var, width=20).pack(anchor="w")

        ttk.Label(parent, text="Activation").pack(anchor="w", pady=(8, 0))
        self.activation_var = tk.StringVar(value="relu")
        ttk.Combobox(parent, textvariable=self.activation_var,
                     values=["relu", "sigmoid", "tanh"], width=17,
                     state="readonly").pack(anchor="w")

        ttk.Label(parent, text="Learning rate").pack(anchor="w", pady=(8, 0))
        self.lr_var = tk.StringVar(value="0.3")
        ttk.Entry(parent, textvariable=self.lr_var, width=20).pack(anchor="w")

        ttk.Label(parent, text="Epochs").pack(anchor="w", pady=(8, 0))
        self.epochs_var = tk.StringVar(value="150")
        ttk.Entry(parent, textvariable=self.epochs_var, width=20).pack(anchor="w")

        ttk.Label(parent, text="Samples per shape").pack(anchor="w", pady=(8, 0))
        self.samples_var = tk.StringVar(value="150")
        ttk.Entry(parent, textvariable=self.samples_var, width=20).pack(anchor="w")

        ttk.Separator(parent).pack(fill="x", pady=12)

        ttk.Button(parent, text="Rebuild network", command=self._build_network).pack(fill="x", pady=3)
        ttk.Button(parent, text="Train on synthetic shapes", command=self._train).pack(fill="x", pady=3)
        ttk.Button(parent, text="Run gradient check", command=self._run_gradient_check).pack(fill="x", pady=3)

        ttk.Separator(parent).pack(fill="x", pady=12)

        ttk.Label(parent, text="Draw a shape, then:", font=("Helvetica", 11, "bold")).pack(anchor="w")
        ttk.Button(parent, text="Classify drawing", command=self._classify_drawing).pack(fill="x", pady=3)
        ttk.Button(parent, text="Clear canvas", command=self._clear_canvas).pack(fill="x", pady=3)

        ttk.Separator(parent).pack(fill="x", pady=12)
        self.status_var = tk.StringVar(value="Ready. Train the network, then draw a shape.")
        ttk.Label(parent, textvariable=self.status_var, wraplength=190,
                  foreground="#2255aa").pack(anchor="w", pady=(4, 0))

        self.result_var = tk.StringVar(value="")
        ttk.Label(parent, textvariable=self.result_var, font=("Helvetica", 14, "bold"),
                  wraplength=190).pack(anchor="w", pady=(10, 0))

    def _build_drawing_area(self, parent):
        ttk.Label(parent, text="Draw here (circle / square / triangle / cross)",
                  font=("Helvetica", 12, "bold")).pack(anchor="w")
        self.canvas = tk.Canvas(parent, width=CANVAS_PIXELS, height=CANVAS_PIXELS,
                                 bg="black", cursor="crosshair", highlightthickness=1,
                                 highlightbackground="#888")
        self.canvas.pack(pady=8)
        self.canvas.bind("<B1-Motion>", self._on_draw)
        self.canvas.bind("<Button-1>", self._on_draw)

        ttk.Label(parent, text="Loss during training", font=("Helvetica", 12, "bold")).pack(anchor="w", pady=(10, 0))
        self.loss_fig, self.loss_ax = plt.subplots(figsize=(4.2, 2.6), dpi=100)
        self.loss_canvas = FigureCanvasTkAgg(self.loss_fig, master=parent)
        self.loss_canvas.get_tk_widget().pack()
        self._redraw_loss()

    def _build_visualization(self, parent):
        ttk.Label(parent, text="Network activations", font=("Helvetica", 12, "bold")).pack(anchor="w")
        self.net_fig, self.net_ax = plt.subplots(figsize=(5.6, 5.6), dpi=100)
        self.net_canvas = FigureCanvasTkAgg(self.net_fig, master=parent)
        self.net_canvas.get_tk_widget().pack()

    # ------------------------------------------------------------------
    # Network construction
    # ------------------------------------------------------------------
    def _build_network(self):
        try:
            hidden = [int(x.strip()) for x in self.hidden_var.get().split(",") if x.strip()]
        except ValueError:
            messagebox.showerror("Invalid input", "Hidden layers must be comma-separated integers.")
            return

        layer_sizes = [GRID * GRID] + hidden + [len(SHAPES)]
        activations = [self.activation_var.get()] * len(hidden) + ["softmax"]

        self.net = NeuralNetwork(layer_sizes, activations, loss="cross_entropy")
        self.loss_history = []
        self._redraw_loss()
        self._draw_network_diagram(activations_snapshot=None, layer_sizes=layer_sizes)
        self.status_var.set(f"Network rebuilt: {layer_sizes}. Not yet trained.")
        self.result_var.set("")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _train(self):
        if self.net is None:
            self._build_network()
        try:
            lr = float(self.lr_var.get())
            epochs = int(self.epochs_var.get())
            n_per_class = int(self.samples_var.get())
        except ValueError:
            messagebox.showerror("Invalid input", "Learning rate/epochs/samples must be numeric.")
            return

        self.status_var.set("Generating synthetic training data...")
        self.root.update_idletasks()
        X, y, _ = generate_dataset(n_per_class=n_per_class, seed=np.random.randint(0, 10_000))

        self.loss_history = []

        def on_epoch_end(epoch, loss):
            self.loss_history.append(loss)
            if epoch % 5 == 0 or epoch == epochs - 1:
                self._redraw_loss()
                self.status_var.set(f"Training... epoch {epoch}/{epochs}  loss={loss:.4f}")
                self.root.update()

        self.net.train(X, y, epochs=epochs, lr=lr, batch_size=32, on_epoch_end=on_epoch_end)

        preds = self.net.predict(X)
        acc = (np.argmax(preds, axis=1) == np.argmax(y, axis=1)).mean()
        self.status_var.set(f"Training complete. Train accuracy: {acc*100:.1f}%. Now draw a shape!")

    # ------------------------------------------------------------------
    # Gradient checking
    # ------------------------------------------------------------------
    def _run_gradient_check(self):
        if self.net is None:
            self._build_network()
        X, y, _ = generate_dataset(n_per_class=4, seed=1)
        err = gradient_check(self.net, X, y, n_checks=40)
        messagebox.showinfo(
            "Gradient check",
            f"Max relative error between analytic and numerical gradients:\n\n"
            f"{err:.3e}\n\n"
            f"(Values below ~1e-4 confirm backprop is implemented correctly. "
            f"Occasional larger values with ReLU can occur right at the activation's "
            f"non-differentiable kink at 0 — try 'sigmoid' or 'tanh' for a cleaner check.)"
        )

    # ------------------------------------------------------------------
    # Drawing canvas
    # ------------------------------------------------------------------
    def _on_draw(self, event):
        x, y = event.x, event.y
        gx, gy = x // CELL, y // CELL
        brush = 1  # radius in grid cells
        for dx in range(-brush, brush + 1):
            for dy in range(-brush, brush + 1):
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < GRID and 0 <= ny < GRID:
                    dist = (dx ** 2 + dy ** 2) ** 0.5
                    intensity = max(0.0, 1.0 - dist / (brush + 1))
                    self.drawing_grid[ny, nx] = min(1.0, self.drawing_grid[ny, nx] + intensity)
        self._redraw_canvas_pixel(gx, gy, brush)

    def _redraw_canvas_pixel(self, gx, gy, brush):
        for dx in range(-brush, brush + 1):
            for dy in range(-brush, brush + 1):
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < GRID and 0 <= ny < GRID:
                    v = self.drawing_grid[ny, nx]
                    gray = int(v * 255)
                    color = f"#{gray:02x}{gray:02x}{gray:02x}"
                    self.canvas.create_rectangle(
                        nx * CELL, ny * CELL, (nx + 1) * CELL, (ny + 1) * CELL,
                        fill=color, outline=color
                    )

    def _clear_canvas(self):
        self.canvas.delete("all")
        self.drawing_grid = np.zeros((GRID, GRID))
        self.result_var.set("")

    # ------------------------------------------------------------------
    # Classification + visualization
    # ------------------------------------------------------------------
    def _classify_drawing(self):
        if self.net is None:
            messagebox.showwarning("No network", "Build/train a network first.")
            return
        if self.drawing_grid.sum() == 0:
            messagebox.showwarning("Empty canvas", "Draw a shape first.")
            return

        X = self.drawing_grid.flatten().reshape(1, -1)
        activations = self.net.get_activation_snapshot(X)
        probs = activations[-1][0]
        pred_idx = int(np.argmax(probs))
        pred_label = SHAPES[pred_idx]
        confidence = probs[pred_idx] * 100

        self.result_var.set(f"Prediction: {pred_label.upper()}  ({confidence:.1f}% confidence)")

        layer_sizes = [layer.shape[0] for layer in [X]] + \
                      [w.shape[1] for w in self.net.weights]
        self._draw_network_diagram(activations_snapshot=activations, layer_sizes=layer_sizes)

    # ------------------------------------------------------------------
    # Matplotlib drawing helpers
    # ------------------------------------------------------------------
    def _redraw_loss(self):
        self.loss_ax.clear()
        if self.loss_history:
            self.loss_ax.plot(self.loss_history, color="#2255aa")
        self.loss_ax.set_xlabel("epoch")
        self.loss_ax.set_ylabel("loss")
        self.loss_ax.set_title("Training loss")
        self.loss_fig.tight_layout()
        self.loss_canvas.draw()

    def _draw_network_diagram(self, activations_snapshot, layer_sizes):
        """
        Draws a simplified neuron diagram. Because the input layer has 400
        neurons (20x20), we only show a capped number of representative
        neurons per layer so the diagram stays readable; node color encodes
        activation strength when a snapshot is provided.
        """
        self.net_ax.clear()
        self.net_ax.axis("off")
        max_shown = 14  # cap neurons drawn per layer for readability

        n_layers = len(layer_sizes)
        xs = np.linspace(0.05, 0.95, n_layers)

        positions = []  # list of list of (x, y) per layer
        shown_counts = []
        for li, size in enumerate(layer_sizes):
            shown = min(size, max_shown)
            shown_counts.append(shown)
            ys = np.linspace(0.9, 0.1, shown) if shown > 1 else [0.5]
            positions.append([(xs[li], y) for y in ys])

        # draw connections (lightly, only between shown neurons)
        for li in range(n_layers - 1):
            for (x0, y0) in positions[li]:
                for (x1, y1) in positions[li + 1]:
                    self.net_ax.plot([x0, x1], [y0, y1], color="#cccccc", linewidth=0.4, zorder=1)

        # draw neurons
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
                self.net_ax.scatter(x, y, s=260, color=c, edgecolors="black",
                                     linewidths=0.6, zorder=2)

            label = "input" if li == 0 else ("output" if li == n_layers - 1 else f"hidden {li}")
            self.net_ax.text(xs[li], 1.0, f"{label}\n(n={layer_sizes[li]})",
                              ha="center", va="bottom", fontsize=9)

        if activations_snapshot is not None:
            out = activations_snapshot[-1][0]
            pred_idx = int(np.argmax(out))
            for i, (x, y) in enumerate(positions[-1]):
                if i < len(SHAPES):
                    self.net_ax.text(x + 0.03, y, SHAPES[i], fontsize=8, va="center")

        self.net_fig.tight_layout()
        self.net_canvas.draw()


def main():
    root = tk.Tk()
    app = NeuralSandbox(root)
    root.mainloop()


if __name__ == "__main__":
    main()
