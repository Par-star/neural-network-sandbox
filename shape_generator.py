"""
shape_generator.py
===================
Procedurally generates small rasterized images of simple shapes
(circle, square, triangle, cross) so the from-scratch network has
something to train on, without needing any external dataset.

Every image is a GRID x GRID grayscale array flattened to a vector,
matching the format the hand-drawing canvas produces.
"""

import numpy as np

GRID = 20
SHAPES = ["circle", "square", "triangle", "cross"]


def _blank():
    return np.zeros((GRID, GRID), dtype=float)


def _draw_circle(rng):
    img = _blank()
    cx, cy = rng.uniform(8, 12), rng.uniform(8, 12)
    r = rng.uniform(6, 9)
    thickness = rng.uniform(1.2, 2.2)
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    img[np.abs(dist - r) < thickness] = 1.0
    return img


def _draw_square(rng):
    img = _blank()
    size = rng.uniform(8, 14)
    cx, cy = rng.uniform(9, 11), rng.uniform(9, 11)
    half = size / 2
    thickness = rng.uniform(1.0, 2.0)
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    left, right = cx - half, cx + half
    top, bottom = cy - half, cy + half
    on_border = (
        ((np.abs(xx - left) < thickness) & (yy >= top) & (yy <= bottom)) |
        ((np.abs(xx - right) < thickness) & (yy >= top) & (yy <= bottom)) |
        ((np.abs(yy - top) < thickness) & (xx >= left) & (xx <= right)) |
        ((np.abs(yy - bottom) < thickness) & (xx >= left) & (xx <= right))
    )
    img[on_border] = 1.0
    return img


def _draw_triangle(rng):
    img = _blank()
    cx, cy = rng.uniform(9, 11), rng.uniform(7, 9)
    size = rng.uniform(9, 13)
    p1 = np.array([cx, cy - size / 2])
    p2 = np.array([cx - size / 2, cy + size / 2])
    p3 = np.array([cx + size / 2, cy + size / 2])

    def draw_line(pA, pB):
        n_steps = 60
        for t in np.linspace(0, 1, n_steps):
            x = int(round(pA[0] + t * (pB[0] - pA[0])))
            y = int(round(pA[1] + t * (pB[1] - pA[1])))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    xi, yi = x + dx, y + dy
                    if 0 <= xi < GRID and 0 <= yi < GRID:
                        img[yi, xi] = 1.0

    draw_line(p1, p2)
    draw_line(p2, p3)
    draw_line(p3, p1)
    return img


def _draw_cross(rng):
    img = _blank()
    cx, cy = rng.uniform(9, 11), rng.uniform(9, 11)
    arm = rng.uniform(7, 9)
    thickness = rng.uniform(1.3, 2.3)
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    horiz = (np.abs(yy - cy) < thickness) & (np.abs(xx - cx) < arm)
    vert = (np.abs(xx - cx) < thickness) & (np.abs(yy - cy) < arm)
    img[horiz | vert] = 1.0
    return img


_DRAW_FN = {
    "circle": _draw_circle,
    "square": _draw_square,
    "triangle": _draw_triangle,
    "cross": _draw_cross,
}


def _add_noise(img, rng, amount=0.05):
    noisy = img + rng.normal(0, amount, size=img.shape)
    return np.clip(noisy, 0, 1)


def generate_dataset(n_per_class=200, seed=0, noise=0.03):
    """Returns X (N, GRID*GRID) and y (N, num_classes) one-hot, plus the label list."""
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []
    for class_idx, shape in enumerate(SHAPES):
        for _ in range(n_per_class):
            img = _DRAW_FN[shape](rng)
            img = _add_noise(img, rng, amount=noise)
            X_list.append(img.flatten())
            one_hot = np.zeros(len(SHAPES))
            one_hot[class_idx] = 1.0
            y_list.append(one_hot)
    X = np.array(X_list)
    y = np.array(y_list)
    # shuffle
    perm = rng.permutation(len(X))
    return X[perm], y[perm], SHAPES


if __name__ == "__main__":
    X, y, labels = generate_dataset(n_per_class=5, seed=1)
    print("Dataset shape:", X.shape, y.shape)
    print("Labels:", labels)
    # quick ASCII preview of one sample per class
    for class_idx, shape in enumerate(labels):
        idx = np.argmax(y[:, class_idx])
        img = X[idx].reshape(GRID, GRID)
        print(f"\n{shape}:")
        for row in img:
            print("".join("#" if v > 0.5 else "." for v in row))
