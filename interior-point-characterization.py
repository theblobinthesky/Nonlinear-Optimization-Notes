import matplotlib.pyplot as plt
import numpy as np

size = 4.0
n = 3

def get_convex_cone_grid() -> np.ndarray:
    num_steps = 5
    g1 = np.array([-1.0, 0.0, 0.0])
    g2 = np.array([-1.0, 1.0, 0.0])
    g3 = np.array([-1.0, 1.0, 1.0])

    # Sample barycentric coordinates over the triangle
    u = np.linspace(0, 1, num_steps)
    v = np.linspace(0, 1, num_steps)
    uu, vv = np.meshgrid(u, v)
    mask = uu + vv <= 1.0  # keep only points inside triangle

    uu = uu[mask]
    vv = vv[mask]
    ww = 1.0 - uu - vv  # barycentric coordinate 3

    triangle_points = (
        uu[:, None] * g1 +
        vv[:, None] * g2 +
        ww[:, None] * g3
    )  # (M, 3)

    # Stretch into a cone by scaling with t in [0, size]
    t_vals = np.linspace(0, size, num_steps)
    cone_points = triangle_points[:, None, :] * t_vals[None, :, None]  # (M, T, 3)

    return cone_points.reshape(-1, 3)


def get_derivative_of_g_grid() -> np.ndarray:
    num_steps = 10
    im_derivative_of_g_basis_vectors = [(1, 0, 0), (0, 1, 0)]

    k = len(im_derivative_of_g_basis_vectors)
    vals = np.linspace(-size, size, num=num_steps)
    im_derivative_of_g_basis_vectors = np.array(im_derivative_of_g_basis_vectors)

    # shape: (k, num_steps, n)
    im_derivative_of_g_grid = (
        im_derivative_of_g_basis_vectors.reshape((k, 1, n))
        * vals.reshape((1, -1, 1))
    )

    def product_and_sum_up_wrt_k_basis_vectors(im_derivative_of_g_grid: np.ndarray) -> np.ndarray:
        output_hyper_grid = np.zeros([num_steps] * k + [n])

        for i in range(k):
            shape = [1] * i + [num_steps] + [1] * (k - 1 - i) + [n]
            output_hyper_grid += im_derivative_of_g_grid[i].reshape(shape)

        return output_hyper_grid.reshape((-1, n))

    im_derivative_of_g_grid = product_and_sum_up_wrt_k_basis_vectors(im_derivative_of_g_grid)
    print("derivative grid shape:", im_derivative_of_g_grid.shape)
    return im_derivative_of_g_grid


points_a = get_convex_cone_grid()
points_b = get_derivative_of_g_grid()

points = np.concatenate([points_a, points_b], axis=0)

# Minkowski difference: points_b - points_a
minkowski_difference_points = (
    points_b.reshape((-1, 1, n)) - points_a.reshape((1, -1, n))
).reshape((-1, n))

# Layer coloring: each "layer" corresponds to one derivative-of-g point (one row of points_b)
num_a = points_a.shape[0]
num_b = points_b.shape[0]
layer_indices = np.tile(np.arange(num_a), num_b)

def plot_points(points: np.ndarray, title="Points", colors=None):
    m, dim = points.shape

    if dim == 1:
        plt.figure()
        if colors is not None:
            plt.scatter(np.arange(m), points[:, 0], c=colors, cmap="viridis")
        else:
            plt.plot(points[:, 0])
        plt.scatter([0], [0], color="red", s=50)  # origin
        plt.xlabel("Index")
        plt.ylabel("Value")
        plt.title(title + " (1D)")
        plt.grid(True)
        plt.show()

    elif dim == 2:
        plt.figure()
        if colors is not None:
            plt.scatter(points[:, 0], points[:, 1], c=colors, cmap="viridis")
        else:
            plt.scatter(points[:, 0], points[:, 1])
        plt.scatter([0], [0], color="red", s=60)  # origin
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(title + " (2D)")
        plt.axis("equal")
        plt.grid(True)
        plt.show()

    elif dim == 3:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")

        if colors is not None:
            ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                       c=colors, cmap="viridis", s=10)
        else:
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=10)

        # origin in bright red
        ax.scatter([0], [0], [0], color="red", s=80)

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title(title + " (3D)")

        # Simple equal axis scaling
        xyz = points
        max_range = np.ptp(xyz, axis=0).max()
        mid = xyz.mean(axis=0)
        r = max_range / 2 if max_range > 0 else 1.0
        ax.set_xlim(mid[0] - r, mid[0] + r)
        ax.set_ylim(mid[1] - r, mid[1] + r)
        ax.set_zlim(mid[2] - r, mid[2] + r)

        plt.show()

    else:
        raise ValueError(f"Can only plot 1D, 2D, or 3D points, got dimension {dim}.")


# Plot original sets (cone and derivative grid) together
plot_points(points, title="Cone + derivative image")

# Plot Minkowski difference with layer-wise coloring
plot_points(minkowski_difference_points,
            title="Minkowski difference (image - cone)",
            colors=layer_indices)
