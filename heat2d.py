#!/usr/bin/env python3
"""2D heat equation solver:  u_t = alpha * (u_xx + u_yy)  on a rectangle,
with Dirichlet (fixed-temperature) boundaries.

Time-stepping schemes:
  explicit  - forward Euler (FTCS); conditionally stable
  implicit  - backward Euler; unconditionally stable
  cn        - Crank-Nicolson; unconditionally stable, 2nd order in time
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")  # headless backend (works in containers)
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from matplotlib.animation import FuncAnimation, PillowWriter


def initial_condition(kind, X, Y, Lx, Ly, t_init):
    if kind == "uniform":
        return np.full_like(X, t_init)
    if kind == "hotspot":  # Gaussian blob in the centre
        s = 0.1 * min(Lx, Ly)
        return t_init + 100.0 * np.exp(-((X - Lx / 2) ** 2 + (Y - Ly / 2) ** 2) / (2 * s**2))
    if kind == "block":  # hot square in the centre
        u = np.full_like(X, t_init)
        mask = (abs(X - Lx / 2) < 0.15 * Lx) & (abs(Y - Ly / 2) < 0.15 * Ly)
        u[mask] = t_init + 100.0
        return u
    raise ValueError(f"unknown initial condition: {kind}")


def apply_bc(u, left, right, bottom, top):
    u[:, 0], u[:, -1], u[0, :], u[-1, :] = left, right, bottom, top


def laplacian_interior(nx, ny, dx, dy):
    """Sparse 5-point Laplacian on interior nodes, plus the constant BC vector."""
    mx, my = nx - 2, ny - 2
    Dxx = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(mx, mx)) / dx**2
    Dyy = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(my, my)) / dy**2
    L = sp.kron(sp.identity(my), Dxx) + sp.kron(Dyy, sp.identity(mx))
    return L.tocsc()


def bc_vector(nx, ny, dx, dy, left, right, bottom, top):
    mx, my = nx - 2, ny - 2
    b = np.zeros((my, mx))
    b[:, 0] += left / dx**2
    b[:, -1] += right / dx**2
    b[0, :] += bottom / dy**2
    b[-1, :] += top / dy**2
    return b.ravel()


def solve(args):
    nx, ny = args.nx, args.ny
    x = np.linspace(0, args.lx, nx)
    y = np.linspace(0, args.ly, ny)
    dx, dy = x[1] - x[0], y[1] - y[0]
    X, Y = np.meshgrid(x, y)  # arrays are indexed [j (y), i (x)]
    a = args.alpha

    dt_max = dx**2 * dy**2 / (2 * a * (dx**2 + dy**2))
    dt = args.dt if args.dt else 0.9 * dt_max
    if args.method == "explicit" and dt > dt_max:
        raise SystemExit(f"Explicit scheme unstable: dt={dt:.3g} > dt_max={dt_max:.3g}. "
                         "Lower --dt or use --method implicit/cn.")
    nsteps = int(round(args.tmax / dt))
    dt = args.tmax / nsteps
    bcs = (args.left, args.right, args.bottom, args.top)

    u = initial_condition(args.ic, X, Y, args.lx, args.ly, args.t_init)
    apply_bc(u, *bcs)

    if args.method != "explicit":
        theta = 1.0 if args.method == "implicit" else 0.5
        L = laplacian_interior(nx, ny, dx, dy)
        I = sp.identity(L.shape[0], format="csc")
        solver = spla.splu((I - theta * dt * a * L).tocsc())  # factor once
        Bmat = (I + (1 - theta) * dt * a * L).tocsc()
        b = a * dt * bc_vector(nx, ny, dx, dy, *bcs)

    print(f"grid {nx}x{ny}, dx={dx:.4g}, dy={dy:.4g}, dt={dt:.4g}, steps={nsteps}, method={args.method}")

    n_frames = max(2, args.frames)
    save_at = set(np.linspace(0, nsteps, n_frames).astype(int))
    frames, times = [], []
    for n in range(nsteps + 1):
        if n in save_at:
            frames.append(u.copy())
            times.append(n * dt)
        if n == nsteps:
            break
        if args.method == "explicit":
            c = a * dt
            un = u.copy()
            un[1:-1, 1:-1] = u[1:-1, 1:-1] + c * (
                (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dx**2
                + (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dy**2
            )
            u = un
        else:
            rhs = Bmat @ u[1:-1, 1:-1].ravel() + b
            u[1:-1, 1:-1] = solver.solve(rhs).reshape(ny - 2, nx - 2)
    return x, y, np.array(frames), np.array(times)


def save_outputs(args, x, y, frames, times):
    os.makedirs(args.out, exist_ok=True)
    vmin, vmax = frames.min(), frames.max()
    extent = [x[0], x[-1], y[0], y[-1]]

    # Final state
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(frames[-1], origin="lower", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax)
    ax.set(xlabel="x", ylabel="y", title=f"Temperature at t = {times[-1]:.3g}")
    fig.colorbar(im, label="T")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "final.png"), dpi=150)
    plt.close(fig)

    # Snapshot panel
    idx = np.linspace(0, len(frames) - 1, 6).astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for ax, i in zip(axes.ravel(), idx):
        im = ax.imshow(frames[i], origin="lower", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax)
        ax.set_title(f"t = {times[i]:.3g}")
    fig.colorbar(im, ax=axes, label="T", shrink=0.8)
    fig.savefig(os.path.join(args.out, "snapshots.png"), dpi=120)
    plt.close(fig)

    np.savez(os.path.join(args.out, "result.npz"), x=x, y=y, t=times, u=frames)

    if args.gif:
        fig, ax = plt.subplots(figsize=(5, 4.2))
        im = ax.imshow(frames[0], origin="lower", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax)
        fig.colorbar(im, label="T")
        title = ax.set_title("")
        ax.set(xlabel="x", ylabel="y")

        def update(k):
            im.set_data(frames[k])
            title.set_text(f"t = {times[k]:.3g}")
            return im, title

        FuncAnimation(fig, update, frames=len(frames)).save(
            os.path.join(args.out, "heat.gif"), writer=PillowWriter(fps=12))
        plt.close(fig)
    print(f"Results written to {args.out}/")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lx", type=float, default=1.0, help="domain width")
    p.add_argument("--ly", type=float, default=1.0, help="domain height")
    p.add_argument("--nx", type=int, default=101, help="grid points in x")
    p.add_argument("--ny", type=int, default=101, help="grid points in y")
    p.add_argument("--alpha", type=float, default=0.01, help="thermal diffusivity")
    p.add_argument("--tmax", type=float, default=5.0, help="end time")
    p.add_argument("--dt", type=float, default=None, help="time step (default: 0.9 * explicit stability limit)")
    p.add_argument("--method", choices=["explicit", "implicit", "cn"], default="cn")
    p.add_argument("--ic", choices=["hotspot", "block", "uniform"], default="hotspot", help="initial condition")
    p.add_argument("--t-init", type=float, default=0.0, help="background initial temperature")
    p.add_argument("--left", type=float, default=0.0, help="left boundary temperature")
    p.add_argument("--right", type=float, default=0.0, help="right boundary temperature")
    p.add_argument("--bottom", type=float, default=0.0, help="bottom boundary temperature")
    p.add_argument("--top", type=float, default=0.0, help="top boundary temperature")
    p.add_argument("--frames", type=int, default=60, help="number of saved frames")
    p.add_argument("--gif", action="store_true", help="also write an animated GIF")
    p.add_argument("--out", default="output", help="output directory")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    x, y, frames, times = solve(args)
    save_outputs(args, x, y, frames, times)
