# 2D Heat Equation Solver

Solves `u_t = α (u_xx + u_yy)` on a rectangle with fixed-temperature (Dirichlet) boundaries,
using finite differences. Schemes: `explicit` (FTCS), `implicit` (backward Euler), `cn` (Crank-Nicolson, default).

## Run locally
    pip install -r requirements.txt
    python heat2d.py --gif --out output
    python heat2d.py --help

## Run with Docker
    docker build -t heat2d .
    docker run --rm -v "$(pwd)/output:/output" heat2d                      # defaults + GIF
    docker run --rm -v "$(pwd)/output:/output" heat2d --left 100 --ic uniform --tmax 10 --gif

Outputs: `final.png`, `snapshots.png`, `result.npz` (x, y, t, u), optional `heat.gif`.
