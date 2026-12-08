# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "numpy",
#   "scipy",
#   "matplotlib",
# ]
# ///
"""
Steady Two-Dimensional Heat Conduction in an L-Bar
Solves the problem using:
  1. Finite Difference Method (FDM) - both exact 9-node energy balance,
     whiteboard equations, and refined FDM grid.
  2. Finite Element Method (FEM) - 2D 4-node bilinear quadrilateral (Q4)
     elements (equivalent to Abaqus DC2D4), both coarse (15-node) and fine mesh.

Geometry (L-shaped cross-section, thickness t = 5 mm):
  - Width: 5 * dx = 6.0 cm (dx = dy = 1.2 cm)
  - Left section (0 <= x <= 2.4 cm): height = 2 * dy = 2.4 cm
  - Right section (2.4 <= x <= 6.0 cm): height = 1 * dy = 1.2 cm

Boundary Conditions & Properties:
  - Thermal conductivity: k = 15 W/(m*C)
  - Volumetric heat generation: e_gen = 2e6 W/m^3
  - Left surface (x = 0): insulated (adiabatic)
  - Bottom surface (y = 0): constant temperature T_bot = 90 C
  - Entire top surface (top horizontal + vertical step + lower top):
      convection with h = 80 W/(m^2*C), T_inf = 25 C
  - Right surface (x = 6.0 cm): uniform inward heat flux q_s = 5000 W/m^2
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


# ---------------------------------------------------------------------------
# Problem parameters (SI units)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LBarParams:
    k: float = 15.0          # Thermal conductivity [W/(m*C)]
    e_gen: float = 2.0e6     # Heat generation rate [W/m^3]
    h: float = 80.0          # Convection coefficient [W/(m^2*C)]
    T_inf: float = 25.0      # Ambient air temperature [C]
    q_right: float = 5000.0  # Inward heat flux on right face [W/m^2]
    T_bot: float = 90.0      # Bottom surface temperature [C]
    dx: float = 0.012        # Coarse grid spacing in x [m] (1.2 cm)
    dy: float = 0.012        # Coarse grid spacing in y [m] (1.2 cm)
    thickness: float = 0.005 # Plate thickness in z [m] (5 mm)


# Coordinates (i, j) of the 9 unknown nodes in the coarse grid (x = i*dx, y = j*dy)
COARSE_UNKNOWN_NODES: list[tuple[int, int, int]] = [
    (1, 0, 2),
    (2, 1, 2),
    (3, 2, 2),
    (4, 0, 1),
    (5, 1, 1),
    (6, 2, 1),
    (7, 3, 1),
    (8, 4, 1),
    (9, 5, 1),
]


# ---------------------------------------------------------------------------
# 1. Whiteboard 9-node FDM equations (as written on the board)
# ---------------------------------------------------------------------------
def solve_fdm_whiteboard() -> np.ndarray:
    """Solve the exact 9x9 system written on the classroom whiteboard."""
    A = np.array(
        [
            # T1     T2    T3    T4    T5     T6    T7     T8     T9
            [-2.03,  1.0,  0.0,  1.0,  0.0,   0.0,  0.0,   0.0,   0.0],   # Node 1
            [-1.0,   4.12, -1.0, 0.0, -2.0,   0.0,  0.0,   0.0,   0.0],   # Node 2
            [ 0.0,   1.0, -2.13, 0.0,  0.0,   1.0,  0.0,   0.0,   0.0],   # Node 3
            [-1.0,   0.0,  0.0,  4.0, -2.0,   0.0,  0.0,   0.0,   0.0],   # Node 4
            [ 0.0,  -1.0,  0.0, -1.0,  4.0,  -1.0,  0.0,   0.0,   0.0],   # Node 5
            [ 0.0,   0.0,  1.0,  0.0,  2.0, -6.13,  1.0,   0.0,   0.0],   # Node 6
            [ 0.0,   0.0,  0.0,  0.0,  0.0,  -1.0,  4.13, -1.0,   0.0],   # Node 7
            [ 0.0,   0.0,  0.0,  0.0,  0.0,   0.0, -1.0,   4.13, -1.0],   # Node 8
            [ 0.0,   0.0,  0.0,  0.0,  0.0,   0.0,  0.0,   1.0,  -2.06],  # Node 9
        ],
        dtype=float,
    )
    b = np.array(
        [-11.2, 22.4, -12.8, 109.2, 109.2, -212.0, 202.4, 202.4, -105.2],
        dtype=float,
    )
    return np.linalg.solve(A, b)


# ---------------------------------------------------------------------------
# 2. General Structured-Grid FDM Solver (energy balance on control volumes)
# ---------------------------------------------------------------------------
def build_lbar_grid_nodes(refine: int, p: LBarParams):
    """
    Create structured grid nodes on the L-bar with spacing l = dx / refine.
    Domain:
      - 0 <= i <= 5*refine, 0 <= j <= refine           (bottom bar)
      - 0 <= i <= 2*refine, refine < j <= 2*refine     (upper-left block)
    """
    l = p.dx / refine
    nx_total = 5 * refine
    nx_step = 2 * refine
    ny_step = 1 * refine
    ny_total = 2 * refine

    ij_to_id: dict[tuple[int, int], int] = {}
    coords: list[tuple[float, float]] = []

    for j in range(ny_total + 1):
        i_max = nx_total if j <= ny_step else nx_step
        for i in range(i_max + 1):
            nid = len(coords)
            ij_to_id[(i, j)] = nid
            coords.append((i * l, j * l))

    return ij_to_id, np.array(coords, dtype=float), l, nx_total, nx_step, ny_step, ny_total


def solve_fdm(p: LBarParams, refine: int = 1):
    """
    Solve 2D steady conduction on the L-bar using the control-volume FDM
    energy balance method for any integer refinement factor >= 1.
    For refine=1, this reproduces the exact 15-node (9-unknown) FDM equations.
    """
    ij_to_id, coords, l, nx_total, nx_step, ny_step, ny_total = build_lbar_grid_nodes(
        refine, p
    )
    n_nodes = len(coords)
    A = lil_matrix((n_nodes, n_nodes), dtype=float)
    b = np.zeros(n_nodes, dtype=float)

    def cell_in_domain(ci: int, cj: int) -> bool:
        """Return True if unit grid cell [ci, ci+1] x [cj, cj+1] lies inside the L-bar."""
        if ci < 0 or cj < 0:
            return False
        if cj < ny_step:
            return ci < nx_total
        if cj < ny_total:
            return ci < nx_step
        return False

    # Each node (i, j) owns the 4 quarter-cells around it that lie in the domain.
    # This automatically handles interior nodes, flat boundaries, outer corners,
    # and the re-entrant inner corner (Node 6) with exact energy balance!
    for (i, j), nid in ij_to_id.items():
        if j == 0:
            # Bottom boundary: Dirichlet T = T_bot
            A[nid, nid] = 1.0
            b[nid] = p.T_bot
            continue

        # Determine which of the 4 surrounding cells exist:
        ne = cell_in_domain(i, j)
        nw = cell_in_domain(i - 1, j)
        se = cell_in_domain(i, j - 1)
        sw = cell_in_domain(i - 1, j - 1)

        # Control volume area = (number of existing quarter-cells) * (l/2)^2
        n_qcells = int(ne) + int(nw) + int(se) + int(sw)
        area = n_qcells * 0.25 * l * l
        b[nid] -= p.e_gen * area  # Move +e_gen*V to RHS (equation: sum_in = 0 => A*T = b)

        # Conduction along the 4 cardinal directions:
        # Conductance = k * (face_length / l)
        # East neighbor (i+1, j): shared by NE and SE quarter-cells
        e_len = (0.5 * l if ne else 0.0) + (0.5 * l if se else 0.0)
        if e_len > 0.0:
            g = p.k * e_len / l
            A[nid, nid] -= g
            A[nid, ij_to_id[(i + 1, j)]] += g

        # West neighbor (i-1, j): shared by NW and SW quarter-cells
        w_len = (0.5 * l if nw else 0.0) + (0.5 * l if sw else 0.0)
        if w_len > 0.0:
            g = p.k * w_len / l
            A[nid, nid] -= g
            A[nid, ij_to_id[(i - 1, j)]] += g

        # North neighbor (i, j+1): shared by NE and NW quarter-cells
        n_len = (0.5 * l if ne else 0.0) + (0.5 * l if nw else 0.0)
        if n_len > 0.0:
            g = p.k * n_len / l
            A[nid, nid] -= g
            A[nid, ij_to_id[(i, j + 1)]] += g

        # South neighbor (i, j-1): shared by SE and SW quarter-cells
        s_len = (0.5 * l if se else 0.0) + (0.5 * l if sw else 0.0)
        if s_len > 0.0:
            g = p.k * s_len / l
            A[nid, nid] -= g
            A[nid, ij_to_id[(i, j - 1)]] += g

        # Boundary fluxes on exposed quarter-cell faces:
        # A face is exposed whenever a quarter-cell is in the domain and its
        # neighbor across that face is outside the domain.
        conv_len = 0.0
        flux_len = 0.0

        # Exposed top faces (all top horizontal surfaces have convection)
        if sw and not nw:
            conv_len += 0.5 * l
        if se and not ne:
            conv_len += 0.5 * l

        # Exposed right faces: vertical step (i == nx_step) has convection;
        # far-right face (i == nx_total) has uniform inward heat flux q_right.
        right_exposed = (0.5 * l if (nw and not ne) else 0.0) + (
            0.5 * l if (sw and not se) else 0.0
        )
        if right_exposed > 0.0:
            if i == nx_step:
                conv_len += right_exposed
            elif i == nx_total:
                flux_len += right_exposed

        if conv_len > 0.0:
            A[nid, nid] -= p.h * conv_len
            b[nid] -= p.h * conv_len * p.T_inf

        if flux_len > 0.0:
            b[nid] -= p.q_right * flux_len

        # Left surface (i == 0): insulated => q'' = 0 (nothing to add)

    T = spsolve(A.tocsr(), b)
    return coords, ij_to_id, T


# ---------------------------------------------------------------------------
# 3. 2D Finite Element Method (FEM) Solver with Q4 Elements (Abaqus DC2D4)
# ---------------------------------------------------------------------------
def build_lbar_q4_mesh(refine: int, p: LBarParams):
    """
    Build a structured Q4 (4-node bilinear quadrilateral) mesh on the L-bar.
    Returns:
      coords: (N, 2) node coordinates
      ij_to_id: mapping from (i, j) grid index to node ID
      elements: (M, 4) element connectivity (CCW: SW, SE, NE, NW)
      conv_edges: list of (n1, n2) node pairs on the convection boundary
      flux_edges: list of (n1, n2) node pairs on the right heat-flux boundary
      dirichlet_nodes: array of node IDs on the bottom boundary (y = 0)
    """
    ij_to_id, coords, _, nx_total, nx_step, ny_step, ny_total = build_lbar_grid_nodes(
        refine, p
    )

    elements: list[list[int]] = []
    # Bottom bar cells
    for j in range(ny_step):
        for i in range(nx_total):
            elements.append(
                [
                    ij_to_id[(i, j)],
                    ij_to_id[(i + 1, j)],
                    ij_to_id[(i + 1, j + 1)],
                    ij_to_id[(i, j + 1)],
                ]
            )
    # Upper-left block cells
    for j in range(ny_step, ny_total):
        for i in range(nx_step):
            elements.append(
                [
                    ij_to_id[(i, j)],
                    ij_to_id[(i + 1, j)],
                    ij_to_id[(i + 1, j + 1)],
                    ij_to_id[(i, j + 1)],
                ]
            )

    # Convection boundary edges:
    conv_edges: list[tuple[int, int]] = []
    # Top horizontal (y = 2*dy, 0 <= x <= 2*dx)
    for i in range(nx_step):
        conv_edges.append((ij_to_id[(i, ny_total)], ij_to_id[(i + 1, ny_total)]))
    # Vertical step (x = 2*dx, dy <= y <= 2*dy)
    for j in range(ny_step, ny_total):
        conv_edges.append((ij_to_id[(nx_step, j)], ij_to_id[(nx_step, j + 1)]))
    # Lower top horizontal (y = dy, 2*dx <= x <= 5*dx)
    for i in range(nx_step, nx_total):
        conv_edges.append((ij_to_id[(i, ny_step)], ij_to_id[(i + 1, ny_step)]))

    # Right heat-flux boundary edges (x = 5*dx, 0 <= y <= dy)
    flux_edges: list[tuple[int, int]] = [
        (ij_to_id[(nx_total, j)], ij_to_id[(nx_total, j + 1)]) for j in range(ny_step)
    ]

    # Bottom Dirichlet nodes (y = 0)
    dirichlet_nodes = np.array(
        [ij_to_id[(i, 0)] for i in range(nx_total + 1)], dtype=int
    )

    return (
        coords,
        ij_to_id,
        np.array(elements, dtype=int),
        conv_edges,
        flux_edges,
        dirichlet_nodes,
    )


def solve_fem_q4(p: LBarParams, refine: int = 1):
    """
    Solve 2D steady heat conduction on the L-bar using 4-node bilinear
    quadrilateral finite elements (Q4, equivalent to Abaqus DC2D4).
    """
    coords, ij_to_id, elements, conv_edges, flux_edges, dirichlet_nodes = (
        build_lbar_q4_mesh(refine, p)
    )
    n_nodes = len(coords)
    K = lil_matrix((n_nodes, n_nodes), dtype=float)
    f = np.zeros(n_nodes, dtype=float)

    # 2x2 Gauss-Legendre quadrature on [-1, 1] x [-1, 1]
    gp = 1.0 / np.sqrt(3.0)
    gauss_pts = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]

    # Element assembly (conduction stiffness + volumetric heat generation)
    for elem in elements:
        xe = coords[elem]  # (4, 2)
        ke = np.zeros((4, 4), dtype=float)
        fe = np.zeros(4, dtype=float)

        for xi, eta in gauss_pts:
            # Bilinear shape functions
            N = 0.25 * np.array(
                [
                    (1.0 - xi) * (1.0 - eta),
                    (1.0 + xi) * (1.0 - eta),
                    (1.0 + xi) * (1.0 + eta),
                    (1.0 - xi) * (1.0 + eta),
                ]
            )
            # Derivatives w.r.t. (xi, eta)
            dN_dxi = 0.25 * np.array(
                [
                    [-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)],
                    [-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)],
                ]
            )
            J = dN_dxi @ xe
            detJ = np.linalg.det(J)
            dN_dx = np.linalg.solve(J, dN_dxi)  # (2, 4)

            ke += p.thickness * p.k * (dN_dx.T @ dN_dx) * detJ
            fe += p.thickness * p.e_gen * N * detJ

        for a in range(4):
            f[elem[a]] += fe[a]
            for b_idx in range(4):
                K[elem[a], elem[b_idx]] += ke[a, b_idx]

    # Convection boundary edges (consistent 1D linear edge matrix)
    for n1, n2 in conv_edges:
        edge_len = float(np.linalg.norm(coords[n2] - coords[n1]))
        kc = (p.thickness * p.h * edge_len / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])
        fc = (p.thickness * p.h * p.T_inf * edge_len / 2.0) * np.array([1.0, 1.0])
        edge = (n1, n2)
        for a in range(2):
            f[edge[a]] += fc[a]
            for b_idx in range(2):
                K[edge[a], edge[b_idx]] += kc[a, b_idx]

    # Right surface inward heat flux edges
    for n1, n2 in flux_edges:
        edge_len = float(np.linalg.norm(coords[n2] - coords[n1]))
        fq = (p.thickness * p.q_right * edge_len / 2.0) * np.array([1.0, 1.0])
        f[n1] += fq[0]
        f[n2] += fq[1]

    # Save unmodified K and f before applying Dirichlet BCs (for reaction heat flow)
    K_orig = K.tocsr()
    f_orig = f.copy()

    # Apply Dirichlet boundary condition T = T_bot on bottom surface
    # Partition into free and constrained DOFs
    is_dirichlet = np.zeros(n_nodes, dtype=bool)
    is_dirichlet[dirichlet_nodes] = True
    free_nodes = np.where(~is_dirichlet)[0]

    T = np.zeros(n_nodes, dtype=float)
    T[dirichlet_nodes] = p.T_bot

    rhs = f_orig[free_nodes] - K_orig[free_nodes][:, dirichlet_nodes] @ T[dirichlet_nodes]
    T[free_nodes] = spsolve(K_orig[free_nodes][:, free_nodes], rhs)

    # Energy balance check [W]
    # Total nodal reaction at Dirichlet nodes: R = K_orig * T - f_orig
    reactions = K_orig @ T - f_orig
    Q_bottom_in = float(np.sum(reactions[dirichlet_nodes]))  # Heat entering from bottom (negative = leaving)

    # Heat generated in entire volume
    area_total = (2 * p.dx) * (2 * p.dy) + (3 * p.dx) * (1 * p.dy)
    Q_gen = p.e_gen * area_total * p.thickness

    # Heat entering through right surface
    Q_right_in = p.q_right * (1 * p.dy) * p.thickness

    # Heat leaving by convection on top surface
    Q_conv_out = 0.0
    for n1, n2 in conv_edges:
        edge_len = float(np.linalg.norm(coords[n2] - coords[n1]))
        T_avg = 0.5 * (T[n1] + T[n2])
        Q_conv_out += p.h * edge_len * p.thickness * (T_avg - p.T_inf)

    energy_balance = {
        "Q_gen_W": Q_gen,
        "Q_right_in_W": Q_right_in,
        "Q_conv_out_W": Q_conv_out,
        "Q_bottom_out_W": -Q_bottom_in,
        "residual_W": (Q_gen + Q_right_in) - (Q_conv_out - Q_bottom_in),
    }

    return coords, ij_to_id, elements, T, energy_balance


def sample_coarse_nodes(
    ij_to_id: dict[tuple[int, int], int], T: np.ndarray, refine: int
) -> np.ndarray:
    """Extract temperatures at the 9 original coarse node locations (T1..T9)."""
    return np.array(
        [T[ij_to_id[(i * refine, j * refine)]] for _, i, j in COARSE_UNKNOWN_NODES],
        dtype=float,
    )


def plot_comparison(
    p: LBarParams,
    fdm_fine_coords: np.ndarray,
    fdm_fine_T: np.ndarray,
    fem_fine_coords: np.ndarray,
    fem_fine_T: np.ndarray,
    fem_fine_elems: np.ndarray,
    T_fdm_coarse: np.ndarray,
    out_path: Path,
) -> None:
    """Plot side-by-side 2D temperature fields (FDM vs FEM) and coarse node labels."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)

    # Convert coordinates to cm for display
    vmin = min(float(fdm_fine_T.min()), float(fem_fine_T.min()))
    vmax = max(float(fdm_fine_T.max()), float(fem_fine_T.max()))
    levels = np.linspace(vmin, vmax, 25)

    # Build triangles from Q4 elements for smooth tricontourf on L-shape without bridging the cutout
    tris = []
    for e in fem_fine_elems:
        tris.append([e[0], e[1], e[2]])
        tris.append([e[0], e[2], e[3]])
    tris = np.array(tris, dtype=int)

    panels = [
        (axes[0], fdm_fine_coords, fdm_fine_T, "FDM Temperature Field (Fine Grid)"),
        (axes[1], fem_fine_coords, fem_fine_T, "FEM Temperature Field (Q4 / DC2D4 Fine Mesh)"),
    ]

    l_outline = np.array(
        [[0, 0], [6.0, 0], [6.0, 1.2], [2.4, 1.2], [2.4, 2.4], [0, 2.4]]
    )

    cf = None
    for ax, coords, T_vals, title in panels:
        x_cm = coords[:, 0] * 100.0
        y_cm = coords[:, 1] * 100.0
        cf = ax.tricontourf(x_cm, y_cm, tris, T_vals, levels=levels, cmap="inferno")
        ax.tricontour(
            x_cm, y_cm, tris, T_vals, levels=12, colors="white", linewidths=0.5, alpha=0.6
        )
        ax.add_patch(Polygon(l_outline, fill=False, edgecolor="black", linewidth=1.8))

        # Overlay original 9 unknown nodes
        for idx, (nid, i, j) in enumerate(COARSE_UNKNOWN_NODES):
            nx, ny = i * p.dx * 100.0, j * p.dy * 100.0
            ax.plot(nx, ny, "wo", markersize=4.5, markeredgecolor="black", markeredgewidth=0.8)
            ax.annotate(
                f"N{nid}",
                (nx, ny),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
                fontweight="bold",
                color="black",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("y (cm)")
        ax.set_aspect("equal")
        ax.set_xlim(-0.3, 6.4)
        ax.set_ylim(-0.3, 2.8)

    cbar = fig.colorbar(cf, ax=axes, shrink=0.88, pad=0.02)
    cbar.set_label("Temperature (°C)")

    fig.suptitle(
        "Steady 2D Heat Conduction in an L-Bar — FDM vs FEM Comparison",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    p = LBarParams()
    fine_refine = 16  # 0.75 mm spacing (1,792 Q4 elements)

    # Solve all variants
    T_wb = solve_fdm_whiteboard()

    _, ij_fdm1, T_fdm1_all = solve_fdm(p, refine=1)
    T_fdm1 = sample_coarse_nodes(ij_fdm1, T_fdm1_all, refine=1)

    fdm_fine_coords, ij_fdm_fine, T_fdm_fine_all = solve_fdm(p, refine=fine_refine)
    T_fdm_fine = sample_coarse_nodes(ij_fdm_fine, T_fdm_fine_all, refine=fine_refine)

    _, ij_fem1, _, T_fem1_all, eb_fem1 = solve_fem_q4(p, refine=1)
    T_fem1 = sample_coarse_nodes(ij_fem1, T_fem1_all, refine=1)

    fem_fine_coords, ij_fem_fine, fem_fine_elems, T_fem_fine_all, eb_fem_fine = (
        solve_fem_q4(p, refine=fine_refine)
    )
    T_fem_fine = sample_coarse_nodes(ij_fem_fine, T_fem_fine_all, refine=fine_refine)

    # Print derived FDM dimensionless constants
    hl_k = p.h * p.dx / p.k
    el2_k = p.e_gen * (p.dx**2) / p.k
    ql_k = p.q_right * p.dx / p.k

    print("=" * 88)
    print("STEADY 2D HEAT CONDUCTION IN AN L-BAR — FDM & FEM SOLVER")
    print("=" * 88)
    print(f"Coarse spacing l = dx = dy = {p.dx*100:.2f} cm | k = {p.k} W/(m*C) | h = {p.h} W/(m^2*C)")
    print(f"h*l/k = {hl_k:.4f} | e_gen*l^2/k = {el2_k:.2f} C | q_s*l/k = {ql_k:.2f} C")
    print(f"Fine mesh refinement: {fine_refine}x ({len(fem_fine_elems)} Q4 elements, {len(fem_fine_coords)} nodes)")
    print()

    header = (
        f"{'Node':<6} {'(x, y) cm':<12} | {'Whiteboard':>10} | {'FDM (1x)':>10} | "
        f"{'FEM Q4 (1x)':>11} | {'FDM (16x)':>10} | {'FEM (16x)':>10} | {'FDM1x-FEM16x':>12}"
    )
    print(header)
    print("-" * len(header))
    for idx, (nid, i, j) in enumerate(COARSE_UNKNOWN_NODES):
        x_cm, y_cm = i * p.dx * 100.0, j * p.dy * 100.0
        diff = T_fdm1[idx] - T_fem_fine[idx]
        print(
            f"T{nid:<5} ({x_cm:3.1f}, {y_cm:3.1f})  | "
            f"{T_wb[idx]:10.3f} | {T_fdm1[idx]:10.3f} | {T_fem1[idx]:11.3f} | "
            f"{T_fdm_fine[idx]:10.3f} | {T_fem_fine[idx]:10.3f} | {diff:+10.3f} C"
        )

    print()
    print("Note on Whiteboard Equations:")
    print("  - Node 1 on the board has '-2.03 T1' instead of '-2.064 T1' (h*l/k = 0.064).")
    print("  - Node 2 on the board has '4.12 T2' instead of '4.128 T2' (2*h*l/k = 0.128).")
    print("  - Max difference between Whiteboard and Exact 1x FDM:",
          f"{np.max(np.abs(T_wb - T_fdm1)):.3f} C (at Node {np.argmax(np.abs(T_wb - T_fdm1)) + 1})")
    print("  - Max difference between Fine FDM (16x) and Fine FEM (16x):",
          f"{np.max(np.abs(T_fdm_fine - T_fem_fine)):.4f} C")
    print()

    print("Global Energy Balance (Fine FEM, plate thickness = 5 mm):")
    print(f"  Heat generated (Q_gen):       {eb_fem_fine['Q_gen_W']:8.4f} W")
    print(f"  Heat in right face (Q_right): {eb_fem_fine['Q_right_in_W']:8.4f} W")
    print(f"  Heat out convection (Q_conv): {eb_fem_fine['Q_conv_out_W']:8.4f} W")
    print(f"  Heat out bottom (Q_bottom):   {eb_fem_fine['Q_bottom_out_W']:8.4f} W")
    print(f"  Balance residual:             {eb_fem_fine['residual_W']:+.2e} W")

    out_plot = Path(__file__).with_name("lbar_fdm_vs_fem.png")
    plot_comparison(
        p,
        fdm_fine_coords,
        T_fdm_fine_all,
        fem_fine_coords,
        T_fem_fine_all,
        fem_fine_elems,
        T_fdm1,
        out_plot,
    )
    print(f"\nSaved temperature contour plot to: {out_plot}")


if __name__ == "__main__":
    main()
