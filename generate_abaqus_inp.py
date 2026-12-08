# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "numpy",
# ]
# ///
"""
Generate standard Abaqus solver input files (.inp) for the Steady 2D Heat
Conduction in an L-Bar problem:
  - lbar_coarse.inp : 15 nodes (numbered 1..15 exactly as in the slide diagram),
                      7 DC2D4 elements (dx = dy = 1.2 cm).
  - lbar_fine.inp   : 1,905 nodes, 1,792 DC2D4 elements (16x refinement, 0.75 mm)
                      for a converged FEM reference solution.

No Abaqus installation is required to generate these files. On any machine with
Abaqus installed, run:
    abaqus job=lbar_fine interactive
or open Abaqus/CAE -> File -> Import -> Model... -> lbar_fine.inp
"""

from __future__ import annotations

from pathlib import Path


# Problem constants (SI units: m, W, C)
K_COND = 15.0
E_GEN = 2.0e6
H_CONV = 80.0
T_INF = 25.0
Q_RIGHT = 5000.0
T_BOT = 90.0
DX = 0.012
DY = 0.012
THICKNESS = 0.005


def write_abaqus_inp(out_path: Path, refine: int, match_slide_numbering: bool = False) -> None:
    l = DX / refine
    nx_total = 5 * refine
    nx_step = 2 * refine
    ny_step = 1 * refine
    ny_total = 2 * refine

    ij_to_nid: dict[tuple[int, int], int] = {}
    nodes: list[tuple[int, float, float]] = []

    if match_slide_numbering and refine == 1:
        # Exact 1..15 numbering from the slide diagram:
        # Top row (y=2*dy):    1, 2, 3
        # Middle row (y=dy):   4, 5, 6, 7, 8, 9
        # Bottom row (y=0):   10, 11, 12, 13, 14, 15
        ordered_ij = [
            (0, 2), (1, 2), (2, 2),
            (0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
            (0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0),
        ]
        for nid, (i, j) in enumerate(ordered_ij, start=1):
            ij_to_nid[(i, j)] = nid
            nodes.append((nid, i * l, j * l))
    else:
        nid = 1
        for j in range(ny_total + 1):
            i_max = nx_total if j <= ny_step else nx_step
            for i in range(i_max + 1):
                ij_to_nid[(i, j)] = nid
                nodes.append((nid, i * l, j * l))
                nid += 1

    # Build DC2D4 elements (CCW: n1=SW, n2=SE, n3=NE, n4=NW)
    # In Abaqus DC2D4: S1=bottom (1-2), S2=right (2-3), S3=top (3-4), S4=left (4-1)
    elements: list[tuple[int, int, int, int, int]] = []
    conv_s3_elems: list[int] = []  # top horizontal faces
    conv_s2_elems: list[int] = []  # vertical step faces
    right_s2_elems: list[int] = []  # right heat-flux faces

    eid = 1
    # Bottom bar cells (0 <= j < ny_step, 0 <= i < nx_total)
    for j in range(ny_step):
        for i in range(nx_total):
            n1 = ij_to_nid[(i, j)]
            n2 = ij_to_nid[(i + 1, j)]
            n3 = ij_to_nid[(i + 1, j + 1)]
            n4 = ij_to_nid[(i, j + 1)]
            elements.append((eid, n1, n2, n3, n4))
            if j == ny_step - 1 and i >= nx_step:
                conv_s3_elems.append(eid)
            if i == nx_total - 1:
                right_s2_elems.append(eid)
            eid += 1

    # Upper-left block cells (ny_step <= j < ny_total, 0 <= i < nx_step)
    for j in range(ny_step, ny_total):
        for i in range(nx_step):
            n1 = ij_to_nid[(i, j)]
            n2 = ij_to_nid[(i + 1, j)]
            n3 = ij_to_nid[(i + 1, j + 1)]
            n4 = ij_to_nid[(i, j + 1)]
            elements.append((eid, n1, n2, n3, n4))
            if j == ny_total - 1:
                conv_s3_elems.append(eid)
            if i == nx_step - 1:
                conv_s2_elems.append(eid)
            eid += 1

    bottom_nodes = [ij_to_nid[(i, 0)] for i in range(nx_total + 1)]

    # Monitor nodes corresponding to the 9 original unknown nodes (T1..T9)
    monitor_ij = [
        (0, 2), (1, 2), (2, 2),
        (0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
    ]
    monitor_nodes = [ij_to_nid[(i * refine, j * refine)] for i, j in monitor_ij]

    def format_id_list(ids: list[int], per_line: int = 12) -> list[str]:
        lines = []
        for idx in range(0, len(ids), per_line):
            chunk = ids[idx : idx + per_line]
            lines.append(", ".join(str(x) for x in chunk))
        return lines

    lines: list[str] = [
        "*HEADING",
        f"Steady 2D Heat Conduction in an L-Bar (refine={refine}x, {len(elements)} DC2D4 elements)",
        "** Units: SI (m, W, degC)",
        "**",
        "** ------------------------------------------------------------------",
        "** NODES",
        "** ------------------------------------------------------------------",
        "*NODE, NSET=ALL_NODES",
    ]
    for nid, x, y in nodes:
        lines.append(f"{nid:5d}, {x:12.6f}, {y:12.6f}")

    lines += [
        "**",
        "** ------------------------------------------------------------------",
        "** ELEMENTS (4-node linear 2D heat transfer quadrilateral: DC2D4)",
        "** ------------------------------------------------------------------",
        "*ELEMENT, TYPE=DC2D4, ELSET=ALL_ELEMS",
    ]
    for eid_val, n1, n2, n3, n4 in elements:
        lines.append(f"{eid_val:5d}, {n1:5d}, {n2:5d}, {n3:5d}, {n4:5d}")

    lines += [
        "**",
        "** ------------------------------------------------------------------",
        "** NODE SETS & ELEMENT SETS",
        "** ------------------------------------------------------------------",
        "*NSET, NSET=BOTTOM_NODES",
        *format_id_list(bottom_nodes),
        "** Monitor nodes correspond to slide Nodes 1..9 in order",
        "*NSET, NSET=MONITOR_NODES",
        *format_id_list(monitor_nodes),
        "*ELSET, ELSET=CONV_TOP_ELEMS",
        *format_id_list(conv_s3_elems),
        "*ELSET, ELSET=CONV_STEP_ELEMS",
        *format_id_list(conv_s2_elems),
        "*ELSET, ELSET=RIGHT_FLUX_ELEMS",
        *format_id_list(right_s2_elems),
        "**",
        "** ------------------------------------------------------------------",
        "** SURFACES",
        "** ------------------------------------------------------------------",
        "*SURFACE, TYPE=ELEMENT, NAME=CONV_SURF",
        "CONV_TOP_ELEMS, S3",
        "CONV_STEP_ELEMS, S2",
        "*SURFACE, TYPE=ELEMENT, NAME=RIGHT_SURF",
        "RIGHT_FLUX_ELEMS, S2",
        "**",
        "** ------------------------------------------------------------------",
        "** SECTION & MATERIAL (thickness = 5 mm = 0.005 m, k = 15 W/m*C)",
        "** ------------------------------------------------------------------",
        "*SOLID SECTION, ELSET=ALL_ELEMS, MATERIAL=LBAR_MAT",
        f"{THICKNESS:.6f},",
        "*MATERIAL, NAME=LBAR_MAT",
        "*CONDUCTIVITY",
        f"{K_COND:.4f},",
        "**",
        "** ------------------------------------------------------------------",
        "** STEP: STEADY-STATE HEAT TRANSFER",
        "** ------------------------------------------------------------------",
        "*STEP, NAME=SteadyHeatTransfer",
        "*HEAT TRANSFER, STEADY STATE",
        "1.0, 1.0, 1e-5, 1.0",
        "** Bottom surface: T = 90 C (DOF 11)",
        "*BOUNDARY",
        f"BOTTOM_NODES, 11, 11, {T_BOT:.2f}",
        "** Volumetric heat generation: 2e6 W/m^3",
        "*DFLUX",
        f"ALL_ELEMS, BF, {E_GEN:.6e}",
        "** Right surface: uniform inward heat flux 5000 W/m^2",
        "*DSFLUX",
        f"RIGHT_SURF, S, {Q_RIGHT:.2f}",
        "** Entire top & step surface: convection h = 80 W/(m^2*C), T_inf = 25 C",
        "*SFILM",
        f"CONV_SURF, F, {T_INF:.2f}, {H_CONV:.2f}",
        "**",
        "** Output requests (ODB field + printed table of Nodes 1..9 in .dat)",
        "*OUTPUT, FIELD",
        "*NODE OUTPUT",
        "NT, RFL",
        "*ELEMENT OUTPUT, DIRECTIONS=YES",
        "HFL,",
        "*NODE PRINT, NSET=MONITOR_NODES",
        "NT11",
        "*END STEP",
        "",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path.name}: {len(nodes)} nodes, {len(elements)} DC2D4 elements")


def main() -> None:
    base = Path(__file__).parent
    write_abaqus_inp(base / "lbar_coarse.inp", refine=1, match_slide_numbering=True)
    write_abaqus_inp(base / "lbar_fine.inp", refine=16, match_slide_numbering=False)


if __name__ == "__main__":
    main()
