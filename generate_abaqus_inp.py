# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "numpy",
# ]
# ///
"""
Generate 3D Abaqus solver input files (.inp) using 8-node linear heat transfer
brick elements (DC3D8) extruded across the 5 mm thickness:
  - lbar_coarse.inp : 30 nodes (15 on z=0 numbered 1..15 matching slide diagram,
                      15 on z=5 mm), 7 DC3D8 elements.
  - lbar_fine.inp   : 1,521 nodes, 896 DC3D8 elements (8x in-plane, 2 layers in z).

Run on any PC with Abaqus installed:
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


def write_abaqus_3d_inp(
    out_path: Path, refine_xy: int, nz_elems: int, match_slide_numbering: bool = False
) -> None:
    l = DX / refine_xy
    dz = THICKNESS / nz_elems
    nx_total = 5 * refine_xy
    nx_step = 2 * refine_xy
    ny_step = 1 * refine_xy
    ny_total = 2 * refine_xy

    ijk_to_nid: dict[tuple[int, int, int], int] = {}
    nodes: list[tuple[int, float, float, float]] = []

    nid = 1
    for k in range(nz_elems + 1):
        z = k * dz
        if match_slide_numbering and refine_xy == 1:
            ordered_ij = [
                (0, 2), (1, 2), (2, 2),
                (0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
                (0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0),
            ]
            for i, j in ordered_ij:
                ijk_to_nid[(i, j, k)] = nid
                nodes.append((nid, i * l, j * l, z))
                nid += 1
        else:
            for j in range(ny_total + 1):
                i_max = nx_total if j <= ny_step else nx_step
                for i in range(i_max + 1):
                    ijk_to_nid[(i, j, k)] = nid
                    nodes.append((nid, i * l, j * l, z))
                    nid += 1

    # Build DC3D8 brick elements:
    #   z=k   face: n1(i,j), n2(i+1,j), n3(i+1,j+1), n4(i,j+1)
    #   z=k+1 face: n5(i,j), n6(i+1,j), n7(i+1,j+1), n8(i,j+1)
    # Abaqus DC3D8 faces:
    #   S1: 1-2-3-4 (z=0 back)   S2: 5-8-7-6 (z=t front)
    #   S3: 1-5-6-2 (y=0 bottom) S4: 2-6-7-3 (x=+ right)
    #   S5: 3-7-8-4 (y=+ top)    S6: 4-8-5-1 (x=0 left)
    elements: list[tuple[int, int, int, int, int, int, int, int, int]] = []
    conv_s5_elems: list[int] = []   # top horizontal faces (+y)
    conv_s4_elems: list[int] = []   # vertical step faces (+x)
    right_s4_elems: list[int] = []  # far-right heat-flux faces (+x)

    eid = 1
    for k in range(nz_elems):
        # Bottom bar cells
        for j in range(ny_step):
            for i in range(nx_total):
                n1 = ijk_to_nid[(i, j, k)]
                n2 = ijk_to_nid[(i + 1, j, k)]
                n3 = ijk_to_nid[(i + 1, j + 1, k)]
                n4 = ijk_to_nid[(i, j + 1, k)]
                n5 = ijk_to_nid[(i, j, k + 1)]
                n6 = ijk_to_nid[(i + 1, j, k + 1)]
                n7 = ijk_to_nid[(i + 1, j + 1, k + 1)]
                n8 = ijk_to_nid[(i, j + 1, k + 1)]
                elements.append((eid, n1, n2, n3, n4, n5, n6, n7, n8))
                if j == ny_step - 1 and i >= nx_step:
                    conv_s5_elems.append(eid)
                if i == nx_total - 1:
                    right_s4_elems.append(eid)
                eid += 1

        # Upper-left block cells
        for j in range(ny_step, ny_total):
            for i in range(nx_step):
                n1 = ijk_to_nid[(i, j, k)]
                n2 = ijk_to_nid[(i + 1, j, k)]
                n3 = ijk_to_nid[(i + 1, j + 1, k)]
                n4 = ijk_to_nid[(i, j + 1, k)]
                n5 = ijk_to_nid[(i, j, k + 1)]
                n6 = ijk_to_nid[(i + 1, j, k + 1)]
                n7 = ijk_to_nid[(i + 1, j + 1, k + 1)]
                n8 = ijk_to_nid[(i, j + 1, k + 1)]
                elements.append((eid, n1, n2, n3, n4, n5, n6, n7, n8))
                if j == ny_total - 1:
                    conv_s5_elems.append(eid)
                if i == nx_step - 1:
                    conv_s4_elems.append(eid)
                eid += 1

    bottom_nodes = [
        ijk_to_nid[(i, 0, k)]
        for k in range(nz_elems + 1)
        for i in range(nx_total + 1)
    ]

    # Monitor nodes on z = 0 plane corresponding to slide Nodes 1..9
    monitor_ij = [
        (0, 2), (1, 2), (2, 2),
        (0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
    ]
    monitor_nodes = [ijk_to_nid[(i * refine_xy, j * refine_xy, 0)] for i, j in monitor_ij]

    def format_id_list(ids: list[int], per_line: int = 12) -> list[str]:
        return [
            ", ".join(str(x) for x in ids[idx : idx + per_line])
            for idx in range(0, len(ids), per_line)
        ]

    lines: list[str] = [
        "*HEADING",
        f"Steady 3D Heat Conduction in an L-Bar ({len(elements)} DC3D8 elements, t = 5 mm)",
        "** Units: SI (m, W, degC)",
        "**",
        "** ------------------------------------------------------------------",
        "** NODES (x, y, z)",
        "** ------------------------------------------------------------------",
        "*NODE, NSET=ALL_NODES",
    ]
    for nid_val, x, y, z in nodes:
        lines.append(f"{nid_val:5d}, {x:12.6f}, {y:12.6f}, {z:12.6f}")

    lines += [
        "**",
        "** ------------------------------------------------------------------",
        "** ELEMENTS (8-node linear 3D heat transfer brick: DC3D8)",
        "** ------------------------------------------------------------------",
        "*ELEMENT, TYPE=DC3D8, ELSET=ALL_ELEMS",
    ]
    for e in elements:
        lines.append(
            f"{e[0]:5d}, {e[1]:5d}, {e[2]:5d}, {e[3]:5d}, {e[4]:5d}, "
            f"{e[5]:5d}, {e[6]:5d}, {e[7]:5d}, {e[8]:5d}"
        )

    lines += [
        "**",
        "** ------------------------------------------------------------------",
        "** NODE SETS & ELEMENT SETS",
        "** ------------------------------------------------------------------",
        "*NSET, NSET=BOTTOM_NODES",
        *format_id_list(bottom_nodes),
        "** Monitor nodes correspond to slide Nodes 1..9 on z = 0",
        "*NSET, NSET=MONITOR_NODES",
        *format_id_list(monitor_nodes),
        "*ELSET, ELSET=CONV_TOP_ELEMS",
        *format_id_list(conv_s5_elems),
        "*ELSET, ELSET=CONV_STEP_ELEMS",
        *format_id_list(conv_s4_elems),
        "*ELSET, ELSET=RIGHT_FLUX_ELEMS",
        *format_id_list(right_s4_elems),
        "**",
        "** ------------------------------------------------------------------",
        "** SURFACES",
        "** ------------------------------------------------------------------",
        "*SURFACE, TYPE=ELEMENT, NAME=CONV_SURF",
        "CONV_TOP_ELEMS, S5",
        "CONV_STEP_ELEMS, S4",
        "*SURFACE, TYPE=ELEMENT, NAME=RIGHT_SURF",
        "RIGHT_FLUX_ELEMS, S4",
        "**",
        "** ------------------------------------------------------------------",
        "** SECTION & MATERIAL (k = 15 W/m*C)",
        "** ------------------------------------------------------------------",
        "*SOLID SECTION, ELSET=ALL_ELEMS, MATERIAL=LBAR_MAT",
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
        "** Bottom surface (y = 0): T = 90 C (DOF 11)",
        "*BOUNDARY",
        f"BOTTOM_NODES, 11, 11, {T_BOT:.2f}",
        "** Volumetric heat generation: 2e6 W/m^3",
        "*DFLUX",
        f"ALL_ELEMS, BF, {E_GEN:.6e}",
        "** Right surface (x = 6.0 cm): uniform inward heat flux 5000 W/m^2",
        "*DSFLUX",
        f"RIGHT_SURF, S, {Q_RIGHT:.2f}",
        "** Entire top & vertical step surfaces: convection h = 80 W/(m^2*C), T_inf = 25 C",
        "*SFILM",
        f"CONV_SURF, F, {T_INF:.2f}, {H_CONV:.2f}",
        "** Left (x=0), front (z=5mm), and back (z=0) surfaces are insulated (default)",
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
    print(f"Wrote 3D {out_path.name}: {len(nodes)} nodes, {len(elements)} DC3D8 elements")


def main() -> None:
    base = Path(__file__).parent
    write_abaqus_3d_inp(base / "lbar_coarse.inp", refine_xy=1, nz_elems=1, match_slide_numbering=True)
    write_abaqus_3d_inp(base / "lbar_fine.inp", refine_xy=8, nz_elems=2, match_slide_numbering=False)


if __name__ == "__main__":
    main()
