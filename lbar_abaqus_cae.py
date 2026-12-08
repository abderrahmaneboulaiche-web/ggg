# -*- coding: utf-8 -*-
"""
Abaqus/CAE Python Script — Steady 2D Heat Conduction in an L-Bar
Compatible with Abaqus 2019–2025 (Python 2.7 and Python 3.x).

How to run on a machine with Abaqus installed:
  Option A (GUI): Open Abaqus/CAE -> File -> Run Script... -> select this file.
  Option B (CLI): abaqus cae noGUI=lbar_abaqus_cae.py

This script creates:
  - Parametric 2D L-bar geometry (6.0 cm x 2.4 cm / 1.2 cm, thickness 5 mm)
  - Material (k = 15 W/m*C) and Homogeneous Solid Section
  - Steady-state Heat Transfer step
  - BCs & Loads:
      * Bottom surface: T = 90 C
      * Left surface: insulated (default adiabatic in Abaqus)
      * Top horizontal + vertical step + lower top: convection (h=80, T_inf=25)
      * Right surface: inward heat flux q'' = 5000 W/m^2
      * Body heat generation: e_gen = 2e6 W/m^3
  - Structured DC2D4 mesh (1.5 mm global seed; change MESH_SIZE below if desired)
  - Saves 'lbar_heat_conduction.cae' and writes 'LBar_CAE_Job.inp'
"""

from __future__ import division, print_function

from abaqus import mdb
from abaqusConstants import (
    BOTH,
    DC2D4,
    DEFORMABLE_BODY,
    EMBEDDED_COEFF,
    OFF,
    ON,
    QUAD,
    STANDARD,
    STEADY_STATE,
    STRUCTURED,
    TWO_D_PLANAR,
)
import mesh
import regionToolset

# ---------------------------------------------------------------------------
# Problem parameters (SI units: m, W, C)
# ---------------------------------------------------------------------------
DX = 0.012          # 1.2 cm
DY = 0.012          # 1.2 cm
THICKNESS = 0.005   # 5 mm
K_COND = 15.0       # W/(m*C)
E_GEN = 2.0e6       # W/m^3
H_CONV = 80.0       # W/(m^2*C)
T_INF = 25.0        # C
Q_RIGHT = 5000.0    # W/m^2
T_BOT = 90.0        # C
MESH_SIZE = 0.0015  # 1.5 mm (set to 0.012 to match the 15-node coarse grid)

MODEL_NAME = "LBar_HeatConduction"
PART_NAME = "LBar"
STEP_NAME = "SteadyHeat"
JOB_NAME = "LBar_CAE_Job"

# 1. Create model
model = mdb.Model(name=MODEL_NAME)

# 2. Sketch and create 2D planar shell part
s = model.ConstrainedSketch(name="LBar_Profile", sheetSize=0.2)
pts = [
    (0.0, 0.0),
    (5.0 * DX, 0.0),
    (5.0 * DX, 1.0 * DY),
    (2.0 * DX, 1.0 * DY),
    (2.0 * DX, 2.0 * DY),
    (0.0, 2.0 * DY),
]
for i in range(len(pts)):
    s.Line(point1=pts[i], point2=pts[(i + 1) % len(pts)])

p = model.Part(name=PART_NAME, dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
p.BaseShell(sketch=s)

# Partition the L-shape horizontally at y = DY so structured quad meshing works cleanly
t_sketch = p.MakeSketchTransform(
    sketchPlane=p.faces[0], sketchPlaneSide=BOTH, origin=(0.0, 0.0, 0.0)
)
s_part = model.ConstrainedSketch(
    name="Partition_Line", sheetSize=0.2, transform=t_sketch
)
s_part.Line(point1=(0.0, 1.0 * DY), point2=(2.0 * DX, 1.0 * DY))
p.PartitionFaceBySketch(faces=p.faces, sketch=s_part)

# 3. Material and Section
mat = model.Material(name="LBar_Material")
mat.Conductivity(table=((K_COND,),))

model.HomogeneousSolidSection(
    name="LBar_Section", material="LBar_Material", thickness=THICKNESS
)
all_faces_region = regionToolset.Region(faces=p.faces)
p.SectionAssignment(region=all_faces_region, sectionName="LBar_Section")

# 4. Assembly
asm = model.rootAssembly
inst = asm.Instance(name="LBar-1", part=p, dependent=ON)

# 5. Steady-State Heat Transfer Step
model.HeatTransferStep(
    name=STEP_NAME,
    previous="Initial",
    response=STEADY_STATE,
    timePeriod=1.0,
    initialInc=1.0,
    minInc=1e-5,
    maxInc=1.0,
)

# 6. Helper to pick edges by midpoint
def pick_edges(edge_midpoints):
    edges = inst.edges.findAt(*[((x, y, 0.0),) for (x, y) in edge_midpoints])
    return edges

# Bottom surface: y = 0, x in [0, 5*DX] -> T = 90 C
bottom_edges = pick_edges([(2.5 * DX, 0.0)])
model.TemperatureBC(
    name="Bottom_Temp_90C",
    createStepName=STEP_NAME,
    region=regionToolset.Region(edges=bottom_edges),
    magnitude=T_BOT,
)

# Volumetric heat generation over all faces
model.BodyHeatFlux(
    name="Heat_Generation",
    createStepName=STEP_NAME,
    region=regionToolset.Region(faces=inst.faces),
    magnitude=E_GEN,
)

# Right surface: x = 5*DX, y in [0, DY] -> inward heat flux 5000 W/m^2
right_edges = pick_edges([(5.0 * DX, 0.5 * DY)])
right_surf = regionToolset.Region(side1Edges=right_edges)
model.SurfaceHeatFlux(
    name="Right_Heat_Flux",
    createStepName=STEP_NAME,
    region=right_surf,
    magnitude=Q_RIGHT,
)

# Entire top surface (top horizontal + vertical step + lower top) -> convection
conv_edges = pick_edges([
    (1.0 * DX, 2.0 * DY),   # Top horizontal
    (2.0 * DX, 1.5 * DY),   # Vertical step
    (3.5 * DX, 1.0 * DY),   # Lower top horizontal
])
conv_surf = regionToolset.Region(side1Edges=conv_edges)
model.FilmCondition(
    name="Top_Convection",
    createStepName=STEP_NAME,
    surface=conv_surf,
    definition=EMBEDDED_COEFF,
    filmCoeff=H_CONV,
    sinkTemperature=T_INF,
)

# Left surface (x = 0) is insulated (zero flux is natural/default in Abaqus)

# 7. Mesh with DC2D4 structured quadrilateral elements
p.setMeshControls(regions=p.faces, elemShape=QUAD, technique=STRUCTURED)
p.setElementType(
    regions=(p.faces,),
    elemTypes=(mesh.ElemType(elemCode=DC2D4, elemLibrary=STANDARD),),
)
p.seedPart(size=MESH_SIZE, deviationFactor=0.1, minSizeFactor=0.1)
p.generateMesh()
asm.regenerate()

# 8. Create Job, write input file, and save .cae database
job = mdb.Job(
    name=JOB_NAME,
    model=MODEL_NAME,
    description="Steady 2D Heat Conduction in an L-Bar (DC2D4)",
)
job.writeInput(consistencyChecking=OFF)
mdb.saveAs(pathName="lbar_heat_conduction.cae")

print("Successfully built LBar_HeatConduction CAE model and saved lbar_heat_conduction.cae")
print("To solve: job.submit() or run 'abaqus job=%s interactive'" % JOB_NAME)
