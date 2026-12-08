# -*- coding: utf-8 -*-
"""
Abaqus/CAE Python Script — Steady 3D Heat Conduction in an L-Bar (DC3D8)
Compatible with Abaqus 2019-2025 (Python 2.7 and Python 3.x).

How to run on a machine with Abaqus installed:
  Option A (GUI): Open Abaqus/CAE -> File -> Run Script... -> select this file.
  Option B (CLI): abaqus cae noGUI=lbar_abaqus_cae.py

This script builds a 3D solid L-bar (6.0 cm x 2.4 cm / 1.2 cm, extruded 5 mm
in z) with DC3D8 hex elements, saves 'lbar_heat_conduction_3d.cae', and writes
'LBar_3D_Job.inp'.
"""

from __future__ import division, print_function

from abaqus import mdb
from abaqusConstants import (
    DC3D8,
    DEFORMABLE_BODY,
    EMBEDDED_COEFF,
    HEX,
    OFF,
    ON,
    STANDARD,
    STEADY_STATE,
    STRUCTURED,
    THREE_D,
    XZPLANE,
)
import mesh
import regionToolset

# ---------------------------------------------------------------------------
# Problem parameters (SI units: m, W, C)
# ---------------------------------------------------------------------------
DX = 0.012          # 1.2 cm
DY = 0.012          # 1.2 cm
THICKNESS = 0.005   # 5 mm extrusion depth in z
K_COND = 15.0       # W/(m*C)
E_GEN = 2.0e6       # W/m^3
H_CONV = 80.0       # W/(m^2*C)
T_INF = 25.0        # C
Q_RIGHT = 5000.0    # W/m^2
T_BOT = 90.0        # C
MESH_SIZE = 0.002   # 2 mm global seed

MODEL_NAME = "LBar_HeatConduction_3D"
PART_NAME = "LBar_3D"
STEP_NAME = "SteadyHeat"
JOB_NAME = "LBar_3D_Job"

# 1. Create model
model = mdb.Model(name=MODEL_NAME)

# 2. Sketch L-profile and extrude 5 mm in z into a 3D solid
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

p = model.Part(name=PART_NAME, dimensionality=THREE_D, type=DEFORMABLE_BODY)
p.BaseSolidExtrude(sketch=s, depth=THICKNESS)

# Partition the 3D solid at y = DY so structured hex meshing works cleanly
datum = p.DatumPlaneByPrincipalPlane(principalPlane=XZPLANE, offset=1.0 * DY)
p.PartitionCellByDatumPlane(datumPlane=p.datums[datum.id], cells=p.cells)

# 3. Material and 3D Solid Section
mat = model.Material(name="LBar_Material")
mat.Conductivity(table=((K_COND,),))

model.HomogeneousSolidSection(
    name="LBar_Section", material="LBar_Material", thickness=None
)
p.SectionAssignment(
    region=regionToolset.Region(cells=p.cells), sectionName="LBar_Section"
)

# 4. Assembly
asm = model.rootAssembly
inst = asm.Instance(name="LBar_3D-1", part=p, dependent=ON)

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

# 6. Helper to pick 3D faces by center point
def pick_faces(face_points):
    return inst.faces.findAt(*[(pt,) for pt in face_points])

z_mid = 0.5 * THICKNESS

# Bottom face (y = 0): T = 90 C
bottom_faces = pick_faces([(2.5 * DX, 0.0, z_mid)])
model.TemperatureBC(
    name="Bottom_Temp_90C",
    createStepName=STEP_NAME,
    region=regionToolset.Region(faces=bottom_faces),
    magnitude=T_BOT,
)

# Volumetric heat generation over all 3D cells
model.BodyHeatFlux(
    name="Heat_Generation",
    createStepName=STEP_NAME,
    region=regionToolset.Region(cells=inst.cells),
    magnitude=E_GEN,
)

# Right face (x = 5*DX): uniform inward heat flux 5000 W/m^2
right_faces = pick_faces([(5.0 * DX, 0.5 * DY, z_mid)])
model.SurfaceHeatFlux(
    name="Right_Heat_Flux",
    createStepName=STEP_NAME,
    region=regionToolset.Region(side1Faces=right_faces),
    magnitude=Q_RIGHT,
)

# Entire top surface (top horizontal + vertical step + lower top) -> convection
conv_faces = pick_faces([
    (1.0 * DX, 2.0 * DY, z_mid),   # Top horizontal
    (2.0 * DX, 1.5 * DY, z_mid),   # Vertical step
    (3.5 * DX, 1.0 * DY, z_mid),   # Lower top horizontal
])
model.FilmCondition(
    name="Top_Convection",
    createStepName=STEP_NAME,
    surface=regionToolset.Region(side1Faces=conv_faces),
    definition=EMBEDDED_COEFF,
    filmCoeff=H_CONV,
    sinkTemperature=T_INF,
)

# Left (x=0), front (z=5mm), and back (z=0) faces are insulated (default adiabatic)

# 7. Mesh with 3D DC3D8 structured hexahedral elements
p.setMeshControls(regions=p.cells, elemShape=HEX, technique=STRUCTURED)
p.setElementType(
    regions=(p.cells,),
    elemTypes=(mesh.ElemType(elemCode=DC3D8, elemLibrary=STANDARD),),
)
p.seedPart(size=MESH_SIZE, deviationFactor=0.1, minSizeFactor=0.1)
p.generateMesh()
asm.regenerate()

# 8. Create Job, write .inp, and save .cae
job = mdb.Job(
    name=JOB_NAME,
    model=MODEL_NAME,
    description="Steady 3D Heat Conduction in an L-Bar (DC3D8)",
)
job.writeInput(consistencyChecking=OFF)
mdb.saveAs(pathName="lbar_heat_conduction_3d.cae")

print("Built 3D LBar CAE model and saved lbar_heat_conduction_3d.cae")
print("To solve: job.submit() or run 'abaqus job=%s interactive'" % JOB_NAME)
