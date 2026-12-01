"""RNA 常量（自 MP7Tools/utils/items.py 裁剪）。"""

ENUM_AXIS = [
    ("X", "X", "X Axis"),
    ("Y", "Y", "Y Axis"),
    ("Z", "Z", "Z Axis"),
]

AXIS_ENUM_PROPERTY = dict(
    name="Axis to be aligned",
    description="Select the axis to be aligned, multiple choices are allowed",
    items=ENUM_AXIS,
    options={"ENUM_FLAG", "SKIP_SAVE"},
)

ALIGN_METHOD_PROPERTY = dict(
    items=[
        ("MIN", "Min", "Align to Min Point"),
        ("CENTER", "Center", "Center Align"),
        ("MAX", "Max", "Align to Max Point"),
    ],
    default="CENTER",
)

DEFAULT_XYZ_ENUM = 263  # X|Y|Z for ENUM_FLAG bitmask

ENUM_DISTRIBUTION_SORTED_AXIS = [
    ("0", "X", "Sort distribution by X axis"),
    ("1", "Y", "Sort distribution by Y axis"),
    ("2", "Z", "Sort distribution by Z axis"),
]

ENUM_DISTRIBUTION_MODE = [
    ("FIXED", "Fixed", "Space objects evenly within overall bounds"),
    ("ADJUSTMENT", "Adjustment", "Fixed spacing from active object"),
]

VALID_OBJ_TYPE = (
    "FONT",
    "OBJECT",
    "META",
    "SURFACE",
    "CURVES",
    "LATTICE",
    "POINTCLOUD",
    "GPENCIL",
    "GREASEPENCIL",
    "ARMATURE",
    "MESH",
)
