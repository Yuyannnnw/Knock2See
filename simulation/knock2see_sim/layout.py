"""Fixed scene layout, importable without robosuite or a renderer.

World coordinates in metres. The robot base sits at x = -0.56 and faces +x; the robot's left
is +y. Bins form one row in front of the robot, ordered left to right as seen by the robot:
ceramic, glass, metal, plastic.
"""

import numpy as np

MATERIALS = ("ceramic", "glass", "metal", "plastic")

TABLE_TOP_Z = 0.8
SPAWN_XY = (-0.15, 0.0)
BIN_X = 0.10
BIN_Y = {"ceramic": 0.27, "glass": 0.09, "metal": -0.09, "plastic": -0.27}
BIN_INNER = 0.15       # inner width of each square bin
BIN_WALL = 0.008       # wall thickness
BIN_HEIGHT = 0.06      # wall height above the table
BIN_FLOOR = 0.008      # floor thickness
CUBE_HALF = 0.025      # default object when no cup is given


def bin_center(material):
    """(x, y) of a material's bin."""
    return np.array([BIN_X, BIN_Y[material]])
