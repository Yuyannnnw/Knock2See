"""Knock2See simulation. Import the environment only after choosing MUJOCO_GL."""


def make_env(**kwargs):
    """Create the Franka tabletop environment; see FrankaTabletop for options."""
    from .environment import FrankaTabletop

    return FrankaTabletop(**kwargs)
