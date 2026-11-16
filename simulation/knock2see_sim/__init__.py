"""Knock2See simulation. Import the environment only after choosing MUJOCO_GL."""


def make_env(**kwargs):
    """Create the Franka tabletop environment; see FrankaTabletop for options."""
    from .environment import FrankaTabletop

    return FrankaTabletop(**kwargs)


def __getattr__(name):
    if name == "Knock2SeeEnv":
        from .episode import Knock2SeeEnv
        return Knock2SeeEnv
    raise AttributeError(name)
