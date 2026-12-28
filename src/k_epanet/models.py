from typing import Literal

from pydantic import BaseModel, Field

from .edits import ACTIONS

_ACTION_HELP = "\n".join(f"- {k}: {v}" for k, v in ACTIONS.items())


class Intervention(BaseModel):
    """One change to the network. All interventions of a call are applied together: if one
    fails, or EPANET rejects the result, nothing is saved."""

    action: Literal[tuple(ACTIONS)] = Field(  # type: ignore[valid-type]
        ...,
        description="What to change:\n" + _ACTION_HELP,
    )
    id: str = Field(
        ...,
        description=(
            "ID of the node, link, curve, pattern, rule or label to change (or the new ID for "
            "add_*). Group edits (set_diameter, set_length, set_roughness, set_minor_loss, "
            "set_elevation, set_demand, set_demand_pattern, set_emitter, set_initial_quality, "
            "status) also accept '*' (all), 'tag:<tag>' or 'A,B,C'. For set_option, set_time, "
            "set_report, set_energy, set_reaction and set_backdrop it is the keyword, e.g. "
            "'DEMAND MODEL', 'DURATION', 'GLOBAL PRICE', 'WALL P3'. For delete_control / "
            "replace_control it is the control number (1 = first)."
        ),
    )
    value: str | None = Field(
        None,
        description="The new value, in the format given for each action (numbers in the units "
        "of the .inp).",
    )
    diameter: float | None = Field(
        None,
        description="For set_diameter, add_pipe and add_valve: diameter in the units of the "
        ".inp (mm with SI flow units such as LPS, inches with US units; tank diameter in m/ft).",
    )
    from_node: str | None = Field(None, description="For add_pipe/add_pump/add_valve: start node.")
    to_node: str | None = Field(None, description="For add_pipe/add_pump/add_valve: end node.")


class Observation(BaseModel):
    """A field measurement to compare with the simulation (calibration)."""

    location: str = Field(..., description="Node or link ID where it was measured.")
    parameter: Literal["pressure", "head", "demand", "quality", "level", "flow", "velocity"] = Field(
        ..., description="What was measured (level only for tanks; flow/velocity for links)."
    )
    time: str = Field(..., description="Elapsed simulation time, e.g. '6:30' or '6.5' (hours).")
    value: float = Field(..., description="Measured value, in the units of the .inp results.")
