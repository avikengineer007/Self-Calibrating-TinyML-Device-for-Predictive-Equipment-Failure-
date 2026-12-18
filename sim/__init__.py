"""Python digital twin for rotating-machine vibration, bearing faults, and sensor drift."""

from sim.bearing import (
    BEARING_FAULTS,
    BearingDefectFrequencies,
    BearingGeometry,
    compute_defect_frequencies,
    synthesize_bearing_fault,
)
from sim.machine import (
    OPERATING_MODES,
    OperatingModeSpec,
    get_operating_mode,
    synthesize_machine_vibration,
)
from sim.sensor import (
    DriftConfig,
    apply_sensor_model,
    generate_temperature_profile,
)
from sim.twin import DigitalTwin, SimulationResult

__all__ = [
    "BEARING_FAULTS",
    "BearingDefectFrequencies",
    "BearingGeometry",
    "compute_defect_frequencies",
    "synthesize_bearing_fault",
    "OPERATING_MODES",
    "OperatingModeSpec",
    "get_operating_mode",
    "synthesize_machine_vibration",
    "DriftConfig",
    "apply_sensor_model",
    "generate_temperature_profile",
    "DigitalTwin",
    "SimulationResult",
]
