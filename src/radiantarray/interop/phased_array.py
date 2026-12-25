"""Element patterns for phased-array-modeling (``phased_array``)."""

from __future__ import annotations

from typing import Any

import numpy as np

from radiantarray.pattern import ElementPattern


def element_patterns(pattern: ElementPattern) -> dict[str, Any]:
    """One ``GriddedElementPattern`` per port, by port name.

    The squared magnitude is the linear realized gain of the embedded element, so the gain of
    an array of N equal elements is N times that at its beam peak. Phase refers to the port's
    own position, because the consumer adds the phase of each position itself.
    """
    try:
        from phased_array import GriddedElementPattern
    except ImportError as error:
        raise ImportError("this adapter needs: pip install 'radiantarray[pam]'") from error
    theta, phi = np.radians(pattern.theta_deg), np.radians(pattern.phi_deg)
    e_theta, e_phi = pattern.at_ports
    return {
        name: GriddedElementPattern(theta, phi, e_theta[..., i], e_phi[..., i])
        for i, name in enumerate(pattern.port_names)
    }
