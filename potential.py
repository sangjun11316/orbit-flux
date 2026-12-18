"""Prepare perturbing electrostatic fields relative to an ion orbit."""

import numpy as np


def perturbing_potential(xgc,pot0,dpot,reference_pot0,reference_dpot,
                         include_axisymmetric,include_perturbation):
    """Select the field components appropriate to the orbit diagnostic.

    In XGC1 the perturbation flag selects the nonaxisymmetric field. The
    axisymmetric flag selects the remaining axisymmetric field relative to
    the potential used to generate the orbit.
    """
    if xgc=="xgc1":
        dpot0=dpot.mean(axis=0)
        return (float(include_axisymmetric)*(pot0+dpot0-reference_pot0-reference_dpot)
                +float(include_perturbation)*(dpot-dpot0))
    return (float(include_axisymmetric)*(pot0-reference_pot0)
            +float(include_perturbation)*(dpot-reference_dpot))
