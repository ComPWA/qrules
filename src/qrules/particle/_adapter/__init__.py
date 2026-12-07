"""Shared helpers for converting external particle databases to QRules particles."""

from __future__ import annotations

from typing import TYPE_CHECKING

import attrs

from qrules.quantum_numbers import UNKNOWN, Parity

if TYPE_CHECKING:
    from qrules.particle import Particle


def mark_unknown_parities(particle: Particle, /) -> Particle:
    """Distinguish C- and G-parities that are not defined from those that are unknown.

    Particle databases do not consistently distinguish a parity that does not exist for
    a particle from a parity that exists, but has not been measured. This function
    decides that based on the other quantum numbers of the particle:

    - :math:`C`-parity exists only for particles that are their own antiparticle.
    - :math:`G`-parity exists only for non-strange, flavorless mesons with isospin.

    Missing parities that exist are set to `.UNKNOWN`, the others stay `None`. The
    (spatial) `~.Particle.parity` is handled by `spatial_parity` instead.
    """
    changes: dict[str, UNKNOWN] = {}
    if particle.c_parity is None and _has_c_parity(particle):
        changes["c_parity"] = UNKNOWN
    if particle.g_parity is None and _has_g_parity(particle):
        changes["g_parity"] = UNKNOWN
    if not changes:
        return particle
    return attrs.evolve(particle, **changes)


def spatial_parity(parity: Parity | UNKNOWN | None, /) -> Parity | UNKNOWN:
    """Every particle has a (spatial) parity, so a missing one is `.UNKNOWN`."""
    if parity is None:
        return UNKNOWN
    return parity


def _has_c_parity(particle: Particle, /) -> bool:
    return particle.charge == 0 and _is_flavorless_boson(particle)


def _has_g_parity(particle: Particle, /) -> bool:
    return particle.isospin is not None and _is_flavorless_boson(particle)


def _is_flavorless_boson(particle: Particle, /) -> bool:
    return not any((
        particle.baryon_number,
        particle.strangeness,
        particle.charmness,
        particle.bottomness,
        particle.topness,
        particle.electron_lepton_number,
        particle.muon_lepton_number,
        particle.tau_lepton_number,
    ))
