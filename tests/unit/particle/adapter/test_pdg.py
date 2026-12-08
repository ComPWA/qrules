from fractions import Fraction
from unittest.mock import MagicMock, PropertyMock

import pytest
from pdg.errors import PdgNoDataError

from qrules.particle import ParticleCollection, load_pdg
from qrules.particle._adapter.pdg import _load_pdg_particles, _to_mass, _to_width
from qrules.quantum_numbers import UNKNOWN, Parity


@pytest.fixture(scope="module")
def official_particles() -> ParticleCollection:
    return load_pdg(source="pdg")


def describe_load_pdg():
    def it_caches_particle_definitions_and_returns_independent_collections(
        official_particles: ParticleCollection,
    ):
        cache_info_before = _load_pdg_particles.cache_info()

        second_collection = load_pdg(source="pdg")

        cache_info_after = _load_pdg_particles.cache_info()
        assert cache_info_after.hits == cache_info_before.hits + 1
        assert cache_info_after.misses == cache_info_before.misses
        assert second_collection == official_particles
        assert second_collection is not official_particles

        second_collection.discard("gamma")
        assert "gamma" not in second_collection
        assert "gamma" in official_particles

    @pytest.mark.parametrize(
        ("mcid", "name"),
        [
            (12, "nu_e"),
            (-2212, "pbar"),
            (443, "J/psi(1S)"),
            (9010221, "f_0(980)0"),
            (5122, "Lambda_b()0"),
        ],
    )
    def it_uses_official_names(
        official_particles: ParticleCollection,
        mcid: int,
        name: str,
    ):
        assert official_particles.find(mcid).name == name

    def it_loads_pion_quantum_numbers(
        official_particles: ParticleCollection,
    ):
        pion = official_particles.find(211)
        assert pion.spin == 0
        assert pion.charge == +1
        assert pion.isospin is not None
        assert pion.isospin.magnitude == 1
        assert pion.isospin.projection == +1
        assert pion.parity == Parity(-1)
        assert pion.c_parity is None
        assert pion.g_parity == Parity(-1)

    @pytest.mark.parametrize(
        ("mcid", "parity", "c_parity", "g_parity"),
        [
            pytest.param(111, Parity(-1), Parity(+1), Parity(-1), id="pi0"),
            pytest.param(23, UNKNOWN, UNKNOWN, None, id="Z0-P-not-listed"),
            pytest.param(24, UNKNOWN, None, None, id="W+-P-not-listed"),
            pytest.param(203312, UNKNOWN, None, None, id="Xi(1690)--P-is-?"),
        ],
    )
    def it_distinguishes_unknown_from_undefined_parities(
        official_particles: ParticleCollection,
        mcid: int,
        parity: Parity,
        c_parity: Parity | None,
        g_parity: Parity | None,
    ):
        particle = official_particles.find(mcid)
        assert particle.parity == parity
        assert particle.c_parity == c_parity
        assert particle.g_parity == g_parity

    def it_loads_antiproton_quantum_numbers(
        official_particles: ParticleCollection,
    ):
        antiproton = official_particles.find(-2212)
        assert antiproton.spin == Fraction(1, 2)
        assert antiproton.charge == -1
        assert antiproton.baryon_number == -1
        assert antiproton.isospin is not None
        assert antiproton.isospin.projection == Fraction(-1, 2)
        assert antiproton.parity == Parity(-1)

    @pytest.mark.parametrize(
        ("mcid", "lepton_numbers"),
        [
            (11, (+1, 0, 0)),
            (-12, (-1, 0, 0)),
            (13, (0, +1, 0)),
            (-14, (0, -1, 0)),
            (15, (0, 0, +1)),
            (-16, (0, 0, -1)),
        ],
    )
    def it_loads_lepton_numbers(
        official_particles: ParticleCollection,
        mcid: int,
        lepton_numbers: tuple[int, int, int],
    ):
        particle = official_particles.find(mcid)
        assert (
            particle.electron_lepton_number,
            particle.muon_lepton_number,
            particle.tau_lepton_number,
        ) == lepton_numbers

    @pytest.mark.parametrize(
        ("mcid", "flavor_numbers"),
        [
            (+321, (+1, 0, 0, 0)),
            (-321, (-1, 0, 0, 0)),
            (+411, (0, +1, 0, 0)),
            (-411, (0, -1, 0, 0)),
            (+521, (0, 0, +1, 0)),
            (-521, (0, 0, -1, 0)),
        ],
    )
    def it_loads_flavor_numbers(
        official_particles: ParticleCollection,
        mcid: int,
        flavor_numbers: tuple[int, int, int, int],
    ):
        particle = official_particles.find(mcid)
        assert (
            particle.strangeness,
            particle.charmness,
            particle.bottomness,
            particle.topness,
        ) == flavor_numbers

    def it_prefers_official_spin(official_particles: ParticleCollection):
        assert official_particles.find(104122).spin == Fraction(3, 2)

    def it_uses_measured_mass_and_width(
        official_particles: ParticleCollection,
    ):
        rho = official_particles.find(113)
        assert rho.mass == pytest.approx(0.7752611563582926)
        assert rho.width == pytest.approx(0.14739133387028722)

    def it_derives_width_from_lifetime(
        official_particles: ParticleCollection,
    ):
        muon = official_particles.find(13)
        assert muon.width == pytest.approx(2.9959292110062035e-19)

    def it_uses_zero_width_for_stable_particle(
        official_particles: ParticleCollection,
    ):
        assert official_particles.find(22).width == 0.0

    @pytest.mark.parametrize(
        ("mcid", "width"),
        [
            (9010221, 0.055),  # 10 to 100 MeV
            (2224, 0.117),  # 114 to 117 to 120 MeV
        ],
    )
    def it_uses_central_value_for_width_ranges(
        official_particles: ParticleCollection,
        mcid: int,
        width: float,
    ):
        assert official_particles.find(mcid).width == pytest.approx(width)


def describe_to_mass():
    def it_uses_antiparticle_mass_if_particle_has_no_mass():
        source = MagicMock(self_conjugate=False, mcid=1, name="particle")
        source.has_mass_entry = False
        type(source).mass = PropertyMock(side_effect=PdgNoDataError("no mass"))
        source.antiparticle.has_mass_entry = True
        source.antiparticle.mass = 0.5
        assert _to_mass(source) == 0.5


def describe_to_width():
    def it_uses_antiparticle_width_if_particle_has_no_decay_data():
        source = MagicMock(self_conjugate=False)
        source.has_width_entry = False
        source.has_lifetime_entry = False
        source.width = 0.0
        source.antiparticle.has_width_entry = True
        source.antiparticle.has_lifetime_entry = False
        source.antiparticle.width = 0.25
        assert _to_width(source) == 0.25
