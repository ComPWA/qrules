from itertools import product

import pytest

from qrules.conservation_rules import (
    CParityCoupling,
    CParityCouplingEdgeInput,
    CParityEdgeInput,
    CParityNodeInput,
    c_parity_conservation,
)
from qrules.quantum_numbers import UNKNOWN, Parity


def describe_c_parity_conservation():
    @pytest.mark.parametrize(
        ("rule_input", "expected"),
        [
            (
                (
                    [CParityEdgeInput(spin_magnitude=0.0, pid=1, c_parity=-1)],
                    [
                        CParityEdgeInput(spin_magnitude=0.0, pid=1, c_parity=-1),
                        CParityEdgeInput(spin_magnitude=0.0, pid=1, c_parity=+1),
                    ],
                    None,
                ),
                True,
            ),
            (
                (
                    [CParityEdgeInput(spin_magnitude=0.0, pid=1, c_parity=+1)],
                    [
                        CParityEdgeInput(spin_magnitude=0.0, pid=1, c_parity=-1),
                        CParityEdgeInput(spin_magnitude=0.0, pid=1, c_parity=+1),
                    ],
                    None,
                ),
                False,
            ),
        ],
    )
    def it_c_parity_all_defined(rule_input, expected):
        assert c_parity_conservation(*rule_input) is expected

    @pytest.mark.parametrize(
        ("rule_input", "expected"),
        [
            (
                (
                    [CParityEdgeInput(spin_magnitude=0, pid=123, c_parity=c_parity)],
                    [
                        CParityEdgeInput(spin_magnitude=0, pid=100),
                        CParityEdgeInput(spin_magnitude=0, pid=-100),
                    ],
                    CParityNodeInput(l_magnitude, s_magnitude=0),
                ),
                (-1) ** l_magnitude == c_parity,
            )
            for c_parity, l_magnitude in product([-1, +1], range(5))
        ],
    )
    def it_c_parity_multiparticle_boson(rule_input, expected):
        assert c_parity_conservation(*rule_input) is expected

    @pytest.mark.parametrize(
        ("rule_input", "expected"),
        [
            (
                (
                    [CParityEdgeInput(spin_magnitude=0, pid=123, c_parity=c_parity)],
                    [
                        CParityEdgeInput(spin_magnitude=0.5, pid=100),
                        CParityEdgeInput(spin_magnitude=0.5, pid=-100),
                    ],
                    CParityNodeInput(l_magnitude, s_magnitude),
                ),
                (s_magnitude + l_magnitude) % 2 == abs(c_parity - 1) / 2,
            )
            for c_parity, s_magnitude, l_magnitude in product(
                [-1, +1], range(5), range(5)
            )
        ],
    )
    def it_c_parity_multiparticle_fermion(rule_input, expected):
        assert c_parity_conservation(*rule_input) is expected


def describe_CParityCoupling():
    pi_plus = CParityCouplingEdgeInput(spin_magnitude=0, parity=-1, pid=211)
    pi_minus = CParityCouplingEdgeInput(spin_magnitude=0, parity=-1, pid=-211)
    proton = CParityCouplingEdgeInput(spin_magnitude=0.5, parity=+1, pid=2212)
    antiproton = CParityCouplingEdgeInput(spin_magnitude=0.5, parity=-1, pid=-2212)

    @pytest.mark.parametrize(
        ("max_angular_momentum", "single", "expected"),
        [
            (1, CParityCouplingEdgeInput(1, -1, 113, c_parity=-1), True),
            (0, CParityCouplingEdgeInput(1, -1, 113, c_parity=-1), False),
            (0, CParityCouplingEdgeInput(0, +1, 9010221, c_parity=+1), True),
            (3, CParityCouplingEdgeInput(1, -1, 1, c_parity=+1), False),
            (3, CParityCouplingEdgeInput(1, -1, 1, c_parity=None), True),
        ],
    )
    def it_couples_boson_pairs(max_angular_momentum, single, expected):
        rule = CParityCoupling(max_angular_momentum)
        assert rule([single], [pi_plus, pi_minus]) is expected
        assert rule([pi_plus, pi_minus], [single]) is expected

    @pytest.mark.parametrize(
        ("max_angular_momentum", "single", "expected"),
        [
            # eta(c): 0-+ with L=0, S=0
            (0, CParityCouplingEdgeInput(0, -1, 441, c_parity=+1), True),
            # J/psi: 1-- with L=0, S=1
            (0, CParityCouplingEdgeInput(1, -1, 443, c_parity=-1), True),
            # chi(c1): 1++ needs L=1, S=1
            (0, CParityCouplingEdgeInput(1, +1, 20443, c_parity=+1), False),
            (1, CParityCouplingEdgeInput(1, +1, 20443, c_parity=+1), True),
            # exotic 1-+: parity allows L=0, but C-parity then requires S=0, so J=0
            (1, CParityCouplingEdgeInput(1, -1, 1, c_parity=+1), False),
        ],
    )
    def it_couples_fermion_pairs(max_angular_momentum, single, expected):
        rule = CParityCoupling(max_angular_momentum)
        assert rule([single], [proton, antiproton]) is expected

    def it_ignores_undetermined_nodes():
        rule = CParityCoupling(max_angular_momentum=1)
        rho = CParityCouplingEdgeInput(1, -1, 113, c_parity=-1)
        k_plus = CParityCouplingEdgeInput(spin_magnitude=0, parity=-1, pid=321)
        assert rule([pi_plus, pi_minus], [pi_plus, pi_minus]) is True  # not isobar
        assert rule([rho], [pi_plus, k_plus]) is True  # no particle-antiparticle pair

    def it_multiplies_defined_c_parities():
        rule = CParityCoupling(max_angular_momentum=0)
        photon = CParityCouplingEdgeInput(1, -1, 22, c_parity=-1)
        jpsi = CParityCouplingEdgeInput(1, -1, 443, c_parity=-1)
        eta_c = CParityCouplingEdgeInput(0, -1, 441, c_parity=+1)
        chi_c1 = CParityCouplingEdgeInput(1, +1, 20443, c_parity=+1)
        assert rule([jpsi], [photon, eta_c]) is True
        assert rule([jpsi], [photon, chi_c1]) is True
        assert rule([eta_c], [photon, chi_c1]) is False

    def it_skips_pairs_that_are_not_particle_antiparticle():
        rule = CParityCoupling(max_angular_momentum=0)
        exotic = CParityCouplingEdgeInput(1, -1, 1, c_parity=+1)
        kaon = CParityCouplingEdgeInput(0, -1, pid=321)
        assert rule([exotic], [pi_plus, kaon]) is True


def test_c_parity_skips_pairs_without_angular_momentum():
    pi_plus = CParityEdgeInput(spin_magnitude=0, pid=211)
    pi_minus = CParityEdgeInput(spin_magnitude=0, pid=-211)
    rho = CParityEdgeInput(spin_magnitude=1, pid=113, c_parity=Parity(-1))
    node = CParityNodeInput(l_magnitude=None, s_magnitude=None)
    assert c_parity_conservation([rho], [pi_plus, pi_minus], node) is True


def test_c_parity_skips_fermion_pairs_without_coupled_spin():
    proton = CParityEdgeInput(spin_magnitude=0.5, pid=2212)
    antiproton = CParityEdgeInput(spin_magnitude=0.5, pid=-2212)
    eta_c = CParityEdgeInput(spin_magnitude=0, pid=441, c_parity=Parity(+1))
    node = CParityNodeInput(l_magnitude=0, s_magnitude=None)
    assert c_parity_conservation([eta_c], [proton, antiproton], node) is True


def describe_unknown_c_parity():
    @pytest.mark.parametrize("c_parity_in", [-1, +1, UNKNOWN])
    def it_passes_if_one_side_is_unknown(c_parity_in: int | UNKNOWN):
        ingoing = [CParityEdgeInput(spin_magnitude=0, pid=1, c_parity=c_parity_in)]
        outgoing = [
            CParityEdgeInput(spin_magnitude=0, pid=2, c_parity=UNKNOWN),
            CParityEdgeInput(spin_magnitude=0, pid=3, c_parity=+1),
        ]
        node = CParityNodeInput(l_magnitude=0, s_magnitude=0)
        assert c_parity_conservation(ingoing, outgoing, node) is True

    @pytest.mark.parametrize(
        ("c_parity_in", "expected"),
        [(-1, True), (+1, False), (UNKNOWN, True)],
    )
    def it_uses_c_parity_of_boson_pair(c_parity_in: int | UNKNOWN, expected: bool):
        # C of a boson-antiboson pair is (-1)^L, independent of the individual parities
        ingoing = [CParityEdgeInput(spin_magnitude=1, pid=1, c_parity=c_parity_in)]
        outgoing = [
            CParityEdgeInput(spin_magnitude=0, pid=+5, c_parity=UNKNOWN),
            CParityEdgeInput(spin_magnitude=0, pid=-5, c_parity=UNKNOWN),
        ]
        node = CParityNodeInput(l_magnitude=1, s_magnitude=0)
        assert c_parity_conservation(ingoing, outgoing, node) is expected


def describe_CParityCoupling_with_unknown_parity():
    pi_plus = CParityCouplingEdgeInput(spin_magnitude=0, parity=-1, pid=211)
    pi_minus = CParityCouplingEdgeInput(spin_magnitude=0, parity=-1, pid=-211)

    def it_passes_if_the_c_parity_of_the_single_state_is_unknown():
        rule = CParityCoupling(max_angular_momentum=0)
        single = CParityCouplingEdgeInput(1, -1, 113, c_parity=UNKNOWN)
        assert rule([single], [pi_plus, pi_minus]) is True

    def it_allows_all_couplings_if_a_parity_is_unknown():
        # J=1 couples to pi+ pi- only with L=1, which a 1++ state forbids by parity
        rule = CParityCoupling(max_angular_momentum=1)
        known = CParityCouplingEdgeInput(1, +1, 1, c_parity=-1)
        unknown = CParityCouplingEdgeInput(1, UNKNOWN, 1, c_parity=-1)
        assert rule([known], [pi_plus, pi_minus]) is False
        assert rule([unknown], [pi_plus, pi_minus]) is True
