from itertools import product

import pytest

from qrules.conservation_rules import (
    GParityCoupling,
    GParityCouplingEdgeInput,
    GParityEdgeInput,
    GParityNodeInput,
    g_parity_conservation,
)
from qrules.quantum_numbers import UNKNOWN, Parity


def describe_g_parity_conservation():
    @pytest.mark.parametrize(
        ("rule_input", "expected"),
        [
            (
                (
                    [
                        GParityEdgeInput(
                            isospin_magnitude=0,
                            spin_magnitude=0,
                            pid=123,
                            g_parity=g_parity_in[0],
                        )
                    ],
                    [
                        GParityEdgeInput(
                            isospin_magnitude=0,
                            spin_magnitude=0,
                            pid=0,
                            g_parity=g_parity_out[0][0],
                        ),
                        GParityEdgeInput(
                            isospin_magnitude=0,
                            spin_magnitude=0,
                            pid=0,
                            g_parity=g_parity_out[0][1],
                        ),
                    ],
                    GParityNodeInput(l_magnitude=0, s_magnitude=0),
                ),
                g_parity_in[1] is g_parity_out[1],
            )
            for g_parity_in, g_parity_out in product(
                [
                    (+1, True),
                    (-1, False),
                ],
                [
                    ((+1, +1), True),
                    ((-1, -1), True),
                    ((-1, +1), False),
                    ((+1, -1), False),
                ],
            )
        ],
    )
    def it_g_parity_all_defined(rule_input, expected):
        assert g_parity_conservation(*rule_input) is expected

    @pytest.mark.parametrize(
        ("rule_input", "expected"),
        [
            (
                (
                    [
                        GParityEdgeInput(
                            isospin_magnitude=isospin,
                            spin_magnitude=0,
                            pid=123,
                            g_parity=g_parity,
                        )
                    ],
                    [
                        GParityEdgeInput(
                            isospin_magnitude=0,
                            spin_magnitude=0,
                            pid=100,
                        ),
                        GParityEdgeInput(
                            isospin_magnitude=0,
                            spin_magnitude=0,
                            pid=-100,
                        ),
                    ],
                    GParityNodeInput(l_magnitude, s_magnitude=0),
                ),
                (-1) ** (l_magnitude + isospin) == g_parity,
            )
            for g_parity, isospin, l_magnitude in product([-1, +1], [0, 1], range(5))
        ],
    )
    def it_g_parity_multiparticle_boson(rule_input, expected):
        assert g_parity_conservation(*rule_input) is expected

    @pytest.mark.parametrize(
        ("g_parity", "isospin", "l_magnitude"),
        list(product([-1, +1], [0, 1], range(5))),
    )
    def it_g_parity_multiparticle_boson_fusion(
        g_parity: int, isospin: int, l_magnitude: int
    ):
        ingoing = [
            GParityEdgeInput(isospin_magnitude=0, spin_magnitude=0, pid=pid)
            for pid in (+100, -100)
        ]
        outgoing = [
            GParityEdgeInput(
                isospin_magnitude=isospin,
                spin_magnitude=0,
                pid=123,
                g_parity=g_parity,
            )
        ]
        node = GParityNodeInput(l_magnitude, s_magnitude=0)
        expected = (-1) ** (l_magnitude + isospin) == g_parity
        assert g_parity_conservation(ingoing, outgoing, node) is expected


def describe_unknown_g_parity():
    @pytest.mark.parametrize(
        ("g_parity_in", "g_parities_out"),
        [
            (UNKNOWN, (-1, -1)),
            (-1, (UNKNOWN, -1)),
            (+1, (-1, UNKNOWN)),
        ],
    )
    def it_passes_if_one_state_is_unknown(
        g_parity_in: int | UNKNOWN, g_parities_out: tuple[int | UNKNOWN, int | UNKNOWN]
    ):
        ingoing = [
            GParityEdgeInput(
                isospin_magnitude=0, spin_magnitude=0, pid=1, g_parity=g_parity_in
            )
        ]
        outgoing = [
            GParityEdgeInput(isospin_magnitude=1, spin_magnitude=0, pid=2, g_parity=g)
            for g in g_parities_out
        ]
        node = GParityNodeInput(l_magnitude=0, s_magnitude=0)
        assert g_parity_conservation(ingoing, outgoing, node) is True

    @pytest.mark.parametrize(
        ("g_parity_in", "expected"),
        [(-1, True), (+1, False), (UNKNOWN, True)],
    )
    def it_uses_g_parity_of_boson_pair(g_parity_in: int | UNKNOWN, expected: bool):
        # G of a boson-antiboson pair is (-1)^(L+I), independent of individual parities
        ingoing = [
            GParityEdgeInput(
                isospin_magnitude=1, spin_magnitude=0, pid=1, g_parity=g_parity_in
            )
        ]
        outgoing = [
            GParityEdgeInput(
                isospin_magnitude=1, spin_magnitude=0, pid=pid, g_parity=UNKNOWN
            )
            for pid in (+5, -5)
        ]
        node = GParityNodeInput(l_magnitude=0, s_magnitude=0)
        assert g_parity_conservation(ingoing, outgoing, node) is expected

    @pytest.mark.parametrize("l_magnitude", range(4))
    def it_passes_fusion_into_unknown_g_parity(l_magnitude: int):
        # The pair has known G-parities, but the single final state has not, so the
        # rule cannot be checked and must not compare against one of the pair
        ingoing = [
            GParityEdgeInput(
                isospin_magnitude=1, spin_magnitude=0, pid=pid, g_parity=-1
            )
            for pid in (+5, -5)
        ]
        outgoing = [
            GParityEdgeInput(
                isospin_magnitude=0, spin_magnitude=0, pid=1, g_parity=UNKNOWN
            )
        ]
        node = GParityNodeInput(l_magnitude, s_magnitude=0)
        assert g_parity_conservation(ingoing, outgoing, node) is True


def describe_GParityCoupling():
    pi_plus = GParityCouplingEdgeInput(
        1, spin_magnitude=0, parity=-1, pid=211, g_parity=-1
    )
    pi_minus = GParityCouplingEdgeInput(
        1, spin_magnitude=0, parity=-1, pid=-211, g_parity=-1
    )
    k_plus = GParityCouplingEdgeInput(0.5, spin_magnitude=0, parity=-1, pid=321)
    k_minus = GParityCouplingEdgeInput(0.5, spin_magnitude=0, parity=-1, pid=-321)
    proton = GParityCouplingEdgeInput(0.5, spin_magnitude=0.5, parity=+1, pid=2212)
    antiproton = GParityCouplingEdgeInput(0.5, spin_magnitude=0.5, parity=-1, pid=-2212)

    @pytest.mark.parametrize(
        ("max_angular_momentum", "single", "expected"),
        [
            # phi: I=0 and G=-1 with L=1
            (1, GParityCouplingEdgeInput(0, 1, -1, 333, g_parity=-1), True),
            (0, GParityCouplingEdgeInput(0, 1, -1, 333, g_parity=-1), False),
            # rho: I=1 and G=+1 with L=1
            (1, GParityCouplingEdgeInput(1, 1, -1, 113, g_parity=+1), True),
            # f0: I=0 and G=+1 with L=0
            (0, GParityCouplingEdgeInput(0, 0, +1, 9010221, g_parity=+1), True),
            # exotic 1-+ with I=1 and G=-1: parity requires odd L, but G-parity even L
            (3, GParityCouplingEdgeInput(1, 1, -1, 1, g_parity=-1), False),
            (3, GParityCouplingEdgeInput(1, 1, -1, 1, g_parity=None), True),
        ],
    )
    def it_couples_boson_pairs(max_angular_momentum, single, expected):
        rule = GParityCoupling(max_angular_momentum)
        assert rule([single], [k_plus, k_minus]) is expected
        assert rule([k_plus, k_minus], [single]) is expected

    @pytest.mark.parametrize(
        ("max_angular_momentum", "single", "expected"),
        [
            # rho: 1-- with I=1 needs L=0, S=1, so C=-1 and G=+1
            (0, GParityCouplingEdgeInput(1, 1, -1, 113, g_parity=+1), True),
            # exotic 1-+ with I=1: C=+1 requires S=0, so J=0
            (1, GParityCouplingEdgeInput(1, 1, -1, 1, g_parity=-1), False),
        ],
    )
    def it_couples_fermion_pairs(max_angular_momentum, single, expected):
        rule = GParityCoupling(max_angular_momentum)
        assert rule([single], [proton, antiproton]) is expected

    def it_multiplies_defined_g_parities():
        rule = GParityCoupling(max_angular_momentum=0)
        rho = GParityCouplingEdgeInput(1, 1, -1, 113, g_parity=+1)
        omega = GParityCouplingEdgeInput(0, 1, -1, 223, g_parity=-1)
        assert rule([rho], [pi_plus, pi_minus]) is True
        assert rule([omega], [pi_plus, pi_minus]) is False
        assert rule([omega], [rho, pi_plus]) is True
        assert rule([rho], [rho, pi_plus]) is False

    def it_ignores_undetermined_nodes():
        rule = GParityCoupling(max_angular_momentum=1)
        rho = GParityCouplingEdgeInput(1, 1, -1, 113, g_parity=+1)
        assert rule([k_plus, k_minus], [k_plus, k_minus]) is True  # not isobar
        assert rule([rho], [k_plus, pi_minus]) is True  # no particle-antiparticle pair

    def it_skips_half_integer_isospin():
        rule = GParityCoupling(max_angular_momentum=0)
        single = GParityCouplingEdgeInput(0.5, 1, -1, 1, g_parity=-1)
        assert rule([single], [k_plus, k_minus]) is True


def test_g_parity_skips_pairs_without_angular_momentum():
    pi_plus = GParityEdgeInput(isospin_magnitude=1, spin_magnitude=0, pid=211)
    pi_minus = GParityEdgeInput(isospin_magnitude=1, spin_magnitude=0, pid=-211)
    rho = GParityEdgeInput(
        isospin_magnitude=1, spin_magnitude=1, pid=113, g_parity=Parity(+1)
    )
    node = GParityNodeInput(l_magnitude=None, s_magnitude=None)
    assert g_parity_conservation([rho], [pi_plus, pi_minus], node) is True


@pytest.mark.parametrize(
    ("g_parity", "expected"),
    [(+1, False), (-1, True)],
)
def test_g_parity_of_fermion_pairs(g_parity: int, expected: bool):
    proton = GParityEdgeInput(isospin_magnitude=0.5, spin_magnitude=0.5, pid=2212)
    antiproton = GParityEdgeInput(isospin_magnitude=0.5, spin_magnitude=0.5, pid=-2212)
    single = GParityEdgeInput(
        isospin_magnitude=1, spin_magnitude=1, pid=1, g_parity=Parity(g_parity)
    )
    node = GParityNodeInput(l_magnitude=0, s_magnitude=0)  # G = (-1)^(L+S+I) = -1
    assert g_parity_conservation([single], [proton, antiproton], node) is expected


def test_g_parity_skips_fermion_pairs_without_coupled_spin():
    proton = GParityEdgeInput(isospin_magnitude=0.5, spin_magnitude=0.5, pid=2212)
    antiproton = GParityEdgeInput(isospin_magnitude=0.5, spin_magnitude=0.5, pid=-2212)
    single = GParityEdgeInput(
        isospin_magnitude=1, spin_magnitude=1, pid=1, g_parity=Parity(+1)
    )
    node = GParityNodeInput(l_magnitude=0, s_magnitude=None)
    assert g_parity_conservation([single], [proton, antiproton], node) is True


def describe_GParityCoupling_with_unknown_parity():
    k_plus = GParityCouplingEdgeInput(0.5, spin_magnitude=0, parity=-1, pid=321)
    k_minus = GParityCouplingEdgeInput(0.5, spin_magnitude=0, parity=-1, pid=-321)

    def it_passes_if_the_g_parity_of_the_single_state_is_unknown():
        rule = GParityCoupling(max_angular_momentum=0)
        single = GParityCouplingEdgeInput(0, 1, -1, 333, g_parity=UNKNOWN)
        assert rule([single], [k_plus, k_minus]) is True

    def it_does_not_multiply_unknown_g_parities():
        rule = GParityCoupling(max_angular_momentum=0)
        single = GParityCouplingEdgeInput(0, 0, +1, 1, g_parity=-1)
        unknown = GParityCouplingEdgeInput(1, 0, -1, 2, g_parity=UNKNOWN)
        pion = GParityCouplingEdgeInput(1, 0, -1, 211, g_parity=-1)
        assert rule([single], [unknown, pion]) is True
