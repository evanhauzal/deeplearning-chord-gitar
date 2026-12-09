import numpy as np

from synthetic_test import nada
from tuner import STRINGS, arahan_dari_cent, cek_stem, cent


def test_cent_exact_reference():
    assert abs(cent(440.0, 440.0)) < 1e-9


def test_direction_rules():
    assert arahan_dari_cent(-6, 5)[1] == "terlalu rendah, kencangkan"
    assert arahan_dari_cent(6, 5)[1] == "terlalu tinggi, kendurkan"
    assert arahan_dari_cent(0, 5)[1] == "sudah pas"


def test_synthetic_all_strings_offsets():
    offsets = (-50, -25, -10, 0, 10, 25, 50)
    tol = 5.0
    for senar, target in STRINGS.items():
        for off in offsets:
            f = target * 2 ** (off / 1200.0)
            result = cek_stem(nada(f), senar, tol=tol)
            assert result is not None, (senar, off)
            expected = "rendah" if off < -tol else "tinggi" if off > tol else "pas"
            assert result.status == expected, (senar, off, result)
            assert abs(result.selisih_cent - off) <= 3.0, (senar, off, result)


def test_measured_frequency_does_not_depend_on_selected_target():
    audio = nada(82.41)
    measured = [cek_stem(audio, selected) for selected in STRINGS]
    assert all(result is not None for result in measured)
    assert max(result.frekuensi_hz for result in measured) - min(
        result.frekuensi_hz for result in measured) < 0.1
    assert all(abs(result.frekuensi_hz - 82.41) < 1.0 for result in measured)
    assert measured[-1].selisih_cent < -2300  # E2 yang diuji terhadap target E4
