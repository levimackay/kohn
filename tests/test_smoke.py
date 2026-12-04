import kohn


def test_version_and_sniff() -> None:
    assert kohn.__version__ == "0.1.0"
    calc = kohn.read_str(" Entering Gaussian System, Link 0=g16\n")
    assert calc.package == "Gaussian"
