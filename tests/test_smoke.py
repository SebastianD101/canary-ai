import canaryai


def test_package_imports_and_has_version() -> None:
    assert isinstance(canaryai.__version__, str)
    assert canaryai.__version__
