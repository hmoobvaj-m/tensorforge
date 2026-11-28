from importlib.metadata import version

import tensorforge


def test_package_import() -> None:
    assert tensorforge.__name__ == "tensorforge"


def test_package_metadata() -> None:
    assert version("tensorforge")
