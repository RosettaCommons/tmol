import pytest
from yaml import YAMLError

from tmol_core.ligand._params_file import _load_params_files


@pytest.mark.parametrize("suffix", [".tmol", ".params"])
def test_yaml_error_details(tmp_path, suffix):
    path = tmp_path / f"LG1{suffix}"
    path.write_text("version: 1\nchemical: [\n")
    with pytest.raises(ValueError) as error:
        _load_params_files([path])
    cause = error.value.__cause__
    assert isinstance(cause, YAMLError)
    assert str(cause) in str(error.value)
    assert ("Rosetta" in str(error.value)) == (suffix == ".params")


def test_rosetta_params_hint(tmp_path):
    path = tmp_path / "LG1.params"
    path.write_text("NAME LG1\nIO_STRING LG1 X\nATOM C1 CH3 CT3 0.0\n")
    with pytest.raises(ValueError, match=r"ligand_params_files.*\.tmol YAML.*Rosetta"):
        _load_params_files([path])
