"""The array entry gives the same results as the configured workflow and writes nothing by itself."""
import re
from pathlib import Path

import numpy as np
import pytest

import soilwadi

ROOT = Path(__file__).resolve().parents[1]


def heat_profile():
    times, depths = np.linspace(0, 1, 120), np.linspace(0.05, 0.25, 21)
    t, z = np.meshgrid(times, depths, indexing="ij")
    k = np.pi / 0.2
    return times, depths, (0.25 + 0.02 * np.exp(-0.002 * k**2 * t) * np.sin(k * (z - 0.05))
                           + 0.01 * np.exp(-0.008 * k**2 * t) * np.sin(2 * k * (z - 0.05)))


def test_arrays_give_the_equation_and_a_first_estimate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    times, depths, theta = heat_profile()
    before = theta.copy()
    result = soilwadi.discover(times.tolist(), depths.tolist(), theta.tolist(), differentiation="fd", invert=False)
    assert result.terms == ("theta_zz",) and result.equation == "theta_t = f[theta_zz] * (theta_zz)"
    assert np.median(result.coarse["theta_zz"]) == pytest.approx(0.002, rel=0.05)
    assert result.coarse["theta"].shape == result.coarse["theta_zz"].shape
    with pytest.raises(ValueError, match="No coefficients"):
        result.coefficients(0.25)
    assert np.array_equal(theta, before) and not list(tmp_path.iterdir())


def test_same_structure_as_the_configured_run(tmp_path):
    from soilwadi.template_api import build_template
    times, depths, theta = heat_profile()
    np.savez(tmp_path / "observations.npz", times=times, depths=depths, theta=theta)
    raw = build_template("group", selection_only=True, budget="full")
    raw["data"]["path"] = str(tmp_path / "observations.npz")
    raw["preprocess"]["differentiation"] = "fd"
    configured = soilwadi.run(raw, device="cpu", output=tmp_path / "run")
    direct = soilwadi.discover(times, depths, theta, differentiation="fd", invert=False)
    assert direct.selection.library_fingerprint == configured.selection.library_fingerprint
    assert direct.terms == configured.selection.terms


@pytest.mark.parametrize("soil,form", [("homogeneous", "network"), ("homogeneous", "bspline"), ("heterogeneous", "network")])
def test_inverted_coefficients_save_and_reload(tmp_path, soil, form):
    result = soilwadi.discover(*heat_profile(), soil=soil, coefficient_form=form, differentiation="fd", budget="quickstart",
                             device="cpu", settings=dict(structure=dict(grouping=dict(min_group_size=20))))
    assert result.selection.status == "selected" and result.inversion.status == "completed"
    depth = None if soil == "homogeneous" else 0.1
    values = result.coefficients([0.255, 0.26, 0.27], depth)
    assert tuple(values) == result.terms and all(v.shape == (3,) for v in values.values())
    assert np.shape(result.coefficients(0.26, depth)[result.terms[0]]) == ()
    with pytest.warns(UserWarning, match="outside the observed range 0.25-0.2759"):
        result.coefficients([0.245, 0.26], depth)
    assert result.predict([0.1, 0.2], 0.5).shape == (2,)
    assert ("depth" in result.coarse) == (soil == "heterogeneous")
    folder = result.save(tmp_path / "saved")
    loaded = soilwadi.load_model(folder / "inversion" / "model.pt")
    assert np.array_equal(loaded.predict([0.1, 0.2], 0.5), result.predict([0.1, 0.2], 0.5))
    with pytest.raises(FileExistsError):
        result.save(folder)


@pytest.mark.parametrize("change,match", [
    (dict(theta=np.zeros((3, 21))), "shape"), (dict(theta=np.full((120, 21), 25.0)), r"\[0,1\]"),
    (dict(depths=np.geomspace(0.05, 0.25, 21)), "equally spaced"), (dict(times=np.linspace(1, 0, 120)), "increas"),
    (dict(soil="heterogeneous", selector="group"), "requires soil"), (dict(settings=dict(data=dict(noise=1))), "settings may contain"),
])
def test_unusable_input_is_explained(change, match):
    times, depths, theta = heat_profile()
    with pytest.raises(ValueError, match=match):
        soilwadi.discover(**{**dict(times=times, depths=depths, theta=theta, differentiation="fd", invert=False), **change})


def test_front_page_works_outside_the_repository(capsys):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.findall(r"\]\((?!https?://|#)[^)]+\)", text)  # PyPI cannot resolve relative links
    assert not re.findall(r'(?:src|href)="(?!https?://)', text)
    paths = re.findall(r'WenxSong/SoilWaDi/(?:(?:blob|tree)/)?main/([^)#"\s]+)', text)
    assert "docs/images/logo.png" in paths
    for path in paths:
        assert (ROOT / path).exists(), path
    exec(re.search(r"```python\n(.*?)```", text, re.S).group(1), {})
    equation, estimate = capsys.readouterr().out.strip().splitlines()
    assert equation == "theta_t = f[theta_zz] * (theta_zz)" and float(estimate) == pytest.approx(0.002, rel=0.05)
