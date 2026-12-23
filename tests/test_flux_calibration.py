"""Total-flux calibration of finite PSF models and coverage of fitted pixels."""

import re
import warnings

import numpy as np
import pytest

from jwst_psfmc import (
    CompositeModel, ConstantBackground, JointObservation, Normal, Parameter, ParameterSet, PointSource,
    PSFOperator, PSFSpec, RenderContext, SersicProfile, SersicSource, Uniform, encircled_energy,
    load_model_results, optimize_model_fit, prepare_joint_model_fitting, prepare_model_fitting,
    run_model_mcmc, save_model_results, summarize_decomposition, summarize_model_results,
)

CORE, SLOPE = 1.5, 1.6


def moffat(radius):
    """Unit-flux circular profile with a wing at every radius."""
    return (SLOPE - 1) / (np.pi * CORE**2) * (1 + (radius / CORE)**2)**-SLOPE


def moffat_ee(radius):
    return 1 - (1 + (radius / CORE)**2)**(1 - SLOPE)


def truncated_epsf(half=12, oversamp=4, circular=True):
    u = np.arange(-half * oversamp, half * oversamp + 1) / oversamp
    radius = np.hypot(u[:, None], u[None, :])
    return np.where(radius <= half, moffat(radius), 0) if circular else moffat(radius)


def calibrated(**options):
    settings = dict(oversamp=4, pixel_scale=.03, ee=moffat_ee(12))
    return PSFSpec.from_epsf(truncated_epsf(), **(settings | options))


def scene(shape, spec, *, components=("agn", "host"), position=.5, mask=None, data=None, **operator):
    context = RenderContext(shape, psf_operator=PSFOperator(spec, oversamp=4, **operator))
    parts, params = [], []
    if "agn" in components:
        parts.append(PointSource("agn"))
        params.append(Parameter("agn.flux", 1., prior=Uniform(0, 100)))
        params += [Parameter(f"agn.{k}", 0., prior=Uniform(-position, position)) if position
                   else Parameter(f"agn.{k}", fixed=0.) for k in ("dx", "dy")]
    if "host" in components:
        parts.append(SersicSource("host"))
        params.append(Parameter("host.flux", 1., prior=Uniform(0, 100)))
        params += [Parameter(f"host.{k}", fixed=v)
                   for k, v in dict(dx=0., dy=0., re=2., n=1., q=.8, pa=20.).items()]
    data = np.zeros(shape) if data is None else data
    return prepare_model_fitting(data, CompositeModel(parts), ParameterSet(params), context=context,
                                 noise_options={"err": np.ones(shape), "mask": mask})


def test_builtin_curve_values_and_limits():
    assert encircled_energy("F200W", 2.0) == pytest.approx(.979, abs=1e-12)
    assert encircled_energy(" f444w ", 3.5) == pytest.approx(.975, abs=1e-12)
    assert .962 < encircled_energy("F200W", 1.3) < .968
    radii = np.geomspace(.01, 3.5, 200)
    for band in ("F070W", "F277W", "F480M"):
        assert np.all(np.diff([encircled_energy(band, r) for r in radii]) >= 0)
    for args, options, message in [
        (("F999W", 2), {}, "unknown NIRCam filter"), (("F200W", 5), {}, "outside the tabulated"),
        (("F200W", np.nan), {}, "outside the tabulated"), ((None, 2), {}, "unknown NIRCam filter"),
        (("F200W", 2), {"instrument": "NIRISS"}, "no built-in encircled energy"),
        (("F200W", True), {}, "real number"), (("F200W", "2"), {}, "real number"),
    ]:
        with pytest.raises(ValueError, match=message):
            encircled_energy(*args, **options)


@pytest.mark.parametrize("circular", [True, False])
@pytest.mark.parametrize("amplitude", [1, 7.3e4])
def test_calibration_recovers_the_unnormalized_total_response(circular, amplitude):
    raw = truncated_epsf(circular=circular)
    spec = PSFSpec.from_epsf(amplitude * raw, oversamp=4, pixel_scale=.03, ee=moffat_ee(12))
    assert spec.support_radius == pytest.approx(12)
    assert spec.ee_radius_arcsec == pytest.approx(.36)
    # The corners of a square ePSF keep their flux beyond the circle.
    np.testing.assert_allclose(spec.scale * spec.samples, raw, rtol=2e-3)


def test_point_and_sersic_fits_return_total_flux():
    # A point source with wings that the finite model does not contain.
    y, x = np.indices((15, 15)) - 7
    with pytest.warns(UserWarning, match="encloses 91.8%"):
        fit = scene((15, 15), calibrated(), components=("agn",), position=0, data=20 * moffat(np.hypot(x, y)))
    assert optimize_model_fit(fit, objective="ml").best.sample_vector == pytest.approx([20], rel=2e-3)

    # The same constant applies to Sersic profiles of any index and radius.
    context = RenderContext((9, 9))
    full = PSFOperator(calibrated(), oversamp=4)
    relative = PSFOperator(calibrated(ee=None, ee_correction=False), oversamp=4)
    for n, re in ((1, 1.), (4, 3.)):
        profile = SersicProfile(1, re, n)
        np.testing.assert_allclose(full.render_sersic(profile, 0, 0, context),
                                   moffat_ee(12) * relative.render_sersic(profile, 0, 0, context), rtol=1e-12)


def test_jwst_default_and_explicit_encircled_energy():
    epsf = truncated_epsf(half=20)
    spec = PSFSpec.from_epsf(epsf, oversamp=4, pixel_scale=.1, filter="f200w", source="mosaic ePSF")
    assert spec.flux_convention == "total"
    assert spec.ee == encircled_energy("F200W", 2.)
    assert spec.scale * spec.samples.sum() / 16 == pytest.approx(spec.ee)
    assert spec.metadata["ee_source"].endswith("F200W") and "JDox" in spec.metadata["ee_source"]
    override = PSFSpec.from_epsf(epsf, oversamp=4, pixel_scale=.1, filter="F200W", ee=.97527)
    assert (override.ee, override.ee_source) == (.97527, "user")
    roman = PSFSpec.from_epsf(epsf, oversamp=4, pixel_scale=.11, telescope="Roman", filter="F158", ee=.96)
    assert roman.ee == .96
    within = PSFSpec.from_epsf(epsf, oversamp=4, pixel_scale=.11, telescope="Roman", ee_correction=False)
    assert (within.flux_convention, within.ee) == ("within_radius", None)
    assert within.scale * within.samples.sum() / 16 == pytest.approx(1)

    for options, message in [
        ({}, "supply filter"), ({"filter": "F158", "telescope": "Roman"}, "no built-in encircled energy"),
        ({"filter": "F770W", "instrument": "MIRI"}, "no built-in encircled energy"),
        ({"ee": .9, "ee_correction": False}, "cannot be combined"), ({"ee": 0}, "ee must lie"), ({"ee": 1.1}, "ee must lie"),
    ]:
        with pytest.raises(ValueError, match=message):
            PSFSpec.from_epsf(epsf, oversamp=4, pixel_scale=.1, **options)
    with pytest.raises(ValueError, match="positive flux"):
        PSFSpec.from_epsf(epsf - .05, oversamp=4, pixel_scale=.1, ee=.9)
    with pytest.raises(ValueError, match="cover a circle"):
        PSFSpec.from_epsf(epsf, oversamp=4, pixel_scale=.1, ee=.9, origin=(0, 0))


def test_flux_convention_declaration_and_legacy_metadata():
    base = dict(samples=np.ones((5, 5)), response_kind="effective", spacing=.5, origin=(2, 2),
                normalization_reference="external")
    legacy = PSFSpec(**base)
    # Archives from earlier releases are compared against this mapping.
    assert legacy.flux_convention == "undeclared"
    assert not {"flux_convention", "ee", "ee_radius_arcsec", "ee_source"} & legacy.metadata.keys()
    declared = PSFSpec(**base, scale=.3, flux_convention="total", ee=.975, ee_radius_arcsec=2)
    assert declared.scale == .3
    assert declared.metadata["flux_convention"] == "total"
    PSFSpec(**base, flux_convention="total")
    PSFSpec(**base, flux_convention="within_radius", ee_radius_arcsec=2)
    for options in ({"flux_convention": "all"}, {"ee": .9}, {"ee_radius_arcsec": 2}, {"ee_source": "table"},
                    {"flux_convention": "total", "ee": .9}, {"flux_convention": "total", "ee_radius_arcsec": 2},
                    {"flux_convention": "total", "ee_source": "table"}, {"flux_convention": "within_radius"},
                    {"flux_convention": "within_radius", "ee": .9, "ee_radius_arcsec": 2},
                    {"flux_convention": "total", "ee": 2, "ee_radius_arcsec": 1}):
        with pytest.raises(ValueError):
            PSFSpec(**base, **options)


def test_support_radius_is_the_circle_with_real_samples():
    def radius(epsf, **options):
        return PSFSpec.from_epsf(epsf, oversamp=4, pixel_scale=.03, ee=.97, **options).support_radius

    epsf = truncated_epsf()
    padded = np.pad(epsf, 16)
    center = (padded.shape[0] - 1) / 2
    assert radius(padded) == 12
    assert radius(padded, origin=(center + 8, center)) == pytest.approx(10, abs=.02)
    assert radius(padded, origin=(center + 4, center - 4)) == pytest.approx(12 - 2**.5, abs=.02)
    # Residue from shifting, rotating or subtracting does not extend the circle.
    corner = epsf.copy()
    corner[0, 0] = 1e-16
    assert radius(corner) == 12
    corner[0, 0] = epsf.max()
    assert radius(corner) == 12
    assert radius(np.fft.ifft2(np.fft.fft2(padded)).real) == 12
    # Clipped negative wings leave zeros inside the circle and at its edge.
    clipped = np.where(np.random.default_rng(1).random(epsf.shape) < .1, 0, epsf)
    clipped[48, 48] = epsf[48, 48]
    assert radius(clipped) == pytest.approx(12, abs=.3)

    corner[0, 0] = 1e-16
    spec = PSFSpec.from_epsf(corner, oversamp=4, pixel_scale=.03, ee=.97)
    with pytest.raises(ValueError, match="beyond the circle"):
        scene((25, 25), spec, position=0)


def test_point_sources_require_psf_coverage():
    spec = calibrated(ee=.97)
    scene((16, 16), spec)  # The farthest corner is 11.3 pixels away with the prior.
    with pytest.raises(ValueError, match="at most 16x16 pixels.*farther than 11.29 native pixels .0.338 arcsec"):
        scene((25, 25), spec)
    y, x = np.indices((25, 25)) - 12
    scene((25, 25), spec, mask=np.hypot(x, y) > 11.29)
    # The position prior counts towards the distance.
    scene((25, 25), spec, position=0, mask=np.hypot(x, y) > 12)
    with pytest.raises(ValueError, match="beyond the circle"):
        scene((25, 25), spec, mask=np.hypot(x, y) > 12)
    scene((25, 25), spec, components=("host",))
    # The encircled energy refers to a circle, so corners of a square do not count.
    square = PSFSpec.from_epsf(truncated_epsf(circular=False), oversamp=4, pixel_scale=.03, ee=.97)
    scene((17, 17), square, position=0)
    with pytest.raises(ValueError, match="beyond the circle"):
        scene((25, 25), square, position=0)


@pytest.mark.parametrize("position", [.05, .2008, .43, .777])
def test_advice_in_the_coverage_error_passes_the_check(position):
    # A 2-arcsec PSF at 30 mas, where rounding the radius up used to fail.
    u = np.arange(-267, 268) / 4
    radius = np.hypot(u[:, None], u[None, :])
    spec = PSFSpec.from_epsf(np.where(radius <= 66.75, moffat(radius), 0), oversamp=4, pixel_scale=.03, ee=.975)
    with pytest.raises(ValueError) as error:
        scene((135, 135), spec, position=position)
    side, mask_radius = re.search(r"at most (\d+)x\d+ pixels.* farther than ([\d.]+) native", str(error.value)).groups()
    side = int(side)
    scene((side, side), spec, position=position)
    with pytest.raises(ValueError):
        scene((side + 1, side + 1), spec, position=position)
    y, x = np.indices((135, 135)) - 67
    scene((135, 135), spec, position=position, mask=np.hypot(x, y) > float(mask_radius))


def test_coverage_uses_the_stated_position_of_every_point_source():
    spec = calibrated(ee=.97)

    def prepare(shape, parameters, names):
        context = RenderContext(shape, psf_operator=PSFOperator(spec, oversamp=4, max_offset=2))
        parameters = [Parameter(f"{name}.flux", fixed=1.) for name in names] + parameters
        return prepare_model_fitting(np.zeros(shape), CompositeModel([PointSource(n) for n in names]),
                                     ParameterSet(parameters), context=context,
                                     noise_options={"err": np.ones(shape)})

    # An offset beyond max_offset is not shortened to that limit.
    with pytest.raises(ValueError, match="beyond the circle"):
        prepare((1, 21), [Parameter("a.dx", fixed=3.), Parameter("a.dy", fixed=0.)], ["a"])
    # An unbounded prior is limited by max_offset.
    normal = [Parameter("a.dx", 0., prior=Normal(0, 1)), Parameter("a.dy", fixed=0.)]
    prepare((1, 21), normal, ["a"])
    with pytest.raises(ValueError, match="beyond the circle"):
        prepare((1, 23), normal, ["a"])
    # A missing parameter of one source does not hide the next one.
    with pytest.raises(ValueError, match="point source 'b'"):
        prepare((25, 25), [Parameter("a.dx", fixed=0.), Parameter("b.dx", fixed=0.),
                           Parameter("b.dy", fixed=0.)], ["a", "b"])


def test_coverage_warnings_do_not_break_undeclared_specs():
    legacy = PSFSpec(truncated_epsf(), "effective", .25, (48, 48), "external")
    with pytest.warns(UserWarning, match="beyond the circle"):
        scene((25, 25), legacy)
    with pytest.warns(UserWarning, match="encloses 90.0%"):
        scene((9, 9), calibrated(ee=.9), components=("host",))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scene((9, 9), legacy)
        scene((9, 9), calibrated(ee=.95))


def test_flux_convention_reaches_summaries_and_archives(tmp_path):
    fit = scene((9, 9), calibrated(ee=.97), position=0)
    result = run_model_mcmc(fit, seed=3, sampling_options={"nsteps": 40, "burn_in": 10})
    path = tmp_path / "fit.npz"
    save_model_results(path, result)
    summary = summarize_model_results(load_model_results(path))
    for name in ("agn.flux", "host.flux"):
        assert summary[name]["flux_convention"] == "total"
        assert summary[name]["ee"] == .97
        assert summary[name]["ee_radius_arcsec"] == pytest.approx(.36)
        assert summary[name]["ee_source"] == "user"
    decomposition = summarize_decomposition(fit, result, point="agn")
    assert {key: decomposition[key] for key in ("flux_convention", "ee", "ee_source")} == {
        "flux_convention": "total", "ee": .97, "ee_source": "user"}
    assert decomposition["ee_radius_arcsec"] == pytest.approx(.36)


def test_joint_coverage_and_summary_follow_aliases():
    model = CompositeModel([PointSource("point"), ConstantBackground("sky")])
    params = ParameterSet([
        Parameter("flux_a", 1., prior=Uniform(0, 5)), Parameter("flux_b", 1., prior=Uniform(0, 5)),
        Parameter("shared", 1., prior=Uniform(0, 5)), Parameter("point.dx", fixed=0.),
        Parameter("point.dy", fixed=0.), Parameter("far", fixed=2.), Parameter("sky.level", fixed=0.),
    ])

    def frame(name, spec, **aliases):
        context = RenderContext((17, 17), psf_operator=PSFOperator(spec, oversamp=4))
        return JointObservation(name=name, band="F200W", data=np.zeros((17, 17)), model=model,
                                exposures=(name,), registration="WCS", calibration="mock", context=context,
                                noise_options={"err": np.ones((17, 17))},
                                aliases={k.replace("_", "."): v for k, v in aliases.items()})

    total, within = calibrated(ee=.97), calibrated(ee=None, ee_correction=False)
    legacy = PSFSpec(truncated_epsf(), "effective", .25, (48, 48), "external")
    with pytest.warns(UserWarning, match="'shared' mixes declared and undeclared"):
        joint = prepare_joint_model_fitting(
            [frame("a", total, point_flux="flux_a"), frame("b", within, point_flux="flux_b"),
             frame("c", total, point_flux="shared"), frame("d", legacy, point_flux="shared")], params)
    result = run_model_mcmc(joint, seed=5, sampling_options={"nsteps": 20, "burn_in": 5})
    summary = summarize_model_results(result)
    assert [summary[name]["flux_convention"] for name in ("flux_a", "flux_b", "shared")] == [
        "total", "within_radius", "mixed"]
    assert "ee" not in summary["shared"] and "ee" not in summary["flux_b"]
    others = [frame("a", total, point_flux="flux_a"), frame("b", total, point_flux="flux_b")]
    with pytest.raises(ValueError, match="'shared' is a total flux in some frames"):
        prepare_joint_model_fitting(others + [frame("c", total, point_flux="shared"),
                                              frame("d", within, point_flux="shared")], params)
    smaller = PSFSpec.from_epsf(truncated_epsf(), oversamp=4, pixel_scale=.02, ee_correction=False)
    with pytest.raises(ValueError, match="'shared' refers to different PSF radii"):
        prepare_joint_model_fitting(others + [frame("c", within, point_flux="shared"),
                                              frame("d", smaller, point_flux="shared")], params)
    with pytest.raises(ValueError, match="beyond the circle"):
        prepare_joint_model_fitting([frame("a", total, point_flux="flux_a", point_dx="far"),
                                     frame("b", total, point_flux="flux_b"),
                                     frame("c", total, point_flux="shared")], params)
