"""Prepare and evaluate image models with fixed Gaussian covariance."""

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import math
import warnings

import numpy as np

from ._render_accuracy import assess_rendering
from .models import CompositeModel, PointSource, _sum_components
from .noise import PreparedNoise, prepare_noise
from .parameters import ParameterSet
from .rendering import RenderContext


@dataclass(frozen=True, eq=False)
class PreparedModelFit:
    """Image, parameters, geometry and noise cached for model evaluation.

    Use :func:`prepare_model_fitting` to construct this object.
    """

    data: np.ndarray = field(repr=False)
    model: CompositeModel
    parameters: ParameterSet
    context: RenderContext
    noise: PreparedNoise
    provenance: dict = field(default_factory=dict)


def _array_digest(array, dtype):
    values = np.asarray(array)
    digest = hashlib.sha256(str(values.shape).encode())
    if values.flags.c_contiguous and values.dtype == np.dtype(dtype):
        digest.update(memoryview(values).cast("B"))
    else:
        # A mostly masked covariance may be large even when its observed
        # submatrix is small. Hash conversions in bounded C-order chunks.
        with np.nditer(values, flags=["external_loop", "buffered", "zerosize_ok"],
                       op_dtypes=[dtype], order="C", casting="unsafe") as chunks:
            for chunk in chunks:
                digest.update(np.ascontiguousarray(chunk).tobytes())
    return digest.hexdigest()


_MIN_EE = 0.95


def _check_psf_coverage(model, parameters, context, valid, aliases):
    """Require the PSF to reach every fitted pixel around each point source.

    PSF flux missing between the source and a fitted pixel is absorbed by the
    other components. For a bright AGN it can exceed the host flux. Coverage
    means the circle to which the encircled energy refers, so the corners of
    a square PSF array do not count.
    """
    if context.psf_operator is None:
        return
    spec = context.psf_operator.spec
    if spec.ee is not None and spec.ee < _MIN_EE:
        warnings.warn(f"the PSF encloses {spec.ee:.1%} of the total flux (below {_MIN_EE:.0%}); "
                      "a larger PSF model is recommended", UserWarning, stacklevel=3)
    limit = context.psf_operator.max_offset
    radius = spec.support_radius
    y, x = np.nonzero(valid)
    x, y = x - context.center[0], y - context.center[1]
    for component in model.components:
        if type(component) is not PointSource:
            continue
        bounds = []
        for key in ("dx", "dy"):
            name = f"{component.name}.{key}"
            root = parameters._roots.get(aliases.get(name, name))
            if root is None:
                break  # Missing parameters are reported when the model is evaluated.
            low, high = (root.fixed,) * 2 if root.prior is None else root.prior._support
            # Rendering is limited to max_offset, which bounds an infinite prior.
            bounds.append((low if math.isfinite(low) else -limit, high if math.isfinite(high) else limit))
        if len(bounds) < 2:
            continue
        (x0, x1), (y0, y1) = bounds
        distance = np.hypot(np.maximum(abs(x - x0), abs(x - x1)), np.maximum(abs(y - y0), abs(y - y1)))
        uncovered = distance > radius + 1e-9
        if not np.any(uncovered):
            continue
        # Round down, so that following the advice always passes this check.
        safe = math.floor(100 * max(0.0, radius - math.hypot(x1 - x0, y1 - y0) / 2)) / 100
        arcsec = ("" if spec.native_pixel_scale is None
                  else f" ({math.floor(1000 * safe * spec.native_pixel_scale) / 1000:.3f} arcsec)")
        dx, dy = max(abs(x0), abs(x1)), max(abs(y0), abs(y1))
        side = next((n for n in range(max(context.shape), 0, -1)
                     if math.hypot((n - 1) / 2 + dx, (n - 1) / 2 + dy) <= radius), 0)
        stamp = f"Use a square stamp of at most {side}x{side} pixels with the same center, " if side else ""
        message = (f"{np.count_nonzero(uncovered)} fitted pixels lie beyond the circle covered by the PSF model "
                   f"around point source {component.name!r}, allowing for its position prior. {stamp}"
                   f"{'mask' if side else 'Mask'} pixels farther than {safe:.2f} native pixels{arcsec} from the "
                   "center of that prior, or use a larger PSF model. The fft_periodic noise backend does not "
                   "accept masks")
        if spec.flux_convention == "undeclared":
            warnings.warn(message, UserWarning, stacklevel=3)
        else:
            raise ValueError(message)


def prepare_model_fitting(
    data, model: CompositeModel, parameters: ParameterSet, *,
    context: RenderContext | None = None, noise_options: Mapping | None = None,
    data_unit: str = "flux per output pixel",
    render_references: Mapping | None = None, render_reference_label: str | None = None,
    render_epsilon_max: float = .1, _aliases: Mapping | None = None,
) -> PreparedModelFit:
    """Prepare a model for deterministic image and likelihood evaluation.

    Parameters
    ----------
    data : array-like, shape (ny, nx)
        Image in flux per output pixel.
    model : CompositeModel
        Image model. A single component can be wrapped in a composite.
    parameters : ParameterSet
        Physical parameter definitions used by the model.
    context : RenderContext, optional
        Render geometry. Defaults to the shape of the data.
    noise_options : mapping, optional
        Keyword arguments to :func:`~jwst_psfmc.noise.prepare_noise`. Supply
        err here, or an explicit covariance for the dense backend.
    data_unit : str, optional
        Unit label for provenance. No unit conversion is applied.
    render_references : mapping, optional
        Independent unit-flux reference images keyed by source component,
        at the same fixed geometry and phase. Each image uses the same PSF
        normalization and native pixel units as its fitted component.
    render_reference_label : str, optional
        Provenance of the supplied references.
    render_epsilon_max : float, optional
        Budget on the whitened norm of the image difference. A witnessed
        exceedance warns before fitting and is separate from sampler status.

    Returns
    -------
    PreparedModelFit
        Fit with owned data and cached fixed covariance.

    Raises
    ------
    ValueError
        If the noise input or the render geometry is invalid, or if a PSF
        with a declared flux convention does not reach every fitted pixel
        around a point source.

    Warns
    -----
    UserWarning
        If the PSF encloses less than 95% of the total flux, or if a PSF
        without a declared flux convention does not reach every fitted pixel
        around a point source.
    """
    if not isinstance(data_unit, str) or not data_unit.strip():
        raise ValueError("data_unit must be a nonempty unit label")
    options = {} if noise_options is None else noise_options
    noise = prepare_noise(data, **options)
    shape = noise.valid.shape
    if context is None:
        context = RenderContext(shape)
    elif context.shape != shape:
        raise ValueError(f"render context shape must match the data shape {shape}")
    _check_psf_coverage(model, parameters, context, noise.valid, _aliases or {})
    digests = {"data": _array_digest(data, "<f8"), "valid": _array_digest(noise.valid, "u1")}
    for key in ("err", "kernel", "covariance"):
        if options.get(key) is not None:
            digests[key] = _array_digest(options[key], "<f8")
    data = np.where(noise.valid, np.asarray(data, dtype=float), 0.0)
    data.setflags(write=False)
    provenance = {"data_unit": data_unit, "input_sha256": digests}
    fit = PreparedModelFit(data, model, parameters, context, noise, provenance)
    accuracy = assess_rendering(fit, render_references, render_reference_label, render_epsilon_max)
    if render_references is not None:
        accuracy["reference_sha256"] = {name: _array_digest(image, "<f8")
                                        for name, image in render_references.items()}
    provenance["render_accuracy"] = accuracy
    return fit


def evaluate_model_fit(fit: PreparedModelFit, sample_vector=None, *, decompose: bool = False) -> dict:
    """Evaluate a prepared model, Gaussian likelihood, and sampling-space prior.

    Parameters
    ----------
    fit : PreparedModelFit
        Prepared model and fixed covariance.
    sample_vector : array-like, optional
        One vector in `fit.parameters.free_names` order and sampling
        coordinates. Defaults to the initial vector. All-fixed models
        use an empty vector.
    decompose : bool, optional
        Include component images, data, residuals and a valid-pixel mask.
        Residual and standardized-residual images use NaN at masked pixels.
        The whitened residual is an observed-order vector since dense
        whitening mixes pixels.

    Returns
    -------
    dict
        Physical `values`, rendered `image`, `log_likelihood`, `log_prior`,
        `log_posterior`, and `metadata` describing the noise calculation.

    Raises
    ------
    ValueError
        If the sampling vector is outside support or the render is invalid.
    KeyError
        If the model requests an undefined physical parameter.
    """
    if sample_vector is None:
        sample_vector = fit.parameters.initial
    log_prior = fit.parameters.log_prior_in_sampling_space(sample_vector)
    if not np.isfinite(log_prior):
        raise ValueError("sample vector is outside prior support")
    values = fit.parameters.decode(sample_vector)
    result = _evaluate_image(fit, values, decompose)
    result.update(values=values, log_prior=log_prior,
                  log_posterior=result["log_likelihood"] + log_prior)
    return result


def _evaluate_image(fit, values, decompose):
    if decompose:
        parts = fit.model.render_components(values, fit.context)
        image = _sum_components(parts, fit.context.shape)
    else:
        image = fit.model.render(values, fit.context)
    residual = fit.data - image
    log_likelihood = fit.noise.log_likelihood(residual)
    metadata = {"noise": fit.noise.metadata, "render_accuracy": fit.provenance["render_accuracy"]}
    if fit.context.psf_operator is not None:
        metadata["psf"] = fit.context.psf_operator.metadata
    result = {
        "image": image,
        "log_likelihood": log_likelihood,
        "metadata": metadata,
    }
    if decompose:
        valid = fit.noise.valid
        standardized = np.full(fit.context.shape, np.nan)
        standardized[valid] = fit.noise.standardize(residual)
        result.update(
            components=parts, data=np.where(valid, fit.data, np.nan), valid=valid,
            residual=np.where(valid, residual, np.nan), standardized_residual=standardized,
            whitened_residual=fit.noise.whiten(residual),
        )
    return result
