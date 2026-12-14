"""M11 continuous Sérsic index tests."""
import numpy as np
import pytest
from jwst_psfmc import (
    CompositeModel, Parameter, ParameterSet, Uniform, LogUniform, PSFOperator,
    RenderContext, SersicSource, SersicProfile, prepare_model_fitting,
    optimize_model_fit, run_model_mcmc, save_model_results, load_model_results,
    prepare_joint_model_fitting, PointSource)
from tests.test_rendering import gaussian_spec, continuous_gaussian_convolution, gaussian_pixel_response
from tests.test_joint import frame


def make_fit(prior, truth=2.35, joint=False):
    ctx = RenderContext((5, 6), psf_operator=PSFOperator(
        gaussian_spec('effective'), oversamp=8, max_offset=.5))
    params = [Parameter('host.n', 2., prior=prior)]
    params += [Parameter('host.'+k, fixed=v) for k, v in
               dict(re=.85, q=.63, pa=31, dx=.1, dy=-.12, flux=1.).items()]
    data = continuous_gaussian_convolution(SersicProfile(1,.85,truth,.63,31), ctx,.1,-.12)
    opts = dict(context=ctx, noise_options={'err': np.full(ctx.shape,.002)})
    if not joint:
        return prepare_model_fitting(data, CompositeModel([SersicSource('host')]),
                                     ParameterSet(params), **opts)
    model = CompositeModel([SersicSource('host'), PointSource('ps')])
    params += [Parameter('ps.dx', fixed=0.), Parameter('ps.dy', fixed=0.),
               Parameter('pre.flux', fixed=0.), Parameter('on.flux', .15, prior=Uniform(-1,1))]
    ps = gaussian_pixel_response(np.arange(6)-ctx.center[0], np.arange(5)-ctx.center[1], .68,.81)
    frames = [frame(k, data+f*ps, model, aliases={'ps.flux': k+'.flux'}, **opts)
              for k,f in [('pre',0.),('on',.2)]]
    return prepare_joint_model_fitting(frames, ParameterSet(params))


@pytest.mark.parametrize('lo,hi', [(.2,7),(.29999,4),(.3,7.001),(-1,3)])
def test_reject_support(lo, hi):
    fit = make_fit(Uniform(lo,hi))
    with pytest.raises(ValueError, match='prior support'):
        optimize_model_fit(fit)


@pytest.mark.parametrize('prior,truth', [(Uniform(.5,4),1.27), (Uniform(.3,7),6.7),
                                         (LogUniform(.3,7),.35)])
def test_independent_recovery(prior, truth):
    fit = make_fit(prior,truth)
    best = optimize_model_fit(fit, objective='ml').best
    assert best.success
    assert fit.parameters.decode(best.sample_vector)['host.n'] == pytest.approx(truth,abs=.1)


def test_joint():
    fit = make_fit(Uniform(.3,7),joint=True)
    best = optimize_model_fit(fit, objective='ml').best
    assert best.success
    values = fit.parameters.decode(best.sample_vector)
    assert abs(values['host.n']-2.35)<.1
    assert abs(values['on.flux']-.2)<.002


@pytest.mark.parametrize('backend', ['emcee','nautilus'])
def test_sampler(tmp_path,backend):
    pytest.importorskip(backend)
    fit = make_fit(Uniform(.3,7))
    opts = dict(nsteps=24,burn_in=4,nwalkers=8) if backend=='emcee' else dict(
        n_live=30,n_eff=80,n_like_max=2400)
    result = run_model_mcmc(fit, sampler=backend, seed=42, sampling_options=opts)
    if backend == "nautilus":
        assert result.status == "converged", result.diagnostics
    x = result.physical_samples
    assert x.size and np.ptp(x)>0 and np.all((x>=.3)&(x<=7))
    path = tmp_path/'free_n'
    save_model_results(path,result)
    restored = load_model_results(path)
    np.testing.assert_array_equal(restored.physical_samples,x)
    assert restored.metadata['parameters']==result.metadata['parameters']


@pytest.mark.parametrize('n', [.2,.25,.3,.49,.5,.75,1.25,2.35,3.99,4.,5.25,6.99,7.])
def test_intrinsic(n):
    from scipy.integrate import quad
    from astropy.modeling.models import Sersic2D
    from math import gamma, tau, exp
    p = SersicProfile(1.,.7,n,.31)
    def ring(r):
        return tau*p.q*r*float(p.intensity(r,0))
    for a,b in [(0,p.re),(p.re,np.inf)]:
        assert quad(ring,a,b,epsabs=1e-10)[0] == pytest.approx(.5,abs=1e-8)
    amp = p.b_n**(2*n)*exp(-p.b_n)/(tau*p.q*n*p.re**2*gamma(2*n))
    model = Sersic2D(amplitude=amp,r_eff=p.re,n=n,ellip=1-p.q)
    r = np.geomspace(.001,5,30)
    np.testing.assert_allclose(p.intensity(r,r),model(r,r),rtol=1e-11,atol=1e-14)


def test_eight_parameter_correlated_recovery():
    from tests.test_model_inference import free_shape_sersic_fit
    base, truth = free_shape_sersic_fit()
    truth['host.n'] = 1.35
    ctx = RenderContext(base.data.shape, psf_operator=PSFOperator(
        gaussian_spec('effective'), oversamp=16, max_offset=.5))
    data = continuous_gaussian_convolution(
        SersicProfile(1.1,1.32,1.35,.52,38.),ctx,.19,-.22) + .012
    xy = np.array(list(np.ndindex(data.shape)))
    adjacent = abs(xy[:,None]-xy[None]).sum(2)==1
    cov = .002**2*(np.eye(data.size)+.12*adjacent)
    params = ParameterSet([*base.parameters._free,Parameter('host.n',1.2,prior=Uniform(.3,7))])
    fit = prepare_model_fitting(data,base.model,params,context=ctx,
                                noise_options={'backend':'dense','covariance':cov})
    best = optimize_model_fit(fit,objective='ml',max_evaluations=2000).best
    assert best.success
    fitted = params.decode(best.sample_vector)
    print(fitted)
    for key,expected in truth.items():
        assert fitted[key] == pytest.approx(expected,abs={
            'host.n':.05,'host.pa':.2,'host.re':.03,'sky.level':.0002
        }.get(key,.01))
