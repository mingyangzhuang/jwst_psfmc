"""Run from repository root with python -m scripts.validate_m11_free_n."""
import numpy as np
from scipy.stats import qmc
from jwst_psfmc import PSFOperator, SersicProfile, RenderContext
from tests.test_rendering import gaussian_spec, continuous_gaussian_convolution

ctx = RenderContext((5, 6))
ops = [PSFOperator(gaussian_spec(k), oversamp=16, max_offset=.5)
       for k in ('pre_pixel', 'effective')]


def compare(case):
    n, re, q, pa, dx, dy = case
    p = SersicProfile(1, re, n, q, pa)
    ref = continuous_gaussian_convolution(p, ctx, dx, dy)
    return ref, np.array([op.render_sersic(p, dx, dy, ctx) for op in ops])


def cases(lo, hi):
    for n in sorted({lo, hi, *[v for v in (.25,.3,.31,.5,.75,1.3,2.7,4,4.5,5.8,6.99) if lo<v<hi]}):
        for re in (.03, .2, 1.2, 5):
            yield n, re, .2, 49, .49, -.5
    for n, r, q, a, x, y in qmc.Sobol(6, seed=112).random_base2(9):
        yield lo+(hi-lo)*n, .03*(5/.03)**r, .2+.8*q, 180*a, x-.5, y-.5


def measure(case):
    ref, models = compare(case)
    delta = models-ref
    norm = np.linalg.norm(delta, axis=(1, 2))
    return np.column_stack([norm/.02, abs(delta).max((1, 2)), abs(delta.sum((1, 2))),
                            norm/np.linalg.norm(ref)*300])


def scan_images(n):
    ref, images = compare((n, .7, .52, 35, .19, -.22))
    return np.concatenate([ref[None], images])


if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(4) as pool:
        for stage, lo, hi in [(1,.5,4), (2,.2,7)]:
            grid = list(cases(lo, hi))
            print(stage, len(grid), flush=True)
            errors = np.array(pool.map(measure, grid, chunksize=4))
            np.savez(f's{stage}_errors.npz', cases=grid, errors=errors)
            print('maxima', errors.max(0), 'failures', (errors > [.1,.0005,.0002,.1]).sum(0), flush=True)
            ns = np.linspace(lo, hi, round((hi-lo)/.005)+1)
            images = np.array(pool.map(scan_images, ns, chunksize=5))
            np.savez(f's{stage}_scan.npz', ns=ns, images=images)
            for idx in [0,20,len(ns)//2,len(ns)-1]:
                data = images[idx,0]
                for sn in (10,30,100,300):
                    ll = -.5*np.sum((images-data)**2, axis=(2,3))*(sn/np.linalg.norm(data))**2
                    ll -= ll.max(0)
                    diff = ll[:,1:]-ll[:,:1]
                    print(ns[idx], sn, abs(diff[ll[:,0]>-5]).max(0), ns[ll.argmax(0)])
