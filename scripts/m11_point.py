"""Profile out signed central PSF and host flux at fixed geometry. Noiseless tests."""
import numpy as np
from tests.test_rendering import gaussian_pixel_response
from scripts.validate_m11_free_n import ctx, ops

z = np.load('s2_scan.npz')
use = z['ns']>=.3
ns = z['ns'][use]
images = z['images'][use].reshape(len(ns),3,-1)
for k,op in enumerate(ops,1):
    host = images[:,k]
    ps = op.render_point(.19,-.22,ctx).ravel()
    orth = host - np.outer(host@ps,ps)/(ps@ps)
    for width in (1.,1.02):
        point = gaussian_pixel_response(np.arange(6)-ctx.center[0]-.19,
                                        np.arange(5)-ctx.center[1]+.22,.68*width,.81*width).ravel()
        for truth in (0,.3,.7,1.5,3,4,6,7):
            galaxy = images[np.argmin(abs(ns-truth)),0] if truth else 0.
            for flux in ([0,.01,.1,1,10] if truth else [1]):
                d = galaxy + flux*point
                h = np.maximum(0,(orth@d)/(orth**2).sum(1))
                f = (ps@d-h*(host@ps))/(ps@ps)
                resid = d-h[:,None]*host-f[:,None]*ps
                i = np.argmin((resid**2).sum(1))
                print(k,width,truth,flux,ns[i],h[i],f[i]-flux)
