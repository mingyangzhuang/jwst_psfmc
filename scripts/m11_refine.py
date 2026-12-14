"""Resolution sensitivity at high S/N in selected boundary cases."""
from scripts.validate_m11_free_n import (np, ctx, gaussian_spec, PSFOperator,
    SersicProfile, continuous_gaussian_convolution)
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--fine", action="store_true")
fine = parser.parse_args().fine
levels = [(64,64)] if fine else [(8,16),(16,16),(16,32),(32,32),(32,64)]
for n in ((.3,.5,7) if fine else (.2,.3,.5,2.25,4,7)):
    for re,q in [(.03,.2),(.7,.52)]:
        p = SersicProfile(1,re,n,q,35)
        ref = continuous_gaussian_convolution(p,ctx,.19,-.22,angles=512)
        for kind in ('pre_pixel','effective'):
            row = []
            for s,t in levels:
                op = PSFOperator(gaussian_spec(kind,spacing=1/t),oversamp=s,max_source_cells=1500000,max_offset=.5)
                diff = op.render_sersic(p,.19,-.22,ctx)-ref
                row.append(300*np.linalg.norm(diff)/np.linalg.norm(ref))
            print(n,re,kind,*row,flush=True)
