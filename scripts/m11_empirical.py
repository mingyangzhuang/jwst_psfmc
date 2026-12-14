"""F200W OBS002 resolution check, calibrated as in validate_empirical_psf.models."""
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("path")
parser.add_argument("--fine", action="store_true")
args = parser.parse_args()
import numpy as np
from astropy.io import fits
from jwst_psfmc import PSFSpec, PSFOperator, SersicProfile, RenderContext

a = fits.getdata(args.path).astype(float)
y,x = np.indices(a.shape)
cy,cx = (np.array(a.shape)-1)/2
norm = a[np.hypot(x-cx,y-cy)<=48].sum()/16
crop = a[int(cy)-120:int(cy)+121,int(cx)-120:int(cx)+121]
spec = PSFSpec(crop,'effective',.25,(120,120),'nominal 0.36 arcsec aperture',scale=1/norm)
levels = (8,16,32) if args.fine else (4,8,16)
limit = 5500000 if args.fine else 1500000
ops = [PSFOperator(spec,oversamp=s,max_offset=.5,max_source_cells=limit) for s in levels]
ctx = RenderContext((5,6))
for n in ((.3,4,7) if args.fine else (.2,.3,.5,1.7,4,5.5,7)):
    for r in (.03,.7):
        p = SersicProfile(1,r,n,.4,35)
        images = [op.render_sersic(p,.19,-.22,ctx) for op in ops]
        print(n,r,*[300*np.linalg.norm(im-images[-1])/np.linalg.norm(images[-1])
                    for im in images[:-1]],flush=True)
