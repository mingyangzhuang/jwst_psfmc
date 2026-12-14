"""Conditional n recovery on the independent M11 scan. Hold all other parameters fixed."""
import numpy as np
from scipy.special import softmax

rng = np.random.default_rng(115)
for stage in (1,2):
    z = np.load(f's{stage}_scan.npz')
    use = z['ns']>=.3-1e-12
    n = z['ns'][use]
    m = z['images'][use].reshape(len(n),3,-1)
    for kind in (1,2):
        for sn in (10,30,100,300):
            out = []
            for truth in [.7,1,1.5,2,3,4,5,6,6.8]:
                if truth>=n[-1]: continue
                d = m[np.argmin(abs(n-truth)),0]
                sigma = np.linalg.norm(d)/sn
                residual = (m[:,kind]-d)/sigma
                ll = rng.normal(size=(100,len(d))) @ residual.T - .5*(residual**2).sum(1)
                ll[:,[0,-1]] -= np.log(2)
                cdf = softmax(ll,axis=1).cumsum(1)
                lo,a,b,c,hi = n[(cdf[:,:,None]>[.025,.16,.5,.84,.975]).argmax(1)].T
                out.extend(zip((b-truth)/((c-a)/2),(a<=truth)&(truth<=c),(lo<=truth)&(truth<=hi)))
            print(stage,kind,sn,len(out),np.median(np.array(out)[:,0]),np.mean(out,0)[1:])
