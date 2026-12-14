import numpy as np
for stage in [1,2]:
    z = np.load(f's{stage}_errors.npz')
    e = z['errors'][z['cases'][:,0]>=.3]
    print('stage, physical cases',stage,len(e))
    for sn in (30,100,300):
        print(sn,(e[:,:,3]*sn/300>.1).sum(0))
    z = np.load(f's{stage}_scan.npz')
    use = z['ns']>=.3-1e-12
    n = z['ns'][use]
    images = z['images'][use]
    for sn in (30,100,300):
        errors = []
        shifts = []
        for truth in (.3,.5,.7,1,1.5,2,2.5,3,4,5,6,7):
            if not n.min()-1e-12<=truth<=n.max(): continue
            data = images[np.argmin(abs(n-truth)),0]
            ll = -.5*np.sum((images-data)**2,axis=(2,3))*(sn/np.linalg.norm(data))**2
            ll -= ll.max(0)
            errors.append(abs((ll[:,1:]-ll[:,:1])[ll[:,0]>-5]).max(0))
            shifts.append(abs(n[ll.argmax(0)]-truth))
        print(sn,np.max(errors,0),np.max(shifts,0))
