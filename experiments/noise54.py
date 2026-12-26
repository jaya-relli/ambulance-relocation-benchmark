"""Estimated posts with the larger travel-time error (0.54), 2023, 3 seeds."""
import pol2 as Q
from pol2 import *
if __name__=='__main__':
    for s in (.45,.54):
        Q.NS=s; print(s,{n:round(float(np.mean([r['mean'] for r in Q.score(2023,(1000,1001,1002),places='bau',**k)])),2) for n,k in (('closest',{}),('estimated choice',dict(kappa=kap)))})
