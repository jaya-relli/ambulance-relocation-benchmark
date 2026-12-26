"""Corrected random instances: staying is free (tau=0 at the current station), coverage stays sparse as size grows, moves can pay off."""
import numpy as np
from dmexclp_instance import random_instance as _r
def random_instance(rng,A,B,J,K,mu=0.05,rmin=0):
    i=_r(rng,A,B,J,K,mu=mu,coverage_prob=min(.5,2.5/B)); i.tau[np.arange(A),i.cur_base]=0.; i.R_max=int(rng.integers(rmin,A+1)); return i
