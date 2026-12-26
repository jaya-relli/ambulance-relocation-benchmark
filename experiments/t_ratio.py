from e3_solvers import *
for n in (4,6,8,10,15):
    r=[setup(n,s) for s in range(10)]; print(n,'P0/PR',round(float(np.median([x[2]['stay']/x[2]['R'] for x in r])),3),'PC/PR',round(float(np.median([x[2]['C']/x[2]['R'] for x in r])),3),'milp max',round(max(x[5] for x in r),3))
