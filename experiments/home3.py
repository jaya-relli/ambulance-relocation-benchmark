import sys,json; sys.path[:0]=['experiments','src']
from pol import *
o={'real':{}}
for c,Us in (('sf',(18,22,26,30,34,38,42,46)),('si',(14,18,22,26,30,35,40))):
    S=L(c); z=S['demand168'].max(0)>0; d=S['demand168'].mean(0)[z]; rl=S['real']; rl=rl[(rl>0)&(rl<120)]; o['real'][c]=float(rl.mean()); o[c]={U:float(d[S['inc'][fleet(S['share'],U)][:,z].sum(0)<3].sum()/d.sum()) for U in Us}
json.dump(o,open('experiments/home3.json','w')); print(o)
