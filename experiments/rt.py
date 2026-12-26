"""Relocation by expected response cost (no coverage levels). Two time scales: idle units only (weight alpha), and the whole fleet with busy units counted at their
assigned stations (weight 1-alpha). A moving unit is absent until it arrives; costs are averaged over the horizon H (minutes)."""
import sys; sys.path[:0]=['experiments','src']
from pol import *
import ctypes as ct
lib_=ct.CDLL(__import__('os').path.abspath('experiments/mv2.dll'),winmode=0); P=ct.c_void_p; D_=ct.c_double; I_=ct.c_int
H8=[I_,I_,P,P,P,P,D_,P]
lib_.ecost.argtypes=H8; lib_.ecost.restype=D_
lib_.singles.argtypes=H8+[P,P,D_,D_,P]; lib_.singles.restype=D_
lib_.qfix.argtypes=[I_,I_,P,P,P,D_,P,I_]; lib_.qfix.restype=None
lib_.seconds.argtypes=H8+[P,P,D_,D_,I_,I_,P]; lib_.seconds.restype=None
_msv={}
def busy_minutes(S):
    """mean minutes a unit is busy per call: fitted service times plus the median observed drive time of the training years"""
    if S['name'] not in _msv: _msv[S['name']]=float(draw(S,np.random.default_rng(0),200000)[1].mean()+S['drv']['train'])
    return _msv[S['name']]
def cost_fn(S,T,kind):
    """answering cost as a function of travel time, and cost when no unit is available"""
    if kind=='mean': return T.copy(),60.
    late=S['delay'][0].sf(8-T,*S['delay'][1])
    if kind=='le8': return late*60,60.
    a=float(kind[3:]); return a*late*60+(1-a)*T,60.
class RT:
    def __init__(s,S,T,SS,H=120.,alpha=1.,rho=.05,kind='mean',dem=None,thr=0.,load=True):
        d=S['demand168'] if dem is None else dem; z=d.max(0)>0; s.w=np.ascontiguousarray(d[:,z]/d[:,z].sum(1,keepdims=True)); T=T[:,z]; s.B,s.J=T.shape
        c,s.tail=cost_fn(S,T,kind); s.C=np.ascontiguousarray(c); s.ord=np.ascontiguousarray(np.argsort(T,0,kind='stable').T.astype(np.int32)); s.SS=np.ascontiguousarray(SS,float); s.H,s.alpha,s.rho,s.thr,s.load=H,alpha,rho,thr,load; s.S=S; s.at=d.sum(1)/d.sum()*168*len(S['C22']['times'])/(365*1440)*busy_minutes(S)   # offered traffic by hour (training-year volume, mean busy minutes per call)
    def head(s,cnt,h,q): s._w=s.w[h]; return [s.B,s.J,s.ord.ctypes.data,s.C.ctypes.data,s._w.ctypes.data,q.ctypes.data,s.tail,cnt.ctypes.data]
    def qvec(s,full,h,q0,it=12):
        q=np.full(s.B,q0)
        if s.load: s._w=s.w[h]; lib_.qfix(s.B,s.J,s.ord.ctypes.data,s._w.ctypes.data,full.ctypes.data,s.at[h],q.ctypes.data,it)
        return q
    def levels(s,idle,full,n,U,h):
        """(weight, counts, busy probabilities) of each time scale"""
        q=s.qvec(full,h,1-n/U); return [(a,c,qq) for a,c,qq in ((s.alpha,idle,q),(1-s.alpha,full,q)) if a>0]
    def singles(s,idle,lev,h):
        v=np.zeros((s.B,s.B)); [lib_.singles(*s.head(c,h,q),idle.ctypes.data,s.SS.ctypes.data,s.H,a,v.ctypes.data) for a,c,q in lev]; v[idle==0]=-1e18; np.fill_diagonal(v,-1e18); return v
    def seconds(s,idle,lev,h,o1,b1):
        v=np.zeros((s.B,s.B)); mv=idle.copy()   # own buffer: the kernel changes the count array while it runs
        [lib_.seconds(*s.head(c,h,q),mv.ctypes.data,s.SS.ctypes.data,s.H,a,o1,b1,v.ctypes.data) for a,c,q in lev]; k=idle.copy(); k[o1]-=1; v[k<=0]=-1e18; np.fill_diagonal(v,-1e18); return v
    def best(s,idle,full,n,U,h,R):
        lev=s.levels(idle,full,n,U,h); v=s.singles(idle,lev,h); i=int(v.argmax()); g=v.flat[i]
        if g<=max(s.thr,1e-9): return [],0.
        o,b=divmod(i,s.B); M=[(o,b)]
        if R>=2:
            v2=s.seconds(idle,lev,h,o,b); i=int(v2.argmax())
            if v2.flat[i]>g+max(s.thr,1e-9): M.append(divmod(i,s.B)); g=v2.flat[i]
        return M,g
    def __call__(s,idle,t,asg):
        n=len(idle)
        if n<2: return {}
        h=(s.S['h0']+int((s.S['m0']+t)//60))%168; ic=np.bincount(list(idle.values()),minlength=s.B).astype(np.int32); fc=np.bincount(asg,minlength=s.B).astype(np.int32)
        M,_=s.best(ic,fc,n,len(asg),h,min(2,max(1,int(round(s.rho*n))))); out={}
        for o,b in M:
            u=next(u for u,x in idle.items() if x==o and u not in out); out[u]=int(b)
        return out
