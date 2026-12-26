"""Writes fig_inputs.json, the small extract of sf.pkl and si.pkl that make_figs.py needs. Run after setup_data.py."""
import json,os,pickle,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); O={}
for c in ('sf','si'):
    with open(os.path.join(H,c+'.pkl'),'rb') as f: S=pickle.load(f)
    r=np.asarray(S['real'],float); r=r[(r>0)&(r<120)]
    O[c]=dict(observed_mean=float(r.mean()),observed_p90=float(np.percentile(r,90)),fleet=int(S['fleet']),share=[float(x) for x in S['share']],inc=np.asarray(S['inc']).astype(int).tolist(),has_demand=(S['demand168'].max(0)>0).astype(int).tolist())
with open(os.path.join(H,'fig_inputs.json'),'w') as f: json.dump(O,f)
