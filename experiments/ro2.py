"""Travel times between all places (stations, hospitals, zones) on the road network, and direct speed calibration from trips whose origin and destination are known."""
import json,numpy as np,pandas as pd,networkx as nx,os
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
HOSP={'ZSFG':(37.7557,-122.4049),'UCSF Parnassus':(37.7631,-122.4578),'UCSF Mission Bay':(37.7655,-122.3905),'CPMC Van Ness':(37.7862,-122.4213),'CPMC Mission Bernal':(37.7476,-122.4206),'CPMC Davies':(37.7690,-122.4351),'St Francis':(37.7895,-122.4163),'St Marys':(37.7739,-122.4540),'Kaiser':(37.7825,-122.4428),'VA':(37.7822,-122.5046),'Chinese':(37.7957,-122.4092)}
def cent(g):
    R=[p[0] for p in (g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']])]; best=None
    for r in R:
        r=np.array(r)[:,:2]; x,y=r[:,0],r[:,1]; q=x[:-1]*y[1:]-x[1:]*y[:-1]; a=q.sum()/2; m=(((y[:-1]+y[1:])*q).sum()/(6*a),((x[:-1]+x[1:])*q).sum()/(6*a)); best=max(best or (0,None),(abs(a),m),key=lambda t:t[0])
    return best[1]
def main():
    G=nx.read_graphml('data/processed/sf_drive_network.graphml'); G=G.subgraph(max(nx.strongly_connected_components(G),key=len)).copy(); n=list(G.nodes); ix={a:i for i,a in enumerate(n)}; xy=np.array([(float(G.nodes[a]['y']),float(G.nodes[a]['x'])) for a in n]); print('nodes',len(n),'edge attrs',list(next(iter(G.edges(data=True)))[2])[:14])
    E=[(ix[u],ix[v],float(d.get('travel_time',0))/60) for u,v,d in G.edges(data=True)]; E=pd.DataFrame(E,columns=['u','v','t']).groupby(['u','v']).t.min().reset_index(); A=csr_matrix((E.t.clip(1e-4),(E.u,E.v)),shape=(len(n),)*2)
    st=pd.read_csv('data/processed/fire_stations.csv'); z=json.load(open('data/processed/zones.geojson'))['features']; print(st.columns.tolist(),len(st),'zones',len(z)); c=np.array([cent(f['geometry']) for f in z])
    lat=[x for x in st.columns if 'lat' in x.lower() or x=='y'][0]; lon=[x for x in st.columns if 'lon' in x.lower() or 'lng' in x.lower() or x=='x'][0]
    P=np.vstack([st[[lat,lon]].to_numpy(float),np.array(list(HOSP.values())),c]); k=np.array([1.,np.cos(np.radians(37.76))]); _,near=cKDTree(xy*k).query(P*k); D=dijkstra(A,indices=near)[:,near]; print('unreachable',np.isinf(D).sum(),D.shape); T0=pd.read_csv('data/processed/station_zone_traveltime_min.csv',index_col=0).to_numpy(); B=len(st); H=len(HOSP); print('corr with paper matrix',np.corrcoef(np.minimum(D[:B,B+H:],99).ravel(),T0.ravel())[0,1],'ratio',np.median(D[:B,B+H:][T0>1]/T0[T0>1]))
    np.savez('experiments/places.npz',D=np.where(np.isinf(D),99,D),B=B,H=H,P=P)
main()
