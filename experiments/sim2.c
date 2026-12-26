/* Log-driven EMS simulator. Places 0..B-1 stations (posts), then hospitals, then zones; D: free-flow minutes between places (n x n).
 Units have a duty interval; a freed unit drives from its last place to its post and can be dispatched on the way (position interpolated in time). Urgent calls are served first from the queue. */
#include "mv.c"
#include <stdlib.h>
#include <math.h>
typedef struct{double t;int k,i;}Ev; /* k: 0 free,1 duty start,2 duty end,3 epoch,4 call ready */
typedef struct{int n,cap;Ev*h;}Hp;
/* fixed order of simultaneous events: time, kind, index */
static int before(const Ev*a,const Ev*b){return a->t!=b->t?a->t<b->t:(a->k!=b->k?a->k<b->k:a->i<b->i);}
static void push(Hp*H,double t,int k,int i){ if(H->n==H->cap){H->cap*=2;H->h=realloc(H->h,H->cap*sizeof(Ev));} int c=H->n++; while(c){int p=(c-1)/2; Ev _n={t,k,i}; if(!before(&_n,&H->h[p]))break; H->h[c]=H->h[p]; c=p;} H->h[c].t=t;H->h[c].k=k;H->h[c].i=i;}
static Ev pop(Hp*H){Ev r=H->h[0],x=H->h[--H->n]; int c=0; for(;;){int l=2*c+1; if(l>=H->n)break; if(l+1<H->n&&before(&H->h[l+1],&H->h[l]))l++; if(!before(&H->h[l],&x))break; H->h[c]=H->h[l]; c=l;} H->h[c]=x; return r;}
typedef struct{int st,from,post;double t0,t1;}U; /* st 0 off,1 idle,2 busy; idle: leaves from at t0, at post from t1 */
/* cfg: 0 a_norm,1 b_norm,2 a_urg,3 b_urg,4 a_move,5 b_move,6 mode(0 fixed post,1 choose post when freed,2 also move idle units),7 epoch,8 alpha,9 theta,10 horizon,11 max moves,12 tail,13 theta for freed units,14 kappa of the dispatch choice (0: closest),15 seed. spost: post after each job (or null) */
static double unif(unsigned long long a,unsigned long long b,unsigned long long c){unsigned long long x=a*0x9E3779B97F4A7C15ULL^(b+1)*0xBF58476D1CE4E5B9ULL^(c+7)*0x94D049BB133111EBULL; x^=x>>30;x*=0xBF58476D1CE4E5B9ULL;x^=x>>27;x*=0x94D049BB133111EBULL;x^=x>>31; return ((x>>11)+.5)/9007199254740992.;}
EX int sim2(int n,int B,int nz,int z0,const double*D,int m,const double*tc,const int*z,const int*urg,const double*eps,const double*svc,const int*rel,const int*cancel,int nu,const double*da,const double*db,const int*post0,
  const double*cfg,const int*ord,const double*C,const double*w168,const double*at168,double h0,double*resp,double*wait,int*who,double*stat,const int*spost,const int*sp0){
  U*u=calloc(nu,sizeof(U)); int*L=malloc(nu*sizeof(int)),nl=0; Hp H={0,1024,malloc(1024*sizeof(Ev))}; int*Q=malloc((m+1)*sizeof(int)),nq=0; int mode=(int)cfg[6]; double al=cfg[8],moves=0,drive=0,idleT=0,evals=0;
  double SS[MB*MB]; for(int a=0;a<B;a++)for(int b=0;b<B;b++)SS[a*B+b]=a==b?0:cfg[4]+cfg[5]*D[a*n+b];
  for(int i=0;i<nu;i++){push(&H,da[i],1,i);} for(int i=0;i<m;i++)push(&H,tc[i],4,i); if(mode==2)push(&H,cfg[7],3,0);
  int left=m;
  #define TOZ(x,zz,tt) ({U*_v=&u[x]; double _f=_v->t1>_v->t0?((tt)-_v->t0)/(_v->t1-_v->t0):1; if(_f>1)_f=1; if(_f<0)_f=0; (1-_f)*D[_v->from*n+(zz)]+_f*D[_v->post*n+(zz)];})
  #define SERVE(x,i,tt) { U*_u=&u[x]; double _d=TOZ(x,z0+z[i],tt),_tr=(urg[i]?cfg[2]+cfg[3]*_d:cfg[0]+cfg[1]*_d)*eps[i]; resp[i]=_tr; wait[i]=(tt)-tc[i]; who[i]=x; double _e=(tt)+(cancel[i]?svc[i]:_tr+svc[i]); _u->st=2; _u->from=rel[i]; if(spost)_u->post=spost[i]; left--; push(&H,_e,0,x); for(int _k=0;_k<nl;_k++) if(L[_k]==x){L[_k]=L[--nl];break;} }
  while(H.n&&left>0){ Ev e=pop(&H); double t=e.t;
    if(e.k==4){ int i=e.i,b=-1; double bd=1e18; for(int k=0;k<nl;k++){double d=TOZ(L[k],z0+z[i],t); if(cfg[14]>0)d+=log(-log(unif(i,L[k],(unsigned long long)cfg[15])))/cfg[14]; if(d<bd){bd=d;b=L[k];}} if(b>=0)SERVE(b,i,t) else {Q[nq++]=i;} }
    else if(e.k==0||e.k==1){ int x=e.i; U*v=&u[x]; if(e.k==0&&t>=db[x]){v->st=0;continue;} if(e.k==1){v->post=post0[x]; v->from=post0[x]; push(&H,db[x],2,x);}
      v->st=1; v->t0=t; v->t1=t;
      if(nq){ int p=0; for(int k=0;k<nq;k++) if(urg[Q[k]]){p=k;break;} int i=Q[p]; int keep=v->post; v->post=v->from; L[nl++]=x; SERVE(x,i,t) if(!spost)v->post=keep; for(int k=p;k<nq-1;k++)Q[k]=Q[k+1]; nq--; continue; }
      if(mode>=1){ /* best post for the freed unit: insertion value on idle units (al) and on the whole duty fleet (1-al), averaged over the horizon */
        int ci[MB]={0},cf[MB]={0},N=0; for(int k=0;k<nl;k++)ci[u[L[k]].post]++; for(int k=0;k<nu;k++) if(u[k].st&&k!=x){cf[u[k].post]++;N++;} int h=(int)fmod(h0+t/60,168.); double q[MB],v0[MB]={0},q0=1-(nl+1.)/(N+1.); for(int b=0;b<B;b++)q[b]=q0; cf[v->post]++; qfix(B,nz,ord,w168+h*nz,cf,at168[h],q,12); cf[v->post]--; M M1; double ins[MB]; init(&M1,B,nz,ord,C,w168+h*nz,q,cfg[12]);
        if(al>0){double e0=tab(&M1,ci,ins); for(int b=0;b<B;b++){double tau=(cfg[4]+cfg[5]*D[v->from*n+b])/cfg[10]; if(tau>1)tau=1; v0[b]+=al*(tau*e0+(1-tau)*ins[b]);}}
        if(al<1){double e0=tab(&M1,cf,ins); for(int b=0;b<B;b++){double tau=(cfg[4]+cfg[5]*D[v->from*n+b])/cfg[10]; if(tau>1)tau=1; v0[b]+=(1-al)*(tau*e0+(1-tau)*ins[b]);}}
        int bb=v->post; for(int b=0;b<B;b++) if(v0[b]<v0[bb]-(bb==v->post?cfg[13]:0)) bb=b; v->post=bb; evals++; }
      double tr=v->from==v->post?0:cfg[4]+cfg[5]*D[v->from*n+v->post]; v->t1=t+tr; drive+=tr; L[nl++]=x; }
    else if(e.k==2){ int x=e.i; if(u[x].st==1){u[x].st=0; for(int k=0;k<nl;k++) if(L[k]==x){L[k]=L[--nl];break;}} }
    else { if(H.n)push(&H,t+cfg[7],3,0); /* no timer once nothing else can happen */ if(nl<2)continue; int ci[MB]={0},cf[MB]={0},mv[MB]={0},N=0; for(int k=0;k<nl;k++){U*v=&u[L[k]];ci[v->post]++; if(v->t1<=t)mv[v->post]++;} for(int k=0;k<nu;k++) if(u[k].st){cf[u[k].post]++;N++;}
      int h=(int)fmod(h0+t/60,168.); double q[MB],g=0; for(int b=0;b<B;b++)q[b]=1-(double)nl/N; qfix(B,nz,ord,w168+h*nz,cf,at168[h],q,12);
      for(int r=0;r<(int)cfg[11];r++){ double v[MB*MB]; memset(v,0,sizeof v); if(al>0)singles(B,nz,ord,C,w168+h*nz,q,cfg[12],ci,mv,SS,cfg[10],al,v); if(al<1)singles(B,nz,ord,C,w168+h*nz,q,cfg[12],cf,mv,SS,cfg[10],1-al,v); evals++;
        int bo=-1,bb=0; double bg=cfg[9]; for(int o=0;o<B;o++) if(mv[o]) for(int b=0;b<B;b++) if(b!=o&&v[o*B+b]>bg){bg=v[o*B+b];bo=o;bb=b;} if(bo<0)break;
        for(int k=0;k<nl;k++){U*x=&u[L[k]]; if(x->post==bo&&x->t1<=t){x->from=bo;x->post=bb;x->t0=t;x->t1=t+SS[bo*B+bb]; drive+=SS[bo*B+bb];break;}} moves++; ci[bo]--;ci[bb]++;cf[bo]--;cf[bb]++;mv[bo]--; }}
  }
  stat[0]=moves;stat[1]=drive;stat[2]=left;stat[3]=evals; free(u);free(L);free(H.h);free(Q); return left;}
