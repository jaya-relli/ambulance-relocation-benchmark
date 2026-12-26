/* Expected response cost of a set of units and all relocation move sets of size 1 and 2, evaluated exactly.
 Zone j is answered by its k-th nearest available unit with probability (1-q_i) times the busy probabilities of all nearer units; q[b]: busy probability of a unit at station b. cnt[b]: units at station b; ord[j*B+k]: k-th nearest station of zone j;
 C[b*J+j]: cost of answering j from b; w: zone weights. tab(): cost E of cnt and, in O(JB), the cost ins[b] after adding one unit at each b.
 A moving unit is absent for tau=SS[o*B+b] and present afterwards; costs are averaged over the horizon H. */
#include <string.h>
#define EX __declspec(dllexport)
#define MB 64
typedef struct{int B,J;const int*ord;const double*C,*w;const double*q;double tail;}M;
static void init(M*m,int B,int J,const int*ord,const double*C,const double*w,const double*q,double tail){m->B=B;m->J=J;m->ord=ord;m->C=C;m->w=w;m->q=q;m->tail=tail;}
static double tab(const M*m,const int*cnt,double*ins){
  int B=m->B,J=m->J; double tot=0,pn[MB]; const double*q=m->q; for(int b=0;b<B;b++){pn[b]=1;for(int i=0;i<cnt[b];i++)pn[b]*=q[b];} if(ins) memset(ins,0,B*sizeof(double));
  for(int j=0;j<J;j++){ double wj=m->w[j]; if(wj<=0) continue; const int*o=m->ord+j*B; double e[MB],r[MB],rr=1,ee=0;
    for(int k=0;k<B;k++){int n=cnt[o[k]]; if(n){double rn=rr*pn[o[k]]; ee+=(rr-rn)*m->C[o[k]*J+j]; rr=rn;} e[k]=ee; r[k]=rr;}
    ee+=rr*m->tail; tot+=wj*ee;
    if(ins) for(int k=0;k<B;k++) ins[o[k]]+=wj*(e[k]+r[k]*(1-q[o[k]])*m->C[o[k]*J+j]+q[o[k]]*(ee-e[k]));}
  return tot;}
EX double ecost(int B,int J,const int*ord,const double*C,const double*w,const double*q,double tail,const int*cnt){M m;init(&m,B,J,ord,C,w,q,tail);return tab(&m,cnt,0);}
EX double singles(int B,int J,const int*ord,const double*C,const double*w,const double*q,double tail,int*c,const int*mov,const double*SS,double H,double a,double*out){
  M m;init(&m,B,J,ord,C,w,q,tail); double b0=tab(&m,c,0),ins[MB];
  for(int o=0;o<B;o++) if(mov[o]>0){ c[o]--; double e=tab(&m,c,ins); c[o]++; for(int b=0;b<B;b++) if(b!=o){double t=SS[o*B+b]/H; if(t>1)t=1; out[o*B+b]+=a*(b0-t*e-(1-t)*ins[b]);}}
  return b0;}
/* gains of all second moves (o,b) given the first move (o1,b1); mov = movable (idle) units per station */
EX void seconds(int B,int J,const int*ord,const double*C,const double*w,const double*q,double tail,int*c,const int*mov,const double*SS,double H,double a,int o1,int b1,double*out){
  M m;init(&m,B,J,ord,C,w,q,tail); double b0=tab(&m,c,0),i0[MB],i1[MB],t1=SS[o1*B+b1]/H; if(t1>1)t1=1; c[o1]--;
  for(int o=0;o<B;o++) if(mov[o]-(o==o1)>0){ c[o]--; double e=tab(&m,c,i0); c[b1]++; double e1=tab(&m,c,i1); c[b1]--; c[o]++;
    for(int b=0;b<B;b++) if(b!=o){double t2=SS[o*B+b]/H; if(t2>1)t2=1; double v=t1<=t2? t1*e+(t2-t1)*e1+(1-t2)*i1[b] : t2*e+(t1-t2)*i0[b]+(1-t1)*i1[b]; out[o*B+b]+=a*(b0-v);}}
  c[o1]++;}
/* station-specific busy probabilities (Larson/Jarvis-type approximation): the traffic a that reaches station b after nearer units are busy is served by its n units;
 unit busy probability solves n q = a (1-q^n) (n=1 also for stations without a unit). at = calls per minute x mean service minutes. */
EX void qfix(int B,int J,const int*ord,const double*w,const int*cnt,double at,double*q,int it){
  for(int s=0;s<it;s++){ double a[MB]={0},pn[MB]; for(int b=0;b<B;b++){pn[b]=1;for(int i=0;i<cnt[b];i++)pn[b]*=q[b];}
    for(int j=0;j<J;j++){double r=1;const int*o=ord+j*B; for(int k=0;k<B;k++){a[o[k]]+=w[j]*r; r*=pn[o[k]];}}
    for(int b=0;b<B;b++){int n=cnt[b]>0?cnt[b]:1; double x=q[b],A=a[b]*at; for(int i=0;i<4;i++){double p=1;for(int u=0;u<n;u++)p*=x; x=.5*x+.5*(A*(1-p)/n); if(x>.98)x=.98;} q[b]=.5*q[b]+.5*x;}}}
