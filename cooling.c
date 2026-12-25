/* Evaporative cooling, followed in time with the ergodic kinetic equation, with Bose factors and with the cross section 8 pi a^2/(1+k^2 a^2).
   With an effective range rho (in units of a) the cross section is 8 pi a^2/((1-rho k^2 a^2/2)^2+k^2 a^2).
   Energies x=E/depth in the middle of M cells. The kernel depends only on the smallest energy and on the total energy,
   so the collision term is computed with sums over the pairs of given total energy, in M^2 operations. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define PI 3.14159265358979323846
static const double GX[8]={-0.9602898564975363,-0.7966664774136267,-0.5255324099163290,-0.1834346424956498,0.1834346424956498,0.5255324099163290,0.7966664774136267,0.9602898564975363};
static const double GW[8]={0.1012285362903763,0.2223810344533745,0.3137066458778873,0.3626837833783620,0.3626837833783620,0.3137066458778873,0.2223810344533745,0.1012285362903763};
/* W[m*2M+s], total energy (s+1)/M, smallest energy (m+.5)/M, t = depth/E_a; for t=0 this is x_m^2/2 */
void kernel(int M,double t,double*W){
  for(int m=0;m<M;m++){ double xm=(m+.5)/M; for(int s=0;s<2*M;s++){ double S=(s+1.)/M,v=0; W[m*2*M+s]=0; if(s<2*m)continue;
    for(int g=0;g<8;g++){ double th=PI/4*(1+GX[g]),sn=sin(th),cs=cos(th),u=xm*sn*sn,p=sqrt(fmax(xm-u,0)),q=sqrt(fmax(S-xm-u,0));
      double A=1+t*(S-2*u),b=sqrt(t/2/A),P1=q-p,P2=q+p,I=t<1e-9?2*p:(atanh(b*P2)-atanh(b*P1))/(A*b); v+=GW[g]*PI/4*2*xm*sn*cs*sqrt(u)*I; }
    W[m*2*M+s]=2/PI*v; } } }
/* the same with the effective range: 1/((1+e/a)(1+e/b)) = (b/(1+e/a)-a/(1+e/b))/(b-a) */
static void kernelr(int M,double t,double rho,double*W){ if(rho<=0){ kernel(M,t,W); return; }
  double q=sqrt(1-2*rho),a=pow((1-q)/rho,2),b=pow((1+q)/rho,2),*V=malloc(sizeof(double)*2*M*M); kernel(M,t/a,W); kernel(M,t/b,V); for(int i=0;i<2*M*M;i++)W[i]=(b*W[i]-a*V[i])/(b-a); free(V); }
void kernel_range(int M,double t,double rho,double*W){ kernelr(M,t,rho,W); }
/* net[i] = change of x_i^2 f_i/2, times M^2/K; out = atoms which leave, with their energy; fr = frequency of the collisions */
void collide(int M,const double*W,const double*f,int bose,double*net,double*out,double*fr){
  double A[2*M],B[2*M],SA[2*M+1],SB[2*M+1]; memset(net,0,M*sizeof(double)); memset(fr,0,M*sizeof(double)); out[0]=out[1]=0;
  for(int s=0;s<=2*M-2;s++){ int P=s/2;
    for(int p=0;p<=P;p++){ int b=s-p; double fa=f[p],fb=b<M?f[b]:0; A[p]=p<M?fa*fb:0; B[p]=bose?(1+fa)*(1+fb):1; }
    SA[P]=SB[P]=0; for(int p=P;p>0;p--){ double m=(2*p==s)?1:2; SA[p-1]=SA[p]+m*A[p]; SB[p-1]=SB[p]+m*B[p]; }
    double TA=0,TB=0;
    for(int p=0;p<=P;p++){ double w=W[p*2*M+s],m=(2*p==s)?1:2; int b=s-p; double l=w*SB[p]+TB,g=w*SA[p]+TA,r=B[p]*g-A[p]*l; net[p]+=r; fr[p]+=(b<M?f[b]:0)*l;
      if(b!=p){ if(b<M){ net[b]+=r; fr[b]+=f[p]*l; } else { out[0]+=r; out[1]+=r*(b+.5)/M; } }
      TA+=m*w*A[p]; TB+=m*w*B[p]; } } }
static double lin(const double*y,int n,double l0,double dl,double l){ double v=(l-l0)/dl; if(v<=0)return y[0]; if(v>=n-1)return y[n-1]; int i=(int)v; v-=i; return y[i]*(1-v)+y[i+1]*v; }
/* par: m, a, Gamma, E_b, mode (0: the products leave if the trap is not too deep, 1: all the energy stays, 2: nothing stays), Q0, Q1, Tmax, eta0, eta1, ln z0, ln z1, nmin, bose, const (1: constant cross section), C0 (>0: constant C), rho
   the depth is (eta0+eta1 l) times 1/3 of the mean energy, 3-body/background is exp(z0+z1 l), where l goes from 0 to 1 with log Q
   tab: C shallow, C all, d log C/d log T, on nt points of log(kT/E_a) from l0 with step dl; rec: rows of (Q, N, n, T, eta, f(0), time, C, G, thickness/N^(1/3), x mean); returns N0/N, or minus the largest Q/Q1 which was reached */
double path(int M,const double*p,const double*tab,int nt,double l0,double dl,int nr,double*rec,double*fin){
  const double hb=1.054571817e-34,kB=1.380649e-23; double m=p[0],a=p[1],Ga=p[2],Eb=p[3],Q0=p[5],Q1=p[6],Ea=hb*hb/(m*a*a); int mode=(int)p[4],bose=(int)p[13],NK=p[14]>0?1:46; double k0=log(1e-5),dk=.35;
  static double*WK=0; static int M0=0,N0k=0; static double r0=-1; double*W=malloc(sizeof(double)*2*M*M),*V=malloc(sizeof(double)*M*M),*R=calloc(M*M,sizeof(double)),f[M],g[M],net[M],fr[M],nu[M],w[M],h2[M],o[2],x[M];
  if(M!=M0||NK!=N0k||p[16]!=r0){ WK=realloc(WK,sizeof(double)*NK*2*M*M); for(int k=0;k<NK;k++)kernelr(M,p[14]>0?0.:exp(k0+k*dk),p[14]>0?0.:p[16],WK+k*2*M*M); M0=M; N0k=NK; r0=p[16]; }
  if(p[14]>0)memcpy(W,WK,sizeof(double)*2*M*M);
  for(int i=0;i<M;i++)x[i]=(i+.5)/M;
  for(int j=0;j<M;j++)for(int k=0;k<M;k++){ double u=x[j],lo=fmax((double)k/M-u,0),hi=(k+1.)/M-u; V[j*M+k]=hi>0?(pow(hi,1.5)-pow(lo,1.5))/1.5:0; }
  for(int i=0;i<M;i++)for(int q=0;q<400;q++){ double th=(q+.5)/400*PI/2,sn=sin(th),cs=cos(th),y=x[i]*sn*sn*M-.5,c=2*sn*sn*cs*cs/(PI/8)*PI/2/400; int j=(int)floor(y); if(j<0)j=0; if(j>M-2)j=M-2; y-=j; R[i*M+j]+=c*(1-y); R[i*M+j+1]+=c*y; }
  double L=log(Q1/Q0),et=p[8],D=1,time=0,S=1,N=0,E=0,Et=0,res=-1,top=0; for(int i=0;i<M;i++)f[i]=exp(-et*x[i]);
  for(int it=0;it<40;it++){ N=E=0; for(int i=0;i<M;i++){ double c=x[i]*x[i]/2*f[i]/M; N+=c; E+=c*x[i]; } double r=E/N; et*=r/(3/p[8]); for(int i=0;i<M;i++)f[i]=exp(-et*x[i]); }
  D=Q0/(27*pow(N,4)/pow(E,3)); for(int i=0;i<M;i++)f[i]*=D; double N00=N*D; int ir=0; long st;
  for(st=0;st<3000000;st++){
    N=E=0; for(int i=0;i<M;i++){ double c=x[i]*x[i]/2*f[i]/M; N+=c; E+=c*x[i]; }
    double e=E/N,Q=27*pow(N,4)/pow(E,3),l=log(Q/Q0)/L,NN=N*S*S*S; if(l<0)l=0; if(Q>top)top=Q; if(NN<1e-6*N00||!(Q>.5*top)){ res=-top/Q1; break; }
    double z=exp(p[10]+p[11]*l)*Ga,wm=0,cn=pow(m,1.5)/(sqrt(2)*PI*PI*hb*hb*hb);
    for(int j=0;j<M;j++){ double s=0; for(int k=j>0?j-1:0;k<M;k++)s+=V[j*M+k]*f[k]; nu[j]=s; }
    double n0=0; for(int k=0;k<M;k++)n0+=f[k]*(pow((k+1.)/M,1.5)-pow((double)k/M,1.5))/1.5;
    for(int i=0;i<M;i++){ double s=0; for(int j=0;j<=(i<M-1?i+1:i);j++)s+=R[i*M+j]*nu[j]*nu[j]; w[i]=s; wm+=x[i]*x[i]/2*f[i]/M*s; } wm/=N;
    /* the depth, from the 3-body loss, with T at most Tmax and n at least nmin */
    double pre=3*hb/m*pow(a,4)*cn*cn*wm,lo=log(1e-4*Ea),hi=log(p[7]*kB*3/e); if(p[12]>0){ double q=log(pow(p[12]/(cn*n0),2./3)); if(q>lo)lo=q<hi?q:hi; }
    #define CT(y) (p[15]>0?p[15]:lin(tab+nt,nt,l0,dl,log(exp(y)*e/3/Ea)))
    if(pre*exp(3*lo)*CT(lo)>=z)hi=lo; else if(pre*exp(3*hi)*CT(hi)<=z)lo=hi;
    else for(int q=0;q<40;q++){ double y=(lo+hi)/2; if(pre*exp(3*y)*CT(y)>z)hi=y; else lo=y; } 
    Et=exp((lo+hi)/2); double lt=log(Et*e/3/Ea),ct=p[15]>0?p[15]:lin(tab+nt,nt,l0,dl,lt),cs=p[15]>0?p[15]:lin(tab,nt,l0,dl,lt),dc=p[15]>0?0:lin(tab+2*nt,nt,l0,dl,lt);
    double L3=3*hb/m*pow(a,4)*cn*cn*Et*Et*Et,K=8*m*a*a*Et*Et/(PI*hb*hb*hb)/M/M,d=Et/Eb,b=mode==1?1:mode==2?0:d>2./3?1:d>1./6?1./3:0;
    if(NK>1){ double v=(log(Et/Ea)-k0)/dk; if(v<0)v=0; if(v>NK-1.001)v=NK-1.001; int k=(int)v; v-=k; double*w0=WK+k*2*M*M,*w1=w0+2*M*M; for(int i=0;i<2*M*M;i++)W[i]=w0[i]*(1-v)+w1[i]*v; }
    double lam=L3*wm*ct,h=L3*wm*cs/3*b*Eb/(Et*e)-lam*dc/9;
    while(ir<nr&&(l>=(double)ir/(nr-1)-1e-12||Q>=Q1)){ double*q=rec+11*ir; q[0]=Q; q[1]=NN/N00; q[2]=cn*pow(Et,1.5)*n0; q[3]=Et*e/3/kB; q[4]=3/e; q[5]=1.5*f[0]-.5*f[1]; q[6]=time; q[7]=ct; q[8]=lam/Ga; q[9]=Et; q[10]=b; ir++; if(Q>=Q1)ir=nr; }
    if(Q>=Q1){ res=N00/NN; break; }
    collide(M,W,f,bose,net,o,fr); double F=0; for(int i=0;i<M;i++){ fr[i]*=K/(x[i]*x[i]/2); if(fr[i]>F)F=fr[i]; }
    double dt=.7/F; if(dt*(Ga+lam*3)>.01)dt=.01/(Ga+lam*3); if(dt*fabs(h)>.003)dt=.003/fabs(h);
    for(int i=0;i<M;i++)g[i]=fmax(f[i]+dt/2*(K*net[i]/(x[i]*x[i]/2)-(Ga+L3*ct*w[i])*f[i]),1e-300);
    collide(M,W,g,bose,net,o,fr);
    for(int i=0;i<M;i++)f[i]=fmax(f[i]+dt*(K*net[i]/(x[i]*x[i]/2)-(Ga+L3*ct*w[i])*g[i]),1e-300);
    N=E=0; for(int i=0;i<M;i++){ double c=x[i]*x[i]/2*f[i]/M; N+=c; E+=c*x[i]; } e=E/N;
    double de=1+h*dt,y=(p[8]+p[9]*l)*e*de/3; if(y>de)y=de; if(y<.98)y=.98; S*=y; double q=y/de,n3=1/(de*de*de); for(int i=0;i<M;i++)h2[i]=log(f[i]);
    for(int i=0;i<M;i++){ double v=(i+.5)*q-.5; int j=(int)floor(v)-1; if(j<0)j=0; if(j>M-4)j=M-4; v-=j; double c0=-(v-1)*(v-2)*(v-3)/6,c1=v*(v-2)*(v-3)/2,c2=-v*(v-1)*(v-3)/2,c3=v*(v-1)*(v-2)/6; g[i]=n3*exp(c0*h2[j]+c1*h2[j+1]+c2*h2[j+2]+c3*h2[j+3]); }
    memcpy(f,g,M*sizeof(double)); time+=dt; }
  if(fin)memcpy(fin,f,M*sizeof(double)); free(W); free(V); free(R); return res; }
/* self-similar states, for the constant cross section: f = D phi(E/E_t), where the depth decreases at the rate r, in units of K = 8 m a^2 E_t^2 D/(pi hbar^3).
   y = eps D and yh = beta C D, where D is Q if useq, and f(0) if not; rho = A/g0, 3-body loss (at density 1) over background loss.
   res = (growth G, f(0)/Q, mean 3-body/background, eps f(0), beta C f(0)); D0>0: Bose factors for f(0)=D0; phi is read (if phi[0]>0) and returned */
double steady(int M,double y,double yh,double r,double rho,double D0,int useq,double*phi,double*res){
  static int MM=0; static double*W=0,*V=0,*R=0; double x[M],net[M],fr[M],nu[M],w[M],g[M],h2[M],o[2];
  if(MM!=M){ MM=M; W=realloc(W,sizeof(double)*2*M*M); V=realloc(V,sizeof(double)*M*M); R=realloc(R,sizeof(double)*M*M); memset(R,0,sizeof(double)*M*M); kernel(M,0,W);
    for(int j=0;j<M;j++)for(int k=0;k<M;k++){ double u=(j+.5)/M,lo=fmax((double)k/M-u,0),hi=(k+1.)/M-u; V[j*M+k]=hi>0?(pow(hi,1.5)-pow(lo,1.5))/1.5:0; }
    for(int i=0;i<M;i++)for(int q=0;q<400;q++){ double th=(q+.5)/400*PI/2,sn=sin(th),cs=cos(th),v=(i+.5)*sn*sn-.5,c=2*sn*sn*cs*cs/(PI/8)*PI/2/400; int j=(int)floor(v); if(j<0)j=0; if(j>M-2)j=M-2; v-=j; R[i*M+j]+=c*(1-v); R[i*M+j+1]+=c*v; } }
  for(int i=0;i<M;i++)x[i]=(i+.5)/M; if(!(phi[0]>0))for(int i=0;i<M;i++)phi[i]=exp(-5*x[i]);
  double G=0,old=1e9,T=0,dt=0; long st; double g0=0,A=0,h=0,rat=1,wm=0,D=D0;
  for(st=0;st<400000;st++){
    if(st%4==0){ double N=0,E=0; for(int i=0;i<M;i++){ double c=x[i]*x[i]/2*phi[i]/M; N+=c; E+=c*x[i]; } rat=pow(E,3)/(27*pow(N,4)); if(!useq)rat=1;
      double J3=0; wm=0; for(int j=0;j<M;j++){ double s=0; for(int k=j>0?j-1:0;k<M;k++)s+=V[j*M+k]*phi[k]; nu[j]=s; J3+=s*s*s*sqrt(x[j])/M; }
      for(int i=0;i<M;i++){ double s=0; for(int j=0;j<=(i<M-1?i+1:i);j++)s+=R[i*M+j]*nu[j]*nu[j]; w[i]=s; wm+=x[i]*x[i]/2*phi[i]/M*s; } wm/=N;
      g0=pow(y*rat*9/(2048*pow(PI,5))/rho/rho,1./3); A=rho*g0; h=yh*rat*J3/(2*pow(PI,4)*2*E); }
    double f[M]; for(int i=0;i<M;i++)f[i]=(D>0?D:1)*phi[i]; collide(M,W,f,D>0,net,o,fr);
    double q2=D>0?1/D:1,F=0; for(int i=0;i<M;i++){ fr[i]*=q2/(x[i]*x[i]/2)/M/M; if(fr[i]>F)F=fr[i]; } dt=.7/F; if(dt*(r+3*h)>.01)dt=.01/(r+3*h);
    for(int i=0;i<M;i++){ phi[i]+=dt*(net[i]*q2*q2/(x[i]*x[i]/2)/M/M*(D>0?1:1)-(g0+A*w[i])*phi[i]); if(phi[i]<1e-300)phi[i]=1e-300; h2[i]=log(phi[i]); }
    double de=1+h*dt,q=exp(-r*dt)/de,n3=1/(de*de*de);
    for(int i=0;i<M;i++){ double v=(i+.5)*q-.5; int j=(int)floor(v)-1; if(j<0)j=0; if(j>M-4)j=M-4; v-=j; double c0=-(v-1)*(v-2)*(v-3)/6,c1=v*(v-2)*(v-3)/2,c2=-v*(v-1)*(v-3)/2,c3=v*(v-1)*(v-2)/6; g[i]=n3*exp(c0*h2[j]+c1*h2[j+1]+c2*h2[j+2]+c3*h2[j+3]); }
    double z=(15*g[0]-10*g[1]+3*g[2])/8; G=log(z)/dt; for(int i=0;i<M;i++)phi[i]=g[i]/z; T+=dt;
    if(st%200==199){ if(fabs(G-old)<1e-7*(r+fabs(G)))break; old=G; } }
  res[0]=G; res[1]=rat; res[2]=rho*wm; res[3]=y*rat; res[4]=yh*rat; return (3*r-G)/G; }
