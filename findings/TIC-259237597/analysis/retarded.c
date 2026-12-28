/* SPDX-FileCopyrightText: 2026 Sepehr Karimi
   SPDX-License-Identifier: MIT */

/* TIC 259237597. Cartesian three-body integration and apparent conjunctions.
   Input units are au, TDB day and nominal solar mass. See propagate.py. */
#include <math.h>
#include <string.h>
static const double weights[7]={
 0.78451361047755726382,0.23557321335935813368,-1.1776799841788710069,
 1.3151863206839112189,-1.1776799841788710069,0.23557321335935813368,
 0.78451361047755726382};
typedef struct {double r[9],v[9];} State;
static inline void force(const double *r,const double *mu,double *a){
 for(int k=0;k<9;k++) a[k]=0.;
 for(int i=0;i<2;i++) for(int j=i+1;j<3;j++){
  double x=r[3*j]-r[3*i], y=r[3*j+1]-r[3*i+1], z=r[3*j+2]-r[3*i+2];
  double rs=x*x+y*y+z*z;
  double w=1./(rs*sqrt(rs));
  if(i==0 && j==1) {
      const double ir=1./rs, ir2=ir*ir;
      w+=2.*mu[3]*ir2 + 6.*mu[4]*ir2*ir2;
  }
  a[3*i]+=x*w*mu[j]; a[3*i+1]+=y*w*mu[j]; a[3*i+2]+=z*w*mu[j];
  a[3*j]-=x*w*mu[i]; a[3*j+1]-=y*w*mu[i]; a[3*j+2]-=z*w*mu[i];
 }
}
static inline void advance(State *s,const double *mu,double dt){
 double a[9];
 for(int k=0;k<9;k++) s->r[k]+=.5*dt*weights[0]*s->v[k];
 for(int j=0;j<7;j++){
  force(s->r,mu,a);
  double w=.5*dt*(weights[j]+(j<6?weights[j+1]:0.));
  for(int k=0;k<9;k++){
   s->v[k]+=dt*weights[j]*a[k];
   s->r[k]+=w*s->v[k];
  }
 }
}
static inline double minimum(const State *s) {
 return (s->r[3]-s->r[0])*(s->v[3]-s->v[0])+(s->r[4]-s->r[1])*(s->v[4]-s->v[1]);
}
static inline double derivative(const State *s,const double *mu) {
 double a[9],total=0.; force(s->r,mu,a);
 for(int k=0;k<2;k++) {
  double u=s->v[k+3]-s->v[k];
  total+=u*u+(s->r[k+3]-s->r[k])*(a[k+3]-a[k]);
 }
 return total;
}
static inline void conserve(const State *s,const double *mu,double *out){
 for(int k=0;k<4;k++)out[k]=0.;
 for(int i=0;i<3;i++){
  const double *r=s->r+3*i,*v=s->v+3*i;
  for(int k=0;k<3;k++){
   int u=(k+1)%3,w=(k+2)%3;
   out[0]+=.5*mu[i]*v[k]*v[k];
   out[k+1]+=mu[i]*(r[u]*v[w]-r[w]*v[u]);
  }
  for(int j=i+1;j<3;j++){
   double rr=0.;
   for(int k=0;k<3;k++){
    double d=r[k]-s->r[3*j+k]; rr+=d*d;
   }
   out[0]-=mu[i]*mu[j]/sqrt(rr);
   if(i==0 && j==1) out[0]-=mu[0]*mu[1]*(mu[3]/rr+mu[4]/(rr*rr*rr));
  }
 }
}

static const double TPI=6.28318530717958647693;
static inline double square(const double x) {return x*x;}
static void start(const double *p,const double *mu,State *s) {
    const double gm=mu[0]+mu[1],total=gm+mu[2],m3=mu[2]/total;
    const double ey=p[3],ex=p[2]*sqrt(1.-ey*ey);
    const double ci=p[4]/160.,si=sqrt(1.-ci*ci);
    const double n=TPI/p[1],a=cbrt(gm/(n*n)),q=1.-ex*ex-ey*ey;
    // Newton solve the exact sky-plane minimum nearest u=pi/2.
    double u=.25*TPI;
    for(int k=0;k<4;k++){
        double x=cos(u),y=sin(u),t=ex*x+ey*y;
        double dr=(ex*y-ey*x)/(1.+t),rr=1.-si*si*y*y;
        u-=(rr*dr-si*si*x*y)/(rr*(t/(1.+t)+dr*dr)-si*si*(x*x-y*y+2*x*y*dr));
    }
    double x=cos(u),y=sin(u),r=a*q/(1.+ex*x+ey*y),v=n*a/sqrt(q);
    const double ri[3]={r*x,r*y*ci,r*y*si},vi[3]={v*(-y-ey),v*(x+ex)*ci,v*(x+ex)*si};
    double N=TPI/p[6],e=p[7],w=p[8],I=p[10],O=p[11];
    double A=cbrt(total/(N*N)),M=remainder(p[9]-w-N*1288.,TPI),E=M;
    for(int k=0;k<13;k++){
        double d=(E-e*sin(E)-M)/(1.-e*cos(E)); E-=d;
        if(fabs(d)<1.e-14)break;
    }
    const double U[3]={cos(O),sin(O),0.},V[3]={-sin(O)*cos(I),cos(O)*cos(I),sin(I)};
    double sc=sqrt(1.-e*e),cE=cos(E),sE=sin(E);
    for(int k=0;k<3;k++){
        double X=cos(w)*U[k]+sin(w)*V[k],Y=-sin(w)*U[k]+cos(w)*V[k];
        double ro=A*((cE-e)*X+sc*sE*Y),vo=A*N*(-sE*X+sc*cE*Y)/(1.-e*cE);
        for(int j=0;j<3;j++){
            double f=j==0?mu[1]/gm:(j==1?-mu[0]/gm:0.),g=(j==2?1.:0.)-m3;
            s->r[3*j+k]=f*ri[k]+g*ro;
            s->v[3*j+k]=f*vi[k]+g*vo;
        }
    }
}
static inline void elements(const State *s, const double *mu, const int outer,double *a,double *e){
    double v2=0,r2=0,rv=0,gm=mu[0]+mu[1];
    for(int k=0;k<3;k++){
        double r=outer ? s->r[6+k]-(mu[0]*s->r[k]+mu[1]*s->r[k+3])/gm : s->r[k]-s->r[k+3];
        double v=outer ? s->v[6+k]-(mu[0]*s->v[k]+mu[1]*s->v[k+3])/gm : s->v[k]-s->v[k+3];
        r2+=r*r; v2+=v*v; rv+=r*v;
    }
    if(outer)gm+=mu[2];
    *a=1./(2./sqrt(r2)-v2/gm);
    *e=sqrt(fmax(0.,1.-(r2*v2-rv*rv)/(gm*(*a))));
}

static inline void emit(const State *s, const double *mu, const int j,
                        const double tau, const double light, State *z) {
    const int m=3*j+2;
    double h=(tau-s->r[m]/light)/(1.+s->v[m]/light);
    for (int step=0;step<4;step++){
        *z=*s;
        advance(z,mu,h);
        const double dh=(tau-h-z->r[m]/light)/(1.+z->v[m]/light);
        if(fabs(dh)<5.e-14)break;
        h+=dh;
    }
}
static inline void apparent(const State *s,const double *mu,
                            double tau,double light,double *R,double *V,double *A) {
    for(int j=0;j<2;j++){
        State z;
        emit(s,mu,j,tau,light,&z);
        double acc[9];
        force(z.r,mu,acc);
        const double factor=1./(1.+z.v[3*j+2]/light);
        for(int k=0;k<2;k++){
            int l=3*j+k;
            const double sign=(j==0)?1.:-1., v=z.v[l]*factor;
            R[k]+=sign*z.r[l];
            V[k]+=sign*v;
            A[k]+=sign*(acc[l]-v*acc[3*j+2]/light)*factor*factor;
        }
    }
}
static void store(const State *s,const double *mu,double t,const double *before,
                  double light,double *out){
    const double gm=mu[0]+mu[1];
    double now[4],R[2],V[2],A[2];
    conserve(s,mu,now);
    double tau=(mu[0]*s->r[2]+mu[1]*s->r[5])/(gm*light);
    for(int i=0;i<6;i++){
        for(int k=0;k<2;k++) R[k]=V[k]=A[k]=0.;
        apparent(s,mu,tau,light,R,V,A);
        const double u=R[0]*V[0]+R[1]*V[1];
        const double v=V[0]*V[0]+V[1]*V[1]+R[0]*A[0]+R[1]*A[1];
        tau-=u/v;
        if(fabs(u/v)<1.e-13)break;
    }
    out[0]=t+tau;
    out[1]=s->r[2]-s->r[5];
    out[3]=hypot(V[0],V[1]);
    out[2]=(R[0]*V[1]-R[1]*V[0])/out[3];
    out[4]=tau;
    out[5]=(mu[0]*s->r[2]+mu[1]*s->r[5])/gm;
    out[6]=(mu[0]*s->v[2]+mu[1]*s->v[5])/gm;
    elements(s,mu,0,out+7,out+8);
    out[9]=now[0]/before[0]-1.;
    double d=0,den=0;
    for(int j=1;j<=3;j++){ d+=square(now[j]-before[j]);den+=square(before[j]); }
    out[10]=sqrt(d/den);
    out[11]=s->r[8]-out[5];
    elements(s,mu,1,out+12,out+13);
}
int conjunctions(const double *p,const double *mu,double dt,int count,double light,double *out){
    State s,old;start(p,mu,&s);
    double before[4]; conserve(&s,mu,before);
    store(&s,mu,0.,before,light,out);
    if(count==1) return 1;
    const int steps=(int)(p[1]/fabs(dt)*count*.75+5.);
    int m=1;
    double g0=0.;
    for(int i=0;i<steps;i++){
        old=s;advance(&s,mu,dt);
        double g1=minimum(&s);
        if(i>0 && g0*dt<=0. && g1*dt>0.) {
            double h=dt*g0/(g0-g1);
            State x;
            for(int k=0;k<5;k++){
                x=old; advance(&x,mu,h);
                double z=minimum(&x)/derivative(&x,mu);
                if(fabs(z)<1.e-11)break;
                h-=z;
            }
            if(!(h/dt>-.01 && h/dt<1.01)) return -1;
            store(&x,mu,dt*i+h,before,light,out+14*m);
            if(!(out[14*m+1]*out[14*(m-1)+1]<0))return -2;
            if(++m==count)return count;
        }
        g0=g1;
    }
    return -3;
}
