/* sel33c C jumps: state at absolute position p = 33q + r.  X_q = X0 + q*Cbig mod 2^1056 (33 x 32-bit limbs). */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#define L 33
static uint32_t X0[L], CB[L]; static int KR[L]; static uint64_t sm;
static uint64_t sm64(void){uint64_t z=(sm+=0x9E3779B97F4A7C15ULL);z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;return z^(z>>31);}
static inline uint32_t rl(uint32_t v,int k){return k?(v<<k)|(v>>(32-k)):v;}
/* A = X0 + q*Cbig, q given as nq 32-bit limbs (nq = 2 for any 64-bit q, up to 33 for any distance) */
static void xq(uint32_t *A, const uint32_t *q, int nq){
    uint64_t T[L]={0};
    for(int i=0;i<nq;i++){ uint64_t c=0; if(!q[i]) continue;
        for(int j=0;i+j<L;j++){ uint64_t t=(uint64_t)q[i]*CB[j]+(T[i+j]&0xFFFFFFFFu)+c; T[i+j]=t&0xFFFFFFFFu; c=t>>32; } }
    uint64_t c=0; for(int j=0;j<L;j++){ uint64_t t=T[j]+X0[j]+c; A[j]=(uint32_t)t; c=t>>32; }
}
typedef struct { uint32_t W[L]; unsigned k; uint32_t cy; } st_t;
static void jump_to(st_t *s, const uint32_t *q, int nq, unsigned r){   /* position 33*q + r */
    uint32_t A[L]; xq(A,q,nq); uint64_t c=0;
    for(int j=0;j<L;j++){ uint64_t t=(uint64_t)A[j]+CB[j]+c; s->W[j]= j<(int)r ? (uint32_t)t : A[j]; c=t>>32; if(j+1==(int)r) s->cy=(uint32_t)c; }
    if(!r) s->cy=0; s->k=r;
}
static uint32_t next(st_t *s){ unsigned k=s->k; uint32_t sel=s->W[k],x=0;
    for(int j=0,b=0;j<L;j++){ if(j==(int)k) continue; if(sel>>b++&1) x^=rl(s->W[j],KR[j]); }
    uint64_t t=(uint64_t)s->W[k]+CB[k]+s->cy; s->W[k]=(uint32_t)t; s->cy= k==32?0:(uint32_t)(t>>32); s->k= k==32?0:k+1; return x; }
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
int main(int argc,char**argv){
    sm=argc>1?strtoull(argv[1],0,0):0x1234567ULL;
    for(int i=0;i<L;i++){X0[i]=(uint32_t)sm64();CB[i]=(uint32_t)sm64()|1u;KR[i]=(5+7*i)&31;}
    st_t a,b; uint32_t z[2]={0,0}; jump_to(&a,z,2,0); int bad=0,probes=0;
    for(uint64_t i=0;i<3000000;i++){ if(i%49999==0){ uint32_t q[2]={(uint32_t)(i/33),(uint32_t)((i/33)>>32)}; jump_to(&b,q,2,i%33); st_t c=a;
            for(int t=0;t<40;t++) if(next(&c)!=next(&b)) bad++; probes++; } next(&a); }
    printf("C jump == stepping (%d probes x 40 outputs): %s\n",probes,bad?"MISMATCH":"OK");
    volatile uint32_t sink=0; uint32_t q[L]; int N=1000000; double t0=now();
    for(int i=0;i<N;i++){ uint64_t d=0x9E3779B97F4A7C15ULL*(i+1); q[0]=(uint32_t)d; q[1]=(uint32_t)(d>>32); jump_to(&b,q,2,i%33); sink^=b.W[i%33]; }
    printf("jump, any 64-bit distance:       %8.1f ns\n",(now()-t0)*1e9/N);
    N=100000; t0=now();
    for(int i=0;i<N;i++){ for(int j=0;j<L;j++) q[j]=(uint32_t)sm64(); jump_to(&b,q,L,i%33); sink^=b.W[i%33]; }
    printf("jump, any distance (1056-bit):   %8.1f ns\n",(now()-t0)*1e9/N);
    return 0;
}
