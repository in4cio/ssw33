# sel33c model: 33 limbs of a 1056-bit integer X; one cycle = X += Cbig (mod 2^1056); step k outputs, then limb k updated.
import sys
M64=(1<<64)-1; L=33; MOD=1<<(32*L)
def sm64gen(x):
    while True:
        x=(x+0x9E3779B97F4A7C15)&M64; z=x
        z=((z^(z>>30))*0xBF58476D1CE4E5B9)&M64; z=((z^(z>>27))*0x94D049BB133111EB)&M64
        yield z^(z>>31)
def setup(sd):
    g=sm64gen(sd); W=[];C=[]
    for i in range(L): W.append(next(g)&0xFFFFFFFF); C.append((next(g)&0xFFFFFFFF)|1)
    return sum(w<<(32*i) for i,w in enumerate(W)), sum(c<<(32*i) for i,c in enumerate(C))
KT=[[(5+7*j+9*((r+j)%33))%32 for j in range(L)] for r in range(L)]
rl=lambda v,k:((v<<k)|(v>>(32-k)))&0xFFFFFFFF if k else v
limbs=lambda X:[(X>>(32*j))&0xFFFFFFFF for j in range(L)]
def state_at(X0,Cb,p):                 # O(1) big-int jump to absolute position p
    q,r=divmod(p,L); A=limbs((X0+q*Cb)%MOD); B=limbs((X0+(q+1)*Cb)%MOD)
    return [B[j] if j<r else A[j] for j in range(L)], r
def outputs(W,k,n):                    # step from a given state, sequential limb-wise carry
    W=W[:]; out=[]; cy=0
    # carry into limb k at mid-cycle: carry out of limb k-1 in the addition that produced limbs 0..k-1
    # recomputed here from scratch by the caller's state is not possible, so callers start at state_at() which
    # supplies it via cy_in() below
    raise NotImplementedError
def gen(X0,Cb,p,n):                    # n outputs starting at absolute position p
    q,r=divmod(p,L); A=(X0+q*Cb)%MOD; Bn=(A+Cb)%MOD
    out=[]
    while len(out)<n:
        Wa=limbs(A); Wb=limbs(Bn)
        for k in range(r,L):
            W=[Wb[j] if j<k else Wa[j] for j in range(L)]
            s=W[k] or 0xFFFFFFFF; x=0; b=0
            for j in range(L):
                if j==k: continue
                if (s>>b)&1: x^=rl(W[j],KT[k][j])
                b+=1
            out.append(x)
            if len(out)==n: break
        r=0; A=Bn; Bn=(A+Cb)%MOD
    return out
if __name__=="__main__":
    sd=int(sys.argv[1],0)
    X0,Cb=setup(sd)
    ref=[int(l) for l in open(sys.argv[2])]
    print("python == C stream (first 40):", gen(X0,Cb,0,40)==ref)
    # jump == stepping
    s=gen(X0,Cb,0,3000); ok=all(gen(X0,Cb,p,25)==s[p:p+25] for p in (1,32,33,34,500,1111,2970))
    print("jump == stepping (7 positions, incl. mid-cycle):", ok)
    P=L<<(32*L)
    for name,d in [("P = 33*2^1056",P),("P/2",P//2),("P/3",P//3),("P/11",P//11),("old period 33*2^32",33<<32)]:
        st=987654321; a=gen(X0,Cb,st,2000); b=gen(X0,Cb,st+d,2000)
        print(f"offset {name:<20}: {sum(x==y for x,y in zip(a,b))}/2000 equal")
