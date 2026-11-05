import requests, json, sys, os, time
OB="https://huggingface.co/datasets/JoeLeelyf/OVO-Bench/resolve/main/chunked_videos.tar.part%s"
suf=[f"a{c}" for c in "abcdefghijklmno"]; PSZ=10737418240; LASTSZ=2953297920; TOT=PSZ*14+LASTSZ
S=requests.Session(); final={}
def url(p):
    if p not in final or time.time()-final[p][1]>1800:
        r=S.head(OB%suf[p],allow_redirects=True,timeout=60); final[p]=(r.url,time.time())
    return final[p][0]
def get(off,n):
    out=b''
    while n>0:
        p=off//PSZ; o=off%PSZ; take=min(n,(PSZ if p<14 else LASTSZ)-o,64<<20)
        for a in range(6):
            try:
                r=S.get(url(p),headers={"Range":f"bytes={o}-{o+take-1}"},timeout=120); d=r.content
                if len(d)==take: break
                final.pop(p,None)
            except Exception as e: print("retry",a,e,flush=True); final.pop(p,None)
        assert len(d)==take; out+=d; off+=take; n-=take
    return out
want=set(f"{w}.mp4" for w in sys.argv[1].split(",")); outdir=sys.argv[2]; os.makedirs(outdir,exist_ok=True)
have={w for w in want if os.path.exists(os.path.join(outdir,w))}
off=0; k=0; t0=time.time()
while off<TOT and not want<=have:
    h=get(off,512)
    if h==b"\0"*512: break
    name=os.path.basename(h[0:100].rstrip(b"\0").decode()); size=int(h[124:136].rstrip(b"\0 ").decode() or "0",8)
    k+=1
    if k%100==0: print("hdr",k,name,round(off/1e9,1),"GB",round(time.time()-t0),"s",len(have),"/",len(want),flush=True)
    if name in want and name not in have:
        dst=os.path.join(outdir,name)
        with open(dst+".part","wb") as f:
            p=0
            while p<size:
                n=min(64<<20,size-p); f.write(get(off+512+p,n)); p+=n
        os.replace(dst+".part",dst); have.add(name); print("got",name,size,flush=True)
    off+=512+((size+511)//512)*512
print("DONE",len(have),"/",len(want),"missing",sorted(want-have)[:20],flush=True)
