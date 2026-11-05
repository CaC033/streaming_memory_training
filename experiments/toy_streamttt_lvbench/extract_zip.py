import urllib.request, struct, zlib, sys, json, os
BASE="https://huggingface.co/datasets/AIWinter/LVBench/resolve/main/all_videos_split.zip.%03d"
PS=4698669056; LAST=721598004
def stream(off,n,bs=8<<20):
    while n>0:
        p=off//PS; o=off%PS; take=min(n,bs,(PS if p<13 else LAST)-o)
        for a in range(5):
            try:
                d=urllib.request.urlopen(urllib.request.Request(BASE%(p+1),headers={"Range":f"bytes={o}-{o+take-1}"}),timeout=120).read(); break
            except Exception as e: print("retry",a,e,flush=True)
        assert len(d)==take; yield d; off+=take; n-=take
ents=json.loads(sys.argv[1])
for e in ents:
    hdr=b''.join(stream(e['lho'],30)); assert hdr[:4]==b'PK\x03\x04'
    fnl,exl=struct.unpack('<HH',hdr[26:30]); data_off=e['lho']+30+fnl+exl
    out=os.path.join(sys.argv[2],os.path.basename(e['fn'])); dz=zlib.decompressobj(-15); crc=0; nb=0
    with open(out+'.part','wb') as f:
        for ch in stream(data_off,e['cs']):
            u=dz.decompress(ch); f.write(u); crc=zlib.crc32(u,crc); nb+=len(u)
        u=dz.flush(); f.write(u); crc=zlib.crc32(u,crc); nb+=len(u)
    ok = (crc==e['crc'] and nb==e['us']); print(out, nb, ok, flush=True)
    if ok: os.replace(out+'.part',out)

