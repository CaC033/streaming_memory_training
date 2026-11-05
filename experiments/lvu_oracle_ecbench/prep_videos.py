import urllib.request, struct, zlib, sys, json, os, subprocess, time
BASE="https://huggingface.co/datasets/AIWinter/LVBench/resolve/main/all_videos_split.zip.%03d"
PS=4698669056; LAST=721598004
def stream(off,n,bs=16<<20):
    while n>0:
        p=off//PS; o=off%PS; take=min(n,bs,(PS if p<13 else LAST)-o)
        for a in range(8):
            try:
                d=urllib.request.urlopen(urllib.request.Request(BASE%(p+1),headers={"Range":f"bytes={o}-{o+take-1}"}),timeout=180).read()
                if len(d)==take: break
            except Exception as e: print("retry",a,e,flush=True); time.sleep(5)
        assert len(d)==take; yield d; off+=take; n-=take
shard,nsh=int(sys.argv[1]),int(sys.argv[2])
ents=json.load(open("data/lvb_entries.json"))[shard::nsh]
os.makedirs("data/videos_raw",exist_ok=True); os.makedirs("data/videos_1fps",exist_ok=True)
for e in ents:
    key=os.path.basename(e["fn"]); raw=os.path.join("data/videos_raw",key); out1=os.path.join("data/videos_1fps",key)
    if os.path.exists(out1): print("skip",key,flush=True); continue
    if not os.path.exists(raw):
        t0=time.time(); hdr=b"".join(stream(e["lho"],30)); assert hdr[:4]==b"PK\x03\x04"
        fnl,exl=struct.unpack("<HH",hdr[26:30]); data_off=e["lho"]+30+fnl+exl
        dz=zlib.decompressobj(-15); crc=0; nb=0
        with open(raw+".part","wb") as f:
            for ch in stream(data_off,e["cs"]):
                u=dz.decompress(ch); f.write(u); crc=zlib.crc32(u,crc); nb+=len(u)
            u=dz.flush(); f.write(u); crc=zlib.crc32(u,crc); nb+=len(u)
        ok=(crc==e["crc"] and nb==e["us"]); print("extract",key,nb,ok,"%.0fs"%(time.time()-t0),flush=True)
        if not ok: continue
        os.replace(raw+".part",raw)
    t0=time.time()
    r=subprocess.run(["ffmpeg","-y","-loglevel","error","-i",raw,"-vf","fps=1,scale=448:-2","-an","-c:v","libx264","-preset","veryfast","-crf","23",out1+".tmp.mp4"])
    if r.returncode==0: os.replace(out1+".tmp.mp4",out1); print("transcode",key,"%.0fs"%(time.time()-t0),flush=True)
    else: print("FFMPEG_FAIL",key,flush=True)
print("SHARD_DONE",shard,flush=True)

