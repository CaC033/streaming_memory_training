import torch, torch.nn as nn, torch.nn.functional as F, os
import torch.nn as nn
NL = 9
class Enc(nn.Module):
    def __init__(s, base_layer=8, d=4096, h=256):
        super().__init__(); s.b = base_layer; s.ln = nn.LayerNorm(d); s.w1 = nn.Linear(d, h); s.lw = nn.Parameter(torch.zeros(NL)); s.le = nn.Parameter(torch.zeros(NL, h)); s.w2 = nn.Linear(h, d)
    def forward(s, Z, mu):
        Zc = Z - mu; base = Zc[:, s.b]; base = base / base.norm(dim=-1, keepdim=True)
        hh = F.gelu(s.w1(s.ln(Zc)) + s.le); hh = (hh * s.lw.softmax(0)[None, :, None]).sum(1)
        return F.normalize(base + s.w2(hh), dim=-1)
class Scorer(nn.Module):
    def __init__(s, cond):
        super().__init__(); s.cond = cond; s.c = nn.Linear(4096, 64) if cond else None
        s.mlp = nn.Sequential(nn.Linear(256 + 2 + (64 if cond else 0), 256), nn.GELU(), nn.Linear(256, 1))
    def forward(s, proj, use_rank, use_log, lab=None):
        x = [proj, use_rank[:, None], use_log[:, None]]
        if s.cond: x += [s.c(lab)]
        return s.mlp(torch.cat(x, -1)).squeeze(-1)

os.makedirs('results/lab2_dummy', exist_ok=True)
fc, fq = Enc(), Enc()
for m in (fc, fq): nn.init.zeros_(m.w2.weight); nn.init.zeros_(m.w2.bias)
torch.save(dict(fc=fc.state_dict(), fq=fq.state_dict(), tau=0.5, mu=torch.zeros(9, 4096), muq=torch.zeros(9, 4096)), 'results/lab2_dummy/label.pt')
torch.save(Scorer(True).state_dict(), 'results/lab2_dummy/scorer_label.pt'); torch.save(Scorer(False).state_dict(), 'results/lab2_dummy/scorer_nolabel.pt'); print('dummy ok')
