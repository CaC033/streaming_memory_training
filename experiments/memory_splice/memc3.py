from memc import *
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as _rope
class Writer3(nn.Module):
    """Items are fast weights stored as sufficient statistics (G = sum k k^T, C = sum v k^T, per full-attention layer);
    W = C (G + lam I)^-1. Routing: posterior over items + 'new' with reconstruction error as likelihood and count/recency prior."""
    def __init__(self, K=4, r=256, m=16, lam=0.01):
        super().__init__(); d = model.config.text_config.hidden_size; nL = len(FULL); self.K, self.r, self.m, self.lam = K, r, m, lam
        g = torch.Generator().manual_seed(0)
        self.Wk = nn.Parameter(torch.randn(nL, d, r, generator=g) / math.sqrt(d)); self.Wv = nn.Parameter(torch.randn(nL, d, r, generator=g) / math.sqrt(d))
        self.P = nn.Parameter(F.normalize(torch.randn(nL, m, r, generator=g), dim=-1)); self.up = nn.Parameter(torch.randn(nL, r, d, generator=g) / math.sqrt(r))
        self.vgate = nn.Parameter(torch.ones(nL))
        self.logsig = nn.Parameter(torch.tensor(math.log(0.02))); self.logalpha = nn.Parameter(torch.tensor(0.0)); self.wage = nn.Parameter(torch.tensor(0.0))
    def scalars(self): return [self.vgate, self.logsig, self.logalpha, self.wage]
    def kvproj(self, H):
        Ks, Vs = [], []
        for i, li in enumerate(FULL):
            h = H[li].float(); Ks.append(F.normalize(h @ self.Wk[i], dim=-1)); Vs.append(h @ self.Wv[i])
        return torch.stack(Ks), torch.stack(Vs)          # (nL, T, r)
    def W(self, it):
        I = torch.eye(self.r, device=DEV)
        return torch.linalg.solve(it['G'] + self.lam * I, it['C'].transpose(1, 2)).transpose(1, 2)   # (nL, r, r): v ~ W k
    def write(self, bank, H, pos, step, stats=None, info=None):
        Kx, Vx = self.kvproj(H); T = Kx.shape[1]
        Gb = Kx.transpose(1, 2) @ Kx / T; Cb = Vx.transpose(1, 2) @ Kx / T; vn = (Vx ** 2).sum((1, 2))
        items = bank['items']; log = (lambda a: stats.append(a)) if stats is not None else (lambda a: None)
        new = lambda w: dict(G=w * Gb, C=w * Cb, n=1.0, last=step, pos=pos)
        err_of = lambda it: (((Vx - Kx @ self.W(it).transpose(1, 2)) ** 2).sum((1, 2)) / vn).mean()
        bg = bank.get('bg')
        if bg is None: bank['bg'] = dict(G=Gb.detach().clone(), C=Cb.detach().clone())
        else: bank['bg'] = dict(G=bg['G'] + Gb.detach(), C=bg['C'] + Cb.detach())
        if not items: items.append(new(torch.ones((), device=DEV))); log('new'); return
        e_bg = err_of(bg).detach()                          # background fast weight: absorbs every segment, used as the 'new cause' reference
        e = torch.stack([err_of(it) for it in items]) - e_bg
        cnt = torch.tensor([it['n'] for it in items], device=DEV); age = torch.tensor([float(step - it['last']) for it in items], device=DEV)
        sig = self.logsig.exp(); prior = torch.log(cnt) + self.wage * torch.log1p(age)
        lg = torch.cat([prior - e / sig, self.logalpha[None]]); r = torch.softmax(lg, 0); j = int(lg.argmax())
        if info is not None: info.append(dict(err=e.detach().cpu().tolist(), e_bg=float(e_bg), r=r.detach().cpu().tolist(), choice=j))
        for i, it in enumerate(items):                       # soft delta write into every existing item, weighted by its posterior
            it['G'] = it['G'] + r[i] * Gb; it['C'] = it['C'] + r[i] * Cb; it['n'] = it['n'] + float(r[i])
            if i == j: it['last'] = step; it['pos'] = pos
        if j == len(items):
            if len(items) < self.K: items.append(new(r[-1] / r[-1].detach())); log('new')
            else:
                v = int(torch.argmin(prior)); old = items[v]
                items[v] = dict(G=(1 - r[-1]) * old['G'] + r[-1] * Gb, C=(1 - r[-1]) * old['C'] + r[-1] * Cb, n=1.0, last=step, pos=pos); log('replace')
        else: log('merge')
    def kv(self, bank):
        items = bank['items']
        if not items: return None
        out = []
        Ws = [self.W(it) for it in items]
        for i, li in enumerate(FULL):
            T = torch.cat([(W[i] @ self.P[i].T).T @ self.up[i] for W in Ws], 0).to(torch.bfloat16)      # (n*m, d)
            attn = lm.layers[li].self_attn; N = T.shape[0]
            k = attn.k_norm(attn.k_proj(T).view(N, -1, attn.head_dim)).transpose(0, 1)[None]
            v = (attn.v_proj(T).view(N, -1, attn.head_dim).transpose(0, 1)[None] * self.vgate[i]).to(torch.bfloat16)
            pos = torch.tensor([it['pos'] for it in items for _ in range(self.m)], device=DEV).view(1, 1, -1).expand(3, 1, -1)
            cos, sin = lm.rotary_emb(T[None], pos); _, k = _rope(k, k, cos, sin)
            out.append((k.to(torch.bfloat16), v))
        return out
def queries(H, li, pos_ids, n=64):
    """q for n random tokens of the current chunk at full-attention layer li (post q_norm and RoPE)."""
    attn = lm.layers[li].self_attn; h = H[li]; L = h.shape[0]; sel = torch.randperm(L, device=DEV)[:n]
    q, _ = torch.chunk(attn.q_proj(h[sel]).view(len(sel), -1, attn.head_dim * 2), 2, dim=-1)
    q = attn.q_norm(q).transpose(0, 1)[None]
    cos, sin = lm.rotary_emb(h[None, sel], pos_ids[:, :, sel]); q, _ = _rope(q, q, cos, sin)
    return q
def attn_out(q, K, V):
    rep = q.shape[1] // K.shape[1]; K = K.repeat_interleave(rep, 1); V = V.repeat_interleave(rep, 1)
    a = torch.softmax((q.float() @ K.float().transpose(-1, -2)) / math.sqrt(q.shape[-1]), -1); return a @ V.float()
def stream3(S, writer, W, stats=None, info=None, full=False, rec=True, rec_steps=2, on_chunk=None):
    P = S['P']; nC = len(S['spans'])
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0) if full else None
    bank = dict(items=[]); win = []; Hs = {}; mem = None; evkv = {li: [] for li in FULL}; since = 99; rl = []
    for k in range(nC):
        a, b = S['spans'][k]
        if full: cA = fwd(S, a, b, cA, [k])
        n = set_mem(cache, detach_mem(mem)); CAP['on'] = writer is not None; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; strip_mem(cache, n)
        H = CAP['H']
        if writer is not None and rec and mem is not None and since < rec_steps and torch.is_grad_enabled():
            loss = 0.0
            for i, li in enumerate(FULL):
                q = queries(H, li, S['pos'][:, :, a:b]); Ke = torch.cat([x[0] for x in evkv[li]], 2); Ve = torch.cat([x[1] for x in evkv[li]], 2)
                t = attn_out(q, Ke, Ve); s_ = attn_out(q, mem[i][0], mem[i][1])
                loss = loss + ((s_ - t) ** 2).sum() / (t ** 2).sum().clamp_min(1e-6)
            rl.append(loss / len(FULL))
        since += 1
        if writer is not None: Hs[k] = H
        win.append((k, b - a)); keep = keep_recent(win, W)
        if len(keep) < len(win):
            gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]
            if writer is not None:
                off = P
                for kk, nn_ in win:
                    if kk in gone:
                        for li in FULL: evkv[li].append((cache.layers[li].keys[:, :, off:off + nn_].detach(), cache.layers[li].values[:, :, off:off + nn_].detach()))
                    off += nn_
            apply_keep(cache, win, keep, P); win = keep
            if writer is not None:
                for kk in gone: writer.write(bank, Hs.pop(kk), maxpos(S, kk), k, stats, info)
                mem = writer.kv(bank); since = 0
        if on_chunk is not None: on_chunk(k, cache, cA, bank, mem, win)
    return cache, cA, bank, mem, win, c0, rl
