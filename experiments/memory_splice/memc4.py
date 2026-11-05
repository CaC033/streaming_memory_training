"""Combined design: per-segment bounded memory units built the Option C way (learned queries weight hidden states, then the model's own
k_proj / k_norm / RoPE / v_proj), merged EXACTLY (per-query online-softmax accumulator: a merged unit = the compressor applied to all hidden states of the segment)
instead of averaging, a cap of K units (when full: merge the most similar pair, or the adjacent pair for fixed-time units), plus a bounded
raw-KV detail store (later-use selection) whose budget is balanced across segments."""
import zlib
from memc3 import *

class Writer4(Writer2):
    def __init__(self, m=16, r=256, K=4, route='cosine', merge='exact', span=2):
        super().__init__(m=m, r=r, K=K, route='cosine')          # tau / bnew frozen (fixed cosine threshold); Wr still trained
        self.route4, self.merge, self.span = route, merge, span
        self.b_old = nn.Parameter(torch.tensor(0.0)); self.uid = 0
        self.kgate = nn.Parameter(torch.ones(len(FULL)))       # learned key gain for memory tokens (attention temperature; flash attention has no additive bias)
    def scalars(self): return [self.vgate, self.b_old, self.kgate]
    def kv(self, bank):
        items = bank['items']
        if not items: return None
        out = []
        for i, li in enumerate(FULL):
            T = torch.cat([it['tok'][i] for it in items], 0).to(torch.bfloat16); attn = lm.layers[li].self_attn; N = T.shape[0]
            k = attn.k_norm(attn.k_proj(T).view(N, -1, attn.head_dim)).transpose(0, 1)[None]
            v = (attn.v_proj(T).view(N, -1, attn.head_dim).transpose(0, 1)[None] * self.vgate[i]).to(torch.bfloat16)
            pos = torch.tensor([it['pos'] for it in items for _ in range(it['tok'].shape[1])], device=DEV).view(1, 1, -1).expand(3, 1, -1)
            cos, sin = lm.rotary_emb(T[None], pos); _, k = apply_rotary_pos_emb(k, k, cos, sin)
            out.append(((k * self.kgate[i]).to(torch.bfloat16), v))
        return out
    def compress_acc(self, H):
        """Per query: softmax-weighted mean p of the chunk's hidden states and log-normaliser z (online-softmax accumulator)."""
        ps, zs = [], []
        for i, li in enumerate(FULL):
            h = H[li].float(); sc = self.Q[i] @ (h @ self.Wk[i]).T / math.sqrt(self.r)
            zs.append(torch.logsumexp(sc, -1)); ps.append(torch.softmax(sc, -1) @ h)
        return torch.stack(ps), torch.stack(zs)
    def adapt(self, p): return torch.stack([p[i] + (p[i] @ self.down[i]) @ self.up[i] for i in range(len(FULL))])
    @staticmethod
    def combine(p1, z1, p2, z2):
        """Exact merge: equals the compressor applied to the union of both token sets."""
        z = torch.logaddexp(z1, z2); return torch.exp(z1 - z)[..., None] * p1 + torch.exp(z2 - z)[..., None] * p2, z
    def _merge_into(self, it, p, z, c, w):
        old = it['tok']
        if self.merge == 'exact':
            it['p'], it['z'] = self.combine(it['p'], it['z'], p, z); new = self.adapt(it['p'])
        else: new = old + self.gate(old, c) * (c - old)
        it['tok'] = old + w * (new - old); it['count'] += 1
    def _merge_pair(self, items, i, j, bank):
        a, b = items[i], items[j]
        if self.merge == 'exact':
            a['p'], a['z'] = self.combine(a['p'], a['z'], b['p'], b['z']); tok = self.adapt(a['p'])
        else: tok = (a['tok'] * a['count'] + b['tok'] * b['count']) / (a['count'] + b['count'])
        a.update(tok=tok, count=a['count'] + b['count'], pos=max(a['pos'], b['pos']), last=max(a['last'], b['last']))
        bank.setdefault('relabel', []).append((b['uid'], a['uid'])); items.pop(j)
    def write(self, bank, H, pos, step, stats=None):
        p, z = self.compress_acc(H); c = self.adapt(p); self.update_mu(c); items = bank['items']; log = (lambda a: stats.append(a)) if stats is not None else (lambda a: None)
        if self.route4 == 'bound': return self._write_bound(bank, H, p, z, c, pos, step, log)
        def new_item(tok):
            self.uid += 1; return dict(tok=tok, p=p, z=z, pos=pos, last=step, made=step, count=1, uid=self.uid)
        if not items: items.append(new_item(c)); log('new'); return items[-1]['uid']
        n = len(items); w_new = 1.0
        if self.route4 == 'single': j, w = 0, 1.0
        elif self.route4 == 'time': j, w = (n - 1, 1.0) if items[-1]['count'] < self.span else (n, 1.0)
        else:
            kc = self.key(c); f1 = torch.stack([self.key(it['tok']) for it in items]) @ kc
            y, j = self._st(torch.cat([self.tau * f1, self.bnew[None]]), False); w = y[j] if j < n else None; w_new = y[n] if j == n else 1.0
        if j < n:
            it = items[j]; self._merge_into(it, p, z, c, w); it['pos'] = pos; it['last'] = step; log('merge'); return it['uid']
        if n >= self.K:
            if self.route4 == 'time':
                cnt = [items[i]['count'] + items[i + 1]['count'] for i in range(n - 1)]; i = int(np.argmin(cnt)); self._merge_pair(items, i, i + 1, bank)
            else:
                with torch.no_grad():
                    Kk = torch.stack([self.key(it['tok']) for it in items]); Sm = Kk @ Kk.T; Sm.fill_diagonal_(-9)
                    i, jj = divmod(int(Sm.argmax()), n); i, jj = min(i, jj), max(i, jj)
                self._merge_pair(items, i, jj, bank)
            log('pair-merge')
        items.append(new_item(c * w_new)); log('new'); return items[-1]['uid']

    def _write_bound(self, bank, H, p, z, c, pos, step, log, layer=23, delta=0.08):
        """Fixed 16 s chunks, semantic merging that keeps units contiguous: a chunk joins the latest unit unless the change from the previous chunk
        (1 - cosine of mean visual states at the layer-23 input) exceeds delta; at capacity the most similar ADJACENT pair is merged (features centred
        by the running stream mean). Revisits are never merged across time."""
        items = bank['items']; f = H[layer].float().mean(0).detach(); prev = bank.get('prevf'); bank['prevf'] = f
        bank['n'] = bank.get('n', 0) + 1; bank['mu'] = f.clone() if bank.get('mu') is None else bank['mu'] + (f - bank['mu']) / bank['n']
        def new_item():
            self.uid += 1; return dict(tok=c, p=p, z=z, pos=pos, last=step, made=step, count=1, uid=self.uid, fs=f.clone())
        if not items: items.append(new_item()); log('new'); return items[-1]['uid']
        if prev is not None and 1 - float(F.cosine_similarity(prev, f, dim=0)) <= delta:
            it = items[-1]; self._merge_into(it, p, z, c, 1.0); it['fs'] = it['fs'] + f; it['pos'] = pos; it['last'] = step; log('merge'); return it['uid']
        if len(items) >= self.K:
            R = torch.stack([F.normalize(it['fs'] / it['count'] - bank['mu'], dim=0) for it in items]); i = int(torch.argmax((R[:-1] * R[1:]).sum(-1)))
            fs = items[i]['fs'] + items[i + 1]['fs']; self._merge_pair(items, i, i + 1, bank); items[i]['fs'] = fs; log('pair-merge')
        items.append(new_item()); log('new'); return items[-1]['uid']

def all_ev_chunks(s, chunk=16):
    """Chunks overlapping ANY evidence segment (S['ev_chunks'] only covers the last evidence segment). Frame counting as in memc.decode_sample."""
    T0, iv = 0, []
    for seg in s['segments']:
        n = len(np.arange(seg['start'] + 0.5, seg['end'], 1.0))
        if n == 0: continue
        if seg['role'] == 'evidence': iv.append((T0, T0 + n))
        T0 += n
    nch = (T0 + chunk - 1) // chunk
    return sorted({k for k in range(nch) for a, b in iv if a < min(T0, k * chunk + chunk) and k * chunk < b})

def load_tiled(writer, sd, noise=0.02):
    """Load a checkpoint trained with fewer queries: tile its learned queries to writer.m, with small noise so copies can diverge."""
    sd = dict(sd); Q = sd.get('Q')
    if Q is not None and Q.shape[1] != writer.m:
        g = torch.Generator().manual_seed(1); reps = -(-writer.m // Q.shape[1])
        Qt = Q.repeat(1, reps, 1)[:, :writer.m].clone(); Qt[:, Q.shape[1]:] += noise * torch.randn(Qt[:, Q.shape[1]:].shape, generator=g) * Q.std()
        sd['Q'] = Qt
    return writer.load_state_dict(sd, strict=False)

def kv_with_pos(writer, items, poss):
    if not items or not poss: return None
    return writer.kv(dict(items=[dict(it, pos=poss[min(i, len(poss) - 1)]) for i, it in enumerate(items)]))

class RawStore:
    """Bounded raw-KV detail store. Each token carries a later-use score and a label (segment uid, or chunk id for time balancing).
    Over the cap: water-filling quota per label (keep each label's top-q), leftover slots go to the highest remaining scores."""
    def __init__(self, cap, mode): self.cap, self.mode = cap, mode; self.K = None
    def add(self, K, V, s, lab, chunk=-1):
        lab_t = torch.full((len(s),), int(lab), device=DEV, dtype=torch.long); ch_t = torch.full((len(s),), int(chunk), device=DEV, dtype=torch.long); s = s.float()
        if self.K is None: self.K, self.V, self.s, self.u, self.ch = list(K), list(V), s, lab_t, ch_t
        else:
            self.K = [torch.cat([a, b], 2) for a, b in zip(self.K, K)]; self.V = [torch.cat([a, b], 2) for a, b in zip(self.V, V)]
            self.s = torch.cat([self.s, s]); self.u = torch.cat([self.u, lab_t]); self.ch = torch.cat([self.ch, ch_t])
        self.prune()
    def kv_without(self, chunks):
        """Raw KV with the tokens of the given source chunks removed (simulates lost details of those chunks)."""
        if self.K is None: return None
        m = torch.ones(len(self.s), dtype=torch.bool, device=DEV)
        for c in chunks: m &= self.ch != int(c)
        idx = m.nonzero().squeeze(1)
        if len(idx) == 0: return None
        return [(k[:, :, idx], v[:, :, idx]) for k, v in zip(self.K, self.V)]
    def n_from(self, chunks):
        return 0 if self.K is None else int(sum(int((self.ch == int(c)).sum()) for c in chunks))
    def relabel(self, a, b):
        if self.K is not None: self.u[self.u == a] = b
    def prune(self):
        N = len(self.s)
        if N <= self.cap: return
        labs, cnt = self.u.unique(return_counts=True); lo, hi = 0, int(cnt.max())
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if int(torch.clamp(cnt, max=mid).sum()) <= self.cap: lo = mid
            else: hi = mid - 1
        keep = torch.zeros(N, dtype=torch.bool, device=DEV)
        for lb in labs.tolist():
            idx = (self.u == lb).nonzero().squeeze(1)
            if lo > 0: keep[idx[self.s[idx].topk(min(lo, len(idx))).indices]] = True
        rem = self.cap - int(keep.sum())
        if rem > 0:
            sc = self.s.clone(); sc[keep] = -1e30; keep[sc.topk(rem).indices] = True
        idx = keep.nonzero().squeeze(1)
        self.K = [k[:, :, idx] for k in self.K]; self.V = [v[:, :, idx] for v in self.V]; self.s = self.s[idx]; self.u = self.u[idx]; self.ch = self.ch[idx]
    def kv(self): return None if self.K is None else list(zip(self.K, self.V))

def catkv(parts):
    parts = [p for p in parts if p is not None]
    if not parts: return None
    return [(torch.cat([p[i][0] for p in parts], 2), torch.cat([p[i][1] for p in parts], 2)) for i in range(len(FULL))]
def _att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def seed_of(qid): torch.manual_seed(zlib.crc32(str(qid).encode()) % (2 ** 31))

def stream4(S, writer, W, stores, asks=(), on_ask=None, full=True, stats=None, cand=0.10):
    """Bounded window W + memory units (visible to later chunks) + raw detail stores (used at answer time)."""
    P = S['P']; nC = len(S['spans'])
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0) if full else None
    bank = dict(items=[]); win = []; Hs = {}; mem = None; use = {}
    for k in range(nC):
        a_, b_ = S['spans'][k]
        if full: cA = fwd(S, a_, b_, cA, [k])
        n = set_mem(cache, detach_mem(mem)); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; strip_mem(cache, n); H = CAP['H']; Hs[k] = H
        win.append((k, b_ - a_)); off = P; pos_in = {}
        for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
        with torch.no_grad():
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + _att(queries(H, li, S['pos'][:, :, a_:b_], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
        keep = keep_recent(win, W)
        if len(keep) < len(win):
            gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]; pend = []
            for kk in gone:
                o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); tp = u.topk(max(1, round(cand * (o1 - o0))))
                idx = tp.indices + o0
                pend.append((kk, [cache.layers[li].keys[:, :, idx].clone() for li in FULL], [cache.layers[li].values[:, :, idx].clone() for li in FULL], tp.values))
            apply_keep(cache, win, keep, P); win = keep
            for kk, Kr, Vr, sv in pend:
                uid = writer.write(bank, Hs.pop(kk), maxpos(S, kk), k, stats)
                for a, b in bank.pop('relabel', []):
                    for st in stores.values():
                        if st.mode == 'seg': st.relabel(a, b)
                for st in stores.values(): st.add(Kr, Vr, sv, uid if st.mode == 'seg' else kk, kk)
            mem = writer.kv(bank)
        if on_ask is not None and k in asks: on_ask(k, cache, cA, bank, mem, stores)
    return cache, cA, bank, mem
