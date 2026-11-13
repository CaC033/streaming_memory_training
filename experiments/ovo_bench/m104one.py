"""ovo-104 one-pass stream for projector training (only the training-method-independent part).
stream_once: run the B1-like stream (segment budget carved, as training/evaluation) ONE time; at every segment end take a real copy (CPU) of the
full cache of the full-attention layers (prompt prefix + detail store + recent window) and of all DeltaNet / conv states. The stream itself
does not depend on the projector (writes are cut out right after they are made, verified bitwise in ovo-104 smokes), so these snapshots stay
valid after any projector update. Returns the masked read cache (prefix + recent window, DeltaNet stream-end state) as well.
write_all: from the snapshots, write every needed segment's 10 tokens (<|vision_start|> + 8 soft + <|vision_end|>) with or without grad,
in time order (each write sees only its own snapshot, so the order does not change the result) -> per-segment KV of the full layers."""
from m104lib import *
@torch.no_grad()
def stream_once(o, pairs, seed, snap_all=True, need=None):
    Bc = build_inp_pairs(pairs); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1)
    t0 = time.time(); VCc = vision_all(S); tv = time.time() - t0
    z = np.load(f"{TD4}/{o['stream']}.npz"); kends = [int(k) for k in z['kend']]; nT = len(kends)
    SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    SNAP, TPOS = {}, {}
    def hook(k, cache):
        if k not in SIDE_AT: return
        ts_ = [t for t in SIDE_AT[k] if snap_all or t in need]
        if not ts_: return
        sn = dict(kv={li: (cache.layers[li].keys.to('cpu', copy=True), cache.layers[li].values.to('cpu', copy=True)) for li in FULL},
                  lin={i: (r.to('cpu', copy=True), cv.to('cpu', copy=True)) for i, (r, cv) in lin_states(cache).items()})
        for t in ts_: SNAP[t] = sn; TPOS[t] = maxpos(S, k) + 1
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    t0 = time.time(); cache, lay, st = stream100(S, seed, VCc, nsched, nsec, hook=hook); ts = time.time() - t0
    MK = masked_kv(cache, lay); set_kv(cache, MK); del VCc
    nb = sum(x.numel() * x.element_size() for sn in {id(v): v for v in SNAP.values()}.values() for kv in sn['kv'].values() for x in kv) + \
         sum(x.numel() * x.element_size() for sn in {id(v): v for v in SNAP.values()}.values() for rc in sn['lin'].values() for x in rc)
    return dict(S=S, P=P, mp=mp, cache=cache, lay=lay, SNAP=SNAP, TPOS=TPOS, nT=nT, W=torch.from_numpy(z['tile'].astype(np.float32)).to(DEV),
                info=dict(sec_vision=round(tv, 1), sec_stream=round(ts, 1), snap_GB=round(nb / 1e9, 2), nsnap=len(SNAP), budget=st['over_base_max']))
def write_all(R1, soft, tiles, grad=True):
    """KV of the 10 written tokens of each segment in tiles, from its snapshot; returns {li: (len(tiles), NKV, 10, d)} K and V dicts."""
    S = R1['S']; tmpl = fwd(S, 0, R1['P'], None); Ks = {li: [] for li in FULL}; Vs = {li: [] for li in FULL}
    for t in sorted(tiles):
        sn = R1['SNAP'][t]; set_kv(tmpl, {li: (sn['kv'][li][0].to(DEV), sn['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tmpl, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in sn['lin'].items()})
        N0 = {li: tmpl.layers[li].keys.shape[2] for li in FULL}; p = (R1['TPOS'][t] + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        with torch.set_grad_enabled(grad):
            lm(inputs_embeds=torch.cat([EV[:1], soft[t], EV[1:]])[None], position_ids=p, past_key_values=tmpl, use_cache=True)
        for li in FULL: Ks[li].append(tmpl.layers[li].keys[:, :, N0[li]:]); Vs[li].append(tmpl.layers[li].values[:, :, N0[li]:])
    idx = {t: j for j, t in enumerate(sorted(tiles))}
    return {li: torch.cat(Ks[li]) for li in FULL}, {li: torch.cat(Vs[li]) for li in FULL}, idx
def onepass_loss(R1, o, proj, groups, G):
    """mean description cross-entropy over the target groups, every write from its snapshot with grad (no stream rerun)."""
    soft = proj(R1['W']); need = sorted({t for g in groups for t in G[g]}); K_, V_, idx = write_all(R1, soft, need, True); tot = 0.0; ls = []
    for g in groups:
        mem = [idx[t] for t in G[g]]; E, BZ = sec_mean(K_, V_, [mem]); l = desc_ce(R1['cache'], R1['mp'], target_ids(o, G[g]), E, BZ); (l / len(groups)).backward(retain_graph=True); ls.append(float(l))
    return float(np.mean(ls)), ls
