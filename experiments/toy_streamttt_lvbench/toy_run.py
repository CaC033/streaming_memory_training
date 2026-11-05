"""StreamTTT-4B write-mask toy on LVBench (one video).

Modes
  screen : per candidate question, (a) evidence-only clip, full write; (b) text only.
  grid   : per question, distances x conditions; masks applied per token by time.

Write mask: forward hook on FastWeightBlock.lr_outg sets the lr pre-activation of masked
tokens to -1e4, so lr = sigmoid(.)*base_lr == 0 exactly; decay log1p(-lr*alpha) == 0 too.
M2 ("freeze"): fully-masked chunks skip update_chunk (W and momentum unchanged).
"""
import argparse, json, os, sys, time, re
import numpy as np
import torch
import torch.nn.functional as F

STT = os.environ.get("STT_ROOT", "/data/gpfs/projects/punim2888/InteractionMEM-TTT/third_party/StreamTTT")
sys.path.insert(0, STT)
from qwen_vl_utils import process_vision_info  # noqa: E402
from evaluation.utils import load_eval_model  # noqa: E402
from streamttt.streaming.windowing import (  # noqa: E402
    build_window_ranges_from_frames, slice_video_frames, slice_video_metadata,
    prepare_video_only_inputs, build_prompt_ids, build_window_prompt_ids,
    build_model_inputs, build_token_offsets, recompute_single_window_position,
    reset_multimodal_rope_state, metadata_get,
    get_sampled_frame_timestamps, build_window_ranges_from_timestamps,
)
from streamttt.train.trainer import prune_kv_cache  # noqa: E402
from streamttt.models.fast_weight_block import FastWeightBlock  # noqa: E402

LETTERS = ["A", "B", "C", "D"]
CTRL = {"mask": None, "freeze": False, "n_frozen": 0, "n_chunks": 0}


# ---------------------------------------------------------------- patches
def _lr_hook(mod, inp, out):
    m = CTRL["mask"]
    if m is None:
        return out
    assert out.shape[1] == m.shape[0], (out.shape, m.shape)
    nkv = mod._nkv
    out = out.clone()
    head = out[..., :nkv]
    out[..., :nkv] = torch.where(m[None, :, None], head, torch.full_like(head, -1e4))
    return out


def _wrap_update(orig):
    def f(q_chunk, k_chunk, v_chunk, lr_chunk, ld, lb, w0, w1, w2, m0, m1, m2, n0, n1, n2):
        CTRL["n_chunks"] += 1
        if CTRL["freeze"] and bool((lr_chunk == 0).all()):
            CTRL["n_frozen"] += 1
            h = torch.bmm(w2, q_chunk)
            g = F.silu(torch.bmm(w0, q_chunk))
            return torch.bmm(w1, g * h), w0, w1, w2, m0, m1, m2
        return orig(q_chunk, k_chunk, v_chunk, lr_chunk, ld, lb, w0, w1, w2, m0, m1, m2, n0, n1, n2)
    return f


def patch_model(model):
    blocks = [m for m in model.modules() if isinstance(m, FastWeightBlock)]
    for b in blocks:
        assert b.ttt_momentum != "none"
        b.lr_outg._nkv = b.num_fw_kv_heads
        b.lr_outg.register_forward_hook(_lr_hook)
        b.update_chunk = _wrap_update(b.update_chunk)
    gated = [m for m in model.modules() if getattr(m, "alpha", None) is not None and isinstance(m.alpha, torch.nn.Parameter)]
    return blocks, gated


# ---------------------------------------------------------------- data
def parse_q(qtext):
    lines = qtext.split("\n")
    stem = lines[0]
    opts = []
    for ln in lines[1:]:
        mm = re.match(r"\(([A-D])\)\s*(.*)", ln.strip())
        if mm:
            opts.append(f"{mm.group(1)}. {mm.group(2)}")
    assert len(opts) == 4, qtext
    return stem + "\n" + "\n".join(opts) + "\nPlease select the correct answer."


def prep_clip(video_path, t_start, t_end, prompt, vk, args, processor):
    content = {"type": "video", "video": video_path,
               "min_pixels": vk["video_min_pixels"], "max_pixels": vk["video_max_pixels"],
               "total_pixels": vk["video_total_pixels"], "max_frames": args.max_frames, "fps": args.fps}
    if t_start and t_start > 0:
        content["video_start"] = float(t_start)
    if t_end is not None:
        content["video_end"] = float(t_end)
    messages = [{"role": "user", "content": [content, {"type": "text", "text": prompt}]}]
    _, video_inputs, video_kwargs = process_vision_info(
        messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    (video, meta), = video_inputs
    nfr = int(video.shape[0])
    fi = metadata_get(meta, "frames_indices")
    fi = fi.tolist() if torch.is_tensor(fi) else list(fi)
    fps0 = float(metadata_get(meta, "fps"))
    ftimes = np.asarray(fi, dtype=np.float64) / fps0
    tps = 2
    if getattr(args, "window_duration", None):
        _, ft_all, vdur, _ = get_sampled_frame_timestamps(video_path, meta, nfr)
        ranges, _ = build_window_ranges_from_timestamps(ft_all, vdur, args.window_duration, temporal_patch_size=tps)
    else:
        ranges = build_window_ranges_from_frames(nfr, args.max_window_frames, temporal_patch_size=tps)
    sys_ids, qa_ids = build_prompt_ids(processor, prompt, "cpu", answer_prefix="Answer:")
    wins, wv_ids, wtimes = [], [], []
    for (s, e) in ranges:
        inp = prepare_video_only_inputs(processor, slice_video_frames(video, s, e),
                                        slice_video_metadata(meta, s, e), video_kwargs, "cpu")
        inp["pixel_values_videos"] = inp["pixel_values_videos"].bfloat16()
        wins.append(inp)
        wv_ids.append(inp["input_ids"])
        ft = ftimes[s:e]
        wtimes.append(ft.reshape(-1, tps).mean(1))  # one time per temporal patch
    del video
    window_ids = build_window_prompt_ids(sys_ids, qa_ids, wv_ids)
    processed = [build_model_inputs(ids, inp) for ids, inp in zip(window_ids, wins)]
    offsets = build_token_offsets([ids.shape[1] for ids in window_ids])
    full_len = offsets[-1][1]
    # token -> time (NaN = text outside video: always written)
    ttimes = []
    for i, (ids, inp) in enumerate(zip(window_ids, wins)):
        ids = ids[0]
        L = ids.shape[0]
        pre = sys_ids.shape[1] if i == 0 else 0
        suf = qa_ids.shape[1] if i == len(window_ids) - 1 else 0
        T, h, w = [int(x) for x in inp["video_grid_thw"][0].tolist()]
        tpp = h * w // 4
        isv = (ids == VIDEO_TOKEN_ID).numpy()
        nv = int(isv.sum())
        assert nv == T * tpp, (nv, T, tpp)
        assert len(wtimes[i]) == T, (len(wtimes[i]), T)
        grp = np.full(L, -1, dtype=np.int64)
        grp[np.where(isv)[0]] = np.arange(nv) // tpp
        # backward fill non-video tokens inside the video segment with next group's index
        seg = np.arange(pre, L - suf)
        nxt = -1
        lastg = T - 1
        for j in seg[::-1]:
            if grp[j] >= 0:
                nxt = grp[j]
            else:
                grp[j] = nxt if nxt >= 0 else lastg
        t = np.full(L, np.nan)
        t[seg] = wtimes[i][grp[seg]]
        ttimes.append(t)
    patch_times = np.concatenate(wtimes)
    return dict(processed=processed, offsets=offsets, full_len=full_len, ttimes=ttimes,
                patch_times=patch_times, nframes=nfr, t_first=float(ftimes[0]), t_last=float(ftimes[-1]))


# ---------------------------------------------------------------- run
@torch.no_grad()
def stream(model, clip, cond_fn, freeze=False, gate_off=False, gated=None, letter_ids=None):
    device = model.device
    CTRL.update(freeze=freeze, n_frozen=0, n_chunks=0)
    saved = None
    if gate_off:
        saved = [g.alpha.data.clone() for g in gated]
        for g in gated:
            g.alpha.data.zero_()
    reset_multimodal_rope_state(model)
    pkv, states, out, rpm = None, None, None, None
    n_w, n_v = 0, 0
    for i, wcpu in enumerate(clip["processed"]):
        win = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in wcpu.items()}
        s, e = clip["offsets"][i]
        am = torch.ones(1, e, dtype=torch.long, device=device)
        cp = torch.arange(s, e, dtype=torch.long, device=device)
        pos, rpm = recompute_single_window_position(
            model, window_ids=win["input_ids"], attention_mask=torch.ones_like(win["input_ids"]),
            video_grid_thw=win["video_grid_thw"], second_per_grid_ts=win.get("second_per_grid_ts"),
            image_token_id=IMAGE_TOKEN_ID, video_token_id=VIDEO_TOKEN_ID, running_pos_max=rpm)
        t = clip["ttimes"][i]
        wm = np.ones(len(t), dtype=bool)
        vid = ~np.isnan(t)
        wm[vid] = cond_fn(t[vid])
        n_w += int(wm[vid].sum()); n_v += int(vid.sum())
        CTRL["mask"] = torch.from_numpy(wm).to(device)
        mi = dict(win, attention_mask=am, cache_position=cp, position_ids=pos, use_cache=True)
        if pkv is not None:
            mi["past_key_values"] = pkv
        if states is not None:
            mi["states"] = states
        out = model(**mi, logits_to_keep=1)
        pkv = prune_kv_cache(out.past_key_values, MAX_CTX)
        states = getattr(out, "states", None)
    CTRL["mask"] = None
    if saved is not None:
        for g, a in zip(gated, saved):
            g.alpha.data.copy_(a)
    lg = out.logits[0, -1].float()
    drift = {}
    try:
        for li in (0, len(BLOCKS) // 2, len(BLOCKS) - 1):
            w0s = states[li][1].float(); w0i = BLOCKS[li].w0.float().expand_as(w0s)
            drift[str(li)] = float((w0s - w0i).norm() / w0i.norm())
    except Exception as ex:
        drift["err"] = str(ex)[:120]
    CTRL["drift"] = drift
    return lg[letter_ids].cpu().numpy(), n_w / max(n_v, 1), CTRL["n_frozen"], CTRL["n_chunks"]


@torch.no_grad()
def text_only(model, processor, prompt, letter_ids):
    sys_ids, qa_ids = build_prompt_ids(processor, prompt, "cpu", answer_prefix="Answer:")
    ids = torch.cat([sys_ids, qa_ids], 1).to(model.device)
    CTRL["mask"] = None
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=1)
    return out.logits[0, -1].float()[letter_ids].cpu().numpy()


def margin(lg, ans):
    k = LETTERS.index(ans)
    return float(lg[k] - np.max(np.delete(lg, k)))


def main():
    global VIDEO_TOKEN_ID, IMAGE_TOKEN_ID, MAX_CTX
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["screen", "grid", "ovo"], required=True)
    ap.add_argument("--window_duration", type=float, default=None)
    ap.add_argument("--pixels", type=int, default=128)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--questions", required=True)  # jsonl: key, uid, question, answer, ev_s, ev_e, dur_s
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--uids", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max_frames", type=int, default=8192)
    ap.add_argument("--max_window_frames", type=int, default=384)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--pad", type=float, default=30.0)
    ap.add_argument("--distances", default="0,1,5,15,30")
    ap.add_argument("--conds", default="C0,C1,C2,C3,C5,C6,C4s0,C4s1,C4s2,C2f,C3f,C5f,C6f,C1g")
    a = ap.parse_args()
    MAX_CTX = a.ctx
    model, processor, vk = load_eval_model(
        model_type="streamttt", model_name_or_path=a.ckpt, processor_name=a.ckpt,
        max_inference_context_window=a.ctx, multi_forward_training=True,
        video_min_pixels=a.pixels, video_max_pixels=a.pixels, video_total_pixels=256000000, max_frames=a.max_frames)
    model = model.cuda().eval()
    VIDEO_TOKEN_ID = model.config.video_token_id
    IMAGE_TOKEN_ID = model.config.image_token_id
    blocks, gated = patch_model(model)
    global BLOCKS
    BLOCKS = blocks
    letter_ids = [processor.tokenizer(f": {x}").input_ids[-1] for x in LETTERS]
    print(f"patched {len(blocks)} FastWeightBlocks, {len(gated)} gates, letter_ids={letter_ids}", flush=True)

    qs = [json.loads(l) for l in open(a.questions) if l.strip()]
    if a.uids:
        keep = set(a.uids.split(","))
        qs = [q for q in qs if str(q.get("uid", q.get("id"))) in keep]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            if not l.strip():
                continue
            r = json.loads(l)
            done.add((r["uid"], r.get("d"), r["cond"]))
    fo = open(a.out, "a")

    def emit(rec):
        fo.write(json.dumps(rec) + "\n"); fo.flush()
        print(json.dumps(rec), flush=True)

    if a.mode == "ovo":
        BR = ("Question: {question}\nOptions:\n{options}\n\n"
              "Respond only with the letter corresponding to your chosen option (e.g., A, B, C). "
              "Do not include any additional text or explanation in your response.")
        for q in qs:
            uid = str(q["id"])
            todo = [c for c in a.conds.split(",") if (uid, None, c) not in done]
            if not todo:
                continue
            opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(q["options"]))
            prompt = BR.format(question=q["question"], options=opts)
            lids = [processor.tokenizer(f": {chr(65 + i)}").input_ids[-1] for i in range(len(q["options"]))]
            t0 = time.time()
            clip = prep_clip(os.path.join(a.video_dir, f"{uid}.mp4"), 0.0, None, prompt, vk, a, processor)
            prep_s = time.time() - t0
            for c in todo:
                fn = (lambda t: np.zeros_like(t, dtype=bool)) if c == "C0" else (lambda t: np.ones_like(t, dtype=bool))
                t1 = time.time()
                lg, fw, nf, nc = stream(model, clip, fn, gate_off=(c == "C1g"), gated=gated, letter_ids=lids)
                k = int(q["gt"])
                mg = float(lg[k] - np.max(np.delete(lg, k)))
                emit(dict(uid=uid, d=None, cond=c, src=q["video"].split("/")[0], realtime=q["realtime"],
                          n_opt=len(q["options"]), logits=lg.tolist(), gt=k, margin=mg, correct=int(np.argmax(lg) == k),
                          nframes=clip["nframes"], n_windows=len(clip["processed"]), prep_s=prep_s,
                          run_s=time.time() - t1, w_drift=CTRL.get("drift")))
            del clip
            torch.cuda.empty_cache()
        return

    for q in qs:
        prompt = parse_q(q["question"])
        vpath = os.path.join(a.video_dir, q["key"] + ".mp4")
        Es, Ee = q["ev_s"] - a.pad, q["ev_e"] + a.pad
        if a.mode == "screen":
            if (q["uid"], None, "text") not in done:
                lg = text_only(model, processor, prompt, letter_ids)
                emit(dict(uid=q["uid"], d=None, cond="text", logits=lg.tolist(), margin=margin(lg, q["answer"])))
            if (q["uid"], None, "evonly") not in done:
                t0 = time.time()
                clip = prep_clip(vpath, max(0.0, q["ev_s"] - a.pad), q["ev_e"], prompt, vk, a, processor)
                t1 = time.time()
                lg, fw, nf, nc = stream(model, clip, lambda t: np.ones_like(t, dtype=bool), letter_ids=letter_ids)
                emit(dict(uid=q["uid"], d=None, cond="evonly", logits=lg.tolist(), margin=margin(lg, q["answer"]),
                          nframes=clip["nframes"], prep_s=t1 - t0, run_s=time.time() - t1))
            continue
        for d in [float(x) for x in a.distances.split(",")]:
            Tq = q["ev_e"] + 60.0 * d
            if Tq > q["dur_s"] - 1:
                print(f"skip uid={q['uid']} d={d}: beyond video", flush=True); continue
            todo = [c for c in a.conds.split(",") if (q["uid"], d, c) not in done]
            if not todo:
                continue
            t0 = time.time()
            clip = prep_clip(vpath, 0.0, Tq, prompt, vk, a, processor)
            prep_s = time.time() - t0
            pt = clip["patch_times"]
            inE = (pt >= Es) & (pt <= Ee)
            p_rand = float(inE.mean())
            for c in todo:
                base = c[:2]
                freeze = c.endswith("f")
                gate_off = c.endswith("g")
                if base == "C0":
                    fn = lambda t: np.zeros_like(t, dtype=bool)
                elif base == "C1":
                    fn = lambda t: np.ones_like(t, dtype=bool)
                elif base == "C2":
                    fn = lambda t: (t >= Es) & (t <= Ee)
                elif base == "C3":
                    fn = lambda t: ~((t >= Es) & (t <= Ee))
                elif base == "C5":
                    fn = lambda t: t <= Ee
                elif base == "C6":
                    fn = lambda t: t >= Es
                elif base == "C4":
                    seed = int(c[3:].lstrip("s"))
                    rng = np.random.default_rng(1000 * seed + int(q["uid"]))
                    keep_patch = rng.random(len(pt)) < p_rand
                    tbl = dict(zip(np.round(pt, 3).tolist(), keep_patch.tolist()))
                    fn = lambda t, tbl=tbl: np.array([tbl[x] for x in np.round(t, 3).tolist()], dtype=bool)
                else:
                    raise ValueError(c)
                t1 = time.time()
                lg, fw, nf, nc = stream(model, clip, fn, freeze=freeze, gate_off=gate_off, gated=gated, letter_ids=letter_ids)
                emit(dict(uid=q["uid"], key=q["key"], d=d, cond=c, logits=lg.tolist(), answer=q["answer"],
                          margin=margin(lg, q["answer"]), write_frac=fw, n_frozen=nf, n_chunk_calls=nc,
                          nframes=clip["nframes"], t_last=clip["t_last"], p_rand=p_rand,
                          prep_s=prep_s, run_s=time.time() - t1, w_drift=CTRL.get("drift")))
            del clip
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
