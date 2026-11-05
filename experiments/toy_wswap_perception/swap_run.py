"""StreamTTT-4B fast-weight swap toy on Perception Test pairs.

For a pair (A, B) sharing one question q whose answers differ:
  1. hist(X): stream full video X + q with writes ON for everything except the q/answer suffix.
     Its last-token logits are the screening answer (evidence in KV and W).
     Its final fast-weight state, with the uncommitted <1024-token buffer force-committed
     ("flush"), is S_X.
  2. Clear KV. Fresh stream (fresh RoPE positions) of a common tail clip T + q with writes frozen
     (lr=0, chunk updates skipped), initial fast-weight state in {W0, S_A, S_B}.
  3. Same without tail (system prompt + q only), state in {W0, S_A, S_B}.
Only the initial fast-weight state differs between conditions inside a pair; text and tail are identical.
Metric: d(S) = logit[ansA] - logit[ansB]; swap effect = d(S_A) - d(S_B) (> 0 if W carries the answer).
"""
import argparse, json, os, sys, time
import numpy as np
import torch

TOY = os.environ.get("TOY_DIR", "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench")
sys.path.insert(0, TOY)
import toy_run as tr  # noqa: E402  (imports StreamTTT modules, defines CTRL/hooks/prep_clip)
from evaluation.utils import load_eval_model  # noqa: E402
from streamttt.streaming.windowing import build_prompt_ids, recompute_single_window_position, reset_multimodal_rope_state  # noqa: E402
from streamttt.train.trainer import prune_kv_cache  # noqa: E402

BR = ("Question: {question}\nOptions:\n{options}\n\n"
      "Respond only with the letter corresponding to your chosen option (e.g., A, B, C). "
      "Do not include any additional text or explanation in your response.")


HID = {}


def _lm_hook(mod, inp):
    HID["h"] = inp[0][:, -1].detach()


def fp32_logits(model, lids):
    W = model.lm_head.weight[lids].float()
    return (HID["h"][0].float() @ W.T).cpu().numpy()


def dose_states(S, blocks, k):
    out = []
    for st, blk in zip(S, blocks):
        ws = []
        for j, w in enumerate(st[:3]):
            w0 = getattr(blk, f"w{j}").to(w.dtype).expand_as(w)
            ws.append(w0 + k * (w - w0))
        out.append((*ws, *st[3:]))
    return out


def clone_states(S):
    return [None if s is None else tuple(None if x is None else x.clone() for x in s) for s in S]


@torch.no_grad()
def run_stream(model, clip, mask_fn, init_states=None, freeze=False, lids=None):
    """mask_fn(window_index, ttimes, n_windows) -> bool array (True = write)."""
    dev = model.device
    tr.CTRL.update(freeze=freeze, n_frozen=0, n_chunks=0)
    reset_multimodal_rope_state(model)
    pkv, states, out, rpm = None, (clone_states(init_states) if init_states is not None else None), None, None
    nW = len(clip["processed"])
    for i, wcpu in enumerate(clip["processed"]):
        win = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in wcpu.items()}
        s, e = clip["offsets"][i]
        am = torch.ones(1, e, dtype=torch.long, device=dev)
        cp = torch.arange(s, e, dtype=torch.long, device=dev)
        pos, rpm = recompute_single_window_position(
            model, window_ids=win["input_ids"], attention_mask=torch.ones_like(win["input_ids"]),
            video_grid_thw=win["video_grid_thw"], second_per_grid_ts=win.get("second_per_grid_ts"),
            image_token_id=tr.IMAGE_TOKEN_ID, video_token_id=tr.VIDEO_TOKEN_ID, running_pos_max=rpm)
        tr.CTRL["mask"] = torch.from_numpy(mask_fn(i, clip["ttimes"][i], nW)).to(dev)
        mi = dict(win, attention_mask=am, cache_position=cp, position_ids=pos, use_cache=True)
        if pkv is not None:
            mi["past_key_values"] = pkv
        if states is not None:
            mi["states"] = states
        out = model(**mi, logits_to_keep=1)
        pkv = prune_kv_cache(out.past_key_values, tr.MAX_CTX)
        states = out.states
    tr.CTRL["mask"] = None
    lg = out.logits[0, -1].float()[lids].cpu().numpy()
    tr.CTRL["fp32"] = fp32_logits(model, lids)
    return lg, states, dict(n_frozen=tr.CTRL["n_frozen"], n_chunk_calls=tr.CTRL["n_chunks"])


@torch.no_grad()
def run_text(model, processor, prompt, init_states, lids):
    sys_ids, qa_ids = build_prompt_ids(processor, prompt, "cpu", answer_prefix="Answer:")
    ids = torch.cat([sys_ids, qa_ids], 1).to(model.device)
    reset_multimodal_rope_state(model)
    tr.CTRL.update(freeze=True, n_frozen=0, n_chunks=0)
    tr.CTRL["mask"] = torch.zeros(ids.shape[1], dtype=torch.bool, device=model.device)
    kw = dict(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1)
    if init_states is not None:
        kw["states"] = clone_states(init_states)
    out = model(**kw)
    tr.CTRL["mask"] = None
    return out.logits[0, -1].float()[lids].cpu().numpy()


@torch.no_grad()
def flush(states, blocks):
    """Commit each layer's uncommitted buffer as one (short) chunk; drop conv prefix. Returns 11-tuples."""
    assert len(states) == len(blocks), (len(states), len(blocks))
    tr.CTRL.update(freeze=False)
    new, nbuf = [], 0
    for st, blk in zip(states, blocks):
        conv, w0, w1, w2, bk, bv, blr, bld, blm, m0, m1, m2 = st
        L = bk.shape[-1]
        nbuf = max(nbuf, L)
        if L > 0 and bool((blr != 0).any()):
            n0, n1, n2 = (w.norm(dim=2, keepdim=True) for w in (w0, w1, w2))
            _, w0, w1, w2, m0, m1, m2 = blk.update_chunk(torch.zeros_like(bk), bk, bv, blr, bld, blm,
                                                         w0, w1, w2, m0, m1, m2, n0, n1, n2)
        new.append((w0, w1, w2, bk[..., :0], bv[..., :0], blr[:, :0],
                    None if bld is None else bld[:, :0], blm[:, :0], m0, m1, m2))
    return new, nbuf


def drift(S, blocks):
    r = {}
    for li in (0, len(blocks) // 2, len(blocks) - 1):
        w = S[li][0].float(); w0 = blocks[li].w0.float().expand_as(w)
        r[str(li)] = float((w - w0).norm() / w0.norm())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--tail_video", required=True)
    ap.add_argument("--tail_start", type=float, default=600.0)
    ap.add_argument("--tail_len", type=float, default=30.0)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pixels", type=int, default=256)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max_frames", type=int, default=10240)
    ap.add_argument("--window_duration", type=float, default=96.0)
    ap.add_argument("--max_window_frames", type=int, default=384)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--doses", default="")
    a = ap.parse_args()
    tr.MAX_CTX = a.ctx
    model, processor, vk = load_eval_model(
        model_type="streamttt", model_name_or_path=a.ckpt, processor_name=a.ckpt,
        max_inference_context_window=a.ctx, multi_forward_training=True,
        video_min_pixels=a.pixels, video_max_pixels=a.pixels, video_total_pixels=256000000, max_frames=a.max_frames)
    model = model.cuda().eval()
    tr.VIDEO_TOKEN_ID = model.config.video_token_id
    tr.IMAGE_TOKEN_ID = model.config.image_token_id
    blocks, gated = tr.patch_model(model)
    model.lm_head.register_forward_pre_hook(_lm_hook)
    doses = [float(x) for x in a.doses.split(",") if x]
    print(f"patched {len(blocks)} blocks; chunk_size={blocks[0].chunk_size}; gpu={torch.cuda.get_device_name()}", flush=True)

    pairs = [json.loads(l) for l in open(a.pairs) if l.strip()]
    pairs = pairs[a.part::a.nparts]
    if a.limit:
        pairs = pairs[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["pair_id"] for l in open(a.out) if l.strip()}
    fo = open(a.out, "a")

    for p in pairs:
        if p["pair_id"] in done:
            continue
        t0 = time.time()
        opts = p["common_options"]
        prompt = BR.format(question=p["question"], options="\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(opts)))
        lids = [processor.tokenizer(f": {chr(65+i)}").input_ids[-1] for i in range(len(opts))]
        _, qa_ids = build_prompt_ids(processor, prompt, "cpu", answer_prefix="Answer:")
        qa_len = qa_ids.shape[1]

        def hist_mask(i, t, nW):  # write everything except the question/answer suffix
            m = np.ones(len(t), dtype=bool)
            if i == nW - 1:
                m[-qa_len:] = False
            return m

        rec = dict(pair_id=p["pair_id"], question=p["question"], options=opts, area=p.get("area"),
                   ans=[m["common_answer_id"] for m in p["members"]], videos=[m["video_id"] for m in p["members"]])
        S = {}
        for tag, m in zip("AB", p["members"]):
            clip = tr.prep_clip(os.path.join(a.video_dir, m["video_id"] + ".mp4"), 0.0, None, prompt, vk, a, processor)
            lg, st, info = run_stream(model, clip, hist_mask, lids=lids)
            S[tag], nbuf = flush(st, blocks)
            rec[f"scr{tag}"] = lg.tolist(); rec[f"scr{tag}_f32"] = tr.CTRL["fp32"].tolist()
            rec[f"nframes{tag}"] = clip["nframes"]; rec[f"ntok{tag}"] = clip["full_len"]
            rec[f"chunks{tag}"] = info["n_chunk_calls"]; rec[f"nbuf{tag}"] = nbuf
            rec[f"drift{tag}"] = drift(S[tag], blocks)
            del clip, st
        tail = tr.prep_clip(a.tail_video, a.tail_start, a.tail_start + a.tail_len, prompt, vk, a, processor)
        off = lambda i, t, nW: np.zeros(len(t), dtype=bool)
        conds = [("W0", None), ("WA", S["A"]), ("WB", S["B"])]
        for k in doses:
            conds += [(f"WAx{k:g}", dose_states(S["A"], blocks, k)), (f"WBx{k:g}", dose_states(S["B"], blocks, k))]
        for tag, st in conds:
            lg, _, info = run_stream(model, tail, off, init_states=st, freeze=True, lids=lids)
            rec[f"tail_{tag}"] = lg.tolist(); rec[f"tail_{tag}_f32"] = tr.CTRL["fp32"].tolist()
            rec[f"tail_frozen_{tag}"] = [info["n_frozen"], info["n_chunk_calls"]]
            if not doses:
                rec[f"nt_{tag}"] = run_text(model, processor, prompt, st, lids).tolist()
        rec["ntok_tail"] = tail["full_len"]
        rec["sec"] = time.time() - t0
        fo.write(json.dumps(rec) + "\n"); fo.flush()
        print(json.dumps({k: rec[k] for k in ("pair_id", "ans", "scrA", "scrB", "tail_W0", "tail_WA", "tail_WB", "sec")}), flush=True)
        del S, tail
        torch.cuda.empty_cache()
    print("SWAP_END", flush=True)


if __name__ == "__main__":
    main()
