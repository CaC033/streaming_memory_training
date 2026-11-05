"""video-SALMONN S: does test-time writing into the TTT_MEM fast weights matter?

Same model, same inputs, same memory pipeline; only the TTT write rule changes:
  C1  : as released (fast weights updated per mini-batch, carried across 64-frame chunks)
  C0  : no write   (ttt_base_lr = 0 -> eta = 0 -> W stays at trained W0 for the whole video)
  Cr  : no carry   (state reset to W0 at every 64-frame chunk; writes only within a chunk)
  Cg  : branch off (TTT gate tanh(alpha) = 0 -> memory tokens are raw visual embeddings)
Inference settings follow the repository README (w/o reading: workingmemsize = memgroupsize = 0).
Scoring: first-token logits over option letters from generate(max_new_tokens=1).
"""
import argparse, json, os, sys, time
import numpy as np
import torch

SAL = os.environ.get("SAL_ROOT", "/data/gpfs/projects/punim2888/InteractionMEM-TTT/third_party/SALMONN-S")
sys.path.insert(0, SAL)
from transformers import AutoTokenizer, WhisperFeatureExtractor  # noqa: E402
from qwenvl.model.modeling_qwen3_vl import Qwen3VLForConditionalGeneration  # noqa: E402
from qwenvl.model import modeling_qwen3_vl  # noqa: E402
from qwenvl.data.data_qwen import make_supervised_data_module  # noqa: E402
from qwenvl.data.processing_qwen3_vl import Qwen3VLProcessor  # noqa: E402
from qwenvl.train.argument import DataArguments  # noqa: E402
from liger_kernel.transformers.rms_norm import LigerRMSNorm  # noqa: E402
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP  # noqa: E402

LETTERS = ["A", "B", "C", "D", "E"]
TRACK = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conds", default="C1,C0,Cr,Cg")
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    torch.manual_seed(2025)

    # ---- data (repository pipeline, README settings: --interval 1, max_frames 100000)
    data = json.load(open(a.data))
    data = data[a.part::a.nparts]
    if a.limit:
        data = data[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["qid"] for l in open(a.out) if l.strip()}
    todo = [d for d in data if d["qid"] not in done]
    print(f"part {a.part}/{a.nparts}: {len(data)} items, {len(todo)} to do", flush=True)
    if not todo:
        print("SAL_END", flush=True); return
    tmp = a.out + ".todo.json"
    json.dump(todo, open(tmp, "w"))
    da = DataArguments(dataset_use=tmp, video_max_frames=100000, video_min_frames=4, base_interval=1,
                       max_pixels=176400, min_pixels=784, video_max_frame_pixels=176400, video_min_frame_pixels=784,
                       run_test=True)
    proc = Qwen3VLProcessor.from_pretrained(a.base)
    da.video_processor = proc.video_processor
    da.image_processor = Qwen3VLProcessor.from_pretrained(a.base).image_processor
    da.audio_processor = WhisperFeatureExtractor(feature_size=da.feature_size, sampling_rate=da.sampling_rate,
                                                 hop_length=da.hop_length, chunk_length=da.chunk_length)
    da.model_type = "qwen3vl"
    tok = AutoTokenizer.from_pretrained(a.base, padding_side="right", use_fast=False)
    ds = make_supervised_data_module(tokenizer=tok, data_args=da)["train_dataset"]
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=a.workers,
                                         collate_fn=lambda b: b[0], prefetch_factor=1 if a.workers else None)

    # ---- model (as qwenvl/train/train_qwen.py, run_test path)
    modeling_qwen3_vl.Qwen3VLTextRMSNorm = LigerRMSNorm
    modeling_qwen3_vl.Qwen3VLTextMLP = LigerSwiGLUMLP
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.base, attn_implementation=a.attn,
                                                            torch_dtype=torch.bfloat16, device_map="cpu")
    m = model.model
    m.fixed_memory_size = 16384
    m.fixed_memory_size_audio = 4096
    m.stepsize = 4096
    m.ttt_type = "ttt_simsample"
    m.init_ttt_layers(num_heads=8, ttt_hidden_size=1, CG_max_iter=0, slot_type="forward_usekey_carryover",
                      ema_factor=0.1, lag_distances="1024")
    m.init_mem_search(workingmemsize=0, memgroupsize=0, retain_factor="diversity", lambdas="0.0", div_factor=0.0)
    from peft import PeftModel
    torch.cuda.current_device()
    audio_layers = model.model.audio.layers
    del model.model.audio.layers
    model = PeftModel.from_pretrained(model, a.lora)
    model = model.to(torch.bfloat16)
    model.model.model.audio.layers = audio_layers
    model = model.merge_and_unload()
    model.cuda().eval()
    m = model.model
    ttt = m.ttt_layers.ttt
    base_lr = ttt.ttt_base_lr
    gate = m.ttt_gating.gating_alpha
    gate0 = gate.data.clone()
    W1_0 = ttt.W1.detach().float().clone()
    print(f"loaded; ttt={type(ttt).__name__} base_lr={base_lr} mini_batch={m.ttt_minibatch_size} "
          f"tanh(gate) mean={torch.tanh(gate0.float()).mean():.4f} gpu={torch.cuda.get_device_name()}", flush=True)

    orig_fwd = m.ttt_layers.forward

    def ttt_fwd(x, freqs_cis=None, downsample_ids=None, text_query=None, state_track=None):
        if TRACK.get("reset"):
            state_track = None
        h, st = orig_fwd(x, freqs_cis=freqs_cis, downsample_ids=downsample_ids, text_query=text_query, state_track=state_track)
        TRACK["n_calls"] = TRACK.get("n_calls", 0) + 1
        TRACK["last_W1"] = st["W1_states"]
        return h, st
    m.ttt_layers.forward = ttt_fwd

    lids = tok.convert_tokens_to_ids(LETTERS)
    print("letter ids", lids, flush=True)
    fo = open(a.out, "a")
    for it, inp in enumerate(loader):
        t0 = time.time()
        meta = todo[it]
        if not inp.get("should_use", True) or inp.get("ref") != meta["conversations"][1]["value"] or inp.get("video") != meta["video"]:
            print(f"SKIP {meta['qid']}: loader substituted sample", flush=True)
            fo.write(json.dumps(dict(qid=meta["qid"], error="load_failed")) + "\n"); fo.flush()
            continue
        for k in ["tos_key", "video", "image", "prompt", "ref", "audio", "tos_audio", "use_audio", "should_use", "ref_answer"]:
            inp.pop(k, None)
        x = {}
        for k, v in inp.items():
            if k == "pixel_values_videos":
                x[k] = v
            elif isinstance(v, torch.Tensor):
                x[k] = v.to("cuda")
        nframes = int(x["video_grid_thw"][0, 0]) * 2
        rec = dict(qid=meta["qid"], video=meta["video"], gt=LETTERS.index(meta["conversations"][1]["value"].strip()[0]),
                   n_in_tokens=int(x["input_ids"].shape[1]), nframes_approx=nframes, load_s=time.time() - t0)
        for c in a.conds.split(","):
            ttt.ttt_base_lr = 0.0 if c == "C0" else base_lr
            TRACK.clear(); TRACK["reset"] = (c == "Cr")
            gate.data.copy_(torch.zeros_like(gate0) if c == "Cg" else gate0)
            t1 = time.time()
            with torch.no_grad():
                out = model.generate(**x, max_new_tokens=1, do_sample=False, output_scores=True, return_dict_in_generate=True)
            sc = out.scores[0][0].float()
            lg = sc[lids].cpu().numpy()
            W = TRACK.get("last_W1")
            drift = float((W[0].float() - W1_0).norm() / W1_0.norm()) if W is not None else None
            rec[c] = dict(logits=lg.tolist(), pred=int(np.argmax(lg)), top_tok=tok.decode(out.sequences[0, -1:]),
                          ttt_calls=TRACK.get("n_calls"), w_drift_last=drift, s=time.time() - t1)
            del out
            torch.cuda.empty_cache()
        ttt.ttt_base_lr = base_lr; gate.data.copy_(gate0)
        rec["sec"] = time.time() - t0
        fo.write(json.dumps(rec) + "\n"); fo.flush()
        print(json.dumps({k: (v if not isinstance(v, dict) else [v["pred"], round(v["s"], 1), v["w_drift_last"]]) for k, v in rec.items()}), flush=True)
    print("SAL_END", flush=True)


if __name__ == "__main__":
    main()
