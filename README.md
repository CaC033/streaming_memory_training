# Later-Use Memory

**Bounded streaming video memory with stream-written segment tokens**

<p align="center"><a href="https://renagao.github.io/streaming_memory_training/#demo"><img src="docs/assets/buttons/btn_demo.png" height="36" alt="Demo"></a> <a href="https://renagao.github.io/streaming_memory_training/#method"><img src="docs/assets/buttons/btn_method.png" height="36" alt="Method"></a> <a href="https://renagao.github.io/streaming_memory_training/#results"><img src="docs/assets/buttons/btn_results.png" height="36" alt="Results"></a> <a href="https://renagao.github.io/streaming_memory_training/#explore"><img src="docs/assets/buttons/btn_explore.png" height="36" alt="Explore"></a> <a href="https://renagao.github.io/streaming_memory_training/#memory"><img src="docs/assets/buttons/btn_memory.png" height="36" alt="Memory size"></a> <a href="https://renagao.github.io/streaming_memory_training/#start"><img src="docs/assets/buttons/btn_start.png" height="36" alt="Get started"></a></p>

<p align="center">
  <a href="https://renagao.github.io/streaming_memory_training/#demo">
    <img src="docs/assets/later_use_demo.gif" width="720" alt="A 64-minute video streams past three memories of the same size; at the end each is asked the kids' hair colour">
  </a>
  <br>
  <sub>One LVBench video (63.8 min), three memories with the same budget. Asked at the end what colour the two kids' hair is
  (shown at 01:12), Later-Use Memory answers Green (correct); Random and Keep newest answer Black.
  The <a href="https://renagao.github.io/streaming_memory_training/">project page</a> has the interactive version of every section below.</sub>
</p>

A frozen video-language model watches a long video once, in order, and must answer questions that arrive only afterwards.
Its key/value (KV) cache cannot grow with the video, so something has to decide which visual entries to keep, before any
question is known. **Later-Use Memory** keeps the entries that the model itself keeps looking back at.

<details open>
<summary><b>Method</b> — score each token by how much later frames read it</summary>

<br>

The video is processed in one-second chunks. While a visual KV entry $j$ sits in the recent window, every later chunk $k$
attends to it with the model's ordinary attention weights $A_{q\to j}$. Later-Use Memory adds these weights up:

$$
u_j \;=\; \sum_{k\,:\,j \in \mathcal{W}_k} \;\sum_{q \in \mathcal{Q}_k} A_{q\to j}
$$

where $\mathcal{Q}_k$ are the queries of chunk $k$ and $\mathcal{W}_k$ is the recent window chunk $k$ sees. When the entry
leaves the window its score is frozen, and each layer and KV head keeps its top-$C$ entries by $u_j$. Nothing is trained, and
the kept entries are read by plain attention. The same-budget baselines change only the score: a uniform random number
(Random) or the token position (Recent, keeps the newest entries).

**Segment section (optional).** The detail store is exact but holds only about 3% of the video. The segment section adds
one short summary of every 30 seconds (WeMM-Embedding-2B vector → trained projector → ten K/V entries per layer), at most 51
groups taken from the store's bytes; when it is full, neighbouring summaries are averaged. Each layer reads it in a second
softmax that only adds to the original read:

$$
o \;=\; \mathrm{Attn}(q;\,\mathcal{C}) \;+\; g\,\mathrm{Attn}(q;\,\mathcal{S}), \qquad g = 0.2
$$

<a href="https://renagao.github.io/streaming_memory_training/#method">Animated version →</a>
</details>

<details open>
<summary><b>Results</b> — same memory budget, different rule for what to keep</summary>

<br>

Qwen3.5-2B, all bounded methods at the same 8K memory budget. Accuracy in %.

| Method | LVBench | Video-MME all | long | medium | short |
|---|---:|---:|---:|---:|---:|
| Full KV (unbounded, reference) | 37.6 | 59.2 | 41.6 | 62.7 | 73.3 |
| Recent | 32.9 | 56.1 | 41.9 | 52.9 | 73.7 |
| Random | 39.5 | 61.2 | 46.6 | 63.4 | 73.7 |
| DeltaS (2B, our implementation) | 38.7 | 60.1 | 47.2 | 60.1 | 73.1 |
| **Later-Use Memory (store)** | **44.6** | 61.4 | 48.1 | 62.8 | 73.4 |
| Later-Use Memory (store + segments) | 51.5 | 62.0 | 51.3 | 60.8 | 73.8 |

On LVBench the store is ahead of Recent by 11.7 points (95% CI 9.1 to 14.5), of Random by 5.1 (3.0 to 7.2) and of DeltaS
by 5.9 (3.7 to 8.1). The segment path adds 6.3 points on LVBench (4.1 to 8.6); our controls show that this gain does not
depend on the content of the segments, so we treat segments as an optional module.

<a href="https://renagao.github.io/streaming_memory_training/#results">Interactive charts →</a>
</details>

<details>
<summary><b>Explore</b> and <b>Memory size</b> — on the project page</summary>

<br>

- [Explore](https://renagao.github.io/streaming_memory_training/#explore): drag through the hour and see which of the 84 patches of 01:12 each memory still holds.
- [Memory size](https://renagao.github.io/streaming_memory_training/#memory): KV cache of Full KV against video length; Later-Use Memory stays at 101 MB
  (5.79 GB for Full KV on the 63.8-min demo video).
</details>

<details>
<summary><b>Code</b> — which script produces which number</summary>

<br>

All scripts are in `experiments/ovo_bench/`; model loading is in `experiments/memory_splice/memc.py`.

| Paper item | Evaluation | Analysis |
|---|---|---|
| LVBench: Recent, Random, Later-Use Memory (store) | `m150.py` | `an150.py` |
| LVBench: store + segments | `m151.py` | `an151.py` |
| LVBench: Full KV | `m115a.py` | – |
| LVBench: DeltaS (2B) | `m156.py` | `an156.py` |
| Video-MME: all rows except DeltaS | `m153.py` | `an153.py` |
| Video-MME: DeltaS (2B) | `m160.py` | `an160.py` |
| Option-preference analysis | – | `analysis_option_bias_20261121.py`, `analysis_pickA_20261121.py` |

Shared code: `m100lib.py` (streaming loop with the detail store, `stream100`), `m90lib.py` (segment schedule, question
read), `m38lib.py` (frame reader, prompt), `m104lib.py`, `m110lora.py` (K/V adapters), `m111g.py` (gated segment read).
Segment path: WeMM segment vectors `m149w.py` (LVBench) / `m153w.py` (Video-MME); stage 1 projector training
[`tasks/T002_code/`](tasks/T002_code/); stage 2 K/V adapter training `m145.py`. Each script's docstring says what it changes
relative to its parent script.

The development history, experiment reports and notes are on the [`dev`](https://github.com/RenaGao/streaming_memory_training/tree/dev) branch.
</details>

<details>
<summary><b>Get started</b></summary>

<br>

Python 3.10 and one CUDA GPU (our runs used L40S 48 GB, A100 and H100). Pinned versions are in
[`tasks/T002_code/requirements.txt`](tasks/T002_code/requirements.txt):

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.5.4 accelerate==1.13.0 flash-attn==2.8.3 flash-linear-attention==0.5.2 \
            qwen-vl-utils==0.0.14 decord==0.6.0 numpy==1.26.3 pillow==10.2.0 imageio-ffmpeg==0.5.1
huggingface-cli download Qwen/Qwen3.5-2B --local-dir models/Qwen3.5-2B
huggingface-cli download tencent/WeMM-Embedding-2B --local-dir models/WeMM-Embedding-2B   # segment path only
```

Benchmarks (not included): [LVBench](https://github.com/THUDM/LVBench), [Video-MME](https://huggingface.co/datasets/lmms-lab/Video-MME). The scripts read one question file per benchmark from
`experiments/ovo_bench/data/` (`lvb_full_stream.jsonl`, `videomme/vmme_stream.jsonl`; one row per
question with its video path and question time).

```bash
export SMT_ROOT=$PWD                              # repository root (scripts default to the authors' cluster path)
export MEMC_MODEL=$SMT_ROOT/models/Qwen3.5-2B
export WEMM_MODEL=$SMT_ROOT/models/WeMM-Embedding-2B
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd experiments/ovo_bench
python m150.py --smoke 3                          # shortest video, 3 questions, bitwise self-checks
python m150.py --part 0 --nparts 1                # full LVBench: Later-Use / Random / Recent stores
python an150.py                                   # prints the table
```

Each evaluation script writes one `<video>.jsonl` per video and skips videos that are already done, so long runs can be
split with `--part i --nparts n` and resumed. The `.slurm` files are for the authors' cluster.
</details>

<details>
<summary><b>Citation</b></summary>

<br>

```bibtex
@misc{laterusememory2026,
  title  = {Later-Use Memory: Bounded Streaming Video Memory with Stream-Written Segment Tokens},
  author = {The Later-Use Memory authors},
  year   = {2026},
  note   = {Preprint}
}
```
</details>

## Demo

The demo shows one LVBench video (YouTube id `28CIeC8cZks`) with the actual scores and retention decisions of the three
same-budget rules (Keep newest = Recent in the table). Frames are shown for research illustration.
The project page is [`docs/index.html`](docs/index.html); the demo alone is [`docs/demo/index.html`](docs/demo/index.html).
Both run offline.

## License

Code: [MIT](LICENSE). Models and datasets: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
