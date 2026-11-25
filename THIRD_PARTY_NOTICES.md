# Third-party notices

## flash-linear-attention 0.5.2

`experiments/lvu_oracle_ecbench/pylib/fla/` is an unmodified copy of [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
0.5.2 (module `fla`), installed with `pip --target` so that cluster jobs can import it. Outside the cluster, install it with
`pip install flash-linear-attention==0.5.2` instead. It is distributed under the following license:

```
MIT License

Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```

## Models and benchmarks

The code downloads and runs, but does not include, [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) and
[tencent/WeMM-Embedding-2B](https://huggingface.co/tencent/WeMM-Embedding-2B), and the LVBench, Video-MME, OVO-Bench, Vript and
VideoMarathon datasets. Each is subject to its own license and terms of use.

## Demo frames

The demo in `docs/demo/` and `docs/assets/later_use_demo.gif` shows reduced frames of one LVBench video (YouTube id `28CIeC8cZks`)
for research illustration. The frames remain the property of their owners.
