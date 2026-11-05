
src = open('ovo_stream17.py').read()
def rep(old, new, n=1):
    global src
    assert src.count(old) == n, (old[:80], src.count(old)); src = src.replace(old, new)
src = '"""ovo_stream_q3o.py: ovo_stream17.py on Qwen3-Omni-30B-A3B-Instruct (thinker) through memq3o.py; all 48 layers carry KV, no recurrent state."""\n' + src
rep("from memc3 import *", "from memq3o import *")
rep("_K = torch.randn(1, 4, 50, 256,", "_K = torch.randn(1, 4, 50, lm.layers[0].self_attn.head_dim,")
rep("script='ovo_stream17'", "script='ovo_stream_q3o'")
open('ovo_stream_q3o.py', 'w').write(src); print('ok')

