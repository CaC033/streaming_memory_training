
s = open('ovo_stream_q3o.py').read()
a = s.index("    content = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * nC")
b = s.index("    return dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=nC, T=2 * nC), (W_, H_)")
s = s[:a] + "    Bq = build_cpu_q3o(arr, nC, TXT0); del arr\n    Bq.pop('kw'); Bq.pop('pre')\n    return Bq, (W_, H_)\n" + s[b + len("    return dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=nC, T=2 * nC), (W_, H_)\n"):]
open('ovo_stream_q3o.py', 'w').write(s); print('ok')

