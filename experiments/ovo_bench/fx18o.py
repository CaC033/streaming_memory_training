
s = open('ovo_stream18o.py').read()
old = "assert args.prompt == 'ours', 'the text stream (ask_text) always uses the ours prompt'"; assert s.count(old) == 1
s = s.replace(old, "assert args.prompt == 'ours' or args.skip_boost, 'ask_text readings need the ours prompt; sem_reads17 readings (record before the question) work with the official OVO template'")
open('ovo_stream18o.py', 'w').write(s); print('ok')

