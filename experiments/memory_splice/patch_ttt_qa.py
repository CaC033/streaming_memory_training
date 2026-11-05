s = open('lvb_ttt.py').read()
s = s.replace("ap.add_argument('--topk', type=int, default=12)", "ap.add_argument('--topk', type=int, default=12); ap.add_argument('--qa', default='results/lvb_selfqa')")
s = s.replace("def train_online(texts):", '''SUFFIX = "\\nAnswer with the option's letter from the given choices directly."
def sft_step(opt, qtext, letter):
  with torch.enable_grad():
    pre = proc.tokenizer.apply_chat_template([{'role': 'user', 'content': qtext + SUFFIX}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    a = proc.tokenizer.encode(pre, add_special_tokens=False); b = proc.tokenizer.encode(letter, add_special_tokens=False)
    ids = torch.tensor(a + b, device=DEV)[None]; e = model.get_input_embeddings()(ids); p = torch.arange(ids.shape[1], device=DEV).view(1, 1, -1).expand(3, 1, -1)
    ON[0] = True; h = lm(inputs_embeds=e, position_ids=p, use_cache=False).last_hidden_state
    loss = F.cross_entropy(model.lm_head(h[0, len(a) - 1:-1]).float(), ids[0, len(a):]); opt.zero_grad(); loss.backward(); opt.step(); ON[0] = False
    return float(loss)
def train_online_qa(texts, qas):   # per chunk in time order: 1 step on the description, 2 steps on each self-generated QA (~1:4 as NKR's 2:8)
    lora_reset(); opt = torch.optim.AdamW([q for m in LORA for q in (m.A, m.B)], lr=args.lr, weight_decay=0.0); ls = []; lq = []
    for t, qq in zip(texts, qas):
        ls.append(ntp_step(opt, t))
        for qt, L in qq:
            for _ in range(2): lq.append(sft_step(opt, qt, L))
    return ls, lq
def train_offline_qa(texts, qas, epochs=2):
    lora_reset(); opt = torch.optim.AdamW([q for m in LORA for q in (m.A, m.B)], lr=args.lr, weight_decay=0.0); ls = []; lq = []
    items = [('d', t) for t in texts] + [('q', x) for qq in qas for x in qq]
    for ep in range(epochs):
        for i in np.random.default_rng(ep).permutation(len(items)):
            k, x = items[i]
            if k == 'd': ls.append(ntp_step(opt, x))
            else: lq.append(sft_step(opt, x[0], x[1]))
    return ls, lq
def train_online(texts):''')
s = s.replace("        ls_on = train_online(texts); torch.cuda.synchronize(); t4 = time.time(); own_on = lora_get()\n        ls_off = train_offline(texts); t5 = time.time(); own_off = lora_get()",
              "        QA = json.load(open(f'{args.qa}/{v}.json'))['qas']; assert len(QA) == nC\n        ls_on, lq_on = train_online_qa(texts, QA); torch.cuda.synchronize(); t4 = time.time(); own_on = lora_get()\n        ls_off, lq_off = train_offline_qa(texts, QA); t5 = time.time(); own_off = lora_get()")
s = s.replace("offline 5 epochs", "offline 2 epochs")
s = s.replace("loss_offline_last=round(float(np.mean(ls_off[-len(texts):])), 3),",
              "loss_offline_last=round(float(np.mean(ls_off[-len(texts) // 2:])), 3), qa_loss_online_first=round(float(np.mean(lq_on[:20])), 3), qa_loss_online_last=round(float(np.mean(lq_on[-20:])), 3), qa_loss_offline_last=round(float(np.mean(lq_off[-50:])), 3), n_qa=len(lq_on) // 2,")
open('lvb_ttt.py', 'w').write(s); print('ok', s.count('train_online_qa'), s.count('offline 2 epochs'))
