import os, time, random, torch, pandas as pd, bitsandbytes as bnb
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, BitsAndBytesConfig, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sacrebleu.metrics import CHRF, BLEU

D = os.environ.get('EWEBRIDGE_DIR', 'data')
NAME = 'facebook/nllb-200-distilled-600M'
LR1, LR2, E1, E2, BS, N, REPLAY, SKIP = 2e-4, 1e-4, 2, 2, 16, 5000, 500, 80
CUTS = {'unfiltered': 0, 'c30': 30, 'c50': 50, 'c60': 60}
LANG = (('en', 'ee', 'eng_Latn', 'ewe_Latn'), ('ee', 'en', 'ewe_Latn', 'eng_Latn'))
dev = 'cuda'
tok = AutoTokenizer.from_pretrained(NAME)
PAD = tok.pad_token_id
bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)


def base():
    return AutoModelForSeq2SeqLM.from_pretrained(NAME, quantization_config=bnb_cfg, device_map={'': 0})


def load():
    m = prepare_model_for_kbit_training(base(), use_gradient_checkpointing=False)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type='SEQ_2_SEQ_LM',
                     target_modules=['q_proj', 'k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2'])
    return get_peft_model(m, cfg)


def pairs(df):
    out = []
    for s, t, sl, tl in LANG:
        tok.src_lang, tok.tgt_lang = sl, tl
        e = tok(list(df[s]), text_target=list(df[t]), max_length=128, truncation=True)
        out += list(zip(e['input_ids'], e['labels']))
    return out


def collate(b):
    L, M = max(len(x) for x, _ in b), max(len(y) for _, y in b)
    ids = torch.tensor([x + [PAD] * (L - len(x)) for x, _ in b])
    lab = torch.tensor([y + [-100] * (M - len(y)) for _, y in b])
    return {'input_ids': ids.to(dev), 'attention_mask': (ids != PAD).long().to(dev), 'labels': lab.to(dev)}


def fit(model, df, lr, epochs):
    ex = pairs(df)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.PagedAdamW(params, lr=lr)
    total = epochs * ((len(ex) + BS - 1) // BS)
    sch = get_linear_schedule_with_warmup(opt, int(0.05 * total), total)
    scaler = torch.amp.GradScaler()
    model.train()
    for ep in range(epochs):
        random.shuffle(ex)
        tot = 0
        for i in range(0, len(ex), BS):
            with torch.autocast('cuda', dtype=torch.float16):
                loss = model(**collate(ex[i:i + BS])).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sch.step()
            tot += loss.item()
        print('epoch', ep + 1, 'loss', round(tot / (len(ex) / BS), 3))


def translate(model, texts, sl, tl):
    tok.src_lang = sl
    out = []
    for i in range(0, len(texts), 32):
        x = tok(texts[i:i + 32], return_tensors='pt', padding=True, truncation=True, max_length=128).to(dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            y = model.generate(**x, forced_bos_token_id=tok.convert_tokens_to_ids(tl), num_beams=4, max_new_tokens=128)
        out += tok.batch_decode(y, skip_special_tokens=True)
    return out


def score(model, val):
    model.eval()
    r = {}
    for s, t, sl, tl in LANG:
        h = translate(model, list(val[s]), sl, tl)
        r[f'{s}2{t}_chrf'] = round(CHRF(word_order=2).corpus_score(h, [list(val[t])]).score, 2)
        r[f'{s}2{t}_bleu'] = round(BLEU().corpus_score(h, [list(val[t])]).score, 2)
    return r


def run(name, seed, res, sc, hum, val):
    if ((res.run == name) & (res.seed == seed)).any():
        return res
    kind, _, n = name.partition('_')
    n = int(n) if n else N
    random.seed(seed)
    torch.manual_seed(seed)
    t0 = time.time()
    model = load()
    if kind in CUTS:
        pool = sc[sc.chrf >= CUTS[kind]]
        s1 = pool.sample(n, random_state=0)
        fit(model, s1, LR1, E1)
        fit(model, pd.concat([hum, pool.drop(s1.index).sample(REPLAY, random_state=0)])[['en', 'ee']], LR2, E2)
    elif kind == 'human':
        fit(model, hum, LR1, 3)
    r = {'run': name, 'seed': seed, **score(model, val), 'minutes': round((time.time() - t0) / 60, 1)}
    model.save_pretrained(f'{D}/adapters/{name}_{seed}')
    del model
    torch.cuda.empty_cache()
    print(r)
    res = pd.concat([res, pd.DataFrame([r])], ignore_index=True)
    res.to_csv(f'{D}/results.csv', index=False)
    return res


if __name__ == '__main__':
    sc = pd.read_csv(f'{D}/scored.csv')
    sc = sc[sc.id >= SKIP]
    hum, val = pd.read_csv(f'{D}/human_train.csv').drop_duplicates('ee'), pd.read_csv(f'{D}/human_val.csv')
    f = f'{D}/results.csv'
    res = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=['run', 'seed'])
    plan = [(n, 0) for n in ('zeroshot', 'human', *CUTS)]
    plan += [(n, s) for n in ('human', 'unfiltered', 'c30') for s in (1, 2)]
    plan += [(f'c30_{n}', 0) for n in (1250, 2500, 10000)]
    for name, seed in plan:
        res = run(name, seed, res, sc, hum, val)
