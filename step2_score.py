import os, json, torch, pandas as pd
from sacrebleu.metrics import CHRF
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

D = os.environ.get('EWEBRIDGE_DIR', 'data')
NAME = 'facebook/nllb-200-distilled-600M'

gen = pd.DataFrame([json.loads(l) for l in open(f'{D}/generated.jsonl')]).drop_duplicates('id').sort_values('id').reset_index(drop=True)
tok = AutoTokenizer.from_pretrained(NAME, src_lang='ewe_Latn')
model = AutoModelForSeq2SeqLM.from_pretrained(NAME, torch_dtype=torch.float16).to('cuda').eval()
eng = tok.convert_tokens_to_ids('eng_Latn')

texts = gen.ee.tolist()
order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
bt = [None] * len(texts)
for i in range(0, len(order), 32):
    idx = order[i:i + 32]
    x = tok([texts[j] for j in idx], return_tensors='pt', padding=True, truncation=True, max_length=128).to('cuda')
    with torch.no_grad():
        y = model.generate(**x, forced_bos_token_id=eng, num_beams=4, max_new_tokens=128)
    for j, t in zip(idx, tok.batch_decode(y, skip_special_tokens=True)):
        bt[j] = t

chrf = CHRF(word_order=2)
gen['bt'] = bt
gen['chrf'] = [chrf.sentence_score(h, [r]).score for h, r in zip(gen.bt, gen.en)]
gen[['id', 'en', 'ee', 'bt', 'chrf']].to_csv(f'{D}/scored.csv', index=False)
for c in (30, 50, 60):
    print(c, int((gen.chrf >= c).sum()), 'of', len(gen))
