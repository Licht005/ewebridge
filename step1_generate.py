import os, json, time, bz2, urllib.request
import pandas as pd
from datasets import load_dataset
from google import genai
from google.genai import types

D = os.environ.get('EWEBRIDGE_DIR', 'data')
MODEL, BATCH, POOL_SIZE = 'gemini-3.8-flash', 40, 20000
os.makedirs(D, exist_ok=True)


def human_split():
    f = f'{D}/human_train.csv'
    if os.path.exists(f):
        return pd.read_csv(f), pd.read_csv(f'{D}/human_val.csv')
    ds = load_dataset('Ghana-NLP/EWE_ENGLISH_PARALLEL_TEXT')
    h = ds[list(ds)[0]].to_pandas().rename(columns={'text': 'en', 'label': 'ee'})[['en', 'ee']].dropna()
    h = h.drop_duplicates().drop_duplicates('en').sample(frac=1, random_state=42)
    val, train = h[:300], h[300:]
    train.to_csv(f, index=False)
    val.to_csv(f'{D}/human_val.csv', index=False)
    return train, val


def english_pool(train, val):
    f = f'{D}/pool.csv'
    if os.path.exists(f):
        return pd.read_csv(f)
    tsv = f'{D}/eng_sentences.tsv'
    if not os.path.exists(tsv):
        urllib.request.urlretrieve('https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2', f'{D}/eng.bz2')
        open(tsv, 'wb').write(bz2.open(f'{D}/eng.bz2').read())
    p = pd.read_csv(tsv, sep='\t', header=None, names=['id', 'lang', 'en'], quoting=3).dropna()
    n = p.en.str.split().str.len()
    p = p[(n >= 8) & (n <= 40)].drop_duplicates('en')
    p = p[~p.en.str.lower().isin(pd.concat([train, val]).en.str.lower())]
    p = p.sample(POOL_SIZE, random_state=42).reset_index(drop=True)
    p['id'] = p.index
    p = p[['id', 'en']]
    p.to_csv(f, index=False)
    return p


def translate(sents):
    global calls
    tries = 0
    while keys:
        key = keys[calls % len(keys)]
        try:
            r = clients[key].models.generate_content(model=MODEL, contents=json.dumps(sents), config=cfg)
            break
        except Exception as e:
            m = str(e)
            if 'API key' in m or 'PERMISSION_DENIED' in m or '403' in m:
                keys.remove(key)
            elif '429' in m:
                if 'PerDay' in m or key in waited:
                    keys.remove(key)
                    waited.discard(key)
                else:
                    waited.add(key)
                    time.sleep(65)
            elif '400' in m or '404' in m:
                raise
            else:
                tries += 1
                if tries >= 6:
                    raise
                time.sleep(30)
    else:
        raise RuntimeError('no keys left for today')
    calls += 1
    waited.discard(key)
    try:
        out = json.loads(r.text)
    except Exception:
        return None
    ok = isinstance(out, list) and len(out) == len(sents) and all(isinstance(x, str) and x.strip() for x in out)
    return out if ok else None


def generate(pool):
    out = f'{D}/generated.jsonl'
    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                done.add(json.loads(line)['id'])
            except Exception:
                pass
    todo = pool[~pool.id.isin(done)]
    skipped = 0
    for i in range(0, len(todo), BATCH):
        b = todo.iloc[i:i + BATCH]
        try:
            ee = translate(b.en.tolist())
        except Exception as e:
            print(e)
            break
        if ee:
            with open(out, 'a') as f:
                f.write(''.join(json.dumps({'id': int(a), 'en': c, 'ee': x}, ensure_ascii=False) + '\n' for a, c, x in zip(b.id, b.en, ee)))
        else:
            skipped += 1
        time.sleep(max(1, 13 / len(keys)))
    print(sum(1 for _ in open(out)), 'pairs saved,', skipped, 'batches skipped,', len(keys), 'keys left')


if __name__ == '__main__':
    keys = list(dict.fromkeys(os.environ['GEMINI_API_KEYS'].replace(' ', '').split(',')))
    clients = {k: genai.Client(api_key=k) for k in keys}
    train, val = human_split()
    pool = english_pool(train, val)
    shots = train.head(5)
    system = ('Translate each English sentence into natural Ewe, using the special letters ɖ ɛ ƒ ɣ ŋ ɔ ʋ. '
              'Return a JSON array of strings with the same length and order as the input. Examples:\n'
              + '\n'.join(f'{r.en} => {r.ee}' for r in shots.itertuples()))
    cfg = types.GenerateContentConfig(system_instruction=system, response_mime_type='application/json', temperature=0.2)
    calls, waited = 0, set()
    generate(pool)
