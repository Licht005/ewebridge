import os, sys, json, random, pandas as pd
from datasets import load_dataset
from peft import PeftModel
from sacrebleu.metrics import CHRF, BLEU
from sacrebleu.significance import PairedTest
from step3_train import D, base, translate, LANG

METRICS = {'BLEU': BLEU(), 'chrF++': CHRF(word_order=2)}


def flores_data():
    fl = load_dataset('facebook/flores', 'eng_Latn-ewe_Latn')
    d = pd.concat([fl['dev'].to_pandas(), fl['devtest'].to_pandas()], ignore_index=True)
    return {'en': d['sentence_eng_Latn'].tolist(), 'ee': d['sentence_ewe_Latn'].tolist()}


def outputs(name, seed=0):
    return json.load(open(f'{D}/flores_out/{name}_{seed}.json'))


def flores():
    X = flores_data()
    os.makedirs(f'{D}/flores_out', exist_ok=True)
    f = f'{D}/flores.csv'
    done = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=['run', 'seed'])
    for r in pd.read_csv(f'{D}/results.csv').itertuples():
        if ((done.run == r.run) & (done.seed == r.seed)).any():
            continue
        model = base()
        if r.run != 'zeroshot':
            model = PeftModel.from_pretrained(model, f'{D}/adapters/{r.run}_{r.seed}')
        model.eval()
        out, row = {}, {'run': r.run, 'seed': r.seed}
        for s, t, sl, tl in LANG:
            h = translate(model, X[s], sl, tl)
            out[f'{s}2{t}'] = h
            row[f'{s}2{t}_chrf'] = round(CHRF(word_order=2).corpus_score(h, [X[t]]).score, 2)
            row[f'{s}2{t}_bleu'] = round(BLEU().corpus_score(h, [X[t]]).score, 2)
        json.dump(out, open(f'{D}/flores_out/{r.run}_{r.seed}.json', 'w'), ensure_ascii=False)
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(f, index=False)
        print(row)
        del model


def bootstrap():
    X = flores_data()
    rows = []
    for ref, others in (('human', ('unfiltered', 'c30', 'c50', 'c60')), ('unfiltered', ('c30', 'c50', 'c60'))):
        for s, t, _, _ in LANG:
            systems = [(n, outputs(n)[f'{s}2{t}']) for n in (ref, *others)]
            _, res = PairedTest(systems, METRICS, [X[t]], test_type='bs', n_samples=1000)()
            for m in list(res)[1:]:
                for i, n in enumerate(others, 1):
                    rows.append({'baseline': ref, 'system': n, 'direction': f'{s}2{t}', 'metric': m,
                                 'delta': round(res[m][i].score - res[m][0].score, 2), 'p': round(res[m][i].p_value, 3)})
    out = pd.DataFrame(rows)
    out.to_csv(f'{D}/significance.csv', index=False)
    print(out.to_string(index=False))


def audit_sheet():
    en = pd.DataFrame({'en': flores_data()['en']})
    H = {n: outputs(n)['en2ee'] for n in ('zeroshot', 'human', 'c30')}
    ids = en[en.en.str.split().str.len().between(8, 30)].sample(30, random_state=0).index
    rows, key = [], []
    for i in ids:
        for j, n in enumerate(random.Random(i).sample(list(H), 3)):
            rows.append({'item': f'{i}-{j}', 'english': en.en[i], 'ewe': H[n][i], 'adequacy': '', 'fluency': '', 'errors': ''})
            key.append({'item': f'{i}-{j}', 'system': n})
    pd.DataFrame(rows).to_csv(f'{D}/audit_sheet.csv', index=False)
    pd.DataFrame(key).to_csv(f'{D}/audit_key.csv', index=False)


def audit_score():
    s = pd.read_csv(f'{D}/audit_sheet_filled.csv').merge(pd.read_csv(f'{D}/audit_key.csv'), on='item')
    print(s.groupby('system')[['adequacy', 'fluency']].agg(['mean', 'std']).round(2))
    e = s.assign(errors=s.errors.fillna('').str.split(',')).explode('errors').reset_index(drop=True)
    e['errors'] = e.errors.str.strip()
    e = e[e.errors != '']
    print(pd.crosstab(e.errors, e.system))
    s[['system', 'adequacy', 'fluency', 'errors']].to_csv(f'{D}/audit_ratings_public.csv', index=False)


if __name__ == '__main__':
    {'flores': flores, 'bootstrap': bootstrap, 'audit_sheet': audit_sheet, 'audit_score': audit_score}[sys.argv[1]]()
