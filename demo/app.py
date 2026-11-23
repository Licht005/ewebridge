import gradio as gr, spaces, torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

R = 'LucasLicht/ewebridge-nllb-600m-ee-en'
tok = AutoTokenizer.from_pretrained(R)
model = AutoModelForSeq2SeqLM.from_pretrained(R).eval().to('cuda')
L = {'English to Ewe': ('eng_Latn', 'ewe_Latn'), 'Ewe to English': ('ewe_Latn', 'eng_Latn')}


@spaces.GPU
def translate(text, direction):
    src, tgt = L[direction]
    tok.src_lang = src
    x = tok(text, return_tensors='pt', truncation=True, max_length=128).to('cuda')
    with torch.no_grad():
        y = model.generate(**x, forced_bos_token_id=tok.convert_tokens_to_ids(tgt), num_beams=4, max_new_tokens=128)
    return tok.batch_decode(y, skip_special_tokens=True)[0]


gr.Interface(
    translate,
    [gr.Textbox(lines=4, label='Text'), gr.Radio(list(L), value='English to Ewe', label='Direction')],
    gr.Textbox(label='Translation'),
    title='EweBridge: English-Ewe translation',
    description='NLLB-200-distilled-600M fine-tuned with QLoRA on human and back-translation-verified synthetic data. Works best on one or two sentences. It can make mistakes, so do not rely on it for important text. Non-commercial use only (CC BY-NC 4.0).',
    examples=[['Good morning, how are you?', 'English to Ewe'], ['Where is the nearest hospital?', 'English to Ewe'], ['The children are playing in the yard.', 'English to Ewe']],
).launch()
