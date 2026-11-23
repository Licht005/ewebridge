import os, torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

D = os.environ.get('EWEBRIDGE_DIR', 'data')
NAME = 'facebook/nllb-200-distilled-600M'
USER = os.environ['HF_USER']
MODEL, SPACE = f'{USER}/ewebridge-nllb-600m-ee-en', f'{USER}/ewebridge'

model = PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(NAME, torch_dtype=torch.float32), f'{D}/adapters/c30_0').merge_and_unload()
model.push_to_hub(MODEL)
AutoTokenizer.from_pretrained(NAME).push_to_hub(MODEL)

api = HfApi()
api.upload_file(path_or_fileobj='model_card.md', path_in_repo='README.md', repo_id=MODEL)
api.create_repo(SPACE, repo_type='space', space_sdk='gradio', space_hardware='zero-a10g', exist_ok=True)
api.upload_folder(folder_path='demo', repo_id=SPACE, repo_type='space')
print(f'https://huggingface.co/spaces/{SPACE}')
