import os,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.environ['HF_HOME']=str(root/'.cache/hf')
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
from huggingface_hub import snapshot_download
assert shutil.disk_usage(root).free>8*2**30
snapshot_download(repo_id='stable-diffusion-v1-5/stable-diffusion-v1-5',
 revision='451f4fe16113bff5a5d2269ed5ad43b0592e9a14',
 local_dir=root/'models/sd15',max_workers=2,
 allow_patterns=['model_index.json','scheduler/scheduler_config.json','tokenizer/*.json','tokenizer/merges.txt','feature_extractor/preprocessor_config.json','*/config.json','*/*.fp16.safetensors','LICENSE*'])
