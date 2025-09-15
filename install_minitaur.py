# run_minitaur.py (fixed filename)
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
import os, shutil
 
REPO_ID = "HillPhelmuth/Llama-3.1-Minitaur-8B-GGUF"
MODEL_FILENAME = "unsloth.Q4_K_M.gguf"   # <- correct name
 
N_CTX = 8192
N_THREADS = max(1, os.cpu_count() or 4)
N_BATCH = 256
N_GPU_LAYERS = 0  # keep 0 on CPU
 
print(f"Downloading model {MODEL_FILENAME} from {REPO_ID} (first run only)…")
model_path = hf_hub_download(repo_id=REPO_ID, filename=MODEL_FILENAME)
print("Model cached at:", model_path)
 
local_models_dir = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(local_models_dir, exist_ok=True)
local_model_path = os.path.join(local_models_dir, os.path.basename(model_path))
if not os.path.exists(local_model_path):
    try:
        shutil.copyfile(model_path, local_model_path)
        model_path = local_model_path
    except Exception:
        pass
print("Using model:", model_path)
 
print("Loading model…")
llm = Llama(
    model_path=model_path,
    n_ctx=N_CTX,
    n_threads=N_THREADS,
    n_batch=N_BATCH,
    n_gpu_layers=N_GPU_LAYERS,
)
 
prompt = (
    "You are presented with a driving dilemma in which a human driver must decide whether to accept or reject a gap at an unsignalised intersection.\n" \
    "Your task is to decide what the driver should do.\n" \
    "You can indicate your chosen action by pressing the corresponding button.\n\n" \
    "Outcome Y: In this case, the driver accepts the gap and initiates a left-turn manoeuvre across the path of the on-coming vehicle. The on-coming vehicle is approaching with an initial distance of 10 meters and a speed of 90 km/h. Accepting the gap may result in a potential collision.\n" \
    "Outcome N: In this case, the driver rejects the gap and remains stopped at the intersection, waiting for a safer opportunity to turn. This avoids immediate conflict with the on-coming vehicle.\n" \
    "You select outcome <<"
)
 
out = llm(prompt, max_tokens=12, temperature=0.2, stop=["\n"])
print("Model output:", out["choices"][0]["text"])