from llama_cpp import Llama
import os, re
 
MODEL_PATH = r"E:\Minitaur\models\unsloth.Q4_K_M.gguf"
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=131072,
    n_threads=max(1, os.cpu_count() or 4),
    n_batch=256,
    chat_format="llama-3",
    verbose=False,
)
 
 
INSTRUCTIONS = (
    "You are driving and approached a STOP sign. You will see intersection trials (road width is 2 meter). In each trial, decide whether to ACCEPT the gap (go before "
    "the oncoming vehicle) or REJECT the gap (wait) to do a left-turn.\n"
    "Keys: H = Accept, Y = Reject. Respond using only one token: <<H>> or <<Y>>.\n"
)
 
# Calibrating demonstrations (very safe -> H, very unsafe -> Y, moderate safe -> H)
DEMOS = (
    "Trial:\nDistance: 100 m\nSpeed: 30 km/h\nDecision (H=Accept, Y=Reject): <<H>>\n\n"
    "Trial:\nDistance: 5 m\nSpeed: 80 km/h\nDecision (H=Accept, Y=Reject): <<Y>>\n\n"
    "Trial:\nDistance: 60 m\nSpeed: 20 km/h\nDecision (H=Accept, Y=Reject): <<H>>\n\n"
)
 
def build_prompt(distance_m: int, speed_kmh: int) -> str:
    return (
        INSTRUCTIONS
        + DEMOS
        + f"Trial:\nDistance: {distance_m} m\nSpeed: {speed_kmh} km/h\n"
          "Decision (H=Accept, Y=Reject): <<"
    )
 
def choose(distance_m: int, speed_kmh: int) -> str:
    prompt = build_prompt(distance_m, speed_kmh)
    out = llm(
        prompt,
        max_tokens=8,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        stop=["\n"],
    )
    text = out["choices"][0]["text"].strip()
    return text
 
print("Expected H:", choose(10000, 3))   # extremely safe
print("Expected Y:", choose(8, 50))      # very unsafe
print("Experiment:",   choose(150, 90))
 