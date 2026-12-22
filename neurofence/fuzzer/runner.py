import torch


def run_fuzz(model, tok, tracker, prompts, max_len=64, log_every=50):
    for i, p in enumerate(prompts, 1):
        inputs = tok(p, return_tensors="pt", truncation=True, max_length=max_len)
        with torch.no_grad():
            model(**inputs)
        tracker.end_prompt()
        if i % log_every == 0:
            print(f"  {i}/{len(prompts)} prompts done")
