"""Model loading and generation. Greedy decoding never inherits the model's bundled sampling defaults."""
from . import prompts

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
MODEL_REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'


def load_base(device='cuda'):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    # Never download: the model must already be in the project cache (HF_HOME). local_files_only makes a missing
    # cache an error instead of a silent network download.
    import os
    if not os.environ.get('HF_HOME'):
        raise RuntimeError('HF_HOME must point at the project model cache (e.g. ~/project2/hf)')
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, padding_side='left', local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REVISION, torch_dtype=torch.bfloat16,
                                                 attn_implementation='sdpa', local_files_only=True).to(device)
    g = model.generation_config  # bundled: repetition_penalty 1.1, top_p 0.8, top_k 20, temperature 0.7
    g.repetition_penalty, g.temperature, g.top_p, g.top_k = 1.0, None, None, None
    return model, tok


def prompt_texts(tok, prompt_name, expressions):
    return [tok.apply_chat_template(prompts.build(prompt_name, e), tokenize=False, add_generation_prompt=True)
            for e in expressions]


def generate(model, tok, expressions, prompt_name, max_new=128, batch=128, sample=False, temperature=1.0, n=1):
    """Returns one record per completion: {'src': question index, 'text', 'n_tokens', 'eos'}."""
    import torch
    assert max_new <= 128, 'inference rule: at most 128 new tokens'
    stop = {tok.eos_token_id, tok.pad_token_id}
    texts = prompt_texts(tok, prompt_name, expressions)
    was_training = model.training
    model.eval()
    out = []
    k = n if sample else 1
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
            kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, use_cache=True, repetition_penalty=1.0)
            if sample:
                kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0, num_return_sequences=n)
            else:
                kw.update(do_sample=False)
            ids = model.generate(**enc, **kw)[:, enc['input_ids'].shape[1]:]
            for j in range(ids.shape[0]):
                row = ids[j].tolist()
                end = next((t for t, x in enumerate(row) if x in stop), -1)
                toks = row[:end] if end >= 0 else row
                out.append({'src': i + j // k, 'text': tok.decode(toks, skip_special_tokens=True),
                            'n_tokens': (end + 1) if end >= 0 else len(row), 'eos': end >= 0})
    if was_training:
        model.train()
    return out
