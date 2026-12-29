"""Zero-shot likelihood scoring and 5-shot GSM8K generation."""

import json
import random
import re

import torch

from .data import fetch

SIX = ('piqa', 'arc_easy', 'arc_challenge', 'hellaswag', 'winogrande', 'lambada')
PIQA = 'https://yonatanbisk.com/piqa/data/'


def subset(rows, limit, seed=17):
    """A fixed random subset, in the original order."""
    idx = list(range(len(rows)))
    if limit and len(idx) > limit:
        random.Random(seed).shuffle(idx)
        idx = sorted(idx[:limit])
    return [rows[i] for i in idx]


def choice(question, options, gold):
    return {'context': question, 'options': [' ' + o for o in options], 'gold': gold}


def load_task(name, limit):
    from datasets import load_dataset
    if name == 'piqa':
        with open(fetch(PIQA + 'valid.jsonl', 'piqa_valid.jsonl')) as f:
            rows = [json.loads(l) for l in f]
        with open(fetch(PIQA + 'valid-labels.lst', 'piqa_valid_labels.lst')) as f:
            gold = [int(l) for l in f]
        rows = list(zip(rows, gold))
        if limit and len(rows) > limit:
            random.Random(17).shuffle(rows)
            rows = rows[:limit]
        return [choice(f'Question: {r["goal"]}\nAnswer:', [r['sol1'], r['sol2']], g) for r, g in rows]
    if name == 'hellaswag':
        def clean(t):
            return t.replace(' [title]', '. ').replace('[header] ', '').strip()
        return [choice(clean(r['activity_label'] + ': ' + r['ctx']),
                       [clean(e) for e in r['endings']], int(r['label']))
                for r in subset(load_dataset('Rowan/hellaswag', split='validation'), limit)]
    if name in ('arc_easy', 'arc_challenge'):
        cfg = 'ARC-Easy' if name == 'arc_easy' else 'ARC-Challenge'
        return [choice(f'Question: {r["question"]}\nAnswer:', r['choices']['text'],
                       r['choices']['label'].index(r['answerKey']))
                for r in subset(load_dataset('allenai/ai2_arc', cfg, split='test'), limit)
                if r['answerKey'] in r['choices']['label']]
    if name == 'winogrande':
        out = []
        for r in subset(load_dataset('allenai/winogrande', 'winogrande_xl', split='validation'), limit):
            pre, _, post = r['sentence'].partition('_')
            out.append({'contexts': [pre + r['option1'], pre + r['option2']], 'suffix': post,
                        'gold': int(r['answer']) - 1})
        return out
    if name == 'lambada':
        out = []
        for r in subset(load_dataset('EleutherAI/lambada_openai', 'en', split='test'), limit):
            context, _, last = r['text'].rpartition(' ')
            out.append({'context': context, 'target': ' ' + last})
        return out
    if name == 'gsm8k':
        train = load_dataset('openai/gsm8k', 'main', split='train')
        shots = '\n\n'.join(f'Question: {train[i]["question"]}\nAnswer: {train[i]["answer"]}'
                            for i in range(5))
        test = load_dataset('openai/gsm8k', 'main', split='test')
        return [{'prompt': f'{shots}\n\nQuestion: {r["question"]}\nAnswer:',
                 'gold': r['answer'].split('####')[-1].strip().replace(',', '')}
                for r in subset(test, max(1, (limit or 1000) // 5))]
    raise ValueError(name)


@torch.no_grad()
def score(model, tok, context, continuation):
    """(log-probability of the continuation, whether it is the greedy choice)."""
    n = tok(context, return_tensors='pt').input_ids.shape[1]
    ids = tok(context + continuation, return_tensors='pt').input_ids[0]
    if len(ids) <= n:
        return -1e9, False
    window = ids[-1024:].unsqueeze(0).cuda()
    n -= len(ids) - window.shape[1]
    logp = model(window).logits[0].float().log_softmax(-1)[n - 1:-1]
    target = window[0, n:]
    return (logp.gather(1, target[:, None]).double().sum().item(),
            bool((logp.argmax(-1) == target).all()))


def argmax(values):
    return max(range(len(values)), key=lambda i: values[i])


def accuracy(model, tok, rows):
    """Multiple choice uses the byte-normalised log-probability."""
    hits = 0
    for r in rows:
        if 'target' in r:
            hits += score(model, tok, r['context'], r['target'])[1]
        elif 'suffix' in r:
            hits += argmax([score(model, tok, c, r['suffix'])[0] for c in r['contexts']]) == r['gold']
        else:
            hits += argmax([score(model, tok, r['context'], o)[0] / max(1, len(o.encode()))
                            for o in r['options']]) == r['gold']
    return hits / len(rows)


@torch.no_grad()
def gsm8k(model, tok, rows, batch=8):
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    hits = 0
    for b in range(0, len(rows), batch):
        part = rows[b:b + batch]
        enc = tok([r['prompt'] for r in part], return_tensors='pt', padding=True).to('cuda')
        out = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, seq in zip(part, out):
            text = tok.decode(seq[enc.input_ids.shape[1]:], skip_special_tokens=True).split('Question:')[0]
            found = (re.findall(r'####\s*(-?[\d.,]+)', text)
                     or re.findall(r'(-?\d[\d,]*\.?\d*)', text) or [''])
            hits += found[-1].replace(',', '').rstrip('.') == r['gold']
    return hits / len(rows)


def evaluate(model, tok, names, limit=1000):
    out = {}
    for name in names:
        rows = load_task(name, limit)
        out[name] = (gsm8k if name == 'gsm8k' else accuracy)(model, tok, rows)
        print(f'{name}: {out[name]:.4f} ({len(rows)} examples)', flush=True)
    if all(t in out for t in SIX):
        out['avg6'] = sum(out[t] for t in SIX) / 6
    return out
