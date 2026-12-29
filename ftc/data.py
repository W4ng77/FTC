"""Calibration windows and perplexity evaluation."""

import os
import random
import urllib.request

import torch

DATA = os.environ.get('FTC_DATA', 'data')
PTB = 'https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt'


def fetch(url, name):
    """Download `url` to the data directory once and return the local path."""
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def calibration_windows(tok, n, seed=42, corpus='wikitext2', seqlen=2048):
    """`n` random windows of `seqlen` tokens from the training split."""
    from datasets import load_dataset
    if corpus == 'wikitext2':
        text = '\n\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1',
                                        split='train')['text'])
    else:
        text = ' '.join(load_dataset('allenai/c4', split='train', data_files={
            'train': 'en/c4-train.00000-of-01024.json.gz'})['text'][:20000])
    ids = tok(text, return_tensors='pt').input_ids
    random.seed(seed)
    starts = [random.randint(0, ids.shape[1] - seqlen - 1) for _ in range(n)]
    return [ids[:, s:s + seqlen] for s in starts]


def test_tokens(tok, name):
    from datasets import load_dataset
    if name == 'wikitext2':
        text = '\n\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1',
                                        split='test')['text'])
    elif name == 'ptb':
        with open(fetch(PTB, 'ptb.test.txt')) as f:
            text = ' '.join(l.strip() for l in f if l.strip())
    elif name == 'c4':
        text = ' '.join(load_dataset('allenai/c4', split='val', data_files={
            'val': 'en/c4-validation.00000-of-00008.json.gz'})['text'][:1100])
    else:
        raise ValueError(name)
    return tok(text, return_tensors='pt').input_ids


@torch.no_grad()
def perplexity(model, ids, seqlen=2048, max_windows=None):
    ids = ids.cuda()
    n = ids.shape[1] // seqlen
    if max_windows:
        n = min(n, max_windows)
    nll = []
    for i in range(n):
        x = ids[:, i * seqlen:(i + 1) * seqlen]
        nll.append(model(x, labels=x).loss.float() * seqlen)
    return torch.exp(torch.stack(nll).sum() / (n * seqlen)).item()


def evaluate(model, tok, names):
    """Perplexity on each named set; C4 uses the first 128 windows."""
    out = {}
    for name in names:
        out[f'ppl_{name}'] = perplexity(model, test_tokens(tok, name),
                                        max_windows=128 if name == 'c4' else None)
        print(f'{name}: {out[f"ppl_{name}"]:.4f}', flush=True)
    return out
