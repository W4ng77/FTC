"""Compress the attention of a model and measure perplexity.

    python compress.py --method ftc --model llama3 --ratio 0.2

Writes outputs/<tag>.json (settings, per-layer record, perplexity) and, with
--save, outputs/<tag>.pt (compressed attention weights for eval_tasks.py).
"""

import argparse
import json
import os
import time

import torch

from ftc import baselines, compress, data, lestd, models

FTC = dict(windows=256, alpha=0.02, refits=2, anchor=0.5, mu=1.0, core='sparse', layout='auto',
           whiten=True, slice_norm=True, charge_index=True)
ENH_LESTD = dict(windows=128, alpha=0.02, refits=1, anchor=0.0, mu=0.1, core='sparse',
                 layout='head-concat', whiten=False, slice_norm=True, charge_index=False)
PRESETS = {
    'ftc': FTC,
    'seq-svd': {**FTC, 'no_joint': True},
    'enh-lestd': ENH_LESTD,
    'tllm-gen': {**ENH_LESTD, 'core': 'dense', 'slice_norm': False},
    'lestd': dict(alpha=0.02, refits=2),
    'svd-llm': dict(windows=256),
    'basis': dict(windows=256),
    'mpifa': dict(windows=256),
    'dense': {},
}


def parse_args(argv=None):
    on_off = argparse.BooleanOptionalAction
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--method', choices=PRESETS, required=True)
    p.add_argument('--model', choices=models.MODELS, required=True)
    p.add_argument('--ratio', type=float, help='kept fraction of the attention parameters')
    p.add_argument('--tag', help='output name (default: method_model_ratio)')
    p.add_argument('--out', default='outputs')
    p.add_argument('--evals', default='wikitext2', help='comma list of wikitext2, ptb, c4')
    p.add_argument('--save', action='store_true', help='save the compressed weights')
    p.add_argument('--offload', action='store_true',
                   help='keep the model on the CPU and move one layer at a time (Qwen3-32B)')

    g = p.add_argument_group('calibration')
    g.add_argument('--windows', type=int, help='calibration windows of 2048 tokens')
    g.add_argument('--corpus', choices=['wikitext2', 'c4'], default='wikitext2')
    g.add_argument('--seed', type=int, default=42)
    g.add_argument('--mpifa-windows', type=int, default=128,
                   help='windows of the MPIFA reconstruction')

    g = p.add_argument_group('FTC settings and ablations (defaults depend on --method)')
    g.add_argument('--alpha', type=float, help='fraction of the core pruned per round')
    g.add_argument('--refits', type=int, help='refit sweeps per pruning round')
    g.add_argument('--anchor', type=float, help='weight of the dense model in the statistics')
    g.add_argument('--mu', type=float, help='pull of the W_O target towards the original W_O, '
                                            'relative to the mean input energy')
    g.add_argument('--beta', type=float, default=0.5, help='allocator weight of pruned energy')
    g.add_argument('--damping', type=float, default=1e-4, help='relative whitening damping')
    g.add_argument('--core', choices=['sparse', '2:4', 'dense'])
    g.add_argument('--layout', choices=['auto', 'head-concat', 'repeat-expand'],
                   help='auto fits both layouts per layer and keeps the better one')
    g.add_argument('--r1', type=int, help='fixed input rank (default: allocator)')
    g.add_argument('--r2', type=int, help='fixed head rank (default: allocator)')
    g.add_argument('--whiten', action=on_off, help='activation-induced metric for Q/K/V')
    g.add_argument('--slice-norm', action=on_off, help='slice-wise normalization')
    g.add_argument('--charge-index', action=on_off, help='count the core index in the budget')
    g.add_argument('--o-target', action=on_off, default=True, help='dense-output target for W_O')
    g.add_argument('--qkv-target', action=on_off, default=False,
                   help='dense-output target for Q/K/V as well')
    g.add_argument('--no-joint', action='store_true', default=None, help='one SVD per matrix')
    g.add_argument('--no-sequential', action='store_true',
                   help='use dense-model statistics in every layer')
    args = p.parse_args(argv)
    for k, v in PRESETS[args.method].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    args.no_joint = bool(args.no_joint)
    if args.method != 'dense' and not (args.ratio and 0 < args.ratio < 1):
        p.error('--ratio must lie between 0 and 1')
    if args.damping <= 0:
        p.error('--damping must be positive')
    args.tag = args.tag or '_'.join([args.method, args.model] +
                                    ([str(args.ratio)] if args.ratio else []))
    return args


def dense_grams(model, arch, tok, args):
    """Input Grams of the dense model, cached on disk."""
    path = os.path.join(args.out, f'grams_{args.model}_{args.corpus}_n{args.windows}_s{args.seed}.pt')
    if not os.path.exists(path):
        windows = data.calibration_windows(tok, args.windows, args.seed, args.corpus)
        torch.save(baselines.collect_grams(model, arch, windows, args.offload), path)
    return torch.load(path, map_location='cpu')


def run(args, model, arch, tok):
    if args.method in ('ftc', 'seq-svd', 'enh-lestd', 'tllm-gen'):
        windows = data.calibration_windows(tok, args.windows, args.seed, args.corpus)
        return compress.compress_model(model, arch, windows, args)
    if args.method == 'lestd':
        return lestd.compress_model(arch, args.ratio, args.r1 or arch.d, args.r2 or arch.dh,
                                    alpha=args.alpha, refits=args.refits)
    if args.method != 'dense':
        grams = dense_grams(model, arch, tok, args)
        if args.method == 'svd-llm':
            baselines.svd_llm(arch, grams, args.ratio)
        elif args.method == 'basis':
            baselines.basis_sharing(arch, grams, args.ratio)
        else:
            windows = data.calibration_windows(tok, args.mpifa_windows, 3, args.corpus)
            baselines.mpifa(model, arch, grams, windows, args.ratio, offload=args.offload)
    return []


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    model, tok = models.load_model(args.model, args.offload,
                                   torch.float16 if args.method == 'lestd' else None)
    arch = models.Arch(model)
    t0 = time.time()
    layers = run(args, model, arch, tok)
    result = {**vars(args), 'compress_seconds': time.time() - t0}
    if layers:
        q, o = arch.qkv_params, arch.o_params
        kept = sum(r['ratio'] * q + r['ratio_o'] * o for r in layers)
        # parameter values only; the index of a sparse core is not in this number
        result['ratio_values'] = kept / (len(layers) * (q + o))
    if args.save:
        models.save_weights(arch, os.path.join(args.out, args.tag + '.pt'))
    if args.offload:
        model = models.spread(model, arch)
    result.update(data.evaluate(model, tok, args.evals.split(',')), layers=layers)
    with open(os.path.join(args.out, args.tag + '.json'), 'w') as f:
        json.dump(result, f, indent=1)
    return result


if __name__ == '__main__':
    main()
