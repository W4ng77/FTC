"""Downstream accuracy of a model, dense or with weights saved by compress.py.

    python eval_tasks.py --model llama3 --weights outputs/ftc_llama3_0.2.pt

avg6 is the mean of the six zero-shot tasks; GSM8K is 5-shot. Each zero-shot
task uses up to --limit examples, GSM8K a fifth of that.
"""

import argparse
import json
import os

from ftc import models, tasks


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', choices=models.MODELS, required=True)
    p.add_argument('--weights', help='omit to evaluate the dense model')
    p.add_argument('--tasks', default=','.join(tasks.SIX + ('gsm8k',)))
    p.add_argument('--limit', type=int, default=1000)
    p.add_argument('--offload', action='store_true', help='spread the model over GPUs and CPU')
    p.add_argument('--out', default='outputs')
    args = p.parse_args()

    model, tok = models.load_model(args.model, args.offload)
    arch = models.Arch(model)
    name = f'dense_{args.model}'
    if args.weights:
        models.load_weights(arch, args.weights)
        name = os.path.splitext(os.path.basename(args.weights))[0]
    if args.offload:
        model = models.spread(model, arch)
    result = {**vars(args), **tasks.evaluate(model, tok, args.tasks.split(','), args.limit)}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f'tasks_{name}.json'), 'w') as f:
        json.dump(result, f, indent=1)


if __name__ == '__main__':
    main()
