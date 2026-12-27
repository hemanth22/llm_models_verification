#!/usr/bin/env python
"""Linux inference preflight for Hugging Face PyTorch causal language models.
Python 3.10+. No pip dependencies for inventory. Does not install packages,
change limits or download weights. --smoke uses local safetensors only.
Exit 0: no detected blocker (review warnings), 1: blocker, 2: incomplete/usage.
"""
import argparse
import importlib.metadata as md
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

G = 1024**3
MODEL = 'ibm-granite/granite-4.0-350m'
# https://huggingface.co/ibm-granite/granite-4.0-350m/blob/main/config.json
# Rounded from the 705 MB BF16 checkpoint and 715 MB repository.
PROFILE = dict(model_type='granitemoehybrid', hidden_size=1024,
               num_hidden_layers=28, num_attention_heads=16,
               num_key_value_heads=4, max_position_embeddings=32768,
               layer_types=['attention']*28, torch_dtype='bfloat16')


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ''


def fetch(url):
    with urlopen(url, timeout=10) as response:
        data = response.read(8_000_001)
    if len(data) > 8_000_000:
        raise ValueError('metadata too large')
    return json.loads(data)


def metadata(model, offline):
    if not offline:
        try:
            info = fetch('https://huggingface.co/api/models/'+model+'?blobs=true')
            sha = info['sha']
            config = fetch(f'https://huggingface.co/{model}/resolve/{sha}/config.json')
            files = [f for f in info['siblings'] if '/' not in f['rfilename']]

            return config, files, f'Hugging Face @ {sha[:12]}'
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'[WARN] online metadata unavailable: {exc}')
    snap = snapshot(model)
    if snap:
        try:
            config = json.loads((snap/'config.json').read_text())
            files = [dict(rfilename=p.name, size=p.stat().st_size)
                     for p in snap.iterdir() if p.is_file()]
            return config, files, f'local cache {snap}'
        except (OSError, ValueError) as exc:
            print(f'[WARN] local metadata unreadable: {exc}')
    if model == MODEL:
        return dict(PROFILE), [dict(rfilename='model.safetensors',
                                    size=705_000_000)], 'built-in profile'
    return None, [], 'none'


def snapshot(model):
    """Newest cached snapshot holding a config.json, or None."""
    home = os.environ.get('HF_HOME') or Path.home()/'.cache/huggingface'
    hub = Path(os.environ.get('HF_HUB_CACHE') or Path(home)/'hub')
    base = hub/('models--'+model.replace('/', '--'))/'snapshots'
    found = [p.parent for p in base.glob('*/config.json')]
    return max(found, key=lambda p: p.stat().st_mtime, default=None)


def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def available_memory():
    """MemAvailable, reduced to any tighter cgroup v2 limit on this process."""
    match = re.search(r'^MemAvailable:\s+(\d+) kB', read('/proc/meminfo'), re.M)
    if not match:
        return None
    free = int(match[1])*1024
    match = re.search(r'^0::(/.*)$', read('/proc/self/cgroup'), re.M)
    if match:
        root = Path('/sys/fs/cgroup')
        group = root/match[1].lstrip('/')
        while group != root and root in group.parents:
            limit, used = read(group/'memory.max'), read(group/'memory.current')
            if limit.isdigit() and used.isdigit():
                free = min(free, max(0, int(limit)-int(used)))
            group = group.parent
    return free


def gpus():
    if not shutil.which('nvidia-smi'):
        return []
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.free,driver_version',
             '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return out.stdout.strip().splitlines() if out.returncode == 0 else []


def kv_bytes(config, context):
    """16-bit KV cache for one sequence; None if the config lacks the fields."""
    try:
        heads = config['num_attention_heads']
        layers = config.get('layer_types')
        count = (sum('attention' in x for x in layers) if layers
                 else config['num_hidden_layers'])
        dim = config.get('head_dim') or config['hidden_size']//heads
        kv = config.get('num_key_value_heads') or heads
        return 2*count*kv*dim*context*2
    except (KeyError, TypeError):
        return None


SMOKE = '''
import sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
path = sys.argv[1]
start = time.time()
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    path, local_files_only=True, use_safetensors=True, dtype="auto").eval()
print(f"loaded in {time.time()-start:.1f}s, dtype {model.dtype}")
ids = tok("The capital of France is", return_tensors="pt")
start = time.time()
with torch.inference_mode():
    out = model.generate(**ids, max_new_tokens=16, do_sample=False)
new = out.shape[1]-ids["input_ids"].shape[1]
if new < 1:
    sys.exit("no tokens generated")
print(f"{new} tokens in {time.time()-start:.1f}s:", repr(tok.decode(out[0])))
'''


def smoke(model):
    """Return (status, detail) from a short CPU generation in a child process."""
    snap = snapshot(model)
    if not snap or not list(snap.glob('*.safetensors')):
        return 'INCOMPLETE', ('no local safetensors; first run: '
                              f'hf download {model}')
    env = dict(os.environ, HF_HUB_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
    try:
        run = subprocess.run([sys.executable, '-c', SMOKE, str(snap)], cwd='/',
                             env=env, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return 'INCOMPLETE', 'timed out after 300s'
    if run.returncode:
        return 'BLOCK', f'exit {run.returncode}: ' + run.stderr.strip()[-1500:]
    return 'OK', run.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('model', nargs='?', default=MODEL)
    parser.add_argument('--context', type=int, default=4096,
                        help='tokens to size the KV cache for (default 4096)')
    parser.add_argument('--offline', action='store_true',
                        help='use only cached or built-in metadata')
    parser.add_argument('--smoke', action='store_true',
                        help='load local safetensors and generate 16 tokens on CPU')
    args = parser.parse_args()
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', args.model):
        parser.error('model must look like owner/name')
    if args.context < 1:
        parser.error('--context must be positive')

    seen = set()

    def report(status, text):
        seen.add(status)
        print(f'[{status}] {text}')

    print(f'Model: {args.model}')
    if platform.system() != 'Linux':
        report('INCOMPLETE', 'this check supports Linux only')
        return 2
    report('OK' if sys.version_info >= (3, 10) else 'BLOCK',
           f'Python {platform.python_version()} ({sys.executable})')
    report('OK', f'{platform.machine()}, kernel {platform.release()}, '
                 f'{len(os.sched_getaffinity(0))} usable CPUs')

    config, files, source = metadata(args.model, args.offline)
    weights = 0
    if config is None:
        report('INCOMPLETE', 'no model metadata found')
    else:
        report('OK', f"metadata: {source}; type {config.get('model_type')}, "
                     f"dtype {config.get('dtype') or config.get('torch_dtype')}")
        weights = sum(f.get('size') or 0 for f in files
                      if f['rfilename'].endswith('.safetensors'))
        if weights:
            report('OK', f'safetensors weights: {weights/G:.2f} GiB')
        else:
            report('INCOMPLETE', 'no safetensors weights with a known size')
        limit = config.get('max_position_embeddings')
        if limit and args.context > limit:
            report('BLOCK', f'context {args.context} exceeds model limit {limit}')
        if config.get('auto_map'):
            report('WARN', 'model uses custom remote code; review it first')

    for name in ('torch', 'transformers', 'safetensors'):
        found = version(name)
        report('OK' if found else 'BLOCK', f"{name} {found or 'not installed'}")

    cards = gpus()
    for card in cards:
        report('OK', f'GPU: {card}')
    if not cards:
        report('WARN', 'no usable NVIDIA GPU found; expect CPU inference')

    free = available_memory()
    if weights and free is not None:
        cache = kv_bytes(config, args.context)
        if cache is None:
            report('WARN', 'KV cache size unknown; estimate covers weights only')
        need = int(weights*1.2) + (cache or 0) + G
        status = ('OK' if need <= free else
                  'WARN' if cards or weights <= free else 'BLOCK')
        report(status, f'RAM: about {need/G:.2f} GiB needed at {args.context} '
                       f'tokens (estimate), {free/G:.2f} GiB available')
    soft = resource.getrlimit(resource.RLIMIT_AS)[0]
    if soft != resource.RLIM_INFINITY:
        report('WARN', f'address space limited to {soft/G:.2f} GiB (ulimit -v)')

    snap = snapshot(args.model)
    if snap and list(snap.glob('*.safetensors')):
        report('OK', f'weights cached: {snap}')
    elif weights:
        disk = shutil.disk_usage(Path.home()).free
        report('OK' if disk > weights*1.1 else 'BLOCK',
               f'weights not cached; {disk/G:.1f} GiB free in home')

    if args.smoke:
        status, detail = smoke(args.model)
        report(status, f'smoke test: {detail}')

    code = 1 if 'BLOCK' in seen else 2 if 'INCOMPLETE' in seen else 0
    print('Result:', ('no blocker detected' + (' (review warnings)'
          if 'WARN' in seen else ''), 'blocker found', 'incomplete')[code])
    return code


if __name__ == '__main__':
    sys.exit(main())
