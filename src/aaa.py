



from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

try:
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:
    raise ImportError(
        'Install required packages first: pip install torch transformers datasets pandas matplotlib accelerate safetensors'
    ) from exc

ROOT = Path.cwd().resolve()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent

DATA_DIR = ROOT / 'data'
CACHE_DIR = DATA_DIR / 'cache'
STATS_DIR = DATA_DIR / 'stats'
RESULTS_DIR = DATA_DIR / 'results'
FIGURES_DIR = DATA_DIR / 'figures'

for d in [CACHE_DIR, STATS_DIR, RESULTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
COV_DTYPE = torch.float32

print('ROOT:', ROOT)
print('DEVICE:', DEVICE)
print('MODEL DTYPE:', DTYPE)
print('CUDA devices:', torch.cuda.device_count())


@dataclass
class ModelSpec:
    key: str
    label: str
    hf_id: str
    role: str
    token_budget: int
    seq_len: int
    batch_size: int
    is_moe: bool = False
    trust_remote_code: bool = False


MODEL_SPECS: Dict[str, ModelSpec] = {
    'gpt2_small': ModelSpec(
        key='gpt2_small', label='GPT-2 small', hf_id='openai-community/gpt2',
        role='small dense baseline', token_budget=300_000, seq_len=512, batch_size=8,
    ),
    'gpt2_medium': ModelSpec(
        key='gpt2_medium', label='GPT-2 medium', hf_id='openai-community/gpt2-medium',
        role='same-family scale', token_budget=300_000, seq_len=512, batch_size=4,
    ),
    'pythia_1_4b': ModelSpec(
        key='pythia_1_4b', label='Pythia-1.4B', hf_id='EleutherAI/pythia-1.4b',
        role='intermediate dense bridge', token_budget=250_000, seq_len=512, batch_size=2,
    ),
    'llama2_7b': ModelSpec(
        key='llama2_7b', label='Llama-2-7B base', hf_id='meta-llama/Llama-2-7b-hf',
        role='modern dense base', token_budget=150_000, seq_len=512, batch_size=1,
    ),
    'llama2_7b_chat': ModelSpec(
        key='llama2_7b_chat', label='Llama-2-7B chat', hf_id='meta-llama/Llama-2-7b-chat-hf',
        role='matched instruction/chat', token_budget=150_000, seq_len=512, batch_size=1,
    ),
    'mixtral_8x7b': ModelSpec(
        key='mixtral_8x7b', label='Mixtral-8x7B', hf_id='mistralai/Mixtral-8x7B-v0.1',
        role='MoE architecture contrast', token_budget=75_000, seq_len=512, batch_size=1, is_moe=True,
    ),
}

FULL_PHASE1_MODEL_KEYS = [
    'gpt2_small',
    'gpt2_medium',
    'pythia_1_4b',
    'llama2_7b',
    'llama2_7b_chat',
    'mixtral_8x7b',
]

RUN_MODEL_KEYS = FULL_PHASE1_MODEL_KEYS

pd.DataFrame([asdict(MODEL_SPECS[k]) for k in FULL_PHASE1_MODEL_KEYS])



DATASET_NAME = 'Salesforce/wikitext'
DATASET_CONFIG = 'wikitext-103-v1'
DATASET_SPLIT = 'validation'
from datasets import load_dataset

ds = load_dataset(
    "Salesforce/wikitext",
    "wikitext-103-v1",
    split="validation"
)

texts = [x['text'].strip() for x in ds if x.get('text') and x['text'].strip()]
max_docs = None
if max_docs is not None:
    texts = texts[:max_docs]
print(f'Loaded {len(texts):,} non-empty text segments from {DATASET_NAME}/{DATASET_CONFIG}/{DATASET_SPLIT}')
TEXTS =texts
TEXTS[:2]

def load_tokenizer(spec: ModelSpec):
    tok = AutoTokenizer.from_pretrained(spec.hf_id, trust_remote_code=spec.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def build_token_batches(tokenizer, texts: List[str], token_budget: int, seq_len: int, batch_size: int) -> List[Dict[str, torch.Tensor]]:
    token_ids: List[int] = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        token_ids.extend(ids)
        if len(token_ids) >= token_budget + seq_len:
            break

    usable = min(len(token_ids), token_budget)
    usable = (usable // seq_len) * seq_len
    token_ids = token_ids[:usable]
    arr = torch.tensor(token_ids, dtype=torch.long).view(-1, seq_len)

    batches = []
    for start in range(0, arr.shape[0], batch_size):
        input_ids = arr[start:start + batch_size]
        attention_mask = torch.ones_like(input_ids)
        batches.append({'input_ids': input_ids, 'attention_mask': attention_mask})

    print(f'Built {len(batches):,} batches, {usable:,} tokens, seq_len={seq_len}, batch_size={batch_size}')
    return batches


class RunningCovariance:
    def __init__(self, dim: int, dtype: torch.dtype = COV_DTYPE, sample_limit: int = 512):
        self.dim = dim
        self.n = 0
        self.mean = torch.zeros(dim, dtype=dtype, device='cpu')
        self.m2 = torch.zeros((dim, dim), dtype=dtype, device='cpu')
        self.sample_limit = sample_limit
        self._sample_chunks: List[torch.Tensor] = []
        self._sample_n = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().reshape(-1, self.dim).to(device='cpu', dtype=self.mean.dtype)
        if x.numel() == 0:
            return
        if self._sample_n < self.sample_limit:
            take = min(self.sample_limit - self._sample_n, x.shape[0])
            self._sample_chunks.append(x[:take].clone())
            self._sample_n += take
        batch_n = x.shape[0]
        batch_mean = x.mean(dim=0)
        xc = x - batch_mean
        batch_m2 = xc.T @ xc

        if self.n == 0:
            self.n = batch_n
            self.mean = batch_mean
            self.m2 = batch_m2
            return

        total_n = self.n + batch_n
        delta = batch_mean - self.mean
        self.m2 = self.m2 + batch_m2 + torch.outer(delta, delta) * (self.n * batch_n / total_n)
        self.mean = self.mean + delta * (batch_n / total_n)
        self.n = total_n

    def covariance(self) -> torch.Tensor:
        if self.n < 2:
            raise ValueError('Need at least two observations for covariance')
        return self.m2 / (self.n - 1)

    def sample(self) -> torch.Tensor:
        if not self._sample_chunks:
            return torch.empty((0, self.dim), dtype=self.mean.dtype)
        return torch.cat(self._sample_chunks, dim=0)


def metric_from_eigenvalues(vals: np.ndarray) -> Dict[str, float]:
    vals = np.asarray(vals, dtype=np.float64)
    vals = np.maximum(vals, 0.0)
    total = vals.sum()
    d = len(vals)
    if total <= 0:
        return {'d_pr': np.nan, 'd_pr_norm': np.nan, 'd_entropy': np.nan, 'd_entropy_norm': np.nan}

    p = vals / total
    d_pr = (total ** 2) / np.square(vals).sum()
    nz = p[p > 0]
    d_entropy = float(np.exp(-(nz * np.log(nz)).sum()))
    csum = np.cumsum(p)

    out = {
        'd_pr': float(d_pr),
        'd_pr_norm': float(d_pr / d),
        'd_entropy': float(d_entropy),
        'd_entropy_norm': float(d_entropy / d),
        'stable_rank': float(total / vals[0]) if vals[0] > 0 else 0.0,
        'top1_share': float(p[:1].sum()),
        'top10_share': float(p[:10].sum()),
        'top32_share': float(p[:32].sum()),
        'k90': int(np.searchsorted(csum, 0.90) + 1),
        'k95': int(np.searchsorted(csum, 0.95) + 1),
    }

    lo, hi = 10, min(200, d)
    if hi > lo + 5:
        ranks = np.arange(lo, hi)
        y = np.log(vals[lo:hi] + 1e-30)
        out['log_spectrum_slope_10_200'] = float(np.polyfit(ranks, y, deg=1)[0])
    else:
        out['log_spectrum_slope_10_200'] = np.nan
    return out


def sample_svd_metrics(x: torch.Tensor, topk_components: Iterable[int] = (4, 8, 16, 32)) -> Dict[str, Any]:
    if x.shape[0] < 2:
        return {
            'sv_effective_rank': np.nan,
            'sv_stable_rank': np.nan,
            'sv_participation_ratio': np.nan,
            'cos_sim_mean': np.nan,
            'cos_sim_std': np.nan,
            'twonn_id': np.nan,
            **{f've_{k}': np.nan for k in topk_components},
        }

    x = x.float()
    x_centered = x - x.mean(dim=0, keepdim=True)
    _, s, _ = torch.linalg.svd(x_centered, full_matrices=False)
    s = s[s > 1e-10]
    if len(s) == 0:
        return {
            'sv_effective_rank': np.nan,
            'sv_stable_rank': np.nan,
            'sv_participation_ratio': np.nan,
            'cos_sim_mean': np.nan,
            'cos_sim_std': np.nan,
            'twonn_id': np.nan,
            **{f've_{k}': np.nan for k in topk_components},
        }

    p = s / s.sum()
    s2 = s ** 2
    total_s2 = s2.sum().item()
    spec_s2 = s2[0].item()
    sv_effective_rank = math.exp(-(p * torch.log(p)).sum().item())
    sv_stable_rank = total_s2 / spec_s2 if spec_s2 > 0 else 0.0
    den = (s2 ** 2).sum().item()
    sv_participation_ratio = (total_s2 ** 2) / den if den > 0 else 0.0

    x_norm = F.normalize(x, dim=-1)
    sim = x_norm @ x_norm.T
    mask = ~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
    sim_vals = sim[mask]

    dist = torch.cdist(x, x, p=2)
    dist.fill_diagonal_(float('inf'))
    nn = dist.topk(2, dim=1, largest=False).values
    ratio = (nn[:, 1].clamp(min=1e-12) / nn[:, 0].clamp(min=1e-12)).cpu().numpy()
    ratio = ratio[ratio > 1.0]
    twonn_id = 1.0 / float(np.mean(np.log(ratio))) if len(ratio) >= 10 else float('nan')

    out = {
        'sv_effective_rank': float(sv_effective_rank),
        'sv_stable_rank': float(sv_stable_rank),
        'sv_participation_ratio': float(sv_participation_ratio),
        'cos_sim_mean': float(sim_vals.mean().item()),
        'cos_sim_std': float(sim_vals.std().item()),
        'twonn_id': float(twonn_id),
    }
    for k in topk_components:
        out[f've_{k}'] = float(s2[:min(k, len(s2))].sum().item() / total_s2) if total_s2 > 0 else 0.0
    return out


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    n = min(x.shape[0], y.shape[0])
    if n < 2:
        return float('nan')
    x = x[:n].float()
    y = y[:n].float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    num = (x.T @ y).pow(2).sum()
    den = torch.sqrt((x.T @ x).pow(2).sum() * (y.T @ y).pow(2).sum())
    return float((num / den).item()) if den > 0 else 0.0


def layer_cosine_sim(x: torch.Tensor, y: torch.Tensor) -> float:
    n = min(x.shape[0], y.shape[0])
    if n < 1:
        return float('nan')
    x = F.normalize(x[:n].float(), dim=-1)
    y = F.normalize(y[:n].float(), dim=-1)
    return float((x * y).sum(dim=-1).mean().item())


def subspace_novelty(v_a: np.ndarray, v_b: np.ndarray) -> float:
    s = np.linalg.svd(v_a.T @ v_b, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    return float(np.mean(np.sqrt(np.maximum(0.0, 1.0 - s ** 2))))


def load_model(spec: ModelSpec):
    kwargs = {
        'torch_dtype': DTYPE if DEVICE == 'cuda' else torch.float32,
        'low_cpu_mem_usage': True,
        'trust_remote_code': spec.trust_remote_code,
    }
    if DEVICE == 'cuda':
        kwargs['device_map'] = 'auto'
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **kwargs)
    model.eval()
    return model


def get_input_device(model) -> torch.device:
    for p in model.parameters():
        if p.device.type != 'meta':
            return p.device
    return torch.device(DEVICE)


def get_transformer_blocks(model) -> List[torch.nn.Module]:
    if hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        return list(model.transformer.h)
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return list(model.model.layers)
    if hasattr(model, 'gpt_neox') and hasattr(model.gpt_neox, 'layers'):
        return list(model.gpt_neox.layers)
    raise ValueError(f'Could not find transformer blocks for {type(model)}')


def get_hidden_size(model) -> int:
    cfg = model.config
    for attr in ['hidden_size', 'n_embd', 'd_model']:
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    raise ValueError('Could not infer hidden size from model config')


class MoERouterStats:
    def __init__(self, num_layers: int, num_experts: int):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.counts = np.zeros((num_layers, num_experts), dtype=np.int64)
        self.total = np.zeros(num_layers, dtype=np.int64)

    def update_from_router_logits(self, router_logits: Any, top_k: int = 2) -> None:
        if router_logits is None:
            return
        if isinstance(router_logits, torch.Tensor):
            router_logits = [router_logits]
        for layer_idx, logits in enumerate(router_logits):
            if layer_idx >= self.num_layers:
                break
            logits = logits.detach().float().reshape(-1, logits.shape[-1]).cpu()
            k = min(top_k, logits.shape[-1])
            experts = torch.topk(logits, k=k, dim=-1).indices.numpy().reshape(-1)
            bincount = np.bincount(experts, minlength=self.num_experts)[:self.num_experts]
            self.counts[layer_idx] += bincount
            self.total[layer_idx] += len(experts)

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for layer in range(self.num_layers):
            total = max(int(self.total[layer]), 1)
            load = self.counts[layer] / total
            nz = load[load > 0]
            entropy = float(-(nz * np.log(nz)).sum()) if len(nz) else 0.0
            mean_load = 1.0 / self.num_experts
            rows.append({
                'layer': layer,
                'router_entropy': entropy,
                'router_entropy_norm': entropy / math.log(self.num_experts),
                'load_imbalance': float(load.max() / mean_load),
                'most_used_expert': int(load.argmax()),
                'top_expert_load': float(load.max()),
                'routed_assignments': int(self.total[layer]),
            })
        return pd.DataFrame(rows)


def register_residual_input_hooks(blocks: List[torch.nn.Module], stats: List[RunningCovariance]):
    handles = []

    def make_hook(layer_idx: int):
        def hook(module, inputs):
            if not inputs:
                return
            h = inputs[0]
            stats[layer_idx].update(h)
        return hook

    for i, block in enumerate(blocks):
        handles.append(block.register_forward_pre_hook(make_hook(i)))
    return handles


def compute_metrics_from_stats(spec: ModelSpec, stats: List[RunningCovariance], novelty_k: int = 32) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    eig_store: Dict[str, np.ndarray] = {}
    top_vecs: List[np.ndarray] = []
    samples: List[torch.Tensor] = []

    for layer_idx, st in enumerate(stats):
        print(f'  eigendecomposition layer {layer_idx:02d} / {len(stats)-1:02d}')
        cov = st.covariance()
        vals, vecs = torch.linalg.eigh(cov)
        vals = torch.flip(vals, dims=[0]).clamp_min(0).cpu().numpy()
        vecs = torch.flip(vecs, dims=[1])[:, :min(novelty_k, vecs.shape[1])].cpu().numpy()
        eig_store[f'layer_{layer_idx:02d}'] = vals.astype(np.float32)
        top_vecs.append(vecs.astype(np.float32))

        row = {
            'model_key': spec.key,
            'model_label': spec.label,
            'layer': layer_idx,
            'num_layers': len(stats),
            'layer_norm_depth': layer_idx / max(len(stats) - 1, 1),
            'tokens_observed': st.n,
            'hidden_dim': st.dim,
        }
        row.update(metric_from_eigenvalues(vals))
        sample = st.sample()
        samples.append(sample)
        row.update(sample_svd_metrics(sample))
        metric_rows.append(row)

    novelty_rows = []
    for layer_idx in range(len(top_vecs) - 1):
        novelty_rows.append({
            'model_key': spec.key,
            'model_label': spec.label,
            'layer': layer_idx,
            'transition': f'{layer_idx}->{layer_idx + 1}',
            'novelty_k': novelty_k,
            'feature_subspace_novelty': subspace_novelty(top_vecs[layer_idx], top_vecs[layer_idx + 1]),
            'linear_cka': linear_cka(samples[layer_idx], samples[layer_idx + 1]),
            'layer_cosine_sim': layer_cosine_sim(samples[layer_idx], samples[layer_idx + 1]),
        })

    np.savez_compressed(RESULTS_DIR / f'{spec.key}_eigenvalues.npz', **eig_store)
    return pd.DataFrame(metric_rows), pd.DataFrame(novelty_rows)


def run_one_model(spec: ModelSpec, texts: List[str]) -> None:
    print(f'\n=== Running {spec.label} ({spec.hf_id}) ===')
    start_time = time.time()
    tokenizer = load_tokenizer(spec)
    batches = build_token_batches(tokenizer, texts, spec.token_budget, spec.seq_len, spec.batch_size)
    model = load_model(spec)
    blocks = get_transformer_blocks(model)
    hidden_size = get_hidden_size(model)
    input_device = get_input_device(model)
    print(f'blocks={len(blocks)}, hidden_size={hidden_size}, input_device={input_device}')

    stats = [RunningCovariance(hidden_size) for _ in blocks]
    handles = register_residual_input_hooks(blocks, stats)

    router_stats = None
    if spec.is_moe:
        num_experts = int(getattr(model.config, 'num_local_experts', getattr(model.config, 'num_experts', 8)))
        router_stats = MoERouterStats(num_layers=len(blocks), num_experts=num_experts)
        top_k = int(getattr(model.config, 'num_experts_per_tok', 2))
    else:
        top_k = 0

    try:
        with torch.no_grad():
            for batch_idx, batch in enumerate(batches):
                batch = {k: v.to(input_device) for k, v in batch.items()}
                kwargs = dict(**batch, use_cache=False)
                if spec.is_moe:
                    kwargs['output_router_logits'] = True
                outputs = model(**kwargs)
                if spec.is_moe and router_stats is not None:
                    router_logits = getattr(outputs, 'router_logits', None)
                    router_stats.update_from_router_logits(router_logits, top_k=top_k)
                if (batch_idx + 1) % 10 == 0 or batch_idx == len(batches) - 1:
                    seen = sum(st.n for st in stats[:1])
                    print(f'  batch {batch_idx + 1:04d}/{len(batches):04d}, tokens/layer={seen:,}')
    finally:
        for h in handles:
            h.remove()

    metrics_df, novelty_df = compute_metrics_from_stats(spec, stats)
    metrics_df.to_csv(RESULTS_DIR / f'{spec.key}_metrics.csv', index=False)
    novelty_df.to_csv(RESULTS_DIR / f'{spec.key}_novelty.csv', index=False)

    if router_stats is not None:
        router_df = router_stats.to_frame()
        router_df.to_csv(RESULTS_DIR / f'{spec.key}_router.csv', index=False)

    runtime_sec = time.time() - start_time
    metadata = {
        'model_key': spec.key,
        'model_label': spec.label,
        'hf_id': spec.hf_id,
        'role': spec.role,
        'token_budget': spec.token_budget,
        'seq_len': spec.seq_len,
        'batch_size': spec.batch_size,
        'tokens_observed_per_layer': int(stats[0].n) if stats else 0,
        'num_layers': len(blocks),
        'hidden_size': hidden_size,
        'dtype': str(DTYPE),
        'cov_dtype': str(COV_DTYPE),
        'device': DEVICE,
        'runtime_sec': runtime_sec,
        'dataset_name': DATASET_NAME,
        'dataset_config': DATASET_CONFIG,
        'dataset_split': DATASET_SPLIT,
    }
    with open(RESULTS_DIR / f'{spec.key}_metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    del model, tokenizer, stats
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f'Finished {spec.label} in {runtime_sec / 60:.1f} min')

for key in RUN_MODEL_KEYS:
    run_one_model(MODEL_SPECS[key], TEXTS)




def read_all_results() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_files = sorted(RESULTS_DIR.glob('*_metrics.csv'))
    novelty_files = sorted(RESULTS_DIR.glob('*_novelty.csv'))
    router_files = sorted(RESULTS_DIR.glob('*_router.csv'))

    metrics = pd.concat([pd.read_csv(p) for p in metric_files], ignore_index=True) if metric_files else pd.DataFrame()
    novelty = pd.concat([pd.read_csv(p) for p in novelty_files], ignore_index=True) if novelty_files else pd.DataFrame()
    routers = pd.concat([pd.read_csv(p).assign(model_key=p.name.replace('_router.csv', '')) for p in router_files], ignore_index=True) if router_files else pd.DataFrame()
    return metrics, novelty, routers


metrics_df, novelty_df, router_df = read_all_results()
print(metrics_df.head())
print(novelty_df.head())
print(router_df.head() if not router_df.empty else router_df)

def redundancy_summary(metrics: pd.DataFrame, novelty: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if metrics.empty:
        return pd.DataFrame()
    for model_key, g in metrics.groupby('model_key'):
        idx = g['d_pr_norm'].idxmin()
        min_row = g.loc[idx]
        mean_novelty = np.nan
        if not novelty.empty and model_key in set(novelty['model_key']):
            mean_novelty = novelty.loc[novelty['model_key'] == model_key, 'feature_subspace_novelty'].mean()
        rows.append({
            'model_key': model_key,
            'model_label': min_row['model_label'],
            'mean_d_pr_norm': g['d_pr_norm'].mean(),
            'min_d_pr_norm': min_row['d_pr_norm'],
            'mean_sv_effective_rank': g['sv_effective_rank'].mean(),
            'mean_sv_stable_rank': g['sv_stable_rank'].mean(),
            'mean_sv_participation_ratio': g['sv_participation_ratio'].mean(),
            'mean_token_cos_sim': g['cos_sim_mean'].mean(),
            'mean_twonn_id': g['twonn_id'].mean(),
            'min_layer': int(min_row['layer']),
            'min_layer_norm_depth': float(min_row['layer_norm_depth']),
            'mean_d_entropy_norm': g['d_entropy_norm'].mean(),
            'k90_at_hotspot': int(min_row['k90']),
            'top32_share_at_hotspot': float(min_row['top32_share']),
            'mean_feature_subspace_novelty': mean_novelty,
        })
    return pd.DataFrame(rows).sort_values('model_key')


summary_df = redundancy_summary(metrics_df, novelty_df)
summary_df.to_csv(RESULTS_DIR / 'phase1_redundancy_summary.csv', index=False)
summary_df


plt.style.use('seaborn-v0_8-whitegrid')


def savefig(name: str):
    path = FIGURES_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print('saved', path)


if not metrics_df.empty:
    plt.figure(figsize=(9, 5))
    for label, g in metrics_df.groupby('model_label'):
        plt.plot(g['layer_norm_depth'], g['d_pr_norm'], marker='o', linewidth=2, label=label)
    plt.xlabel('Normalized depth')
    plt.ylabel('Participation-ratio effective dimension / hidden dim')
    plt.title('Effective dimension across depth')
    plt.legend()
    savefig('fig2_effective_dimension_depth.png')
    plt.show()

if not metrics_df.empty:
    heat = metrics_df.copy()
    heat['depth_bin'] = (heat['layer_norm_depth'] * 20).round().astype(int)
    pivot = heat.pivot_table(index='model_label', columns='depth_bin', values='d_pr_norm', aggfunc='mean')

    plt.figure(figsize=(10, 4))
    im = plt.imshow(pivot.values, aspect='auto', cmap='viridis')
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xticks(range(len(pivot.columns)), [f'{c/20:.2f}' for c in pivot.columns], rotation=45)
    plt.xlabel('Normalized depth bin')
    plt.title('Model-by-depth effective dimension heatmap')
    cbar = plt.colorbar(im)
    cbar.set_label('D_PR / d')
    savefig('fig3_effective_dimension_heatmap.png')
    plt.show()

if not metrics_df.empty:
    plt.figure(figsize=(9, 5))
    for label, g in metrics_df.groupby('model_label'):
        plt.plot(g['layer_norm_depth'], g['top32_share'], marker='o', linewidth=2, label=label)
    plt.xlabel('Normalized depth')
    plt.ylabel('Top-32 variance share')
    plt.title('Spectral concentration across depth')
    plt.legend()
    savefig('fig4_top32_spectral_concentration.png')
    plt.show()

if not novelty_df.empty:
    plt.figure(figsize=(9, 5))
    for label, g in novelty_df.groupby('model_label'):
        denom = max(g['layer'].max(), 1)
        plt.plot(g['layer'] / denom, g['feature_subspace_novelty'], marker='o', linewidth=2, label=label)
    plt.xlabel('Normalized transition depth')
    plt.ylabel('Feature-subspace novelty')
    plt.title('Feature-subspace novelty between consecutive layers')
    plt.legend()
    savefig('fig5_feature_subspace_novelty.png')
    plt.show()

if not router_df.empty:
    plt.figure(figsize=(9, 4))
    plt.plot(router_df['layer'], router_df['router_entropy_norm'], marker='o', label='Router entropy / log(num_experts)')
    plt.plot(router_df['layer'], router_df['load_imbalance'], marker='s', label='Load imbalance')
    plt.xlabel('Layer')
    plt.title('MoE routing summary')
    plt.legend()
    savefig('fig7_moe_router_summary.png')
    plt.show()


model_table = pd.DataFrame([asdict(MODEL_SPECS[k]) for k in FULL_PHASE1_MODEL_KEYS])
model_table.to_csv(RESULTS_DIR / 'table1_model_metadata.csv', index=False)

metadata_rows = []
for p in sorted(RESULTS_DIR.glob('*_metadata.json')):
    with open(p, 'r', encoding='utf-8') as f:
        metadata_rows.append(json.load(f))
compute_table = pd.DataFrame(metadata_rows)
compute_table.to_csv(RESULTS_DIR / 'table2_compute_budget.csv', index=False)

print(model_table)
print(compute_table)
print(summary_df)




