from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "data" / "diagnostics" / "rank1_cause"


@dataclass
class ModelDiagSpec:
    key: str
    label: str
    hf_id: str
    default_layers: List[int]
    localize_layers: List[int]
    is_moe: bool = False
    trust_remote_code: bool = False


MODEL_SPECS: Dict[str, ModelDiagSpec] = {
    "qwen2_5_7b": ModelDiagSpec(
        key="qwen2_5_7b",
        label="Qwen2.5-7B",
        hf_id="Qwen/Qwen2.5-7B",
        default_layers=[0, 1, 2, 3, 4, 5, 10, 16, 20, 27],
        localize_layers=[3, 4, 5, 6],
    ),
    "qwen2_5_7b_instruct": ModelDiagSpec(
        key="qwen2_5_7b_instruct",
        label="Qwen2.5-7B Instruct",
        hf_id="Qwen/Qwen2.5-7B-Instruct",
        default_layers=[0, 1, 2, 3, 4, 5, 10, 16, 20, 27],
        localize_layers=[3, 4, 5, 6],
    ),
    "qwen2_5_14b": ModelDiagSpec(
        key="qwen2_5_14b",
        label="Qwen2.5-14B",
        hf_id="Qwen/Qwen2.5-14B",
        default_layers=[0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 47],
        localize_layers=[3, 4, 5, 6],
    ),
    "qwen2_5_14b_instruct": ModelDiagSpec(
        key="qwen2_5_14b_instruct",
        label="Qwen2.5-14B Instruct",
        hf_id="Qwen/Qwen2.5-14B-Instruct",
        default_layers=[0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 47],
        localize_layers=[3, 4, 5, 6],
    ),
    "mixtral_8x7b": ModelDiagSpec(
        key="mixtral_8x7b",
        label="Mixtral-8x7B",
        hf_id="mistralai/Mixtral-8x7B-v0.1",
        default_layers=[0, 1, 2, 3, 4, 5, 10, 20, 31],
        localize_layers=[0, 1, 2, 3, 4],
        is_moe=True,
    ),
    "pythia_1_4b": ModelDiagSpec(
        key="pythia_1_4b",
        label="Pythia-1.4B",
        hf_id="EleutherAI/pythia-1.4b",
        default_layers=[0, 1, 2, 3, 4, 5, 10, 15, 23],
        localize_layers=[3, 4, 5, 6],
    ),
}


class CaptureStore:
    def __init__(self, sample_limit: int):
        self.sample_limit = sample_limit
        self.data: Dict[str, List[torch.Tensor]] = {}
        self.meta: Dict[str, Dict[str, List[torch.Tensor]]] = {}
        self.counts: Dict[str, int] = {}
        self.current_input_ids: Optional[torch.Tensor] = None

    def set_batch(self, input_ids: torch.Tensor) -> None:
        self.current_input_ids = input_ids.detach().cpu()

    def add(self, name: str, x: torch.Tensor) -> None:
        x = first_tensor(x)
        if x is None or x.ndim != 3:
            return
        flat = x.detach().reshape(-1, x.shape[-1]).to("cpu", dtype=torch.float32)
        total_seen = self.counts.get(name, 0)
        self.counts[name] = total_seen + flat.shape[0]
        already = sum(chunk.shape[0] for chunk in self.data.get(name, []))
        if already >= self.sample_limit:
            return
        take = min(self.sample_limit - already, flat.shape[0])
        self.data.setdefault(name, []).append(flat[:take].clone())
        if self.current_input_ids is not None:
            bsz, seq_len = self.current_input_ids.shape
            token_ids = self.current_input_ids.reshape(-1)[:take].clone()
            pos = torch.arange(seq_len).repeat(bsz)[:take].clone()
            self.meta.setdefault(name, {}).setdefault("token_id", []).append(token_ids)
            self.meta.setdefault(name, {}).setdefault("position", []).append(pos)

    def tensor(self, name: str) -> torch.Tensor:
        chunks = self.data.get(name, [])
        if not chunks:
            return torch.empty(0, 0)
        return torch.cat(chunks, dim=0)

    def metadata(self, name: str) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for key, chunks in self.meta.get(name, {}).items():
            out[key] = torch.cat(chunks, dim=0).numpy()
        return out

    def names(self) -> List[str]:
        return sorted(self.data.keys(), key=natural_sort_key)


def natural_sort_key(s: str) -> List[Any]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def first_tensor(x: Any) -> Optional[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)):
        for item in x:
            t = first_tensor(item)
            if t is not None:
                return t
    if isinstance(x, dict):
        for item in x.values():
            t = first_tensor(item)
            if t is not None:
                return t
    return None


def get_blocks(model) -> List[torch.nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return list(model.gpt_neox.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    raise ValueError(f"Could not locate transformer blocks for {type(model)}")


def get_input_device(model) -> torch.device:
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_texts(max_docs: Optional[int] = None) -> List[str]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-v1", split="validation")
    texts = [x["text"].strip() for x in ds if x.get("text") and x["text"].strip()]
    return texts[:max_docs] if max_docs is not None else texts


def build_batches(tokenizer, texts: List[str], token_budget: int, seq_len: int, batch_size: int) -> List[Dict[str, torch.Tensor]]:
    token_ids: List[int] = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            token_ids.extend(ids)
        if len(token_ids) >= token_budget + seq_len:
            break
    usable = min(len(token_ids), token_budget)
    usable = (usable // seq_len) * seq_len
    arr = torch.tensor(token_ids[:usable], dtype=torch.long).view(-1, seq_len)
    batches = []
    for start in range(0, arr.shape[0], batch_size):
        input_ids = arr[start : start + batch_size]
        batches.append({"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)})
    return batches


def register_hooks(blocks: List[torch.nn.Module], layers: Iterable[int], localize_layers: Iterable[int], store: CaptureStore):
    handles = []
    layer_set = set(layers)
    localize_set = set(localize_layers)

    def pre_hook(name: str):
        def hook(module, inputs):
            if inputs:
                store.add(name, inputs[0])

        return hook

    def out_hook(name: str):
        def hook(module, inputs, output):
            store.add(name, output)

        return hook

    for i, block in enumerate(blocks):
        if i in layer_set:
            handles.append(block.register_forward_pre_hook(pre_hook(f"L{i:02d}_input")))
        if i in localize_set:
            handles.append(block.register_forward_pre_hook(pre_hook(f"L{i:02d}_input_local")))
            handles.append(block.register_forward_hook(out_hook(f"L{i:02d}_block_output")))
            for attr, label in [
                ("input_layernorm", "input_norm"),
                ("self_attn", "attn_out"),
                ("post_attention_layernorm", "post_attn_norm"),
                ("mlp", "mlp_out"),
                ("ln_1", "input_norm"),
                ("attn", "attn_out"),
                ("ln_2", "post_attn_norm"),
            ]:
                if hasattr(block, attr):
                    handles.append(getattr(block, attr).register_forward_hook(out_hook(f"L{i:02d}_{label}")))
    return handles


def transform_activation(x: torch.Tensor, variant: str) -> torch.Tensor:
    x = x.float()
    if variant == "raw":
        return x
    if variant == "token_l2":
        return F.normalize(x, dim=-1)
    if variant == "token_rms":
        rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
        return x / rms
    if variant == "feature_standardized":
        return (x - x.mean(dim=0, keepdim=True)) / x.std(dim=0, keepdim=True).clamp(min=1e-12)
    raise ValueError(f"Unknown variant: {variant}")


def spectrum_metrics(x: torch.Tensor, metric_device: str = "cuda") -> Dict[str, Any]:
    if x.shape[0] < 2:
        return {}
    device = torch.device(metric_device if metric_device == "cuda" and torch.cuda.is_available() else "cpu")
    x = x.to(device=device, dtype=torch.float32)
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    s2 = (s**2).clamp_min(0)
    total = s2.sum()
    if total.item() <= 0:
        return {}
    p = s2 / total
    d_pr = (total**2 / (s2**2).sum()).item()
    nz = p[p > 0]
    d_entropy = torch.exp(-(nz * torch.log(nz)).sum()).item()
    csum = torch.cumsum(p, dim=0)
    k90 = int(torch.searchsorted(csum, torch.tensor(0.90, device=device)).item() + 1)
    k95 = int(torch.searchsorted(csum, torch.tensor(0.95, device=device)).item() + 1)
    top_vec = None
    if x.shape[0] >= x.shape[1]:
        _, _, vh = torch.linalg.svd(x, full_matrices=False)
        top_vec = vh[0].detach().cpu().numpy()
    else:
        cov = x.T @ x
        vals, vecs = torch.linalg.eigh(cov)
        top_vec = vecs[:, -1].detach().cpu().numpy()
    return {
        "tokens": int(x.shape[0]),
        "hidden_dim": int(x.shape[1]),
        "d_pr": float(d_pr),
        "d_pr_norm": float(d_pr / x.shape[1]),
        "d_entropy": float(d_entropy),
        "d_entropy_norm": float(d_entropy / x.shape[1]),
        "stable_rank": float(total.item() / s2.max().item()) if s2.max().item() > 0 else 0.0,
        "top1_share": float(p[:1].sum().item()),
        "top10_share": float(p[:10].sum().item()),
        "top32_share": float(p[:32].sum().item()),
        "k90": k90,
        "k95": k95,
        "top_pc": top_vec,
    }


def remove_top_pcs(x: torch.Tensor, n_remove: int, metric_device: str = "cuda") -> torch.Tensor:
    device = torch.device(metric_device if metric_device == "cuda" and torch.cuda.is_available() else "cpu")
    x_dev = x.to(device=device, dtype=torch.float32)
    mu = x_dev.mean(dim=0, keepdim=True)
    xc = x_dev - mu
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    basis = vh[:n_remove].T
    residual = xc - (xc @ basis) @ basis.T
    return residual.cpu()


def token_categories(tokenizer, token_ids: np.ndarray) -> pd.DataFrame:
    pieces = [tokenizer.decode([int(t)]) for t in token_ids]
    return pd.DataFrame(
        {
            "token_text": pieces,
            "is_whitespace": [p.isspace() for p in pieces],
            "is_newline": ["\n" in p for p in pieces],
            "is_punct": [bool(re.fullmatch(r"\W+", p.strip())) if p.strip() else False for p in pieces],
            "is_digit": [p.strip().isdigit() for p in pieces],
        }
    )


def pc_projection_analysis(name: str, x: torch.Tensor, top_pc: np.ndarray, meta: Dict[str, np.ndarray], tokenizer) -> Dict[str, Any]:
    if x.numel() == 0 or not meta:
        return {"capture": name}
    x_float = x.float()
    proj = ((x_float - x_float.mean(dim=0, keepdim=True)) @ torch.tensor(top_pc, dtype=torch.float32)).numpy()
    norms = x_float.norm(dim=-1).numpy()
    row: Dict[str, Any] = {
        "capture": name,
        "proj_abs_mean": float(np.mean(np.abs(proj))),
        "proj_std": float(np.std(proj)),
        "corr_proj_norm": safe_corr(proj, norms),
    }
    if "position" in meta:
        row["corr_proj_position"] = safe_corr(proj, meta["position"])
        row["corr_absproj_position"] = safe_corr(np.abs(proj), meta["position"])
    if "token_id" in meta:
        token_id = meta["token_id"]
        counts = pd.Series(token_id).map(pd.Series(token_id).value_counts()).to_numpy()
        row["corr_absproj_token_freq"] = safe_corr(np.abs(proj), counts)
        cats = token_categories(tokenizer, token_id)
        for col in ["is_whitespace", "is_newline", "is_punct", "is_digit"]:
            mask = cats[col].to_numpy(dtype=bool)
            row[f"absproj_mean_{col}"] = float(np.mean(np.abs(proj[mask]))) if mask.any() else float("nan")
            row[f"absproj_mean_not_{col}"] = float(np.mean(np.abs(proj[~mask]))) if (~mask).any() else float("nan")
    return row


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    good = np.isfinite(a) & np.isfinite(b)
    if good.sum() < 3 or np.std(a[good]) == 0 or np.std(b[good]) == 0:
        return float("nan")
    return float(np.corrcoef(a[good], b[good])[0, 1])


def savefig(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_outputs(out_dir: Path, metrics: pd.DataFrame, align: pd.DataFrame, pc_corr: pd.DataFrame) -> None:
    layer_input = metrics[metrics["capture"].str.endswith("_input")].copy()
    if not layer_input.empty:
        fig, ax = plt.subplots(figsize=(11, 6))
        for variant, group in layer_input.groupby("variant"):
            ax.plot(group["layer"], group["top1_share"], marker="o", label=variant)
        ax.set_title("Normalization ablation: top-1 variance share")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Top-1 variance share")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        savefig(fig, out_dir / "normalization_ablation_top1_share.png")

        fig, ax = plt.subplots(figsize=(11, 6))
        for variant, group in layer_input.groupby("variant"):
            ax.plot(group["layer"], group["d_pr_norm"], marker="o", label=variant)
        ax.set_yscale("log")
        ax.set_title("Normalization ablation: D_PR / d")
        ax.set_xlabel("Layer")
        ax.set_ylabel("D_PR / d")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        savefig(fig, out_dir / "normalization_ablation_d_pr_norm.png")

    raw = metrics[metrics["variant"] == "raw"].copy()
    local = raw[~raw["capture"].str.endswith("_input")].copy()
    if not local.empty:
        order = sorted(local["capture"].unique(), key=natural_sort_key)
        local["capture"] = pd.Categorical(local["capture"], categories=order, ordered=True)
        fig, ax = plt.subplots(figsize=(max(12, len(order) * 0.6), 5))
        ax.plot(local.sort_values("capture")["capture"].astype(str), local.sort_values("capture")["top1_share"], marker="o")
        ax.set_title("Block-localization raw top-1 variance share")
        ax.set_ylabel("Top-1 variance share")
        ax.tick_params(axis="x", rotation=70)
        ax.grid(True, alpha=0.25)
        savefig(fig, out_dir / "block_localization_top1_share.png")

    if not align.empty:
        piv = align.pivot(index="capture_a", columns="capture_b", values="abs_top_pc_cosine").fillna(1.0)
        labels = sorted(set(piv.index).union(piv.columns), key=natural_sort_key)
        piv = piv.reindex(index=labels, columns=labels)
        for a in labels:
            for b in labels:
                if pd.isna(piv.loc[a, b]):
                    piv.loc[a, b] = piv.loc[b, a]
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(piv.values.astype(float), vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("Absolute cosine similarity between raw top PCs")
        savefig(fig, out_dir / "top_pc_alignment_heatmap.png")

    if not pc_corr.empty:
        corr_cols = [c for c in pc_corr.columns if c.startswith("corr_")]
        if corr_cols:
            plot_df = pc_corr.set_index("capture")[corr_cols]
            fig, ax = plt.subplots(figsize=(12, max(4, len(plot_df) * 0.35)))
            im = ax.imshow(plot_df.values.astype(float), vmin=-1, vmax=1, cmap="coolwarm")
            ax.set_xticks(range(len(corr_cols)))
            ax.set_yticks(range(len(plot_df.index)))
            ax.set_xticklabels(corr_cols, rotation=45, ha="right")
            ax.set_yticklabels(plot_df.index)
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
            ax.set_title("Top-PC projection correlations")
            savefig(fig, out_dir / "top_pc_projection_correlations.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", default="qwen2_5_14b_instruct", choices=sorted(MODEL_SPECS))
    parser.add_argument("--tokens", type=int, default=20_000)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sample-limit", type=int, default=4096)
    parser.add_argument("--layers", default=None)
    parser.add_argument("--localize-layers", default=None)
    parser.add_argument("--metric-device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()

    spec = MODEL_SPECS[args.model_key]
    layers = parse_layers(args.layers, spec.default_layers)
    localize_layers = parse_layers(args.localize_layers, spec.localize_layers)
    out_dir = OUT_ROOT / spec.key
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, trust_remote_code=spec.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    texts = load_texts()
    batches = build_batches(tokenizer, texts, args.tokens, args.seq_len, args.batch_size)

    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id,
        dtype=dtype if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
        trust_remote_code=spec.trust_remote_code,
    )
    model.eval()
    blocks = get_blocks(model)
    input_device = get_input_device(model)
    store = CaptureStore(args.sample_limit)
    handles = register_hooks(blocks, layers, localize_layers, store)

    start = time.time()
    try:
        with torch.no_grad():
            for i, batch in enumerate(batches):
                store.set_batch(batch["input_ids"])
                batch = {k: v.to(input_device) for k, v in batch.items()}
                model(**batch, use_cache=False)
                print(f"batch {i + 1}/{len(batches)}")
    finally:
        for h in handles:
            h.remove()

    variants = ["raw", "token_l2", "token_rms", "feature_standardized"]
    metric_rows: List[Dict[str, Any]] = []
    top_pcs: Dict[str, np.ndarray] = {}
    pc_rows: List[Dict[str, Any]] = []

    for name in store.names():
        x = store.tensor(name)
        if x.numel() == 0:
            continue
        for variant in variants:
            xt = transform_activation(x, variant)
            row = spectrum_metrics(xt, args.metric_device)
            top_pc = row.pop("top_pc", None)
            if not row:
                continue
            row.update({"capture": name, "variant": variant, "layer": parse_layer_from_name(name)})
            metric_rows.append(row)
            if variant == "raw" and top_pc is not None:
                top_pcs[name] = top_pc
                pc_rows.append(pc_projection_analysis(name, x, top_pc, store.metadata(name), tokenizer))
        for n_remove in [1, 5]:
            residual = remove_top_pcs(x, n_remove, args.metric_device)
            row = spectrum_metrics(residual, args.metric_device)
            row.pop("top_pc", None)
            row.update({"capture": name, "variant": f"remove_top{n_remove}", "layer": parse_layer_from_name(name)})
            metric_rows.append(row)

    align_rows = []
    input_names = [n for n in top_pcs if n.endswith("_input")]
    for i, a in enumerate(input_names):
        for b in input_names[i:]:
            cos = abs(float(np.dot(top_pcs[a], top_pcs[b]) / (np.linalg.norm(top_pcs[a]) * np.linalg.norm(top_pcs[b]) + 1e-12)))
            align_rows.append({"capture_a": a, "capture_b": b, "abs_top_pc_cosine": cos})

    metrics = pd.DataFrame(metric_rows).sort_values(["capture", "variant"])
    align = pd.DataFrame(align_rows)
    pc_corr = pd.DataFrame(pc_rows)

    metrics.to_csv(out_dir / "diagnostic_metrics.csv", index=False)
    align.to_csv(out_dir / "top_pc_alignment.csv", index=False)
    pc_corr.to_csv(out_dir / "top_pc_projection_correlations.csv", index=False)
    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "spec": asdict(spec),
                "layers": layers,
                "localize_layers": localize_layers,
                "tokens": args.tokens,
                "seq_len": args.seq_len,
                "batch_size": args.batch_size,
                "sample_limit": args.sample_limit,
                "runtime_sec": time.time() - start,
            },
            f,
            indent=2,
        )

    plot_outputs(out_dir, metrics, align, pc_corr)
    print(f"Saved diagnostics to {out_dir}")


def parse_layers(raw: Optional[str], default: List[int]) -> List[int]:
    if raw is None or raw.strip() == "":
        return default
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_layer_from_name(name: str) -> int:
    m = re.search(r"L(\d+)_", name)
    return int(m.group(1)) if m else -1


if __name__ == "__main__":
    main()
