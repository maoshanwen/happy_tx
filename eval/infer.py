"""PCVRHyFormer inference script for platform evaluation.

Builds the model from schema + train_config in MODEL_OUTPUT_PATH,
loads checkpoint weights, and writes predictions.json.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import FeatureSchema, NUM_TIME_BUCKETS, PCVRParquetDataset
from model import ModelInput, PCVRHyFormer


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


_FALLBACK_MODEL_CFG = {
    "d_model": 64,
    "emb_dim": 64,
    "num_queries": 1,
    "num_hyformer_blocks": 2,
    "num_heads": 4,
    "seq_encoder_type": "transformer",
    "hidden_mult": 4,
    "dropout_rate": 0.01,
    "seq_top_k": 50,
    "seq_causal": False,
    "action_num": 1,
    "num_time_buckets": NUM_TIME_BUCKETS,
    "rank_mixer_mode": "full",
    "use_rope": False,
    "rope_base": 10000.0,
    "emb_skip_threshold": 0,
    "seq_id_threshold": 10000,
    "enable_seq_domain_context": False,
    "seq_domain_context_scale": 0.15,
    "enable_length_statistics_feature": False,
    "length_statistics_scale": 0.10,
    "ns_tokenizer_type": "rankmixer",
    "user_ns_tokens": 0,
    "item_ns_tokens": 0,
    "enable_hashed_id_bucket_feature": False,
    "hashed_id_bucket_size": 4096,
    "hashed_id_feature_scale": 0.10,
}

_FALLBACK_SEQ_MAX_LENS = "seq_a:256,seq_b:256,seq_c:512,seq_d:512"
_FALLBACK_BATCH_SIZE = 256
_FALLBACK_NUM_WORKERS = 16
_MODEL_CFG_KEYS = list(_FALLBACK_MODEL_CFG.keys())


def build_feature_specs(schema: FeatureSchema, per_position_vocab_sizes: List[int]) -> List[Tuple[int, int, int]]:
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vs = max(per_position_vocab_sizes[offset : offset + length])
        specs.append((vs, offset, length))
    return specs


def _parse_seq_max_lens(raw: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for pair in raw.split(","):
        k, v = pair.split(":")
        out[k.strip()] = int(v.strip())
    return out


def load_train_config(model_dir: str) -> Dict[str, Any]:
    train_cfg = os.path.join(model_dir, "train_config.json")
    if os.path.exists(train_cfg):
        with open(train_cfg, "r") as f:
            data = json.load(f)
        logging.info("Loaded train_config: %s", train_cfg)
        return data
    logging.warning("train_config.json not found, using fallbacks")
    return {}


def resolve_model_cfg(train_config: Dict[str, Any]) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {}
    for key in _MODEL_CFG_KEYS:
        if key == "num_time_buckets":
            if "num_time_buckets" in train_config:
                cfg[key] = train_config["num_time_buckets"]
            elif "use_time_buckets" in train_config:
                cfg[key] = NUM_TIME_BUCKETS if train_config["use_time_buckets"] else 0
            else:
                cfg[key] = _FALLBACK_MODEL_CFG[key]
            continue

        cfg[key] = train_config.get(key, _FALLBACK_MODEL_CFG[key])
    return cfg


def _batch_to_model_input(batch: Dict[str, Any], device: str) -> ModelInput:
    device_batch: Dict[str, Any] = {}
    for k, v in batch.items():
        device_batch[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v

    seq_data: Dict[str, torch.Tensor] = {}
    seq_lens: Dict[str, torch.Tensor] = {}
    seq_tb: Dict[str, torch.Tensor] = {}

    for domain in device_batch["_seq_domains"]:
        seq_data[domain] = device_batch[domain]
        seq_lens[domain] = device_batch[f"{domain}_len"]
        bsz, _, slen = device_batch[domain].shape
        seq_tb[domain] = device_batch.get(
            f"{domain}_time_bucket", torch.zeros(bsz, slen, dtype=torch.long, device=device)
        )

    return ModelInput(
        user_int_feats=device_batch["user_int_feats"],
        item_int_feats=device_batch["item_int_feats"],
        user_dense_feats=device_batch["user_dense_feats"],
        item_dense_feats=device_batch["item_dense_feats"],
        seq_data=seq_data,
        seq_lens=seq_lens,
        seq_time_buckets=seq_tb,
    )


def build_model(dataset: PCVRParquetDataset, model_cfg: Dict[str, Any], ns_groups_json: Optional[str], device: str) -> PCVRHyFormer:
    if ns_groups_json and os.path.exists(ns_groups_json):
        with open(ns_groups_json, "r") as f:
            ns_cfg = json.load(f)
        user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(dataset.user_int_schema.entries)}
        item_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(dataset.item_int_schema.entries)}
        user_ns_groups = [[user_fid_to_idx[f] for f in fids] for fids in ns_cfg["user_ns_groups"].values()]
        item_ns_groups = [[item_fid_to_idx[f] for f in fids] for fids in ns_cfg["item_ns_groups"].values()]
    else:
        user_ns_groups = [[i] for i in range(len(dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(dataset.item_int_schema.entries))]

    user_int_specs = build_feature_specs(dataset.user_int_schema, dataset.user_int_vocab_sizes)
    item_int_specs = build_feature_specs(dataset.item_int_schema, dataset.item_int_vocab_sizes)

    model = PCVRHyFormer(
        user_int_feature_specs=user_int_specs,
        item_int_feature_specs=item_int_specs,
        user_dense_dim=dataset.user_dense_schema.total_dim,
        item_dense_dim=dataset.item_dense_schema.total_dim,
        seq_vocab_sizes=dataset.seq_domain_vocab_sizes,
        user_ns_groups=user_ns_groups,
        item_ns_groups=item_ns_groups,
        **model_cfg,
    ).to(device)
    return model


def get_ckpt_path(model_dir: str) -> Optional[str]:
    if not model_dir or not os.path.isdir(model_dir):
        return None
    for item in os.listdir(model_dir):
        if item.endswith(".pt"):
            return os.path.join(model_dir, item)
    return None


def load_model_state_strict(model: nn.Module, ckpt_path: str, device: str) -> None:
    state_dict = torch.load(ckpt_path, map_location=device)
    # Use strict=False to support loading older checkpoints that don't have
    # weights for optional features like length_statistics_proj, hashed_id_embedding, etc.
    # These are only used if explicitly enabled via enable_length_statistics_feature,
    # enable_hashed_id_bucket_feature flags, which default to False.
    result = model.load_state_dict(state_dict, strict=False)
    if result.missing_keys:
        logging.warning(f"Missing checkpoint keys (expected for optional features): {result.missing_keys}")
    if result.unexpected_keys:
        logging.warning(f"Unexpected checkpoint keys: {result.unexpected_keys}")


def main() -> None:
    model_dir = os.environ.get("MODEL_OUTPUT_PATH", "")
    data_dir = os.environ.get("EVAL_DATA_PATH", "")
    result_dir = os.environ.get("EVAL_RESULT_PATH", "")

    if not model_dir or not data_dir or not result_dir:
        raise ValueError("MODEL_OUTPUT_PATH, EVAL_DATA_PATH and EVAL_RESULT_PATH are required")

    os.makedirs(result_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    schema_path = os.path.join(model_dir, "schema.json")
    if not os.path.exists(schema_path):
        schema_path = os.path.join(data_dir, "schema.json")

    train_cfg = load_train_config(model_dir)
    seq_max_lens = _parse_seq_max_lens(train_cfg.get("seq_max_lens", _FALLBACK_SEQ_MAX_LENS))
    batch_size = int(train_cfg.get("batch_size", _FALLBACK_BATCH_SIZE))
    num_workers = int(train_cfg.get("num_workers", _FALLBACK_NUM_WORKERS))

    dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        is_training=False,
    )

    model_cfg = resolve_model_cfg(train_cfg)
    ns_groups_json = train_cfg.get("ns_groups_json", None)
    if ns_groups_json:
        local_candidate = os.path.join(model_dir, os.path.basename(ns_groups_json))
        if os.path.exists(local_candidate):
            ns_groups_json = local_candidate

    model = build_model(dataset, model_cfg, ns_groups_json, device)

    ckpt_path = get_ckpt_path(model_dir)
    if ckpt_path is None:
        raise FileNotFoundError(f"No .pt checkpoint under {model_dir}")

    load_model_state_strict(model, ckpt_path, device)
    model.eval()

    loader_kwargs: Dict[str, Any] = {
        "batch_size": None,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    test_loader = DataLoader(dataset, **loader_kwargs)

    all_probs: List[float] = []
    all_user_ids: List[int] = []

    with torch.no_grad():
        for batch in test_loader:
            model_input = _batch_to_model_input(batch, device)
            logits, _ = model.predict(model_input)
            probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy().tolist()
            all_probs.extend(probs)
            all_user_ids.extend(batch.get("user_id", []))

    predictions = {"predictions": dict(zip(all_user_ids, all_probs))}
    output_path = os.path.join(result_dir, "predictions.json")
    with open(output_path, "w") as f:
        json.dump(predictions, f)
    logging.info("Saved %d predictions to %s", len(all_probs), output_path)


if __name__ == "__main__":
    main()
