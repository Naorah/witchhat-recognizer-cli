from __future__ import annotations

import random
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from wha.models.embedding import EmbeddingModel
from wha.models.lstm import LSTMClassifier
from wha.models.sklearn_baselines import evaluate_sklearn, train_random_forest, train_xgboost
from wha.models.transformer import TransformerClassifier
from wha.preprocessing.dataset import WhaDataset, build_numpy_arrays, collate_sequences
from wha.training.losses import contrastive_loss, triplet_loss
from wha.training.metrics import build_report_md, classification_report_dict, compute_metrics, save_confusion_matrix
from wha.utils.device import device_label, resolve_device
from wha.utils.runs import (
    init_run,
    save_embeddings_index,
    save_label_map,
    save_metrics,
    save_sklearn_model,
    save_torch_weights,
    write_report,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _label_names(label_map: dict[str, int]) -> list[str]:
    return [name for name, _ in sorted(label_map.items(), key=lambda x: x[1])]


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _verify_checkpoint(history: list[dict], best_epoch: int, val_metrics: dict, tolerance: float = 0.01) -> None:
    if best_epoch <= 0:
        return
    recorded = next((e for e in history if e["epoch"] == best_epoch), None)
    if recorded is None:
        return
    if abs(recorded["f1_macro"] - val_metrics["f1_macro"]) > tolerance:
        warnings.warn(
            f"Checkpoint mismatch: epoch {best_epoch} history f1={recorded['f1_macro']:.4f} "
            f"vs reloaded val f1={val_metrics['f1_macro']:.4f}",
            stacklevel=2,
        )


@torch.no_grad()
def predict_torch(model, loader, device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    preds, labels = [], []
    start = time.perf_counter()
    for features, mask, y in loader:
        features = features.to(device)
        mask = mask.to(device)
        logits = model(features, mask)
        preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
        labels.extend(y.numpy().tolist())
    elapsed = time.perf_counter() - start
    return np.array(labels), np.array(preds), elapsed


def train_epoch_classifier(model, loader, optimizer, criterion, device, max_grad_norm: float | None = None) -> float:
    model.train()
    total_loss = 0.0
    for features, mask, labels in loader:
        features = features.to(device)
        mask = mask.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(features, mask)
        loss = criterion(logits, labels)
        loss.backward()
        if max_grad_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch_classifier(model, loader, criterion, device) -> tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    for features, mask, labels in loader:
        features = features.to(device)
        mask = mask.to(device)
        labels = labels.to(device)
        logits = model(features, mask)
        loss = criterion(logits, labels)
        total_loss += loss.item() * len(labels)
        all_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
    metrics = compute_metrics(all_labels, all_preds)
    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, metrics


def _build_torch_model(config: dict, num_classes: int):
    model_cfg = config["model"]
    mtype = model_cfg["type"]
    max_len = config["data"].get("max_points", 128) + 8
    if mtype == "lstm":
        return LSTMClassifier(
            input_dim=6,
            hidden_dim=model_cfg.get("hidden_dim", 128),
            num_layers=model_cfg.get("num_layers", 2),
            num_classes=num_classes,
            dropout=model_cfg.get("dropout", 0.2),
        )
    if mtype == "transformer":
        return TransformerClassifier(
            input_dim=6,
            d_model=model_cfg.get("d_model", 128),
            nhead=model_cfg.get("nhead", 4),
            num_layers=model_cfg.get("num_layers", 3),
            dim_feedforward=model_cfg.get("dim_feedforward", 256),
            dropout=model_cfg.get("dropout", 0.1),
            num_classes=num_classes,
            max_len=max_len,
            use_cls=model_cfg.get("use_cls", True),
        )
    if mtype == "embedding":
        return EmbeddingModel(
            input_dim=6,
            d_model=model_cfg.get("d_model", 128),
            nhead=model_cfg.get("nhead", 4),
            num_layers=model_cfg.get("num_layers", 3),
            dim_feedforward=model_cfg.get("dim_feedforward", 256),
            dropout=model_cfg.get("dropout", 0.1),
            embed_dim=model_cfg.get("embed_dim", 256),
            max_len=max_len,
            use_cls=model_cfg.get("use_cls", True),
        )
    raise ValueError(f"Unknown torch model type: {mtype}")


def _make_loaders(config: dict, flat: bool = False):
    data_cfg = config["data"]
    splits_dir = data_cfg.get("splits_dir", "datasets/splits")
    max_points = data_cfg.get("max_points", 128)
    use_pose = data_cfg.get("use_pose", False)
    augment = data_cfg.get("augment", False)
    seed = config["training"].get("seed", 42)
    batch_size = config["training"].get("batch_size", 64)

    train_ds = WhaDataset("train", splits_dir, max_points, use_pose, flat=flat, augment=augment, seed=seed)
    val_ds = WhaDataset("val", splits_dir, max_points, use_pose, flat=flat, augment=False)
    test_ds = WhaDataset("test", splits_dir, max_points, use_pose, flat=flat, augment=False)

    if flat:
        return train_ds, val_ds, test_ds

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequences)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_sequences)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_sequences)
    return train_loader, val_loader, test_loader, train_ds.label_map


def train_sklearn(config: dict, run_dir: Path) -> dict[str, Any]:
    data_cfg = config["data"]
    splits_dir = data_cfg.get("splits_dir", "datasets/splits")
    max_points = data_cfg.get("max_points", 128)
    use_pose = data_cfg.get("use_pose", False)
    model_type = config["model"]["type"]

    train_ds = WhaDataset("train", splits_dir, max_points, use_pose, flat=True)
    val_ds = WhaDataset("val", splits_dir, max_points, use_pose, flat=True)
    test_ds = WhaDataset("test", splits_dir, max_points, use_pose, flat=True)

    x_train, y_train = build_numpy_arrays(train_ds, flat=True)
    x_val, y_val = build_numpy_arrays(val_ds, flat=True)
    x_test, y_test = build_numpy_arrays(test_ds, flat=True)

    save_label_map(run_dir, train_ds.label_map)
    kwargs = {**config.get("model", {}), "num_class": len(train_ds.label_map), "random_state": config["training"].get("seed", 42)}

    if model_type == "rf":
        model = train_random_forest(x_train, y_train, **kwargs)
    elif model_type == "xgb":
        model = train_xgboost(x_train, y_train, **kwargs)
    else:
        raise ValueError(f"Unknown sklearn model: {model_type}")

    save_sklearn_model(run_dir, model)
    val_metrics, val_preds, _ = evaluate_sklearn(model, x_val, y_val)
    test_metrics, test_preds, _ = evaluate_sklearn(model, x_test, y_test)

    label_names = _label_names(train_ds.label_map)
    save_confusion_matrix(y_test, test_preds, label_names, run_dir / "confusion_matrix.png")
    report = classification_report_dict(y_test, test_preds, label_names)
    write_report(run_dir, build_report_md(model_type.upper(), test_metrics, report))

    all_metrics = {"val": val_metrics, "test": test_metrics, "model_type": model_type}
    save_metrics(run_dir, all_metrics)
    return all_metrics


def train_torch_classifier(config: dict, run_dir: Path) -> dict[str, Any]:
    device = resolve_device(config.get("device", "auto"))
    set_seed(config["training"].get("seed", 42))

    train_loader, val_loader, test_loader, label_map = _make_loaders(config)
    save_label_map(run_dir, label_map)
    num_classes = len(label_map)
    model = _build_torch_model(config, num_classes).to(device)

    training_cfg = config["training"]
    weight_decay = training_cfg.get("weight_decay", 0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training_cfg.get("lr", 1e-3), weight_decay=weight_decay)
    label_smoothing = training_cfg.get("label_smoothing", 0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    epochs = training_cfg.get("epochs", 30)
    patience = training_cfg.get("patience", 8)
    max_grad_norm = training_cfg.get("max_grad_norm")

    scheduler = None
    if training_cfg.get("scheduler") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=training_cfg.get("scheduler_t0", 10), T_mult=1
        )

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch_classifier(
            model, train_loader, optimizer, criterion, device, max_grad_norm=max_grad_norm
        )
        val_loss, val_metrics = eval_epoch_classifier(model, val_loader, criterion, device)
        if scheduler:
            scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **val_metrics})
        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            best_state = _clone_state(model)
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    save_torch_weights(
        run_dir,
        {"model_state": model.state_dict(), "label_map": label_map, "device": str(device), "best_epoch": best_epoch},
        filename="weights.pt",
    )
    save_torch_weights(
        run_dir,
        {"model_state": model.state_dict(), "label_map": label_map, "device": str(device), "best_epoch": best_epoch},
        filename="best_weights.pt",
    )

    y_val, pred_val, _ = predict_torch(model, val_loader, device)
    y_test, pred_test, infer_time = predict_torch(model, test_loader, device)
    val_metrics = compute_metrics(y_val, pred_val)
    test_metrics = compute_metrics(y_test, pred_test)
    test_metrics["inference_seconds"] = infer_time
    test_metrics["samples"] = len(y_test)
    _verify_checkpoint(history, best_epoch, val_metrics)

    label_names = _label_names(label_map)
    save_confusion_matrix(y_test, pred_test, label_names, run_dir / "confusion_matrix.png")
    report = classification_report_dict(y_test, pred_test, label_names)
    write_report(
        run_dir,
        build_report_md(config["model"]["type"], test_metrics, report)
        + f"\n\nDevice: {device_label(device)}\nBest epoch: {best_epoch}\n",
    )

    all_metrics = {
        "val": val_metrics,
        "test": test_metrics,
        "model_type": config["model"]["type"],
        "device": str(device),
        "best_epoch": best_epoch,
        "history": history,
    }
    save_metrics(run_dir, all_metrics)
    return all_metrics


class _IndexDs:
    """Combined train+val dataset for retrieval index."""

    def __init__(self, train: WhaDataset, val: WhaDataset):
        self.train = train
        self.val = val

    def __len__(self) -> int:
        return len(self.train) + len(self.val)

    def __getitem__(self, i: int):
        return self.train[i] if i < len(self.train) else self.val[i - len(self.train)]

    def get_sign(self, i: int) -> str:
        return self.train.get_sign(i) if i < len(self.train) else self.val.get_sign(i - len(self.train))

    def get_id(self, i: int) -> str:
        return self.train.get_id(i) if i < len(self.train) else self.val.get_id(i - len(self.train))


def _build_class_index(dataset: WhaDataset) -> dict[int, list[int]]:
    by_class: dict[int, list[int]] = {}
    for i in range(len(dataset)):
        _, _, label = dataset.process_row(dataset.df.iloc[i], augment=False)
        by_class.setdefault(label, []).append(i)
    return by_class


def _sample_triplet_batch(by_class: dict[int, list[int]], batch_size: int):
    anchors, positives, negatives = [], [], []
    classes = list(by_class.keys())
    for _ in range(batch_size):
        anchor_label = random.choice(classes)
        neg_label = random.choice([c for c in classes if c != anchor_label])
        anchors.append(random.choice(by_class[anchor_label]))
        positives.append(random.choice(by_class[anchor_label]))
        negatives.append(random.choice(by_class[neg_label]))
    return anchors, positives, negatives


@torch.no_grad()
def _retrieval_accuracy(model, query_ds: WhaDataset, index_ds: WhaDataset, device) -> float:
    model.eval()
    embeddings, signs = [], []
    for i in range(len(index_ds)):
        feat, mask, _ = index_ds[i]
        emb = model(feat.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)).cpu().numpy()[0]
        embeddings.append(emb)
        signs.append(index_ds.get_sign(i))
    embeddings = np.stack(embeddings)

    correct = 0
    for i in range(len(query_ds)):
        feat, mask, _ = query_ds[i]
        query = model(feat.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)).cpu().numpy()
        best_idx = int(np.argmax(embeddings @ query.T))
        if signs[best_idx] == query_ds.get_sign(i):
            correct += 1
    return correct / max(len(query_ds), 1)


def train_embedding(config: dict, run_dir: Path) -> dict[str, Any]:
    device = resolve_device(config.get("device", "auto"))
    set_seed(config["training"].get("seed", 42))

    data_cfg = config["data"]
    splits_dir = data_cfg.get("splits_dir", "datasets/splits")
    max_points = data_cfg.get("max_points", 128)
    use_pose = data_cfg.get("use_pose", False)
    augment = data_cfg.get("augment", False)
    seed = config["training"].get("seed", 42)
    training_cfg = config["training"]
    batch_size = training_cfg.get("batch_size", 64)

    train_ds = WhaDataset("train", splits_dir, max_points, use_pose, augment=augment, seed=seed)
    val_ds = WhaDataset("val", splits_dir, max_points, use_pose, augment=False)
    test_ds = WhaDataset("test", splits_dir, max_points, use_pose, augment=False)
    save_label_map(run_dir, train_ds.label_map)
    num_classes = len(train_ds.label_map)

    # Phase A: supervised pretrain with classification head
    classifier = _build_torch_model(
        {**config, "model": {**config["model"], "type": "transformer"}},
        num_classes,
    ).to(device)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequences)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_sequences)
    pretrain_epochs = training_cfg.get("pretrain_epochs", 15)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=training_cfg.get("lr", 5e-4), weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    for _ in range(pretrain_epochs):
        train_epoch_classifier(classifier, train_loader, optimizer, criterion, device, max_grad_norm=1.0)

    # Phase B: embedding model from pretrained backbone
    model = EmbeddingModel(
        d_model=config["model"].get("d_model", 128),
        nhead=config["model"].get("nhead", 4),
        num_layers=config["model"].get("num_layers", 3),
        dim_feedforward=config["model"].get("dim_feedforward", 256),
        dropout=config["model"].get("dropout", 0.1),
        embed_dim=config["model"].get("embed_dim", 256),
        max_len=max_points + 8,
        use_cls=config["model"].get("use_cls", True),
    ).to(device)
    backbone_state = classifier.state_dict()
    embed_state = model.state_dict()
    for key in embed_state:
        if key.startswith("backbone.") and key.replace("backbone.", "") in backbone_state:
            src_key = key.replace("backbone.", "")
            if embed_state[key].shape == backbone_state[src_key].shape:
                embed_state[key] = backbone_state[src_key]
    model.load_state_dict(embed_state)

    triplet_epochs = training_cfg.get("triplet_epochs", 40)
    steps_per_epoch = training_cfg.get("steps_per_epoch", max(1, len(train_ds) // batch_size))
    margin = training_cfg.get("margin", 0.3)
    use_contrastive = training_cfg.get("use_contrastive", False)
    patience = training_cfg.get("patience", 10)
    opt = torch.optim.AdamW(model.parameters(), lr=training_cfg.get("triplet_lr", training_cfg.get("lr", 5e-4)))

    by_class = _build_class_index(train_ds)
    best_retrieval = -1.0
    best_state = None
    best_epoch = 0
    stale = 0

    for epoch in range(1, triplet_epochs + 1):
        model.train()
        epoch_margin = margin * min(1.0, epoch / 10)
        for _ in range(steps_per_epoch):
            anchors, positives, negatives = _sample_triplet_batch(by_class, batch_size)
            a_feat = torch.stack([train_ds[i][0] for i in anchors]).to(device)
            a_mask = torch.stack([train_ds[i][1] for i in anchors]).to(device)
            p_feat = torch.stack([train_ds[i][0] for i in positives]).to(device)
            p_mask = torch.stack([train_ds[i][1] for i in positives]).to(device)
            n_feat = torch.stack([train_ds[i][0] for i in negatives]).to(device)
            n_mask = torch.stack([train_ds[i][1] for i in negatives]).to(device)
            opt.zero_grad()
            a_emb = model(a_feat, a_mask)
            p_emb = model(p_feat, p_mask)
            n_emb = model(n_feat, n_mask)
            if use_contrastive:
                loss = contrastive_loss(a_emb, p_emb, n_emb, margin=epoch_margin)
            else:
                loss = triplet_loss(a_emb, p_emb, n_emb, margin=epoch_margin)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        val_retrieval = _retrieval_accuracy(model, val_ds, train_ds, device)
        if val_retrieval > best_retrieval:
            best_retrieval = val_retrieval
            best_state = _clone_state(model)
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)

    save_torch_weights(
        run_dir,
        {"model_state": model.state_dict(), "label_map": train_ds.label_map, "device": str(device), "best_epoch": best_epoch},
    )

    index_ds = _IndexDs(train_ds, val_ds)
    model.eval()
    embeddings, ids, signs = [], [], []
    with torch.no_grad():
        for i in range(len(index_ds)):
            feat, mask, _ = index_ds[i]
            emb = model(feat.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)).cpu().numpy()[0]
            embeddings.append(emb)
            ids.append(index_ds.get_id(i))
            signs.append(index_ds.get_sign(i))
    save_embeddings_index(run_dir, np.stack(embeddings), ids, signs)

    from wha.inference.threshold import compute_similarity_threshold, save_threshold

    threshold_info = compute_similarity_threshold(model, val_ds, index_ds, device)
    save_threshold(run_dir, threshold_info)

    start = time.perf_counter()
    test_retrieval = _retrieval_accuracy(model, test_ds, index_ds, device)
    elapsed = time.perf_counter() - start

    test_metrics = {
        "retrieval_top1_accuracy": float(test_retrieval),
        "val_retrieval_top1_accuracy": float(best_retrieval),
        "similarity_threshold": threshold_info["similarity_threshold"],
        "inference_seconds": elapsed,
        "samples": len(test_ds),
    }
    write_report(
        run_dir,
        f"# Run Report — embedding\n\n"
        f"- Test retrieval top-1: **{test_retrieval:.4f}**\n"
        f"- Best val retrieval: **{best_retrieval:.4f}** (epoch {best_epoch})\n"
        f"- Similarity threshold (p{threshold_info['percentile']}): **{threshold_info['similarity_threshold']:.4f}**\n"
        f"- Device: {device_label(device)}\n",
    )
    all_metrics = {"test": test_metrics, "model_type": "embedding", "device": str(device), "best_epoch": best_epoch}
    save_metrics(run_dir, all_metrics)
    return all_metrics


def train_from_config(config: dict, run_dir: Path) -> dict[str, Any]:
    init_run(run_dir, config)
    model_type = config["model"]["type"]
    if model_type in ("rf", "xgb"):
        return train_sklearn(config, run_dir)
    if model_type in ("lstm", "transformer"):
        return train_torch_classifier(config, run_dir)
    if model_type == "embedding":
        return train_embedding(config, run_dir)
    raise ValueError(f"Unsupported model type: {model_type}")


def evaluate_run(run_dir: Path, split: str = "test") -> dict[str, Any]:
    from wha.utils.config import load_config
    from wha.utils.runs import load_label_map, load_sklearn_model, load_torch_weights

    config = load_config(run_dir / "config.yaml")
    model_type = config["model"]["type"]
    label_map = load_label_map(run_dir)

    if model_type in ("rf", "xgb"):
        model = load_sklearn_model(run_dir)
        ds = WhaDataset(
            split,
            config["data"].get("splits_dir", "datasets/splits"),
            config["data"].get("max_points", 128),
            config["data"].get("use_pose", False),
            flat=True,
        )
        x, y = build_numpy_arrays(ds, flat=True)
        metrics, preds, elapsed = evaluate_sklearn(model, x, y)
        metrics["samples"] = len(y)
        label_names = _label_names(label_map)
        save_confusion_matrix(y, preds, label_names, run_dir / f"confusion_matrix_{split}.png")
        return metrics

    device = resolve_device(config.get("device", "auto"))
    weights = load_torch_weights(run_dir, map_location=device)
    if model_type == "embedding":
        model = EmbeddingModel(
            d_model=config["model"].get("d_model", 128),
            nhead=config["model"].get("nhead", 4),
            num_layers=config["model"].get("num_layers", 3),
            embed_dim=config["model"].get("embed_dim", 256),
            max_len=config["data"].get("max_points", 128) + 8,
            use_cls=config["model"].get("use_cls", True),
        ).to(device)
        model.load_state_dict(weights["model_state"])
        from wha.utils.runs import load_embeddings_index

        embeddings, _, signs = load_embeddings_index(run_dir)
        ds = WhaDataset(
            split,
            config["data"].get("splits_dir", "datasets/splits"),
            config["data"].get("max_points", 128),
            config["data"].get("use_pose", False),
        )
        correct = 0
        start = time.perf_counter()
        model.eval()
        with torch.no_grad():
            for i in range(len(ds)):
                feat, mask, _ = ds[i]
                query = model(feat.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)).cpu().numpy()
                best_idx = int(np.argmax(embeddings @ query.T))
                if signs[best_idx] == ds.get_sign(i):
                    correct += 1
        elapsed = time.perf_counter() - start
        return {
            "retrieval_top1_accuracy": correct / max(len(ds), 1),
            "inference_seconds": elapsed,
            "samples": len(ds),
        }

    model = _build_torch_model(config, len(label_map)).to(device)
    model.load_state_dict(weights["model_state"])
    loader = DataLoader(
        WhaDataset(
            split,
            config["data"].get("splits_dir", "datasets/splits"),
            config["data"].get("max_points", 128),
            config["data"].get("use_pose", False),
        ),
        batch_size=config["training"].get("batch_size", 64),
        shuffle=False,
        collate_fn=collate_sequences,
    )
    y_true, y_pred, elapsed = predict_torch(model, loader, device)
    metrics = compute_metrics(y_true, y_pred)
    metrics["inference_seconds"] = elapsed
    metrics["samples"] = len(y_true)
    return metrics
