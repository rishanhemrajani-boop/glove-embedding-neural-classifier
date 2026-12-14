#!/usr/bin/env python3
"""Train a frozen-GloVe mean-pooling MLP on the labeled X-post split.

The script uses the four project labels, supports both chronological and random
splits from 2026-12-12-labeled-splits.csv, chooses the best epoch by validation
macro F1, and writes a checkpoint, metrics, and held-out predictions.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


LABELS = [
    "candidate_party_character",
    "policy_issue",
    "campaign_horse_race",
    "election_process_integrity",
]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Labeled-splits CSV.")
    parser.add_argument(
        "--glove_path",
        type=Path,
        required=True,
        help="GloVe-format text file (.txt or .txt.gz), one word plus numeric vector per line.",
    )
    parser.add_argument(
        "--split_column",
        choices=["split_time", "split_random"],
        default="split_time",
        help="Use split_time for the primary chronological experiment.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/glove_mlp"),
        help="Directory for the model checkpoint, metrics, and predictions.",
    )
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument(
        "--num_hidden_layers",
        type=int,
        default=1,
        help="Number of ReLU + dropout hidden layers. Default 1 preserves the original baseline.",
    )
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2270)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
        help="Default auto prefers CUDA, then Apple MPS, then CPU.",
    )
    parser.add_argument(
        "--exclude_review",
        action="store_true",
        help="Exclude rows marked needs_human_review=yes. Use only as a sensitivity analysis.",
    )
    parser.add_argument(
        "--no_class_weights",
        action="store_true",
        help="Turn off weighted cross-entropy for an ablation experiment.",
    )
    args = parser.parse_args()
    if args.num_hidden_layers < 1:
        parser.error("--num_hidden_layers must be at least 1")
    return args


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if requested == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("Apple MPS was requested but is not available.")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize(text: str) -> list[str]:
    """Keep ordinary alphabetic tokens and contractions; drop normalized handles/URLs."""
    cleaned = text.lower().replace("<user>", " ").replace("<url>", " ")
    return TOKEN_PATTERN.findall(cleaned)


def read_rows(path: Path, split_column: str, exclude_review: bool) -> dict[str, list[dict[str, str]]]:
    required = {"uid", "tweet_id", "date", "text_normalized", "label", split_column}
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        rows = list(reader)

    filtered = []
    for row in rows:
        if row["label"] not in LABEL_TO_ID:
            continue
        if exclude_review and row.get("needs_human_review", "no") == "yes":
            continue
        filtered.append(row)

    partitions = {split: [] for split in ("train", "val", "test")}
    for row in filtered:
        split = row[split_column]
        if split not in partitions:
            raise ValueError(f"Unexpected split value {split!r} for uid={row['uid']}")
        partitions[split].append(row)

    if any(not partitions[split] for split in partitions):
        raise ValueError(f"At least one split is empty after filtering: { {key: len(value) for key, value in partitions.items()} }")
    return partitions


def collect_vocabulary(partitions: dict[str, list[dict[str, str]]]) -> set[str]:
    """Collect text tokens only; labels and split assignments do not affect this lookup set."""
    return {
        token
        for rows in partitions.values()
        for row in rows
        for token in tokenize(row["text_normalized"])
    }


def load_needed_glove(path: Path, needed_words: set[str]) -> tuple[dict[str, np.ndarray], int]:
    """Load only vectors that occur in the supplied corpus, keeping memory use modest."""
    if not path.exists():
        raise FileNotFoundError(f"Could not find GloVe file: {path}")

    opener = gzip.open if path.suffix == ".gz" else open
    embeddings: dict[str, np.ndarray] = {}
    embedding_dim: int | None = None

    with opener(path, "rt", encoding="utf-8", errors="ignore") as source:
        for line_number, line in enumerate(source, start=1):
            parts = line.rstrip().split()
            # Some embedding files have a two-number header such as "400000 100".
            if line_number == 1 and len(parts) == 2 and all(part.isdigit() for part in parts):
                continue
            if len(parts) < 3:
                continue
            word, values = parts[0], parts[1:]
            if word not in needed_words:
                continue
            try:
                vector = np.asarray(values, dtype=np.float32)
            except ValueError as error:
                raise ValueError(f"Could not parse GloVe vector on line {line_number} of {path}") from error
            if embedding_dim is None:
                embedding_dim = int(vector.shape[0])
            if vector.shape[0] != embedding_dim:
                raise ValueError(f"Inconsistent embedding width on line {line_number} of {path}")
            embeddings[word] = vector

    if embedding_dim is None or not embeddings:
        raise ValueError("No needed words were found in the GloVe file. Check its format and tokenizer.")
    return embeddings, embedding_dim


def vectorize_rows(
    rows: list[dict[str, str]], embeddings: dict[str, np.ndarray], embedding_dim: int
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    vectors = np.zeros((len(rows), embedding_dim), dtype=np.float32)
    labels = np.zeros(len(rows), dtype=np.int64)
    total_tokens = 0
    known_tokens = 0
    zero_vector_posts = 0

    for index, row in enumerate(rows):
        tokens = tokenize(row["text_normalized"])
        known_vectors = [embeddings[token] for token in tokens if token in embeddings]
        total_tokens += len(tokens)
        known_tokens += len(known_vectors)
        if known_vectors:
            vectors[index] = np.mean(np.stack(known_vectors), axis=0)
        else:
            zero_vector_posts += 1
        labels[index] = LABEL_TO_ID[row["label"]]

    coverage = {
        "token_coverage": known_tokens / total_tokens if total_tokens else 0.0,
        "oov_token_rate": 1.0 - (known_tokens / total_tokens if total_tokens else 0.0),
        "zero_vector_posts": zero_vector_posts,
    }
    return vectors, labels, coverage


def standardize(train_x: np.ndarray, *other_arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return tuple(((array - mean) / std).astype(np.float32) for array in (train_x, *other_arrays))


class GloveMLP(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float,
        num_classes: int,
        num_hidden_layers: int = 1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        input_dim = embedding_dim
        for _ in range(num_hidden_layers):
            layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
            input_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def metric_summary(true_ids: Iterable[int], predicted_ids: Iterable[int]) -> dict[str, object]:
    true_array = np.asarray(list(true_ids), dtype=np.int64)
    predicted_array = np.asarray(list(predicted_ids), dtype=np.int64)
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for true_id, predicted_id in zip(true_array, predicted_array):
        confusion[true_id, predicted_id] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values = []
    for class_id, label in enumerate(LABELS):
        tp = int(confusion[class_id, class_id])
        fp = int(confusion[:, class_id].sum() - tp)
        fn = int(confusion[class_id, :].sum() - tp)
        support = int(confusion[class_id, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        f1_values.append(f1)

    return {
        "accuracy": float(np.mean(true_array == predicted_array)),
        "macro_f1": float(np.mean(f1_values)),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list = []
    labels_list = []
    for features, labels in loader:
        logits_list.append(model(features.to(device)).cpu())
        labels_list.append(labels.cpu())
    logits = torch.cat(logits_list)
    true_ids = torch.cat(labels_list).numpy()
    return logits.numpy(), true_ids


def write_predictions(
    rows: list[dict[str, str]], logits: np.ndarray, true_ids: np.ndarray, destination: Path
) -> None:
    probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    predicted_ids = probabilities.argmax(axis=1)
    fields = [
        "uid",
        "tweet_id",
        "date",
        "true_label",
        "predicted_label",
        "prediction_confidence",
        "correct",
        "needs_human_review",
    ]
    with destination.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row, true_id, predicted_id, probability_row in zip(rows, true_ids, predicted_ids, probabilities):
            writer.writerow(
                {
                    "uid": row["uid"],
                    "tweet_id": row["tweet_id"],
                    "date": row["date"],
                    "true_label": LABELS[int(true_id)],
                    "predicted_label": LABELS[int(predicted_id)],
                    "prediction_confidence": f"{float(probability_row[predicted_id]):.6f}",
                    "correct": "yes" if true_id == predicted_id else "no",
                    "needs_human_review": row.get("needs_human_review", ""),
                }
            )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    partitions = read_rows(args.data, args.split_column, args.exclude_review)
    needed_words = collect_vocabulary(partitions)
    embeddings, embedding_dim = load_needed_glove(args.glove_path, needed_words)

    train_x, train_y, train_coverage = vectorize_rows(partitions["train"], embeddings, embedding_dim)
    val_x, val_y, val_coverage = vectorize_rows(partitions["val"], embeddings, embedding_dim)
    test_x, test_y, test_coverage = vectorize_rows(partitions["test"], embeddings, embedding_dim)
    train_x, val_x, test_x = standardize(train_x, val_x, test_x)

    train_dataset = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    val_dataset = TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y))
    test_dataset = TensorDataset(torch.from_numpy(test_x), torch.from_numpy(test_y))
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = GloveMLP(
        embedding_dim,
        args.hidden_dim,
        args.dropout,
        len(LABELS),
        num_hidden_layers=args.num_hidden_layers,
    ).to(device)
    counts = np.bincount(train_y, minlength=len(LABELS)).astype(np.float32)
    if np.any(counts == 0):
        raise ValueError(f"A training class is empty: {dict(zip(LABELS, counts.tolist()))}")
    class_weights = len(train_y) / (len(LABELS) * counts)
    loss_weights = None if args.no_class_weights else torch.tensor(class_weights, dtype=torch.float32, device=device)
    loss_function = nn.CrossEntropyLoss(weight=loss_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_state = None
    best_epoch = 0
    best_val_f1 = -1.0
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        total_loss = 0.0
        for features, targets in train_loader:
            features, targets = features.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(features)
            loss = loss_function(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(targets)

        val_logits, val_true = predict(model, val_loader, device)
        val_predictions = val_logits.argmax(axis=1)
        val_metrics = metric_summary(val_true, val_predictions)
        epoch_record = {
            "epoch": epoch,
            "train_loss": total_loss / len(train_dataset),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(epoch_record)
        print(
            f"epoch {epoch:02d} | loss {epoch_record['train_loss']:.4f} | "
            f"val accuracy {epoch_record['val_accuracy']:.4f} | val macro F1 {epoch_record['val_macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {epoch} epochs; best validation macro F1 was at epoch {best_epoch}.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_dir / "glove_mlp_best.pt")

    split_metrics = {}
    split_logits = {}
    split_true = {}
    for split_name, loader, coverage in [
        ("train", DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False), train_coverage),
        ("val", val_loader, val_coverage),
        ("test", test_loader, test_coverage),
    ]:
        logits, true_ids = predict(model, loader, device)
        metrics = metric_summary(true_ids, logits.argmax(axis=1))
        metrics["embedding_coverage"] = coverage
        split_metrics[split_name] = metrics
        split_logits[split_name] = logits
        split_true[split_name] = true_ids

    write_predictions(partitions["test"], split_logits["test"], split_true["test"], args.output_dir / "test_predictions.csv")
    write_predictions(partitions["val"], split_logits["val"], split_true["val"], args.output_dir / "validation_predictions.csv")

    summary = {
        "model": "frozen GloVe mean pooling + MLP",
        "labels": LABELS,
        "data": str(args.data.resolve()),
        "glove_path": str(args.glove_path.resolve()),
        "split_column": args.split_column,
        "exclude_review": args.exclude_review,
        "embedding_dim": embedding_dim,
        "loaded_embeddings": len(embeddings),
        "candidate_vocabulary_size": len(needed_words),
        "device": str(device),
        "hyperparameters": {
            "hidden_dim": args.hidden_dim,
            "num_hidden_layers": args.num_hidden_layers,
            "dropout": args.dropout,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "seed": args.seed,
            "class_weights": None if args.no_class_weights else dict(zip(LABELS, class_weights.tolist())),
        },
        "best_epoch": best_epoch,
        "training_history": history,
        "metrics": split_metrics,
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)

    print("\nFinal test metrics")
    print(json.dumps(split_metrics["test"], indent=2))
    print(f"\nSaved results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
