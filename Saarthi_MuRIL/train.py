"""Train joint intent and BIO entity heads on Google MuRIL."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, BertModel

from evaluation import evaluate
from generate_data import BIO, INTENTS, ROOT, read_rows, write_rows

MODEL_ID = "google/muril-base-cased"
REVISION = "afd9f36c7923d54e97903922ff1b260d091d202f"
INTENT_IDS = {name: index for index, name in enumerate(INTENTS)}
BIO_IDS = {name: index for index, name in enumerate(BIO)}
IGNORE = -100


class JointMuRIL(nn.Module):
    def __init__(self, base, tail_layers):
        super().__init__()
        self.encoder = BertModel.from_pretrained(
            base, revision=REVISION, add_pooling_layer=False, attn_implementation="sdpa",
        )
        self.split_layer = self.encoder.config.num_hidden_layers - tail_layers
        size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.intent = nn.Sequential(nn.LayerNorm(size * 2), nn.Linear(size * 2, len(INTENTS)))
        self.entity = nn.Linear(size, len(BIO))

    @staticmethod
    def attention_bias(hidden, mask):
        bias = (1.0 - mask[:, None, None, :].to(hidden.dtype)) * torch.finfo(hidden.dtype).min
        return bias.expand(-1, 1, hidden.shape[1], -1).contiguous()

    def prefix(self, ids, mask):
        hidden = self.encoder.embeddings(input_ids=ids)
        bias = self.attention_bias(hidden, mask)
        for layer in self.encoder.encoder.layer[:self.split_layer]:
            hidden = layer(hidden, attention_mask=bias)[0]
        return hidden

    def tail(self, hidden, mask):
        bias = self.attention_bias(hidden, mask)
        for layer in self.encoder.encoder.layer[self.split_layer:]:
            hidden = layer(hidden, attention_mask=bias)[0]
        return hidden

    def heads(self, hidden, mask):
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        intent_features = self.dropout(torch.cat((hidden[:, 0], pooled), dim=-1))
        return self.intent(intent_features), self.entity(self.dropout(hidden))

    def forward(self, ids, mask):
        return self.heads(self.tail(self.prefix(ids, mask), mask), mask)


def encode(tokenizer, rows, max_length, labelled=True):
    encoded = tokenizer([row["text"] for row in rows], return_offsets_mapping=True, verbose=False)
    features = []
    for row, entry in zip(rows, encoded.encodings, strict=True):
        ids, offsets = entry.ids, entry.offsets
        if len(ids) > max_length:
            raise ValueError(f"Transcript exceeds {max_length} tokens: {row['text']!r}")
        tags = [BIO_IDS["O"] if end > start else IGNORE for start, end in offsets]
        if labelled:
            for entity in row["entities"]:
                start, end = entity["start"], entity["end"]
                inside = [pos for pos, (left, right) in enumerate(offsets) if right > start and left < end]
                if not inside or offsets[inside[0]][0] != start or offsets[inside[-1]][1] != end:
                    raise ValueError(f"Entity cannot be recovered from tokenizer offsets: {row['text']!r}: {entity}")
                for num, pos in enumerate(inside):
                    prefix = "I" if num else "B"
                    tags[pos] = BIO_IDS[f"{prefix}-{entity['label']}"]
        features.append({
            "row": row, "ids": torch.tensor(ids), "tags": torch.tensor(tags), "offsets": offsets,
            "word_ids": entry.word_ids,
            "intent": INTENT_IDS[row["intent"]] if labelled else IGNORE,
        })
    return features


def pack(examples, key, pad_value, device):
    return nn.utils.rnn.pad_sequence(
        [item[key] for item in examples], batch_first=True, padding_value=pad_value,
    ).to(device)


def mask_for(examples, device):
    lengths = torch.tensor([len(item["ids"]) for item in examples], device=device)
    positions = torch.arange(int(lengths.max().item()), device=device)
    return positions[None, :] < lengths[:, None]


def batches(examples, batch_size, shuffle=False):
    ordered = sorted(examples, key=lambda item: len(item["ids"]))
    if not shuffle:
        return [ordered[start:start + batch_size] for start in range(0, len(ordered), batch_size)]
    pool_size = batch_size * 10
    groups = []
    for start in range(0, len(ordered), pool_size):
        pool = ordered[start:start + pool_size]
        random.shuffle(pool)
        groups.extend(pool[begin:begin + batch_size] for begin in range(0, len(pool), batch_size))
    random.shuffle(groups)
    return groups


@torch.no_grad()
def cache_embeddings(model, features, batch_size, pad_id, device, through_tail=False):
    model.eval()
    key = "frozen" if through_tail else "prefix"
    for group in batches(features, batch_size):
        mask = mask_for(group, device)
        if through_tail:
            hidden = model.tail(pack(group, "prefix", 0.0, device), mask)
        else:
            hidden = model.prefix(pack(group, "ids", pad_id, device), mask)
        for item, sequence in zip(group, hidden.cpu(), strict=True):
            item[key] = sequence[:len(item["ids"])].clone()


def decode_entities(text, offsets, word_ids, logits):
    positions = [index for index, (start, end) in enumerate(offsets) if start < end]
    if not positions:
        return []
    # Inside tags can follow only a beginning/inside tag of the same entity.
    # Same-word WordPiece fragments stay in the previous entity or outside it.
    values = logits[positions].log_softmax(-1)
    vocab_size = len(BIO)
    standard = torch.zeros((vocab_size, vocab_size))
    continuation = torch.full((vocab_size, vocab_size), -torch.inf)
    continuation[0, 0] = 0
    inside_tags = []
    for current in range(2, vocab_size, 2):
        inside_tags.append(current)
        standard[:, current] = -torch.inf
        standard[current - 1:current + 1, current] = 0
        continuation[current - 1:current + 1, current] = 0
    score = values[0].clone()
    score[inside_tags] = -torch.inf
    backtrack = []
    for index in range(1, len(positions)):
        inside_word = word_ids[positions[index - 1]] == word_ids[positions[index]]
        transitions = continuation if inside_word else standard
        score, origin = (score[:, None] + transitions).max(0)
        score += values[index]
        backtrack.append(origin)
    selected = [int(score.argmax())]
    for origin in reversed(backtrack):
        selected.append(int(origin[selected[-1]]))
    entities = []
    for token_index, tag_index in zip(positions, reversed(selected), strict=True):
        if tag_index == 0:
            continue
        prefix, label = BIO[tag_index].split("-", 1)
        start, end = offsets[token_index]
        if prefix == "B":
            entities.append({"label": label, "start": start, "end": end, "text": text[start:end]})
        else:
            entities[-1]["end"] = end
            entities[-1]["text"] = text[entities[-1]["start"]:end]
    return entities


@torch.inference_mode()
def predict_features(model, features, batch_size, pad_id, device, stage=None):
    model.eval()
    outputs = {}
    for group in batches(features, batch_size):
        mask = mask_for(group, device)
        if stage == "frozen":
            intent_logits, entity_logits = model.heads(pack(group, "frozen", 0.0, device), mask)
        elif stage == "tuned":
            intent_logits, entity_logits = model.heads(model.tail(pack(group, "prefix", 0.0, device), mask), mask)
        else:
            intent_logits, entity_logits = model(pack(group, "ids", pad_id, device), mask)
        scores, ids = intent_logits.softmax(-1).max(-1)
        for item, intent_id, score, logits in zip(group, ids.tolist(), scores.tolist(), entity_logits.cpu(), strict=True):
            row = item["row"]
            outputs[row["id"]] = {
                "id": row["id"], "intent": INTENTS[intent_id], "intent_score": score,
                "entities": decode_entities(row["text"], item["offsets"], item["word_ids"], logits),
            }
    return [outputs[item["row"]["id"]] for item in features]


def calculate_weights(features, device):
    intents = Counter(item["intent"] for item in features)
    tags = Counter(tag for item in features for tag in item["tags"].tolist() if tag != IGNORE)
    intent_weight = [max(intents.values()) ** 0.4 / max(intents[index], 1) ** 0.4 for index in range(len(INTENTS))]
    tag_weights = [(max(tags.values()) / max(tags[index], 1)) ** 0.32 for index in range(len(BIO))]
    return torch.tensor(intent_weight, device=device), torch.tensor(tag_weights, device=device)


def delta_prefixes(model, tuned):
    names = ("intent.", "entity.")
    if tuned:
        names += tuple(f"encoder.encoder.layer.{layer}." for layer in range(
            model.split_layer, model.encoder.config.num_hidden_layers,
        ))
    return names


def save_delta(model, checkpoint, tuned):
    names = delta_prefixes(model, tuned)
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()
               if name.startswith(names)}, checkpoint)


def restore_delta(model, checkpoint):
    weights = load_file(checkpoint)
    names = delta_prefixes(model, Path(checkpoint).stem == "tuned")
    expected = {name for name in model.state_dict() if name.startswith(names)}
    if set(weights) != expected:
        missing = sorted(expected - weights.keys())
        unexpected = sorted(weights.keys() - expected)
        raise ValueError(f"Checkpoint parameter mismatch. Missing {missing}. Unexpected {unexpected}.")
    model.load_state_dict(weights, strict=False)


def fit(model, train, validation, args, device, pad_id):
    counts = calculate_weights(train, device)
    history = []
    stages = [("tuned", args.tune_epochs, 0.00025)] if args.warm_start else [
        ("frozen", args.frozen_epochs, 0.002), ("tuned", args.tune_epochs, 0.00035),
    ]
    refs = [item["row"] for item in validation]
    start_time = time.monotonic()
    for phase, epochs, head_lr in stages:
        tuned = phase == "tuned"
        checkpoint = args.output / f"{phase}.safetensors"
        if tuned and not args.warm_start:
            restore_delta(model, args.output / "frozen.safetensors")
            for item in train + validation:
                del item["frozen"]
        if not tuned:
            cache_embeddings(model, train + validation, args.cache_batch_size, pad_id, device, through_tail=True)
        active_layers = model.encoder.encoder.layer[model.split_layer:]
        active_layers.requires_grad_(tuned)
        parameters = [{"params": list(model.intent.parameters()) + list(model.entity.parameters()), "lr": head_lr}]
        if tuned:
            parameters.append({"params": list(active_layers.parameters()), "lr": args.encoder_lr})
        optimizer = torch.optim.AdamW(parameters, weight_decay=0.01)
        best = -1.0
        for epoch in range(1, epochs + 1):
            model.eval()
            model.dropout.train()
            if tuned:
                active_layers.train()
            loss_total = 0.0
            for group in batches(train, args.batch_size, shuffle=True):
                hidden = pack(group, "prefix" if tuned else "frozen", 0.0, device)
                mask = mask_for(group, device)
                if tuned:
                    hidden = model.tail(hidden, mask)
                intent_logits, token_logits = model.heads(hidden, mask)
                gold_intents = torch.tensor([item["intent"] for item in group], device=device)
                tags = pack(group, "tags", IGNORE, device)
                loss = F.cross_entropy(intent_logits, gold_intents, weight=counts[0])
                loss += F.cross_entropy(token_logits.transpose(1, 2), tags, weight=counts[1], ignore_index=IGNORE)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_([param for group in parameters for param in group["params"]], 1.0)
                optimizer.step()
                loss_total += float(loss.detach()) * len(group)
            metrics = evaluate(refs, predict_features(model, validation, args.cache_batch_size, pad_id, device, phase))
            if args.warm_start:
                selection_score = (0.30 * metrics["macro_f1"] + 0.40 * metrics["entity_f1"]
                                   + 0.30 * metrics["joint_exact_accuracy"])
            else:
                selection_score = (metrics["macro_f1"] + metrics["entity_f1"]) / 2
            row = {
                "stage": phase, "epoch": epoch, "train_loss": loss_total / len(train),
                "validation_intent_macro_f1": metrics["macro_f1"], "validation_entity_f1": metrics["entity_f1"],
                "validation_joint_exact_accuracy": metrics["joint_exact_accuracy"], "selection_score": selection_score,
                "elapsed_seconds": round(time.monotonic() - start_time, 1),
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            if selection_score > best:
                best = selection_score
                save_delta(model, checkpoint, tuned)
        write_rows(args.output / "training_history.jsonl", history)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=MODEL_ID)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "model")
    parser.add_argument("--warm-start", type=Path, help="Previously trained tuned.safetensors checkpoint.")
    parser.add_argument("--release-holdout", action="store_true", help="Score the sealed release set after training.")
    parser.add_argument("--frozen-epochs", type=int, default=5)
    parser.add_argument("--tune-epochs", type=int, default=5)
    parser.add_argument("--tail-layers", type=int, default=4, choices=range(1, 12))
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache-batch-size", type=int, default=40)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.frozen_epochs, args.tune_epochs, args.batch_size, args.cache_batch_size) < 1:
        parser.error("Epoch and batch counts must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.base, revision=REVISION, use_fast=True)
    model = JointMuRIL(args.base, args.tail_layers).to(device)
    model.encoder.requires_grad_(False)
    pad_id = tokenizer.pad_token_id
    train = encode(tokenizer, read_rows(args.data / "train.jsonl"), args.max_length)
    validation = encode(tokenizer, read_rows(args.data / "validation.jsonl"), args.max_length)
    print(f"Encoding {len(train)} training and {len(validation)} validation rows on {device}.", flush=True)
    started = time.monotonic()
    cache_embeddings(model, train + validation, args.cache_batch_size, pad_id, device)
    print(f"Cached frozen lower layers in {time.monotonic() - started:.1f}s.", flush=True)
    tail = model.encoder.encoder.layer[model.split_layer:]
    pretrained_tail = {name: tensor.detach().cpu().clone() for name, tensor in tail.state_dict().items()}
    if args.warm_start:
        restore_delta(model, args.warm_start)
    history = fit(model, train, validation, args, device, pad_id)
    tail.load_state_dict(pretrained_tail)
    del train, validation, pretrained_tail

    selected = max(history, key=lambda item: item["selection_score"])
    best_stage = selected["stage"]
    metadata = {
        "base_model": MODEL_ID, "base_revision": REVISION, "checkpoint_type": "MuRIL delta over pinned base",
        "tail_layers": args.tail_layers, "intent_pooling": "CLS + masked mean",
        "max_length": args.max_length, "intents": list(INTENTS),
        "bio_labels": list(BIO), "deploy_default": f"{best_stage}.safetensors",
        "seed": args.seed, "batch_size": args.batch_size, "encoder_lr": args.encoder_lr,
        "frozen_epochs": 0 if args.warm_start else args.frozen_epochs,
        "tune_epochs": args.tune_epochs, "device": str(device),
        "torch_version": str(torch.__version__), "selection": "mean validation intent macro F1 and entity F1",
    }
    if args.warm_start:
        with args.warm_start.open("rb") as file:
            metadata["warm_start_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        metadata["selection"] = "0.30 intent macro F1 + 0.40 exact entity F1 + 0.30 joint exact accuracy"
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    holdout_rows = {split: read_rows(args.data / f"{split}.jsonl") for split in ("test", "challenge")}
    if args.release_holdout:
        from generate_data import validate
        from release_challenge import challenge_rows
        holdout_rows["release"] = challenge_rows()
        validate({split: read_rows(args.data / f"{split}.jsonl") for split in ("train", "validation")}
                 | holdout_rows)
        write_rows(args.output / "release_references.jsonl", holdout_rows["release"])
    holdouts = {}
    for split, rows in holdout_rows.items():
        features = encode(tokenizer, rows, args.max_length, labelled=False)
        cache_embeddings(model, features, args.cache_batch_size, pad_id, device)
        if not args.warm_start:
            cache_embeddings(model, features, args.cache_batch_size, pad_id, device, through_tail=True)
        holdouts[split] = (rows, features)

    results = {"config": metadata, "selected_validation": selected, "scores": {}}
    checkpoints = {"tuned": (args.output / "tuned.safetensors", "tuned")}
    if args.warm_start:
        checkpoints["previous_version"] = (args.warm_start, "tuned")
    else:
        checkpoints["frozen"] = (args.output / "frozen.safetensors", "frozen")
    for stage, (path, prediction_stage) in checkpoints.items():
        restore_delta(model, path)
        results["scores"][stage] = {}
        for split, (rows, features) in holdouts.items():
            predictions = predict_features(model, features, args.cache_batch_size, pad_id, device, prediction_stage)
            report = evaluate(rows, predictions)
            write_rows(args.output / f"{stage}_{split}_predictions.jsonl", predictions)
            results["scores"][stage][split] = report
            print(json.dumps({"stage": stage, "split": split, "examples": len(rows),
                              "intent_macro_f1": report["macro_f1"], "entity_f1": report["entity_f1"],
                              "joint_exact_accuracy": report["joint_exact_accuracy"]}), flush=True)
    results["elapsed_seconds"] = round(time.monotonic() - started, 1)
    (args.output / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
