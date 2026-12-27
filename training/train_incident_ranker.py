"""Train a contact-time ranker using the existing detailed video evidence caches."""

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from app.vision.incident_fusion import FusionHead, fusion_probabilities, sha256
from app.vision.incident_ranker import ContactRanker, ranker_features
from app.vision.learned_verification import confirm_events
from evaluation.metrics import score_clip, summarize
from training.__main__ import load_clips
from training.train_incident_fusion import collect


@dataclass
class Recording:
    path: Path
    split: str
    accident: float | None
    weak: bool
    times: np.ndarray
    candidate: np.ndarray
    previous: np.ndarray
    features: np.ndarray


def load_recordings(fusion_path, device, manifest=Path("data/focused-real-manifest.csv"), visual_cache=Path("data/incident-focus-gpu-v1/fusion/visual-cache")):
    checkpoint = torch.load(fusion_path, map_location="cpu", weights_only=True)
    paths = {name: Path(item["path"]) for name, item in checkpoint["evidence"].items()}
    clips = load_clips(manifest, paths["detector"], 1280,
                       Path("data/focused-real-gpu-v1/full-detail-features"), device, True, True)
    evidence, _, _, _ = collect(clips, paths, visual_cache, device)
    heads = {}
    for name in ("candidate", "verifier"):
        model = FusionHead(len(checkpoint[name]["mean"]))
        model.load_state_dict(checkpoint[name]["model"])
        heads[name] = model
    result = []
    for item in evidence:
        candidate = fusion_probabilities(heads["candidate"], item.candidate, checkpoint["candidate"]["mean"], checkpoint["candidate"]["scale"])
        previous = fusion_probabilities(heads["verifier"], item.verifier, checkpoint["verifier"]["mean"], checkpoint["verifier"]["scale"])
        matrix = ranker_features(item.candidate, item.verifier, candidate, previous, item.visual)
        clip = item.clip
        result.append(Recording(clip.path, clip.split, clip.accident, clip.weak_accident, clip.times, candidate, previous, matrix))
    return result, checkpoint["policy"]


def supervised(parts, seed=307895):
    rng = np.random.default_rng(seed)
    matrices, labels, rank_groups = [], [], []
    for item in parts:
        count = len(item.features)
        if not count or item.weak:
            continue
        times = item.times[:count]
        if item.accident is None:
            positive = np.empty(0, dtype=int)
            negative = np.arange(count)
        else:
            offset = np.abs(times - item.accident)
            positive = np.flatnonzero(offset <= 0.8)
            negative = np.flatnonzero(offset >= 1.4)
            if not len(positive):
                continue
        # Mine the previous verifier's strongest false candidates, then mix
        # in randomly selected negative contexts to avoid narrowing the data.
        strength = item.candidate[:count] * item.previous
        hard = negative[np.argsort(strength[negative])[-min(24, len(negative)):]]
        remaining = np.setdiff1d(negative, hard)
        random_negative = rng.choice(remaining, size=min(16, len(remaining)), replace=False)
        negative = np.concatenate((hard, random_negative))
        selected = np.concatenate((positive, negative))
        if not len(selected):
            continue
        matrix = item.features[selected]
        output = np.concatenate((np.ones(len(positive)), np.zeros(len(negative)))).astype(np.float32)
        matrices.append(matrix)
        labels.append(output)
        if len(positive) and len(negative):
            rank_groups.append((matrix, output.astype(bool)))
    return np.concatenate(matrices), np.concatenate(labels), rank_groups


def pad_rank_groups(groups, mean, scale, device):
    matrices, labels = zip(*groups, strict=True)
    values = [((torch.as_tensor(matrix, device=device) - mean) / scale) for matrix in matrices]
    padded = nn.utils.rnn.pad_sequence(values, batch_first=True)
    positive = nn.utils.rnn.pad_sequence([torch.as_tensor(label, device=device) for label in labels], batch_first=True)
    lengths = torch.tensor([len(value) for value in values], device=device)
    valid = torch.arange(padded.shape[1], device=device)[None, :] < lengths[:, None]
    return padded, positive, valid


def fit(training, validation, device, epochs):
    x, labels, groups = supervised(training)
    vx, vy, validation_groups = supervised(validation)
    x, y, vx, vy = [torch.as_tensor(value, dtype=torch.float32, device=device) for value in (x, labels, vx, vy)]
    mean, scale = x.mean(0), x.std(0).clamp_min(0.01)
    x, vx = (x - mean) / scale, (vx - mean) / scale
    grouped, positive, valid = pad_rank_groups(groups, mean, scale, device)
    vg, vp, vv = pad_rank_groups(validation_groups, mean, scale, device)
    model = ContactRanker(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.02)
    criterion = nn.BCEWithLogitsLoss(pos_weight=(len(y) - y.sum()) / y.sum())
    print(f"Contact ranker: {len(y)} contexts, {int(y.sum())} collision windows, {len(groups)} recordings with competing peaks", flush=True)

    def ranking_loss(matrix, pos, valid_mask):
        logits = model(matrix).squeeze(-1)
        best_positive = logits.masked_fill(~pos, -torch.inf).max(dim=1).values
        best_negative = logits.masked_fill(pos | ~valid_mask, -torch.inf).max(dim=1).values
        return nn.functional.softplus(0.8 + best_negative - best_positive).mean()

    best_loss, best_state, best_epoch = float("inf"), None, 0
    history = []
    for epoch in range(epochs):
        model.train()
        for indices in torch.randperm(len(y)).split(256):
            optimizer.zero_grad()
            loss = criterion(model(x[indices]).flatten(), y[indices])
            loss.backward()
            optimizer.step()
        for indices in torch.randperm(len(groups)).split(32):
            optimizer.zero_grad()
            loss = 0.6 * ranking_loss(grouped[indices], positive[indices], valid[indices])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(criterion(model(vx).flatten(), vy) + 0.6 * ranking_loss(vg, vp, vv))
        history.append(validation_loss)
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"Ranker epoch {epoch + 1}/{epochs}: validation loss {validation_loss:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model.cpu(), mean.cpu(), scale.cpu(), best_epoch, history


def evaluate(items, scores, policy):
    rows = []
    for item, confirmation in zip(items, scores, strict=True):
        candidate_threshold, verifier_threshold = policy["thresholds"]
        events = confirm_events(item.times, item.candidate, confirmation, candidate_threshold, verifier_threshold,
                                cooldown_seconds=policy["cooldown_seconds"], quiet_reset_steps=policy["quiet_reset_steps"])
        rows.append(score_clip(item.accident, item.times[item.candidate >= candidate_threshold], events, 1.0))
    return summarize(rows)


def select_policy(validation, values, baseline):
    choices = []
    for candidate, verifier, cooldown, quiet in itertools.product((0.25, 0.4, 0.5, 0.6),
                 (0.3, 0.45, 0.6, 0.75, 0.85, 0.95), (8.0, 12.0), (5, 8)):
        policy = {"thresholds": (candidate, verifier), "cooldown_seconds": cooldown, "quiet_reset_steps": quiet}
        result = evaluate(validation, values, policy)
        p, r = result["precision"] or 0.0, result["recall"] or 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        near = result["accident_clips_with_candidate_near_label"] / result["accident_clips"]
        acceptable = result["false_positive_rate"] <= baseline["false_positive_rate"]
        choices.append(((acceptable and near >= 0.9 and r >= baseline["recall"], acceptable, f1, r, p), policy))
    return max(choices, key=lambda item: item[0])[1]


def train(fusion_path, output, report_dir, epochs, device, manifest=Path("data/focused-real-manifest.csv"), visual_cache=Path("data/incident-focus-gpu-v1/fusion/visual-cache")):
    if (report_dir / "metrics.json").is_file():
        raise FileExistsError("This ranker experiment is already complete.")
    if not torch.cuda.is_available() and device.startswith("cuda"):
        raise RuntimeError("CUDA is unavailable.")
    torch.manual_seed(307895)
    torch.set_num_threads(4)
    report_dir.mkdir(parents=True, exist_ok=True)
    recordings, baseline_policy = load_recordings(fusion_path, device, manifest, visual_cache)
    parts = {split: [item for item in recordings if item.split == split and not item.weak] for split in ("train", "validation", "test")}
    model, mean, scale, best_epoch, history = fit(parts["train"], parts["validation"], device, epochs)
    validation = parts["validation"]
    baseline = evaluate(validation, [item.previous for item in validation], baseline_policy)
    validation_scores = [fusion_probabilities(model, item.features, mean, scale) for item in validation]
    policy = select_policy(validation, validation_scores, baseline)
    report = {"device": device, "best_epoch": best_epoch, "epochs": epochs, "policy": policy, "history": history,
              "partition_counts": {name: len(items) for name, items in parts.items()}, "splits": {}}
    for split in ("validation", "test"):
        items = parts[split]
        scores = validation_scores if split == "validation" else [fusion_probabilities(model, item.features, mean, scale) for item in items]
        report["splits"][split] = {"previous_fusion": evaluate(items, [item.previous for item in items], baseline_policy),
                                   "contact_ranker": evaluate(items, scores, policy)}
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "mean": mean, "scale": scale, "policy": policy,
                "fusion_sha256": sha256(fusion_path), "fusion_path": fusion_path.as_posix()}, output)
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["splits"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", type=Path, default=Path("models/incident-fusion-incident-focus-gpu-v1.pt"))
    parser.add_argument("--output", type=Path, default=Path("models/incident-contact-ranker-v1.pt"))
    parser.add_argument("--report-dir", type=Path, default=Path("data/incident-ranker-v1"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--manifest", type=Path, default=Path("data/focused-real-manifest.csv"))
    parser.add_argument("--visual-cache", type=Path, default=Path("data/incident-focus-gpu-v1/fusion/visual-cache"))
    args = parser.parse_args()
    train(args.fusion, args.output, args.report_dir, args.epochs, args.device, args.manifest, args.visual_cache)
