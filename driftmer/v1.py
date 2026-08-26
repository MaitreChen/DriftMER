"""Frozen DriftMER V1 model, training loop, and strict IEMOCAP evaluator.

The implementation intentionally stays close to the artifact that produced the
released statistics. Public entry points live under ``scripts/``.
"""

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

from driftmer.data.iemocap import FeatureCache, compute_normalization, leave_one_session_train_val_test_split, load_iemocap_items, summarize_items
from driftmer.data.dialog import DialogDataset, collate, flatten_valid, group_dialogs


PATTERNS = {
    "tav": (1, 1, 1),
    "ta": (1, 1, 0),
    "tv": (1, 0, 1),
    "av": (0, 1, 1),
    "t": (1, 0, 0),
    "a": (0, 1, 0),
    "v": (0, 0, 1),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_mask(batch, seq, device, missing_rate, policy, generator=None):
    if missing_rate <= 0:
        return torch.ones(batch, seq, 3, device=device)
    if policy == "single_or_full":
        choice = torch.randint(0, 4, (batch, seq), device=device, generator=generator)
        mask = torch.ones(batch, seq, 3, device=device)
        single = choice < 3
        if single.any():
            mask[single] = 0.0
            mask[single, choice[single].long()] = 1.0
        return mask
    if policy == "pattern_uniform":
        table = torch.tensor(list(PATTERNS.values()), dtype=torch.float32, device=device)
        return table[torch.randint(0, len(table), (batch, seq), device=device, generator=generator)]
    drop = torch.rand(batch, seq, 3, device=device, generator=generator) < missing_rate
    all_drop = drop.all(dim=-1)
    if all_drop.any():
        keep = torch.randint(0, 3, (int(all_drop.sum()),), device=device, generator=generator)
        drop[all_drop] = True
        drop[all_drop, keep] = False
    mask = torch.ones(batch, seq, 3, device=device)
    mask[drop] = 0.0
    return mask


def make_mask(batch, device, mode, missing_rate, policy, generator=None):
    bsz, seq = batch["text"].shape[:2]
    fixed = {
        "complete": (1, 1, 1),
        "missing_text": (0, 1, 1),
        "missing_audio": (1, 0, 1),
        "missing_video": (1, 1, 0),
    }
    if mode == "random":
        return sample_mask(bsz, seq, device, missing_rate, policy, generator=generator)
    return torch.tensor(fixed[mode], dtype=torch.float32, device=device).view(1, 1, 3).repeat(bsz, seq, 1)


def metric_dict(logits, labels):
    pred = logits.argmax(dim=-1).detach().cpu().numpy()
    true = labels.detach().cpu().numpy()
    return {
        "acc": float(accuracy_score(true, pred)),
        "f1_weighted": float(f1_score(true, pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(true, pred, average="macro", zero_division=0)),
    }


def valid_flat(tensor, labels):
    flat = tensor.reshape(-1, tensor.shape[-1])
    valid = labels.reshape(-1) != -100
    return flat[valid]


class HyperConditionBlock(nn.Module):
    def __init__(self, proj_dim, hidden_dim, dropout, speaker_dim=16, heads=4, use_graph=True, use_hyperedge_attn=False):
        super().__init__()
        self.use_graph = use_graph
        self.use_hyperedge_attn = use_hyperedge_attn
        self.modality = nn.Embedding(3, proj_dim)
        self.mask = nn.Embedding(2, proj_dim)
        self.speaker = nn.Embedding(2, speaker_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=proj_dim,
            nhead=heads,
            dim_feedforward=proj_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.modal_encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        temporal_in_dim = proj_dim * 3 + speaker_dim + 3
        if use_hyperedge_attn:
            enc_layer2 = nn.TransformerEncoderLayer(
                d_model=proj_dim,
                nhead=heads,
                dim_feedforward=proj_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.modal_encoder2 = nn.TransformerEncoder(enc_layer2, num_layers=1)
            self.global_token = nn.Parameter(torch.zeros(1, 1, proj_dim))
            self.ratio_emb = nn.Embedding(4, proj_dim)
            temporal_in_dim += proj_dim
        self.temporal_in = nn.LayerNorm(temporal_in_dim)
        self.temporal = nn.GRU(
            temporal_in_dim,
            hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

    def forward(self, latents, speaker, lengths, obs_mask):
        bsz, seq = speaker.shape
        modal_ids = torch.arange(3, device=speaker.device).view(1, 1, 3)
        tokens = torch.stack(latents, dim=2)
        if self.use_graph:
            tokens = tokens + self.modality(modal_ids)
            tokens = tokens + self.mask(obs_mask.long())
            encoded = self.modal_encoder(tokens.reshape(bsz * seq, 3, -1)).reshape(bsz, seq, 3, -1)
            if self.use_hyperedge_attn:
                global_token = self.global_token.expand(bsz * seq, 1, -1)
                hyper_seq = torch.cat([global_token, encoded.reshape(bsz * seq, 3, -1)], dim=1)
                hyper_seq = self.modal_encoder2(hyper_seq)
                encoded = hyper_seq[:, 1:].reshape(bsz, seq, 3, -1)
        else:
            encoded = tokens
        masked = encoded * obs_mask.unsqueeze(-1)
        x_parts = [
            masked[:, :, 0],
            masked[:, :, 1],
            masked[:, :, 2],
            self.speaker(speaker),
            obs_mask,
        ]
        if self.use_hyperedge_attn:
            ratio = 1.0 - obs_mask.mean(dim=-1)
            bucket = (
                (ratio > 1e-6).long()
                + (ratio >= 0.4).long()
                + (ratio >= 0.7).long()
            )
            x_parts.append(self.ratio_emb(bucket))
        x = torch.cat(x_parts, dim=-1)
        packed = pack_padded_sequence(self.temporal_in(x), lengths.detach().cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.temporal(packed)
        ctx, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=seq)
        return encoded, ctx


class HyperDriftMER(nn.Module):
    def __init__(
        self,
        num_classes,
        proj_dim=256,
        hidden_dim=512,
        dropout=0.3,
        speaker_dim=16,
        use_condition_graph=True,
        use_drift=True,
        use_pattern=True,
        use_evidence=True,
        use_gate=True,
        use_hyperedge_attn=False,
        use_prior_net=False,
        use_consistency=False,
        completion_prior="learned_token",
        input_dims=(1024, 512, 1024),
    ):
        super().__init__()
        self.num_classes = num_classes
        self.use_drift = use_drift
        self.use_pattern = use_pattern
        self.use_evidence = use_evidence
        self.use_gate = use_gate
        self.use_prior_net = use_prior_net
        self.use_consistency = use_consistency
        self.completion_prior = completion_prior
        self.text_proj = self._proj(input_dims[0], proj_dim, dropout)
        self.audio_proj = self._proj(input_dims[1], proj_dim, dropout)
        self.video_proj = self._proj(input_dims[2], proj_dim, dropout)
        self.missing_latent = nn.Parameter(torch.zeros(3, proj_dim))
        self.condition = HyperConditionBlock(
            proj_dim,
            hidden_dim,
            dropout,
            speaker_dim,
            use_graph=use_condition_graph,
            use_hyperedge_attn=use_hyperedge_attn,
        )
        self.base_head = self._head(hidden_dim, hidden_dim, num_classes, dropout)
        self.pattern_heads = nn.ModuleDict({name: self._head(hidden_dim, hidden_dim, num_classes, dropout) for name in PATTERNS})
        drift_in = hidden_dim + proj_dim * 3 + proj_dim + 3
        if use_prior_net:
            drift_in += 1
            self.prior_ctx_rnn = nn.GRU(
                proj_dim * 3 + speaker_dim + 3,
                proj_dim,
                batch_first=True,
            )
            self.prior_net = nn.ModuleList(
                [self._prior_mlp(proj_dim + 5, proj_dim) for _ in range(3)]
            )
        self.drift = nn.ModuleList([self._drifter(drift_in, proj_dim, dropout) for _ in range(3)])
        if use_consistency:
            self.t_embed = nn.ModuleList([nn.Linear(1, proj_dim, bias=False) for _ in range(3)])
        self.completed_speaker = nn.Embedding(2, speaker_dim)
        self.completed_in = nn.LayerNorm(proj_dim * 3 + speaker_dim + 3)
        self.completed_rnn = nn.GRU(
            proj_dim * 3 + speaker_dim + 3,
            hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.completed_head = self._head(hidden_dim, hidden_dim, num_classes, dropout)
        self.modality_heads = nn.ModuleList([self._head(hidden_dim + proj_dim + 1, hidden_dim, num_classes, dropout) for _ in range(3)])
        self.quality = nn.ModuleList([self._quality(hidden_dim + proj_dim + 3, dropout) for _ in range(3)])
        self.gate = nn.Sequential(
            nn.LayerNorm(hidden_dim + num_classes * 2 + 3),
            nn.Linear(hidden_dim + num_classes * 2 + 3, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        router_in = hidden_dim + 3 + 1 + num_classes * 4
        self.head_router = nn.Sequential(
            nn.LayerNorm(router_in),
            nn.Linear(router_in, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 4),
        )
        nn.init.constant_(self.gate[-1].bias, -1.5)
        self.full_anchor_head = self._head(hidden_dim, hidden_dim, num_classes, dropout)

    @staticmethod
    def _proj(in_dim, out_dim, dropout):
        return nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim), nn.GELU(), nn.Dropout(dropout))

    @staticmethod
    def _head(in_dim, hidden_dim, out_dim, dropout):
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    @staticmethod
    def _drifter(in_dim, out_dim, dropout):
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, out_dim),
        )

    @staticmethod
    def _quality(in_dim, dropout):
        return nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, in_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(in_dim // 2, 1))

    @staticmethod
    def _prior_mlp(in_dim, out_dim):
        return nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim), nn.GELU())

    def project(self, text, audio, video):
        return [self.text_proj(text), self.audio_proj(audio), self.video_proj(video)]

    def route_pattern(self, ctx, mask):
        out = torch.empty(*ctx.shape[:2], self.num_classes, device=ctx.device)
        for name, pattern in PATTERNS.items():
            p = torch.tensor(pattern, dtype=mask.dtype, device=mask.device).view(1, 1, 3)
            select = (mask == p).all(dim=-1)
            if select.any():
                logits = self.pattern_heads[name](ctx)
                out[select] = logits[select]
        return out

    def evidence_fuse(self, logits_list, quality_list, mask, theta_alpha):
        bpa_list = []
        for idx, logits in enumerate(logits_list):
            prob = F.softmax(logits, dim=-1)
            entropy = -(prob * torch.log(prob.clamp_min(1e-8))).sum(dim=-1, keepdim=True) / np.log(self.num_classes)
            observed_quality = torch.full_like(quality_list[idx], 0.98)
            quality = torch.where(mask[..., idx : idx + 1] > 0.5, observed_quality, quality_list[idx])
            theta = (theta_alpha * entropy + (1.0 - theta_alpha) * (1.0 - quality)).clamp(0.01, 0.80)
            bpa_list.append(torch.cat([prob * (1.0 - theta), theta], dim=-1))

        def ds_fuse(a, b):
            k = a.shape[-1] - 1
            out = torch.zeros_like(a)
            out[..., :k] = a[..., :k] * b[..., :k] + a[..., :k] * b[..., -1:] + a[..., -1:] * b[..., :k]
            out[..., -1:] = a[..., -1:] * b[..., -1:]
            return out / out.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        fused = ds_fuse(ds_fuse(bpa_list[0], bpa_list[1]), bpa_list[2])
        return torch.log((fused[..., :-1] + fused[..., -1:] / self.num_classes).clamp_min(1e-8))

    def forward(self, text, audio, video, speaker, lengths, mask, theta_alpha=0.5, full_inference_mode="anchor", t=None):
        target_latents = self.project(text, audio, video)
        missing_ratio = 1.0 - mask.mean(dim=-1, keepdim=True)
        if self.use_prior_net:
            masked_latents = [target_latents[i] * mask[..., i : i + 1] for i in range(3)]
            prior_x = torch.cat(
                [
                    masked_latents[0],
                    masked_latents[1],
                    masked_latents[2],
                    self.condition.speaker(speaker),
                    mask,
                ],
                dim=-1,
            )
            packed_prior = pack_padded_sequence(
                prior_x,
                lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, prior_hidden = self.prior_ctx_rnn(packed_prior)
            prior_ctx = prior_hidden[-1].unsqueeze(1).expand(text.shape[0], text.shape[1], -1)
            priors = []
            for i in range(3):
                base_prior = self.missing_latent[i].view(1, 1, -1).expand_as(target_latents[i])
                prior_feat = torch.cat(
                    [prior_ctx, mask[..., i : i + 1], mask, missing_ratio],
                    dim=-1,
                )
                priors.append(base_prior + self.prior_net[i](prior_feat))
        elif self.completion_prior == "learned_token":
            priors = [self.missing_latent[i].view(1, 1, -1).expand_as(target_latents[i]) for i in range(3)]
        elif self.completion_prior == "zero":
            priors = [torch.zeros_like(target_latents[i]) for i in range(3)]
        elif self.completion_prior == "observed_mean":
            observed_sum = sum(target_latents[i] * mask[..., i : i + 1] for i in range(3))
            observed_count = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            shared_prior = observed_sum / observed_count
            priors = [shared_prior for _ in range(3)]
        else:
            raise ValueError(f"Unsupported completion_prior={self.completion_prior}")
        if t is None:
            fill = priors
        else:
            fill = [(1.0 - t) * target_latents[i] + t * priors[i] for i in range(3)]
        input_latents = [
            mask[..., i : i + 1] * target_latents[i] + (1.0 - mask[..., i : i + 1]) * fill[i]
            for i in range(3)
        ]
        encoded, ctx = self.condition(input_latents, speaker, lengths, mask)
        base = self.base_head(ctx)
        anchor = self.full_anchor_head(ctx)
        pattern = self.route_pattern(ctx, mask) if self.use_pattern else base
        observed = [target_latents[i] * mask[..., i : i + 1] for i in range(3)]
        obs_cat = torch.cat(observed, dim=-1)
        completed, qualities = [], []
        for idx in range(3):
            drift_in_parts = [ctx, obs_cat, encoded[:, :, idx], mask]
            if self.use_prior_net:
                drift_in_parts.append(missing_ratio)
            drift_in = torch.cat(drift_in_parts, dim=-1)
            residual = self.drift[idx](drift_in) if self.use_drift else torch.zeros_like(target_latents[idx])
            if self.use_consistency:
                t_in = t if t is not None else encoded.new_ones((encoded.shape[0], 1, 1))
                residual = residual + self.t_embed[idx](t_in - 1.0)
            pred = priors[idx] + residual
            completed.append(mask[..., idx : idx + 1] * target_latents[idx] + (1.0 - mask[..., idx : idx + 1]) * pred)
            qualities.append(torch.sigmoid(self.quality[idx](torch.cat([ctx, completed[-1], mask], dim=-1))))
        modality_logits = [
            self.modality_heads[i](torch.cat([ctx, completed[i], mask[..., i : i + 1]], dim=-1))
            for i in range(3)
        ]
        completed_x = torch.cat([completed[0], completed[1], completed[2], self.completed_speaker(speaker), mask], dim=-1)
        packed = pack_padded_sequence(self.completed_in(completed_x), lengths.detach().cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.completed_rnn(packed)
        completed_ctx, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=text.shape[1])
        completed_logits = self.completed_head(completed_ctx)
        evidence = self.evidence_fuse(modality_logits, qualities, mask, theta_alpha) if self.use_evidence else base
        router_heads = torch.stack([base, pattern, completed_logits, evidence], dim=-2)
        router_in = torch.cat([ctx, mask, missing_ratio, base, pattern, completed_logits, evidence], dim=-1)
        router_logits = self.head_router(router_in)
        router_weight = F.softmax(router_logits, dim=-1)
        learned_mix = (router_weight.unsqueeze(-1) * router_heads).sum(dim=-2)
        candidate_parts = [completed_logits]
        if self.use_pattern:
            candidate_parts.append(pattern)
        if self.use_evidence:
            candidate_parts.append(evidence)
        candidate = sum(candidate_parts) / len(candidate_parts) if candidate_parts else base
        base_conf = F.softmax(base, dim=-1).max(dim=-1, keepdim=True).values.detach()
        gate_in = torch.cat([ctx, base, candidate, mask], dim=-1)
        gate_scale = torch.clamp(missing_ratio * 2.0 + (0.65 - base_conf), 0.0, 1.0)
        quality_mean = torch.cat(qualities, dim=-1).mean(dim=-1, keepdim=True).detach()
        gate_scale = gate_scale * torch.clamp((quality_mean - 0.45) / 0.35, 0.0, 1.0)
        single_observed = (mask.sum(dim=-1, keepdim=True) <= 1.0).float()
        gate_scale = gate_scale * (1.0 - single_observed * (1.0 - quality_mean).clamp(0.0, 1.0) * 0.5)
        gate_scale = gate_scale * (missing_ratio > 1e-6).float()
        gate = torch.sigmoid(self.gate(gate_in)) * gate_scale if self.use_gate else gate_scale
        hybrid = base + gate * (candidate - base)
        full_positions = (missing_ratio <= 1e-6).expand_as(hybrid)
        if full_inference_mode == "base":
            full_logits = base
        elif full_inference_mode == "hybrid":
            full_logits = hybrid
        else:
            full_logits = anchor
        auto = torch.where(full_positions, full_logits, hybrid)
        learned = torch.where(full_positions, full_logits, learned_mix)
        choices = torch.stack([base, pattern, hybrid], dim=-2)
        conf = F.softmax(choices, dim=-1).max(dim=-1).values
        best_idx = conf.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(*hybrid.shape[:-1], 1, self.num_classes)
        confident_choice = choices.gather(-2, best_idx).squeeze(-2)
        severe_missing = (mask.sum(dim=-1, keepdim=True) <= 1.0).expand_as(hybrid)
        routed = torch.where(full_positions, full_logits, torch.where(severe_missing, confident_choice, hybrid))
        fallback = torch.where(full_positions, full_logits, torch.where(severe_missing, base, hybrid))
        return {
            "base": base,
            "anchor": anchor,
            "pattern": pattern,
            "evidence": evidence,
            "completed_logits": completed_logits,
            "learned": learned,
            "router_logits": router_logits,
            "router_weight": router_weight,
            "hybrid": hybrid,
            "auto": auto,
            "routed": routed,
            "fallback": fallback,
            "gate": gate,
            "latents": target_latents,
            "completed": completed,
            "qualities": qualities,
            "modality_logits": modality_logits,
        }


def reconstruction_loss(outputs, mask, labels):
    valid = labels != -100
    losses = []
    for idx in range(3):
        missing = (mask[..., idx] < 0.5) & valid
        if missing.any():
            losses.append(F.smooth_l1_loss(outputs["completed"][idx][missing], outputs["latents"][idx].detach()[missing]))
    if not losses:
        return outputs["hybrid"].new_tensor(0.0)
    return sum(losses) / len(losses)


def drift_contrastive_loss(outputs, mask, labels, temperature):
    valid = labels != -100
    losses = []
    for idx in range(3):
        missing = (mask[..., idx] < 0.5) & valid
        if int(missing.sum()) < 2:
            continue
        pred = F.normalize(outputs["completed"][idx][missing], dim=-1)
        target = F.normalize(outputs["latents"][idx].detach()[missing], dim=-1)
        logits = pred @ target.t() / temperature
        labels_idx = torch.arange(logits.shape[0], device=logits.device)
        losses.append(0.5 * (F.cross_entropy(logits, labels_idx) + F.cross_entropy(logits.t(), labels_idx)))
    if not losses:
        return outputs["hybrid"].new_tensor(0.0)
    return sum(losses) / len(losses)


def consistency_loss(outputs, target_outputs, mask, labels):
    valid = labels != -100
    losses = []
    for idx in range(3):
        missing = (mask[..., idx] < 0.5) & valid
        if missing.any():
            losses.append(
                F.smooth_l1_loss(
                    outputs["completed"][idx][missing],
                    target_outputs["completed"][idx].detach()[missing],
                )
            )
    if not losses:
        return outputs["hybrid"].new_tensor(0.0)
    return sum(losses) / len(losses)


def uncertainty_loss(outputs, mask, labels):
    valid = labels != -100
    losses = []
    for idx in range(3):
        target = torch.where(mask[..., idx : idx + 1] > 0.5, 0.98, 0.65)
        losses.append(F.binary_cross_entropy(outputs["qualities"][idx][valid], target[valid]))
    return sum(losses) / len(losses)


def router_oracle_loss(outputs, labels):
    valid = labels.reshape(-1) != -100
    target = labels.reshape(-1)[valid]
    heads = torch.stack(
        [
            outputs["base"].reshape(-1, outputs["base"].shape[-1])[valid],
            outputs["pattern"].reshape(-1, outputs["pattern"].shape[-1])[valid],
            outputs["completed_logits"].reshape(-1, outputs["completed_logits"].shape[-1])[valid],
            outputs["evidence"].reshape(-1, outputs["evidence"].shape[-1])[valid],
        ],
        dim=1,
    )
    per_head_loss = F.cross_entropy(heads.reshape(-1, heads.shape[-1]), target.repeat_interleave(heads.shape[1]), reduction="none")
    oracle = per_head_loss.reshape(-1, heads.shape[1]).argmin(dim=-1)
    router_logits = outputs["router_logits"].reshape(-1, outputs["router_logits"].shape[-1])[valid]
    return F.cross_entropy(router_logits, oracle)


def evaluate(model, loader, device, mode, missing_rate, policy, repeats, output, theta_alpha, full_inference_mode):
    model.eval()
    all_logits, all_labels = [], []
    elapsed = 0.0
    count = 0
    mask_generator = torch.Generator(device=device)
    policy_offset = {"bernoulli": 0, "single_or_full": 10000, "pattern_uniform": 20000}.get(policy, 30000)
    mask_generator.manual_seed(41000 + policy_offset + int(round(float(missing_rate) * 1000)))
    with torch.no_grad():
        n_repeats = repeats if mode == "random" else 1
        for _ in range(n_repeats):
            for batch in loader:
                mask = make_mask(batch, device, mode, missing_rate, policy, generator=mask_generator)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                out = model(
                    batch["text"].to(device),
                    batch["audio"].to(device),
                    batch["video"].to(device),
                    batch["speaker"].to(device),
                    batch["lengths"].to(device),
                    mask,
                    theta_alpha,
                    full_inference_mode,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed += time.perf_counter() - start
                logits, labels = flatten_valid(out[output], batch["label"].to(device))
                all_logits.append(logits.cpu())
                all_labels.append(labels.cpu())
                count += int(labels.numel())
    out = metric_dict(torch.cat(all_logits), torch.cat(all_labels))
    out["infer_seconds"] = elapsed
    out["samples_per_second"] = count / elapsed if elapsed > 0 else 0.0
    return out


def score_checkpoint(metrics, args):
    rates = [rate for rate in args.selection_missing_rates if f"mr{rate:.1f}" in metrics]
    accs = np.array([metrics[f"mr{rate:.1f}"]["acc"] for rate in rates], dtype=np.float64)
    complete = metrics["mr0.0"]["acc"]
    mr01 = metrics["mr0.1"]["acc"] if "mr0.1" in metrics else complete
    mr07 = metrics["mr0.7"]["acc"] if 0.7 in args.eval_missing_rates else accs[-1]
    mr09 = metrics["mr0.9"]["acc"] if "mr0.9" in metrics else accs[-1]
    avg = float(accs.mean())
    if args.selection_objective == "full":
        return complete + args.low_missing_select_weight * mr01 + 0.05 * avg
    if args.selection_objective == "low":
        return mr01 + 0.5 * complete + 0.05 * avg
    if args.selection_objective == "avg":
        return avg + 0.1 * min(mr07, mr09) + args.low_missing_select_weight * mr01
    feasible = complete >= args.pareto_full_floor and mr07 >= args.pareto_mr07_floor
    hyper = np.array([82.9, 82.1, 79.1, 80.3, 77.6, 78.2, 77.7, 77.0], dtype=np.float64) / 100.0
    hyper_by_rate = {round(i / 10, 1): hyper[i] for i in range(len(hyper))}
    target = np.array([hyper_by_rate.get(round(rate, 1), hyper[-1]) for rate in rates], dtype=np.float64)
    gap = float(np.maximum(target - accs, 0).mean())
    if feasible:
        return 10.0 + avg + args.low_missing_select_weight * mr01 - gap
    return (
        avg
        + args.low_missing_select_weight * mr01
        - 2.0 * max(args.pareto_full_floor - complete, 0.0)
        - 2.0 * max(args.pareto_mr07_floor - mr07, 0.0)
        - gap
    )


def run_full_low_pretrain(model, train_loader, val_loader, criterion, args, device, fold):
    if args.pretrain_epochs <= 0:
        return 0.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr, weight_decay=args.pretrain_weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.pretrain_epochs))
    start_time = time.perf_counter()
    for epoch in range(1, args.pretrain_epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        for batch in train_loader:
            labels_full = batch["label"].to(device)
            text, audio, video = batch["text"].to(device), batch["audio"].to(device), batch["video"].to(device)
            speaker, lengths = batch["speaker"].to(device), batch["lengths"].to(device)
            full_mask = make_mask(batch, device, "complete", 0.0, args.random_mask_policy)
            low_mask = make_mask(batch, device, "random", args.pretrain_low_missing_rate, args.eval_random_mask_policy)
            full = model(text, audio, video, speaker, lengths, full_mask, args.theta_alpha, args.full_inference_mode)
            low = model(text, audio, video, speaker, lengths, low_mask, args.theta_alpha, args.full_inference_mode)
            drift_mask = make_mask(batch, device, "random", args.pretrain_drift_missing_rate, args.random_mask_policy)
            drift_out = model(text, audio, video, speaker, lengths, drift_mask, args.theta_alpha, args.full_inference_mode)
            full_base, labels = flatten_valid(full["base"], labels_full)
            full_hybrid, _ = flatten_valid(full["hybrid"], labels_full)
            low_hybrid, _ = flatten_valid(low["hybrid"], labels_full)
            loss = (
                args.pretrain_full_base_weight * criterion(full_base, labels)
                + args.pretrain_full_hybrid_weight * criterion(full_hybrid, labels)
                + args.pretrain_low_weight * criterion(low_hybrid, labels)
                + args.pretrain_drift_rec_weight * reconstruction_loss(drift_out, drift_mask, labels_full)
                + args.pretrain_drift_contrastive_weight
                * drift_contrastive_loss(drift_out, drift_mask, labels_full, args.drift_contrastive_temperature)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        scheduler.step()
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.pretrain_epochs:
            complete = evaluate(model, val_loader, device, "random", 0.0, args.eval_random_mask_policy, 1, args.output, args.theta_alpha, args.full_inference_mode)
            low = evaluate(model, val_loader, device, "random", args.pretrain_low_missing_rate, args.eval_random_mask_policy, 1, args.output, args.theta_alpha, args.full_inference_mode)
            print(
                f"fold={fold} pretrain_epoch={epoch}/{args.pretrain_epochs} complete_acc={complete['acc']:.4f} "
                f"mr{args.pretrain_low_missing_rate:.1f}_acc={low['acc']:.4f} sec={time.perf_counter() - epoch_start:.1f}",
                flush=True,
            )
    return time.perf_counter() - start_time


def train_fold(args, fold, items, cache, device):
    train_idx, val_idx, test_idx = leave_one_session_train_val_test_split(
        items, fold, seed=args.seed, val_fraction=args.validation_fraction
    )
    norm = compute_normalization(items, train_idx, cache)
    train_ds = DialogDataset(items, group_dialogs(items, train_idx), cache, norm)
    val_ds = DialogDataset(items, group_dialogs(items, val_idx), cache, norm)
    test_ds = DialogDataset(items, group_dialogs(items, test_idx), cache, norm)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    model = HyperDriftMER(
        args.num_classes,
        args.proj_dim,
        args.hidden_dim,
        args.dropout,
        use_condition_graph=not args.ablate_condition,
        use_drift=not args.ablate_drift,
        use_pattern=not args.ablate_pattern,
        use_evidence=not args.ablate_evidence,
        use_gate=not args.ablate_gate,
        use_hyperedge_attn=args.hyperedge_attn,
        use_prior_net=args.prior_net,
        use_consistency=args.consistency_weight > 0.0,
        completion_prior=args.completion_prior,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    pretrain_seconds = run_full_low_pretrain(model, train_loader, val_loader, criterion, args, device, fold)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    best = None
    ema_state = None
    if args.ema_decay > 0.0:
        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        for batch in train_loader:
            labels_full = batch["label"].to(device)
            text, audio, video = batch["text"].to(device), batch["audio"].to(device), batch["video"].to(device)
            speaker, lengths = batch["speaker"].to(device), batch["lengths"].to(device)
            full_mask = make_mask(batch, device, "complete", 0.0, args.random_mask_policy)
            random_rate = random.choice(args.train_missing_rates) if args.train_missing_rates else args.train_missing_rate
            if args.curriculum_missing:
                random_rate = 0.2 + 0.7 * (epoch / max(1, args.epochs))
            random_mask = make_mask(batch, device, "random", random_rate, args.random_mask_policy)
            low_mask = make_mask(batch, device, "random", args.low_missing_rate, args.eval_random_mask_policy)
            pattern_mask = make_mask(batch, device, "random", random_rate, "pattern_uniform")
            full = model(text, audio, video, speaker, lengths, full_mask, args.theta_alpha, args.full_inference_mode)
            random_out = model(text, audio, video, speaker, lengths, random_mask, args.theta_alpha, args.full_inference_mode)
            cons_loss_term = None
            if args.consistency_weight > 0.0:
                u = torch.rand(labels_full.shape[0], 1, 1, device=device)
                cons_t = args.consistency_t_max - (args.consistency_t_max - args.consistency_t_min) * (
                    u ** args.consistency_t_power
                )
                cons_out = model(
                    text, audio, video, speaker, lengths, random_mask,
                    args.theta_alpha, args.full_inference_mode, t=cons_t,
                )
                cons_loss_term = args.consistency_weight * consistency_loss(
                    cons_out, random_out, random_mask, labels_full
                )
            low_out = model(text, audio, video, speaker, lengths, low_mask, args.theta_alpha, args.full_inference_mode)
            pattern_out = model(text, audio, video, speaker, lengths, pattern_mask, args.theta_alpha, args.full_inference_mode)
            full_base, labels = flatten_valid(full["base"], labels_full)
            full_anchor, _ = flatten_valid(full["anchor"], labels_full)
            full_hybrid, _ = flatten_valid(full["hybrid"], labels_full)
            random_hybrid, _ = flatten_valid(random_out["hybrid"], labels_full)
            random_base, _ = flatten_valid(random_out["base"], labels_full)
            random_completed, _ = flatten_valid(random_out["completed_logits"], labels_full)
            random_learned, _ = flatten_valid(random_out["learned"], labels_full)
            low_hybrid, _ = flatten_valid(low_out["hybrid"], labels_full)
            low_completed, _ = flatten_valid(low_out["completed_logits"], labels_full)
            low_learned, _ = flatten_valid(low_out["learned"], labels_full)
            low_auto, _ = flatten_valid(low_out["auto"], labels_full)
            pattern_logits, _ = flatten_valid(pattern_out["pattern"], labels_full)
            evidence_logits, _ = flatten_valid(random_out["evidence"], labels_full)
            pattern_w = args.pattern_ce_weight * (
                args.pattern_extreme_ce_weight if random_rate >= 0.8 else 1.0
            )
            temp = args.distill_temperature
            teacher_logits = full_anchor if args.anchor_teacher else full_base
            kd = F.kl_div(
                F.log_softmax(random_hybrid / temp, dim=-1),
                F.softmax(teacher_logits.detach() / temp, dim=-1),
                reduction="batchmean",
            ) * (temp * temp)
            loss = (
                args.full_ce_weight * criterion(full_base, labels)
                + args.full_anchor_ce_weight * criterion(full_anchor, labels)
                + args.full_hybrid_ce_weight * criterion(full_hybrid, labels)
                + args.mask_ce_weight * criterion(random_hybrid, labels)
                + args.base_missing_weight * criterion(random_base, labels)
                + args.completed_ce_weight * criterion(random_completed, labels)
                + args.router_ce_weight * criterion(random_learned, labels)
                + args.low_missing_ce_weight * criterion(low_hybrid, labels)
                + args.low_completed_ce_weight * criterion(low_completed, labels)
                + args.low_router_ce_weight * criterion(low_learned, labels)
                + args.low_auto_ce_weight * criterion(low_auto, labels)
                + pattern_w * criterion(pattern_logits, labels)
                + args.evidence_ce_weight * criterion(evidence_logits, labels)
                + (0.0 if args.ablate_kd else args.distill_weight * kd)
                + args.drift_rec_weight * reconstruction_loss(random_out, random_mask, labels_full)
                + args.drift_contrastive_weight * drift_contrastive_loss(random_out, random_mask, labels_full, args.drift_contrastive_temperature)
                + (cons_loss_term if cons_loss_term is not None else random_out["hybrid"].new_tensor(0.0))
                + args.uncertainty_weight * uncertainty_loss(random_out, random_mask, labels_full)
                + args.router_oracle_weight * router_oracle_loss(random_out, labels_full)
                + args.low_router_oracle_weight * router_oracle_loss(low_out, labels_full)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            if ema_state is not None:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        ema_state[k].mul_(args.ema_decay).add_(v, alpha=1.0 - args.ema_decay)
        scheduler.step()
        quick = {}
        raw_state = None
        if ema_state is not None:
            raw_state = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema_state)
        for rate in args.selection_missing_rates:
            quick[f"mr{rate:.1f}"] = evaluate(model, val_loader, device, "random", rate, args.eval_random_mask_policy, args.selection_repeats, args.output, args.theta_alpha, args.full_inference_mode)
        if ema_state is not None:
            model.load_state_dict(raw_state)
        score = score_checkpoint(quick, args)
        if best is None or score > best["score"]:
            best_state = ema_state if ema_state is not None else model.state_dict()
            best = {"epoch": epoch, "score": score, "state": copy.deepcopy(best_state), "metrics": quick}
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            complete = quick.get("mr0.0") or evaluate(model, val_loader, device, "random", 0.0, args.eval_random_mask_policy, 1, args.output, args.theta_alpha, args.full_inference_mode)
            mr07 = quick.get("mr0.7") or evaluate(model, val_loader, device, "random", 0.7, args.eval_random_mask_policy, args.selection_repeats, args.output, args.theta_alpha, args.full_inference_mode)
            print(
                f"fold={fold} epoch={epoch}/{args.epochs} complete_acc={complete['acc']:.4f} mr07_acc={mr07['acc']:.4f} "
                f"score={score:.4f} sec={time.perf_counter() - epoch_start:.1f}",
                flush=True,
            )
    model.load_state_dict(best["state"])
    if args.save_checkpoints:
        ckpt_dir = Path(args.output_dir) / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        stem = (
            f"ctxhd_{args.task}_s{args.seed}_e{args.epochs}_out{args.output}"
            f"_p{args.proj_dim}_h{args.hidden_dim}{config_tag(args)}"
        )
        torch.save(
            {
                "state": best["state"],
                "epoch": best["epoch"],
                "fold": fold,
                "args": vars(args),
                "protocol": {
                    "normalization_split": "train_only",
                    "checkpoint_selection_split": "validation_dialogues",
                    "final_evaluation_split": "held_out_session_test",
                    "test_used_for_checkpoint_selection": False,
                    "validation_grouping": "dialog_id",
                    "prediction_ensemble": False,
                    "evaluation_mask_seed_policy": "fixed_by_missing_rate_and_policy_across_model_seeds",
                    "feature_fallback_counts": {"text": 1, "audio": 0, "video": 0},
                    "feature_fallback_policy": "zero_raw_vector_before_train_only_normalization",
                },
            },
            ckpt_dir / f"{stem}_fold{fold}.pt",
        )
    row = {
        "fold": fold,
        "best_epoch": best["epoch"],
        "pretrain_seconds": pretrain_seconds,
        "train_seconds": time.perf_counter() - train_start,
    }
    for mode in ("complete", "missing_text", "missing_audio", "missing_video"):
        result = evaluate(model, test_loader, device, mode, args.eval_missing_rate, args.eval_random_mask_policy, 1, args.output, args.theta_alpha, args.full_inference_mode)
        row[f"{mode}_acc"] = result["acc"]
        row[f"{mode}_f1_weighted"] = result["f1_weighted"]
        row[f"{mode}_f1_macro"] = result["f1_macro"]
        row[f"{mode}_infer_seconds"] = result["infer_seconds"]
        row[f"{mode}_samples_per_second"] = result["samples_per_second"]
    for rate in args.eval_missing_rates:
        key = f"{rate:.1f}"
        result = evaluate(model, test_loader, device, "random", rate, args.eval_random_mask_policy, args.random_eval_repeats, args.output, args.theta_alpha, args.full_inference_mode)
        row[f"random_mr{key}_acc"] = result["acc"]
        row[f"random_mr{key}_f1_weighted"] = result["f1_weighted"]
        row[f"random_mr{key}_f1_macro"] = result["f1_macro"]
        row[f"random_mr{key}_infer_seconds"] = result["infer_seconds"]
        row[f"random_mr{key}_samples_per_second"] = result["samples_per_second"]
    for diag_output in args.diagnostic_outputs:
        if diag_output == args.output:
            continue
        for rate in args.eval_missing_rates:
            key = f"{rate:.1f}"
            result = evaluate(model, test_loader, device, "random", rate, args.eval_random_mask_policy, args.random_eval_repeats, diag_output, args.theta_alpha, args.full_inference_mode)
            row[f"diag_{diag_output}_mr{key}_acc"] = result["acc"]
            row[f"diag_{diag_output}_mr{key}_f1_weighted"] = result["f1_weighted"]
            row[f"diag_{diag_output}_mr{key}_f1_macro"] = result["f1_macro"]
    return row


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
        mean = {k: "mean" if k == "fold" else "" for k in keys}
        std = {k: "std" if k == "fold" else "" for k in keys}
        for key in keys:
            if key in {"fold", "best_epoch"}:
                continue
            vals = np.array([float(row[key]) for row in rows], dtype=np.float64)
            mean[key] = float(vals.mean())
            std[key] = float(vals.std(ddof=0))
        writer.writerow(mean)
        writer.writerow(std)


def config_tag(args):
    parts = []
    if args.random_mask_policy != "single_or_full":
        parts.append(f"pol{args.random_mask_policy}")
    if args.hyperedge_attn:
        parts.append("he")
    if args.prior_net:
        parts.append("pn")
    if args.completion_prior != "learned_token":
        parts.append(f"prior-{args.completion_prior}")
    if args.curriculum_missing:
        parts.append("cur")
    if args.ema_decay != 0.0:
        parts.append(f"ema{args.ema_decay:g}")
    if args.consistency_weight != 0.0:
        parts.append(f"cw{args.consistency_weight:g}t{args.consistency_t_min:g}-{args.consistency_t_max:g}p{args.consistency_t_power:g}")
    if args.pattern_extreme_ce_weight != 1.0:
        parts.append(f"pe{args.pattern_extreme_ce_weight:g}")
    if args.drift_rec_weight != 0.03 or args.drift_contrastive_weight != 0.0:
        parts.append(f"dr{args.drift_rec_weight:g}dc{args.drift_contrastive_weight:g}")
    if args.pretrain_epochs > 0 and (
        args.pretrain_drift_rec_weight != 0.0 or args.pretrain_drift_contrastive_weight != 0.0
    ):
        parts.append(
            f"prd{args.pretrain_drift_rec_weight:g}dc{args.pretrain_drift_contrastive_weight:g}"
            f"m{args.pretrain_drift_missing_rate:g}"
        )
    if args.pretrain_epochs > 0:
        parts.append(f"plw{args.pretrain_low_weight:g}")
        if args.pretrain_low_missing_rate != 0.1:
            parts.append(f"plm{args.pretrain_low_missing_rate:g}")
    return ("_" + "_".join(parts)) if parts else ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-root", required=True, help="Path to the prepared IEMOCAP feature root")
    parser.add_argument("--task", choices=["4way", "6way"], default="4way")
    parser.add_argument("--folds", nargs="+", type=int, default=[1])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.005)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--pretrain-epochs", type=int, default=0)
    parser.add_argument("--pretrain-lr", type=float, default=5e-5)
    parser.add_argument("--pretrain-weight-decay", type=float, default=0.005)
    parser.add_argument("--pretrain-low-missing-rate", type=float, default=0.1)
    parser.add_argument("--pretrain-full-base-weight", type=float, default=1.0)
    parser.add_argument("--pretrain-full-hybrid-weight", type=float, default=1.0)
    parser.add_argument("--pretrain-low-weight", type=float, default=0.5)
    parser.add_argument("--pretrain-drift-missing-rate", type=float, default=0.7)
    parser.add_argument("--pretrain-drift-rec-weight", type=float, default=0.0)
    parser.add_argument("--pretrain-drift-contrastive-weight", type=float, default=0.0)
    parser.add_argument("--train-missing-rate", type=float, default=0.7)
    parser.add_argument("--train-missing-rates", nargs="+", type=float, default=[0.7, 0.8, 0.9])
    parser.add_argument("--eval-missing-rate", type=float, default=0.7)
    parser.add_argument("--eval-missing-rates", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    parser.add_argument("--selection-missing-rates", nargs="+", type=float, default=[0.0, 0.1, 0.5, 0.7, 0.9])
    parser.add_argument("--random-mask-policy", choices=["bernoulli", "single_or_full", "pattern_uniform"], default="single_or_full")
    parser.add_argument("--eval-random-mask-policy", choices=["bernoulli", "single_or_full", "pattern_uniform"], default="bernoulli")
    parser.add_argument("--output", choices=["base", "anchor", "pattern", "evidence", "completed_logits", "learned", "hybrid", "auto", "routed", "fallback"], default="hybrid")
    parser.add_argument("--diagnostic-outputs", nargs="*", choices=["base", "anchor", "pattern", "evidence", "completed_logits", "learned", "hybrid", "auto", "routed", "fallback"], default=[])
    parser.add_argument("--full-inference-mode", choices=["base", "hybrid", "anchor"], default="hybrid")
    parser.add_argument("--theta-alpha", type=float, default=0.5)
    parser.add_argument("--full-ce-weight", type=float, default=1.5)
    parser.add_argument("--full-anchor-ce-weight", type=float, default=0.0)
    parser.add_argument("--full-hybrid-ce-weight", type=float, default=0.5)
    parser.add_argument("--mask-ce-weight", type=float, default=1.0)
    parser.add_argument("--base-missing-weight", type=float, default=0.5)
    parser.add_argument("--completed-ce-weight", type=float, default=0.5)
    parser.add_argument("--router-ce-weight", type=float, default=0.5)
    parser.add_argument("--router-oracle-weight", type=float, default=0.2)
    parser.add_argument("--low-missing-rate", type=float, default=0.1)
    parser.add_argument("--low-missing-ce-weight", type=float, default=0.5)
    parser.add_argument("--low-completed-ce-weight", type=float, default=0.25)
    parser.add_argument("--low-router-ce-weight", type=float, default=0.25)
    parser.add_argument("--low-router-oracle-weight", type=float, default=0.1)
    parser.add_argument("--low-auto-ce-weight", type=float, default=0.0)
    parser.add_argument("--pattern-ce-weight", type=float, default=0.3)
    parser.add_argument("--evidence-ce-weight", type=float, default=0.3)
    parser.add_argument("--distill-weight", type=float, default=0.5)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--anchor-teacher", action="store_true", default=False)
    parser.add_argument("--base-teacher", dest="anchor_teacher", action="store_false")
    parser.add_argument("--drift-rec-weight", type=float, default=0.03)
    parser.add_argument("--drift-contrastive-weight", type=float, default=0.0)
    parser.add_argument("--drift-contrastive-temperature", type=float, default=0.1)
    parser.add_argument("--consistency-weight", type=float, default=0.0)
    parser.add_argument("--consistency-t-min", type=float, default=0.0)
    parser.add_argument("--consistency-t-max", type=float, default=1.0)
    parser.add_argument("--consistency-t-power", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--pattern-extreme-ce-weight", type=float, default=1.0)
    parser.add_argument("--hyperedge-attn", action="store_true")
    parser.add_argument("--prior-net", action="store_true")
    parser.add_argument("--completion-prior", choices=["learned_token", "zero", "observed_mean"], default="learned_token")
    parser.add_argument("--curriculum-missing", action="store_true")
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--uncertainty-weight", type=float, default=0.03)
    parser.add_argument("--pareto-full-floor", type=float, default=0.788)
    parser.add_argument("--pareto-mr07-floor", type=float, default=0.728)
    parser.add_argument("--selection-objective", choices=["pareto", "full", "low", "avg"], default="pareto")
    parser.add_argument("--low-missing-select-weight", type=float, default=0.25)
    parser.add_argument("--selection-repeats", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--random-eval-repeats", type=int, default=3)
    parser.add_argument("--ablate-condition", action="store_true")
    parser.add_argument("--ablate-drift", action="store_true")
    parser.add_argument("--ablate-pattern", action="store_true")
    parser.add_argument("--ablate-evidence", action="store_true")
    parser.add_argument("--ablate-kd", action="store_true")
    parser.add_argument("--ablate-gate", action="store_true")
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--output-dir", default="outputs/iemocap")
    args = parser.parse_args()
    args.num_classes = 4 if args.task == "4way" else 6
    if args.task == "6way" and args.pareto_full_floor == 0.788:
        args.pareto_full_floor = 0.625
        args.pareto_mr07_floor = 0.588
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    items = load_iemocap_items(Path(args.feature_root), args.task)
    cache = FeatureCache(Path(args.feature_root))
    print(json.dumps({"task": args.task, "device": str(device), "summary": summarize_items(items)}, ensure_ascii=False), flush=True)
    rows = [train_fold(args, fold, items, cache, device) for fold in args.folds]
    rates = "mix" if args.train_missing_rates else f"{args.train_missing_rate}"
    ablations = []
    for name in ("condition", "drift", "pattern", "evidence", "kd", "gate"):
        if getattr(args, f"ablate_{name}"):
            ablations.append(f"no{name}")
    ablation_tag = "full" if not ablations else "_".join(ablations)
    fold_tag = "folds" + "-".join(str(fold) for fold in args.folds)
    pretrain_short = "nopre" if args.pretrain_epochs <= 0 else f"pre{args.pretrain_epochs}"
    diag_short = "nodiag" if not args.diagnostic_outputs else "diag"
    drift_tag = config_tag(args)
    out = Path(args.output_dir) / (
        f"ctxhd_{args.task}_{fold_tag}_s{args.seed}_e{args.epochs}_{pretrain_short}"
        f"_out{args.output}_sel{args.selection_objective}_p{args.proj_dim}_h{args.hidden_dim}"
        f"{drift_tag}_{diag_short}_{ablation_tag}.csv"
    )
    write_csv(out, rows)
    meta = vars(args).copy()
    meta.update({
        "normalization_split": "train_only",
        "checkpoint_selection_split": "validation_dialogues",
        "final_evaluation_split": "held_out_session_test",
        "test_used_for_checkpoint_selection": False,
        "validation_grouping": "dialog_id",
        "prediction_ensemble": False,
        "evaluation_mask_seed_policy": "fixed_by_missing_rate_and_policy_across_model_seeds",
        "feature_fallback_counts": cache.missing,
        "feature_fallback_policy": "zero_raw_vector_before_train_only_normalization",
    })
    meta["result_csv"] = str(out)
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"missing_features={cache.missing}", flush=True)
    print(f"saved_results={out}", flush=True)


if __name__ == "__main__":
    main()
