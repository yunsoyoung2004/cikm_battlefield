# ============================================================
# run_edl_v5_distill_scan.py
#
# Inference script for:
#   best_balanced_facebook_dino_edl_v5_distill.pt
#
# Input:
#   ./airsim_map_scan_outputs/frames/*.jpg
#
# Output:
#   ./edl_v5_distill_scan_outputs/edl_v5_scan_predictions.csv
#
# Run:
#   python run_edl_v5_distill_scan.py
#
# Optional:
#   python run_edl_v5_distill_scan.py --frame_dir ./airsim_map_scan_outputs/frames
#   python run_edl_v5_distill_scan.py --ckpt ./checkpoints/best_balanced_facebook_dino_edl_v5_distill.pt
# ============================================================

import os
os.environ.setdefault("SETUPTOOLS_USE_DISTUTILS", "stdlib")

import re
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel, AutoImageProcessor


# ============================================================
# Config
# ============================================================

MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"
IMAGE_SIZE = 224

STATE_CLASSES = [
    "clear_route",
    "possible_enemy_contact",
    "confirmed_enemy_contact",
    "route_blockage",
    "approaching_threat",
    "ambiguous_contact",
    "requires_reconnaissance",
]

STATE_TO_ID = {c: i for i, c in enumerate(STATE_CLASSES)}
ID_TO_STATE = {i: c for c, i in STATE_TO_ID.items()}


# ============================================================
# Utils
# ============================================================

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def parse_pose_from_name(name: str):
    """
    Example:
      scan_0000_x+590_y-270_z-34_yaw+27.jpg
    """
    pattern = r"x([+-]?\d+(?:\.\d+)?)_y([+-]?\d+(?:\.\d+)?)_z([+-]?\d+(?:\.\d+)?)_yaw([+-]?\d+(?:\.\d+)?)"
    m = re.search(pattern, name)

    if not m:
        return None, None, None, None

    return tuple(float(v) for v in m.groups())


def top_probs_text(probs, top_idx, k=5):
    items = []
    for j in range(min(k, top_idx.shape[0])):
        cls = ID_TO_STATE[int(top_idx[j])]
        val = float(probs[int(top_idx[j])])
        items.append(f"{cls}:{val:.4f}")
    return "; ".join(items)


def top_evidence_text(evidence, top_idx, k=5):
    items = []
    for j in range(min(k, top_idx.shape[0])):
        cls = ID_TO_STATE[int(top_idx[j])]
        val = float(evidence[int(top_idx[j])])
        items.append(f"{cls}:{val:.4f}")
    return "; ".join(items)


# ============================================================
# Processor
# ============================================================

class FallbackImageProcessor:
    def __init__(self, image_size=224):
        self.image_size = image_size
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __call__(self, images, return_tensors="pt"):
        if not isinstance(images, list):
            images = [images]

        tensors = []
        for img in images:
            if not isinstance(img, Image.Image):
                img = Image.open(img)

            img = img.convert("RGB")
            img = img.resize((self.image_size, self.image_size), Image.BICUBIC)

            arr = np.asarray(img).astype(np.float32) / 255.0
            arr = np.transpose(arr, (2, 0, 1))
            x = torch.from_numpy(arr)
            x = (x - self.mean) / self.std
            tensors.append(x)

        return {"pixel_values": torch.stack(tensors, dim=0)}


def load_processor():
    try:
        processor = AutoImageProcessor.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            use_fast=False,
        )
        log("[PROCESSOR] AutoImageProcessor loaded")
        return processor
    except Exception as e:
        log(f"[PROCESSOR WARN] AutoImageProcessor failed: {repr(e)}")
        log("[PROCESSOR] Using fallback ImageNet processor")
        return FallbackImageProcessor(IMAGE_SIZE)


# ============================================================
# Model
# ============================================================

class DinoEDLClassifier(nn.Module):
    def __init__(self, model_name, num_classes):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

        hidden_dim = self._infer_hidden_dim()
        log(f"[ENCODER DIM] {hidden_dim}")

        self.evidence_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, num_classes),
        )

    def _infer_hidden_dim(self):
        cfg = self.encoder.config

        for key in ["hidden_size", "hidden_dim", "embed_dim"]:
            if hasattr(cfg, key):
                return int(getattr(cfg, key))

        dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)

        with torch.no_grad():
            out = self.encoder(pixel_values=dummy)
            feat = self._extract_features(out)

        return feat.shape[-1]

    def _extract_features(self, outputs):
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output

        if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            return outputs.last_hidden_state[:, 0]

        if isinstance(outputs, dict):
            if "pooler_output" in outputs and outputs["pooler_output"] is not None:
                return outputs["pooler_output"]
            if "last_hidden_state" in outputs and outputs["last_hidden_state"] is not None:
                return outputs["last_hidden_state"][:, 0]

        if isinstance(outputs, (tuple, list)):
            x = outputs[0]
            if x.ndim == 3:
                return x[:, 0]
            return x

        raise RuntimeError("Cannot extract encoder features")

    def forward(self, pixel_values):
        outputs = self.encoder(pixel_values=pixel_values)
        features = self._extract_features(outputs)

        raw = self.evidence_head(features)

        evidence = F.softplus(raw)
        alpha = evidence + 1.0
        strength = alpha.sum(dim=-1, keepdim=True)
        probs = alpha / strength
        uncertainty = len(STATE_CLASSES) / strength.squeeze(-1)

        return {
            "raw": raw,
            "evidence": evidence,
            "alpha": alpha,
            "strength": strength.squeeze(-1),
            "probs": probs,
            "uncertainty": uncertainty,
        }


# ============================================================
# Calibration / report-control
# ============================================================

def edl_report_control(state, conf, uncertainty, margin, strength):
    """
    Conservative EDL report-control.
    EDL v5 still has contact bias, so final report should be cautious.
    """

    if conf < 0.32 or margin < 0.04:
        return {
            "evidence_level": "low",
            "report_control": "withhold_decision",
            "risk_level": "high_uncertainty",
            "calibration_status": "deferred_high_uncertainty",
        }

    if uncertainty > 0.22 or conf < 0.45 or margin < 0.12:
        return {
            "evidence_level": "medium",
            "report_control": "request_additional_recon",
            "risk_level": "moderate_uncertainty",
            "calibration_status": "recon_required",
        }

    if state in ["confirmed_enemy_contact", "approaching_threat", "route_blockage"]:
        if conf >= 0.62 and uncertainty <= 0.15 and margin >= 0.25:
            return {
                "evidence_level": "high",
                "report_control": "report_confirmed",
                "risk_level": "low_uncertainty",
                "calibration_status": "confirmed_report",
            }

        return {
            "evidence_level": "medium",
            "report_control": "request_additional_recon",
            "risk_level": "moderate_uncertainty",
            "calibration_status": "recon_required",
        }

    if state in ["possible_enemy_contact", "ambiguous_contact", "requires_reconnaissance"]:
        return {
            "evidence_level": "medium" if state == "possible_enemy_contact" else "low",
            "report_control": "request_additional_recon",
            "risk_level": "moderate_uncertainty",
            "calibration_status": "recon_required",
        }

    if state == "clear_route":
        if conf >= 0.55 and uncertainty <= 0.18 and margin >= 0.20:
            return {
                "evidence_level": "high",
                "report_control": "clear_no_report",
                "risk_level": "low_uncertainty",
                "calibration_status": "clear_route",
            }

        return {
            "evidence_level": "medium",
            "report_control": "request_additional_recon",
            "risk_level": "moderate_uncertainty",
            "calibration_status": "recon_required",
        }

    return {
        "evidence_level": "low",
        "report_control": "request_additional_recon",
        "risk_level": "moderate_uncertainty",
        "calibration_status": "recon_required",
    }


# ============================================================
# Loading
# ============================================================

def load_image_tensor(path, processor):
    img = Image.open(path).convert("RGB")
    enc = processor(img, return_tensors="pt")
    return enc["pixel_values"].squeeze(0)


def load_model(ckpt_path, device):
    model = DinoEDLClassifier(MODEL_NAME, num_classes=len(STATE_CLASSES))
    model.to(device)

    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt

    model.load_state_dict(state, strict=True)
    model.eval()

    log(f"[CKPT LOADED] {ckpt_path}")
    return model


# ============================================================
# Main
# ============================================================

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--frame_dir",
        type=str,
        default="./airsim_map_scan_outputs/frames",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="./checkpoints/best_balanced_facebook_dino_edl_v5_distill.pt",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./edl_v5_distill_scan_outputs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="0 means use all frames.",
    )

    args = parser.parse_args()

    frame_dir = Path(args.frame_dir)
    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / "edl_v5_scan_predictions.csv"
    out_summary = out_dir / "edl_v5_scan_summary.csv"

    log("=" * 90)
    log("EDL V5 DISTILL SCAN INFERENCE STARTED")
    log(f"FRAME_DIR={frame_dir.resolve()}")
    log(f"CKPT={ckpt_path.resolve()}")
    log(f"OUT_DIR={out_dir.resolve()}")

    if not frame_dir.exists():
        raise FileNotFoundError(f"frame_dir not found: {frame_dir.resolve()}")

    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path.resolve()}")

    image_paths = sorted(
        list(frame_dir.glob("*.jpg"))
        + list(frame_dir.glob("*.jpeg"))
        + list(frame_dir.glob("*.png"))
    )

    if args.max_frames and args.max_frames > 0:
        image_paths = image_paths[:args.max_frames]

    if not image_paths:
        raise RuntimeError(f"No images found in {frame_dir.resolve()}")

    log(f"Images found: {len(image_paths)}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"DEVICE={device}")

    processor = load_processor()
    model = load_model(ckpt_path, device)

    rows = []

    for start in range(0, len(image_paths), args.batch_size):
        batch_paths = image_paths[start:start + args.batch_size]

        tensors = []
        for p in batch_paths:
            try:
                tensors.append(load_image_tensor(p, processor))
            except Exception as e:
                log(f"[WARN] failed image load: {p} err={repr(e)}")
                tensors.append(torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE))

        pixel_values = torch.stack(tensors, dim=0).to(device)

        out = model(pixel_values)
        probs = out["probs"]
        evidence = out["evidence"]
        uncertainty = out["uncertainty"]
        strength = out["strength"]

        top_probs, top_idx = probs.topk(min(5, len(STATE_CLASSES)), dim=-1)
        top_evi = torch.gather(evidence, 1, top_idx)

        for i, path in enumerate(batch_paths):
            idx1 = int(top_idx[i, 0].item())
            idx2 = int(top_idx[i, 1].item())

            state1 = ID_TO_STATE[idx1]
            state2 = ID_TO_STATE[idx2]

            conf1 = float(top_probs[i, 0].item())
            conf2 = float(top_probs[i, 1].item())
            margin = conf1 - conf2

            unc = float(uncertainty[i].item())
            stren = float(strength[i].item())

            cal = edl_report_control(
                state=state1,
                conf=conf1,
                uncertainty=unc,
                margin=margin,
                strength=stren,
            )

            prob_str = top_probs_text(
                probs[i].detach().cpu().numpy(),
                top_idx[i].detach().cpu().numpy(),
                k=5,
            )

            evi_str = top_evidence_text(
                evidence[i].detach().cpu().numpy(),
                top_idx[i].detach().cpu().numpy(),
                k=5,
            )

            x, y, z, yaw = parse_pose_from_name(path.name)

            rows.append({
                "input_mode": "airsim_scan",
                "image_name": path.name,
                "image_path": str(path),
                "pose_x": x,
                "pose_y": y,
                "pose_z": z,
                "pose_yaw_deg": yaw,

                "head_type": "edl_v5_distill",

                "tactical_state": state1,
                "tactical_state_confidence": conf1,
                "tactical_state_top2": state2,
                "tactical_state_top2_confidence": conf2,
                "state_margin": margin,

                "evidence_level": cal["evidence_level"],
                "report_control": cal["report_control"],
                "risk_level": cal["risk_level"],
                "calibration_status": cal["calibration_status"],
                "calibration_reason": (
                    f"head=edl_v5_distill, conf={conf1:.3f}, "
                    f"unc={unc:.3f}, margin={margin:.3f}, "
                    f"strength={stren:.3f}"
                ),

                "confidence": conf1,
                "uncertainty": unc,
                "evidence_strength": stren,
                "state_strength": stren,

                "top5_state_probs": prob_str,
                "top5_state_evidence": evi_str,
            })

        done = min(start + args.batch_size, len(image_paths))
        if done == len(image_paths) or done % 500 == 0:
            log(f"[INFER] {done}/{len(image_paths)}")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    summary_rows = []

    for col in [
        "tactical_state",
        "tactical_state_top2",
        "report_control",
        "evidence_level",
        "risk_level",
        "calibration_status",
    ]:
        counts = df[col].value_counts()
        for key, count in counts.items():
            summary_rows.append({
                "field": col,
                "value": key,
                "count": int(count),
                "ratio": float(count / len(df)) if len(df) else 0.0,
            })

    for col in [
        "confidence",
        "uncertainty",
        "state_margin",
        "evidence_strength",
    ]:
        summary_rows.append({
            "field": col,
            "value": "mean",
            "count": "",
            "ratio": float(pd.to_numeric(df[col], errors="coerce").mean()),
        })
        summary_rows.append({
            "field": col,
            "value": "median",
            "count": "",
            "ratio": float(pd.to_numeric(df[col], errors="coerce").median()),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_summary, index=False, encoding="utf-8-sig")

    log("=" * 90)
    log("EDL V5 DISTILL SCAN INFERENCE FINISHED")
    log(f"OUT_CSV={out_csv.resolve()}")
    log(f"OUT_SUMMARY={out_summary.resolve()}")
    log(f"ROWS={len(df)}")

    print("\n===== EDL V5 tactical_state =====")
    print(df["tactical_state"].value_counts())

    print("\n===== EDL V5 report_control =====")
    print(df["report_control"].value_counts())

    print("\n===== EDL V5 evidence_level =====")
    print(df["evidence_level"].value_counts())

    print("\n===== Mean values =====")
    print("confidence:", df["confidence"].mean())
    print("uncertainty:", df["uncertainty"].mean())
    print("state_margin:", df["state_margin"].mean())
    print("evidence_strength:", df["evidence_strength"].mean())


if __name__ == "__main__":
    main()