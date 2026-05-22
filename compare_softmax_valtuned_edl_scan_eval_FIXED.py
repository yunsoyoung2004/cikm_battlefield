# ============================================================
# compare_softmax_valtuned_edl_scan_eval_FIXED.py
#
# Compare Balanced Softmax v2 + val-tuned logit bias vs EDL
# on saved AirSim scan frames.
#
# IMPORTANT FIX:
#   - The balanced softmax v2 checkpoint was trained with a simple
#     DinoSoftmaxClassifier: encoder + classifier.
#   - Local model_loader.py's FoundationSoftmaxModel has a different
#     architecture: encoder.encoder + fusion + multiple heads.
#   - Therefore, this script DOES NOT load the balanced softmax v2
#     checkpoint through TacticalInferenceEngine.
#   - Softmax is loaded by a local checkpoint-compatible class.
#   - EDL is still loaded with TacticalInferenceEngine.
#
# Required local files:
#   ./model_loader.py
#   ./airsim_map_scan_outputs/frames/*.jpg
#   ./checkpoints/best_balanced_facebook_dino_softmax_v2.pt
#   ./checkpoints/best_facebook_dinov3_vits16_pretrain_lvd1689m_edl.pt
#
# Run:
#   cd battlefi_local_sim
#   python compare_softmax_valtuned_edl_scan_eval_FIXED.py
# ============================================================

import os
os.environ.setdefault("SETUPTOOLS_USE_DISTUTILS", "stdlib")

import re
import json
from pathlib import Path
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel, AutoImageProcessor
from model_loader import TacticalInferenceEngine


# ============================================================
# Paths
# ============================================================

FRAME_DIR = Path("./airsim_map_scan_outputs/frames")

SOFTMAX_CKPT_CANDIDATES = [
    Path("./checkpoints/best_balanced_facebook_dino_softmax_v2.pt"),
    Path("./best_balanced_facebook_dino_softmax_v2.pt"),
    Path("./export_softmax_v2_valtuned_local/best_balanced_facebook_dino_softmax_v2.pt"),
]

EDL_CKPT = Path("./checkpoints/best_facebook_dinov3_vits16_pretrain_lvd1689m_edl.pt")

OUT_DIR = Path("./softmax_valtuned_edl_scan_compare_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SOFTMAX_CSV = OUT_DIR / "softmax_scan_predictions.csv"
EDL_CSV = OUT_DIR / "edl_scan_predictions.csv"
COMPARE_CSV = OUT_DIR / "softmax_edl_frame_comparison.csv"
SUMMARY_CSV = OUT_DIR / "softmax_edl_summary.csv"
JSONL_PATH = OUT_DIR / "softmax_edl_frame_comparison.jsonl"


# ============================================================
# Model settings
# ============================================================

MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"
IMAGE_SIZE = 224
IMAGE_EXTS = [".jpg", ".jpeg", ".png"]
MAX_FRAMES = None
# MAX_FRAMES = 100

# same: UAV=original, UGV=original
# pseudo: UAV=original, UGV=pseudo crop
# both: run both modes
INPUT_MODE = "both"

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

# Validation-tuned post-hoc logit bias from server experiment.
VALTUNED_LOGIT_BIAS = {
    "clear_route": 0.0,
    "possible_enemy_contact": 0.0,
    "confirmed_enemy_contact": 0.0,
    "route_blockage": 0.4,
    "approaching_threat": 0.0,
    "ambiguous_contact": 0.0,
    "requires_reconnaissance": 0.2,
}


# ============================================================
# Utility
# ============================================================

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    return paths[0]


def parse_pose_from_filename(path: Path):
    name = path.stem
    pattern = r"x([+-]?\d+)_y([+-]?\d+)_z([+-]?\d+)_yaw([+-]?\d+)"
    m = re.search(pattern, name)

    if not m:
        return {
            "pose_x": "",
            "pose_y": "",
            "pose_z": "",
            "pose_yaw_deg": "",
        }

    return {
        "pose_x": float(m.group(1)),
        "pose_y": float(m.group(2)),
        "pose_z": float(m.group(3)),
        "pose_yaw_deg": float(m.group(4)),
    }


def get_frames():
    files = []
    for ext in IMAGE_EXTS:
        files.extend(FRAME_DIR.glob(f"*{ext}"))

    files = sorted(files)

    if MAX_FRAMES is not None:
        files = files[:MAX_FRAMES]

    return files


def make_pseudo_ugv_view(img: Image.Image, image_size: int = 224, seed: int = 42):
    img = img.convert("RGB")
    w, h = img.size

    crop_scale = 0.85
    cw, ch = max(1, int(w * crop_scale)), max(1, int(h * crop_scale))

    rng = np.random.default_rng(seed=seed)

    max_dx = max(1, (w - cw) // 3)
    max_dy = max(1, (h - ch) // 3)

    cx = w // 2 + int(rng.integers(-max_dx, max_dx + 1))
    cy = h // 2 + int(rng.integers(-max_dy, max_dy + 1))

    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))

    crop = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((image_size, image_size))
    crop = ImageEnhance.Contrast(crop).enhance(1.03)

    return crop


def top_probs_text(pred, k=5):
    items = sorted(
        pred["state_probs"].items(),
        key=lambda kv: kv[1],
        reverse=True,
    )[:k]

    return "; ".join([f"{name}:{prob:.4f}" for name, prob in items])


def state_evidence_text(pred, k=5):
    if "state_evidence" not in pred:
        return ""

    items = sorted(
        pred["state_evidence"].items(),
        key=lambda kv: kv[1],
        reverse=True,
    )[:k]

    return "; ".join([f"{name}:{val:.4f}" for name, val in items])


# ============================================================
# Balanced Softmax v2 local model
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


def load_softmax_processor():
    try:
        processor = AutoImageProcessor.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            use_fast=False,
        )
        log("[SOFTMAX PROCESSOR] AutoImageProcessor loaded")
        return processor
    except Exception as e:
        log(f"[SOFTMAX PROCESSOR WARN] AutoImageProcessor failed: {repr(e)}")
        log("[SOFTMAX PROCESSOR] Using fallback ImageNet processor")
        return FallbackImageProcessor(IMAGE_SIZE)


class DinoSoftmaxClassifier(nn.Module):
    def __init__(self, model_name, num_classes):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

        hidden_dim = self._infer_hidden_dim()
        log(f"[SOFTMAX ENCODER DIM] {hidden_dim}")

        self.classifier = nn.Sequential(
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
        logits = self.classifier(features)
        return logits


class BalancedSoftmaxV2Engine:
    def __init__(self, checkpoint_path, force_cuda=False, use_amp=True):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device("cuda:0" if (torch.cuda.is_available() and force_cuda) else "cpu")
        self.use_amp = bool(use_amp and self.device.type == "cuda")

        self.processor = load_softmax_processor()
        self.model = DinoSoftmaxClassifier(MODEL_NAME, num_classes=len(STATE_CLASSES))
        self.model.to(self.device)

        ckpt = torch.load(self.checkpoint_path, map_location=self.device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt

        new_state = {}
        for k, v in state.items():
            if k.startswith("module."):
                k = k[len("module."):]
            new_state[k] = v

        self.model.load_state_dict(new_state, strict=True)
        self.model.eval()
        log(f"[SOFTMAX CKPT LOADED] {self.checkpoint_path.resolve()}")

        self.bias = torch.zeros(len(STATE_CLASSES), dtype=torch.float32, device=self.device)
        for cls, val in VALTUNED_LOGIT_BIAS.items():
            self.bias[STATE_TO_ID[cls]] = float(val)

    def _image_tensor(self, img):
        enc = self.processor(img.convert("RGB"), return_tensors="pt")
        return enc["pixel_values"].to(self.device)

    @torch.no_grad()
    def predict(self, uav_img, ugv_img=None):
        # Softmax balanced v2 is a single-image classifier. We use UAV/original view.
        pixel_values = self._image_tensor(uav_img)

        if self.use_amp:
            with torch.cuda.amp.autocast():
                logits = self.model(pixel_values)
        else:
            logits = self.model(pixel_values)

        # Apply validation-tuned post-hoc logit bias.
        logits = logits + self.bias.view(1, -1)
        probs = F.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()

        ranked = sorted(
            [(STATE_CLASSES[i], float(probs[i])) for i in range(len(STATE_CLASSES))],
            key=lambda kv: kv[1],
            reverse=True,
        )

        state1, conf1 = ranked[0]
        state2, conf2 = ranked[1]
        margin = conf1 - conf2
        uncertainty = 1.0 - conf1

        cal = calibrate_softmax_decision(state1, conf1, margin)

        return {
            "head_type": "softmax_v2_valtuned",
            "tactical_state": state1,
            "tactical_state_confidence": conf1,
            "tactical_state_top2": state2,
            "tactical_state_top2_confidence": conf2,
            "state_margin": margin,
            "raw_evidence_level": cal["evidence_level"],
            "raw_evidence_confidence": conf1,
            "raw_report_control": cal["report_control"],
            "raw_report_confidence": conf1,
            "evidence_level": cal["evidence_level"],
            "report_control": cal["report_control"],
            "risk_level": cal["risk_level"],
            "calibration_status": cal["calibration_status"],
            "calibration_reason": (
                f"head=softmax_v2_valtuned, conf={conf1:.3f}, unc={uncertainty:.3f}, "
                f"margin={margin:.3f}, bias_route={VALTUNED_LOGIT_BIAS['route_blockage']}, "
                f"bias_recon={VALTUNED_LOGIT_BIAS['requires_reconnaissance']}"
            ),
            "confidence": conf1,
            "uncertainty": uncertainty,
            "evidence_strength": 0.0,
            "state_strength": 0.0,
            "state_probs": {STATE_CLASSES[i]: float(probs[i]) for i in range(len(STATE_CLASSES))},
        }


def calibrate_softmax_decision(state, conf, margin):
    if conf < 0.35 or margin < 0.05:
        return {
            "evidence_level": "low",
            "report_control": "withhold_decision",
            "risk_level": "high_uncertainty",
            "calibration_status": "deferred_high_uncertainty",
        }

    if conf < 0.48 or margin < 0.15:
        return {
            "evidence_level": "medium",
            "report_control": "request_additional_recon",
            "risk_level": "moderate_uncertainty",
            "calibration_status": "recon_required",
        }

    if state in ["confirmed_enemy_contact", "approaching_threat", "route_blockage"]:
        if conf >= 0.62 and margin >= 0.25:
            return {
                "evidence_level": "high",
                "report_control": "report_confirmed",
                "risk_level": "low_uncertainty",
                "calibration_status": "confirmed_report",
            }
        return {
            "evidence_level": "medium",
            "report_control": "report_probable",
            "risk_level": "low_to_moderate_uncertainty",
            "calibration_status": "probable_report",
        }

    if state in ["possible_enemy_contact", "ambiguous_contact", "requires_reconnaissance"]:
        return {
            "evidence_level": "medium" if state == "possible_enemy_contact" else "low",
            "report_control": "request_additional_recon",
            "risk_level": "moderate_uncertainty",
            "calibration_status": "recon_required",
        }

    if state == "clear_route":
        if conf >= 0.55 and margin >= 0.20:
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
# Evaluation rows
# ============================================================

def run_one(engine, frame_path, input_mode, step):
    img = Image.open(frame_path).convert("RGB")

    if input_mode == "same":
        uav_img = img
        ugv_img = img
    elif input_mode == "pseudo":
        uav_img = img
        ugv_img = make_pseudo_ugv_view(img, seed=1000 + step)
    else:
        raise ValueError(f"Invalid input_mode: {input_mode}")

    pred = engine.predict(uav_img, ugv_img)
    pose = parse_pose_from_filename(frame_path)

    row = {
        "input_mode": input_mode,
        "image_name": frame_path.name,
        "image_path": str(frame_path),
        **pose,
        "head_type": pred.get("head_type", ""),
        "tactical_state": pred["tactical_state"],
        "tactical_state_confidence": pred["tactical_state_confidence"],
        "tactical_state_top2": pred["tactical_state_top2"],
        "tactical_state_top2_confidence": pred["tactical_state_top2_confidence"],
        "state_margin": pred["state_margin"],
        "raw_evidence_level": pred.get("raw_evidence_level", ""),
        "raw_evidence_confidence": pred.get("raw_evidence_confidence", ""),
        "raw_report_control": pred.get("raw_report_control", ""),
        "raw_report_confidence": pred.get("raw_report_confidence", ""),
        "evidence_level": pred["evidence_level"],
        "report_control": pred["report_control"],
        "risk_level": pred.get("risk_level", ""),
        "calibration_status": pred.get("calibration_status", ""),
        "calibration_reason": pred.get("calibration_reason", ""),
        "confidence": pred["confidence"],
        "uncertainty": pred["uncertainty"],
        "evidence_strength": pred.get("evidence_strength", 0.0),
        "state_strength": pred.get("state_strength", 0.0),
        "top5_state_probs": top_probs_text(pred, k=5),
        "top5_state_evidence": state_evidence_text(pred, k=5),
    }

    return row


def summarize_predictions(df, label):
    rows = []
    n = len(df)

    rows.append({"model": label, "field": "n_frames", "value": "total", "count": n, "ratio": 1.0})

    for col in [
        "input_mode",
        "tactical_state",
        "tactical_state_top2",
        "report_control",
        "raw_report_control",
        "evidence_level",
        "risk_level",
        "calibration_status",
    ]:
        if col not in df.columns:
            continue

        counts = Counter(df[col].fillna("").astype(str).tolist())
        for k, v in counts.items():
            rows.append({"model": label, "field": col, "value": k, "count": v, "ratio": v / n if n else 0.0})

    for col in ["confidence", "uncertainty", "state_margin", "evidence_strength", "state_strength"]:
        if col in df.columns:
            rows.append({"model": label, "field": col, "value": "mean", "count": "", "ratio": float(pd.to_numeric(df[col], errors="coerce").mean())})
            rows.append({"model": label, "field": col, "value": "median", "count": "", "ratio": float(pd.to_numeric(df[col], errors="coerce").median())})

    contact_states = {"possible_enemy_contact", "confirmed_enemy_contact", "approaching_threat"}
    contact_rate = df["tactical_state"].isin(contact_states).mean()
    confirmed_rate = (df["tactical_state"] == "confirmed_enemy_contact").mean()
    recon_or_withhold_rate = df["report_control"].isin(["request_additional_recon", "withhold_decision"]).mean()

    rows.extend([
        {"model": label, "field": "contact_rate", "value": "contact_states", "count": int(df["tactical_state"].isin(contact_states).sum()), "ratio": float(contact_rate)},
        {"model": label, "field": "confirmed_contact_rate", "value": "confirmed_enemy_contact", "count": int((df["tactical_state"] == "confirmed_enemy_contact").sum()), "ratio": float(confirmed_rate)},
        {"model": label, "field": "mitigation_rate", "value": "recon_or_withhold", "count": int(df["report_control"].isin(["request_additional_recon", "withhold_decision"]).sum()), "ratio": float(recon_or_withhold_rate)},
    ])

    return rows


def build_comparison(soft_df, edl_df):
    s = soft_df.copy().add_prefix("softmax_")
    e = edl_df.copy().add_prefix("edl_")

    merged = pd.merge(
        s,
        e,
        left_on=["softmax_input_mode", "softmax_image_name"],
        right_on=["edl_input_mode", "edl_image_name"],
        how="inner",
    )

    merged["same_tactical_state"] = merged["softmax_tactical_state"] == merged["edl_tactical_state"]
    merged["same_report_control"] = merged["softmax_report_control"] == merged["edl_report_control"]

    merged["edl_uncertainty_minus_softmax"] = (
        pd.to_numeric(merged["edl_uncertainty"], errors="coerce")
        - pd.to_numeric(merged["softmax_uncertainty"], errors="coerce")
    )

    merged["edl_confidence_minus_softmax"] = (
        pd.to_numeric(merged["edl_confidence"], errors="coerce")
        - pd.to_numeric(merged["softmax_confidence"], errors="coerce")
    )

    merged["softmax_confirmed_to_edl_recon_or_withhold"] = (
        (merged["softmax_tactical_state"] == "confirmed_enemy_contact")
        & (merged["edl_report_control"].isin(["request_additional_recon", "withhold_decision"]))
    )

    return merged


# ============================================================
# Main
# ============================================================

def main():
    softmax_ckpt = first_existing(SOFTMAX_CKPT_CANDIDATES)

    log("=" * 90)
    log("Val-tuned Softmax v2 vs EDL AirSim scan evaluation started")
    log(f"FRAME_DIR={FRAME_DIR.resolve()}")
    log(f"SOFTMAX_CKPT={softmax_ckpt.resolve()}")
    log(f"EDL_CKPT={EDL_CKPT.resolve()}")
    log(f"OUT_DIR={OUT_DIR.resolve()}")

    if not FRAME_DIR.exists():
        raise FileNotFoundError(f"FRAME_DIR not found: {FRAME_DIR.resolve()}")
    if not softmax_ckpt.exists():
        raise FileNotFoundError(f"Balanced softmax checkpoint not found: {softmax_ckpt.resolve()}")
    if not EDL_CKPT.exists():
        raise FileNotFoundError(f"EDL checkpoint not found: {EDL_CKPT.resolve()}")

    for p in [SOFTMAX_CSV, EDL_CSV, COMPARE_CSV, SUMMARY_CSV, JSONL_PATH]:
        if p.exists():
            p.unlink()

    frames = get_frames()
    if not frames:
        raise RuntimeError(f"No frames found under: {FRAME_DIR.resolve()}")

    log(f"Frames selected: {len(frames)}")
    modes = ["same", "pseudo"] if INPUT_MODE == "both" else [INPUT_MODE]

    log("Loading Balanced Softmax v2 engine...")
    softmax_engine = BalancedSoftmaxV2Engine(
        checkpoint_path=softmax_ckpt,
        force_cuda=False,
        use_amp=True,
    )

    log("Loading EDL engine...")
    edl_engine = TacticalInferenceEngine(
        model_name=MODEL_NAME,
        checkpoint_path=EDL_CKPT,
        force_cuda=False,
        use_amp=True,
        head_type="edl",
    )

    soft_rows = []
    edl_rows = []

    total = len(frames) * len(modes)
    step = 0

    for mode in modes:
        for frame_path in frames:
            step += 1

            soft_row = run_one(softmax_engine, frame_path, mode, step)
            edl_row = run_one(edl_engine, frame_path, mode, step)

            soft_rows.append(soft_row)
            edl_rows.append(edl_row)

            pd.DataFrame(soft_rows).to_csv(SOFTMAX_CSV, index=False, encoding="utf-8-sig")
            pd.DataFrame(edl_rows).to_csv(EDL_CSV, index=False, encoding="utf-8-sig")

            with open(JSONL_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "input_mode": mode,
                    "image_name": frame_path.name,
                    "softmax": soft_row,
                    "edl": edl_row,
                }, ensure_ascii=False) + "\n")

            if step == 1 or step % 20 == 0:
                log(
                    f"[{step:04d}/{total}] mode={mode} image={frame_path.name} | "
                    f"soft={soft_row['tactical_state']} "
                    f"soft_conf={soft_row['confidence']:.3f} "
                    f"soft_unc={soft_row['uncertainty']:.3f} "
                    f"soft_ctrl={soft_row['report_control']} | "
                    f"edl={edl_row['tactical_state']} "
                    f"edl_conf={edl_row['confidence']:.3f} "
                    f"edl_unc={edl_row['uncertainty']:.3f} "
                    f"edl_ctrl={edl_row['report_control']}"
                )

    soft_df = pd.DataFrame(soft_rows)
    edl_df = pd.DataFrame(edl_rows)

    soft_df.to_csv(SOFTMAX_CSV, index=False, encoding="utf-8-sig")
    edl_df.to_csv(EDL_CSV, index=False, encoding="utf-8-sig")

    compare_df = build_comparison(soft_df, edl_df)
    compare_df.to_csv(COMPARE_CSV, index=False, encoding="utf-8-sig")

    summary_rows = []
    summary_rows.extend(summarize_predictions(soft_df, "softmax_v2_valtuned"))
    summary_rows.extend(summarize_predictions(edl_df, "edl"))

    n = len(compare_df)
    summary_rows.extend([
        {"model": "comparison", "field": "same_tactical_state", "value": "true", "count": int(compare_df["same_tactical_state"].sum()), "ratio": float(compare_df["same_tactical_state"].mean()) if n else 0.0},
        {"model": "comparison", "field": "same_report_control", "value": "true", "count": int(compare_df["same_report_control"].sum()), "ratio": float(compare_df["same_report_control"].mean()) if n else 0.0},
        {"model": "comparison", "field": "edl_uncertainty_minus_softmax", "value": "mean", "count": "", "ratio": float(compare_df["edl_uncertainty_minus_softmax"].mean()) if n else 0.0},
        {"model": "comparison", "field": "softmax_confirmed_to_edl_recon_or_withhold", "value": "true", "count": int(compare_df["softmax_confirmed_to_edl_recon_or_withhold"].sum()), "ratio": float(compare_df["softmax_confirmed_to_edl_recon_or_withhold"].mean()) if n else 0.0},
    ])

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")

    log("=" * 90)
    log("Val-tuned Softmax v2 vs EDL AirSim scan evaluation finished")
    log(f"Softmax CSV: {SOFTMAX_CSV.resolve()}")
    log(f"EDL CSV: {EDL_CSV.resolve()}")
    log(f"Comparison CSV: {COMPARE_CSV.resolve()}")
    log(f"Summary CSV: {SUMMARY_CSV.resolve()}")

    print("\n===== SOFTMAX tactical_state =====")
    print(soft_df["tactical_state"].value_counts())

    print("\n===== EDL tactical_state =====")
    print(edl_df["tactical_state"].value_counts())

    print("\n===== SOFTMAX report_control =====")
    print(soft_df["report_control"].value_counts())

    print("\n===== EDL report_control =====")
    print(edl_df["report_control"].value_counts())

    print("\n===== Mean uncertainty =====")
    print("softmax:", soft_df["uncertainty"].mean())
    print("edl:", edl_df["uncertainty"].mean())

    print("\n===== Softmax confirmed -> EDL recon/withhold =====")
    print(compare_df["softmax_confirmed_to_edl_recon_or_withhold"].value_counts())


if __name__ == "__main__":
    main()
