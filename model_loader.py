# ============================================================
# model_loader.py
#
# BattleFi tactical reporting model loader for local AirSim/Unreal inference.
#
# Supports:
#   1) Softmax checkpoint
#   2) EDL checkpoint
#
# Expected local structure:
# battlefi_local_sim/
# ├── checkpoints/
# │   ├── best_facebook_dinov3_vits16_pretrain_lvd1689m_softmax.pt
# │   └── best_facebook_dinov3_vits16_pretrain_lvd1689m_edl.pt
# ├── model_loader.py
# └── run_airsim_capture_infer.py
# ============================================================

import os
os.environ.setdefault("SETUPTOOLS_USE_DISTUTILS", "stdlib")

from pathlib import Path
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoProcessor, AutoModel


# ============================================================
# Label definitions
# Must match training code order exactly.
# ============================================================

TACTICAL_STATES = [
    "clear_route",
    "possible_enemy_contact",
    "confirmed_enemy_contact",
    "route_blockage",
    "approaching_threat",
    "ambiguous_contact",
    "requires_reconnaissance",
]

EVIDENCE_LEVELS = ["low", "medium", "high"]

REPORT_CONTROLS = [
    "report_confirmed",
    "report_probable",
    "request_additional_recon",
    "withhold_decision",
]

OBJECT_LABELS = ["none", "vehicle", "personnel", "obstacle", "drone", "unknown"]
RELATION_LABELS = ["none", "near_route", "approaching", "blocking", "conflict", "unknown"]
EVENT_LABELS = ["none", "stationary", "moving", "approaching", "blocked", "unknown"]


# ============================================================
# Utility functions
# ============================================================

def safe_model_name(model_name: str) -> str:
    return model_name.replace("/", "_").replace("-", "_").replace(".", "_")


def get_device(force_cuda: bool = False) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")

    if force_cuda:
        raise RuntimeError("CUDA is not available. Install CUDA PyTorch or set force_cuda=False.")

    return torch.device("cpu")


def load_processor(model_name: str, hf_token=None):
    try:
        return AutoImageProcessor.from_pretrained(
            model_name,
            token=hf_token,
            trust_remote_code=True,
        )
    except Exception:
        return AutoProcessor.from_pretrained(
            model_name,
            token=hf_token,
            trust_remote_code=True,
        )


def extract_feature(output):
    if torch.is_tensor(output):
        if output.ndim == 3:
            return output[:, 0]
        return output

    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output

    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds

    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0]

    if hasattr(output, "vision_model_output") and output.vision_model_output is not None:
        vout = output.vision_model_output

        if hasattr(vout, "pooler_output") and vout.pooler_output is not None:
            return vout.pooler_output

        if hasattr(vout, "last_hidden_state") and vout.last_hidden_state is not None:
            return vout.last_hidden_state[:, 0]

    if isinstance(output, tuple):
        x = output[0]
        if torch.is_tensor(x):
            if x.ndim == 3:
                return x[:, 0]
            return x

    raise RuntimeError(f"Cannot extract feature from output type: {type(output)}")


def load_checkpoint_state(checkpoint_path: str | Path, device: torch.device):
    checkpoint_path = Path(checkpoint_path)

    try:
        state = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        state = torch.load(
            checkpoint_path,
            map_location=device,
        )

    if isinstance(state, dict):
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        elif "state_dict" in state:
            state = state["state_dict"]
        elif "model" in state:
            state = state["model"]

    if not isinstance(state, dict):
        raise RuntimeError(f"Unsupported checkpoint format: {type(state)}")

    return state


def infer_head_type_from_state_or_path(state: dict, checkpoint_path: str | Path | None):
    keys = set(state.keys())

    if any(k.startswith("state_evidence_head.") for k in keys):
        return "edl"

    if any(k.startswith("state_head.") for k in keys):
        return "softmax"

    if checkpoint_path is not None:
        name = str(checkpoint_path).lower()
        if "edl" in name:
            return "edl"
        if "softmax" in name:
            return "softmax"

    raise RuntimeError(
        "Could not infer head_type from checkpoint. "
        "Expected keys like state_head.* or state_evidence_head.*"
    )


# ============================================================
# Calibration
# ============================================================

def calibrate_decision(
    confidence: float,
    uncertainty: float,
    state_margin: float,
    raw_evidence_level: str,
    raw_report_control: str,
    head_type: str = "softmax",
):
    """
    Confidence-aware report arbitration.

    For Softmax:
      uncertainty = 1 - max probability.

    For EDL:
      uncertainty = K / Dirichlet strength.
      This is closer to evidence insufficiency, so high uncertainty should
      more aggressively trigger recon/withhold.
    """

    confidence = float(max(0.0, min(1.0, confidence)))
    uncertainty = float(max(0.0, min(1.0, uncertainty)))
    state_margin = float(max(0.0, min(1.0, state_margin)))

    reliability_score = (0.65 * confidence) + (0.35 * min(1.0, state_margin * 3.0))

    # EDL-specific stronger uncertainty guard.
    if head_type == "edl":
        if uncertainty >= 0.72:
            return {
                "evidence_level": "low",
                "report_control": "withhold_decision",
                "risk_level": "high_uncertainty",
                "calibration_status": "edl_deferred_high_uncertainty",
                "calibration_reason": (
                    f"head=edl, conf={confidence:.3f}, "
                    f"unc={uncertainty:.3f}, margin={state_margin:.3f}, "
                    f"rel={reliability_score:.3f}"
                ),
            }

        if uncertainty >= 0.52:
            return {
                "evidence_level": "medium",
                "report_control": "request_additional_recon",
                "risk_level": "moderate_uncertainty",
                "calibration_status": "edl_recon_high_uncertainty",
                "calibration_reason": (
                    f"head=edl, conf={confidence:.3f}, "
                    f"unc={uncertainty:.3f}, margin={state_margin:.3f}, "
                    f"rel={reliability_score:.3f}"
                ),
            }

    if confidence < 0.34 or state_margin < 0.010 or reliability_score < 0.32:
        return {
            "evidence_level": "low",
            "report_control": "withhold_decision",
            "risk_level": "high_uncertainty",
            "calibration_status": "deferred_high_uncertainty",
            "calibration_reason": (
                f"head={head_type}, conf={confidence:.3f}, "
                f"unc={uncertainty:.3f}, margin={state_margin:.3f}, "
                f"rel={reliability_score:.3f}"
            ),
        }

    if confidence < 0.46 or state_margin < 0.035 or reliability_score < 0.42:
        return {
            "evidence_level": "medium",
            "report_control": "request_additional_recon",
            "risk_level": "moderate_uncertainty",
            "calibration_status": "recon_required",
            "calibration_reason": (
                f"head={head_type}, conf={confidence:.3f}, "
                f"unc={uncertainty:.3f}, margin={state_margin:.3f}, "
                f"rel={reliability_score:.3f}"
            ),
        }

    if confidence < 0.62 or state_margin < 0.090 or reliability_score < 0.58:
        return {
            "evidence_level": "medium",
            "report_control": "report_probable",
            "risk_level": "low_to_moderate_uncertainty",
            "calibration_status": "probable_report",
            "calibration_reason": (
                f"head={head_type}, conf={confidence:.3f}, "
                f"unc={uncertainty:.3f}, margin={state_margin:.3f}, "
                f"rel={reliability_score:.3f}"
            ),
        }

    return {
        "evidence_level": "high",
        "report_control": "report_confirmed",
        "risk_level": "low_uncertainty",
        "calibration_status": "confirmed_report_allowed",
        "calibration_reason": (
            f"head={head_type}, conf={confidence:.3f}, "
            f"unc={uncertainty:.3f}, margin={state_margin:.3f}, "
            f"rel={reliability_score:.3f}"
        ),
    }


# ============================================================
# Model modules
# ============================================================

class FoundationEncoder(nn.Module):
    def __init__(
        self,
        model_name: str,
        fusion_dim: int = 256,
        freeze: bool = True,
        device: torch.device | None = None,
        use_amp: bool = True,
        amp_dtype=torch.float16,
        hf_token=None,
    ):
        super().__init__()

        self.model_name = model_name
        self.freeze = freeze
        self.device = device or get_device(force_cuda=False)
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype

        self.encoder = AutoModel.from_pretrained(
            model_name,
            token=hf_token,
            trust_remote_code=True,
        ).to(self.device)

        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.encoder.eval()

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224, device=self.device)

            with torch.autocast(
                device_type="cuda",
                dtype=self.amp_dtype,
                enabled=(self.use_amp and self.device.type == "cuda"),
            ):
                out = self.encoder(pixel_values=dummy)
                feat = extract_feature(out)

            in_dim = int(feat.shape[-1])

        self.proj = nn.Sequential(
            nn.Linear(in_dim, fusion_dim),
            nn.ReLU(),
            nn.LayerNorm(fusion_dim),
        )

    def forward(self, pixel_values):
        if self.freeze:
            self.encoder.eval()
            context = torch.no_grad()
        else:
            context = nullcontext()

        with context:
            with torch.autocast(
                device_type="cuda",
                dtype=self.amp_dtype,
                enabled=(self.use_amp and self.device.type == "cuda"),
            ):
                out = self.encoder(pixel_values=pixel_values)
                feat = extract_feature(out)

        return self.proj(feat.float())


class CrossViewFusion(nn.Module):
    def __init__(self, dim: int = 256, heads: int = 4):
        super().__init__()

        self.view_embedding = nn.Parameter(torch.randn(1, 2, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, uav_feat, ugv_feat):
        x = torch.stack([uav_feat, ugv_feat], dim=1)
        x = x + self.view_embedding

        attn_out, _ = self.attn(x, x, x)

        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ff(x))

        return x.mean(dim=1)


class FoundationSoftmaxModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        fusion_dim: int = 256,
        freeze: bool = True,
        device: torch.device | None = None,
        use_amp: bool = True,
        amp_dtype=torch.float16,
        hf_token=None,
    ):
        super().__init__()

        self.encoder = FoundationEncoder(
            model_name=model_name,
            fusion_dim=fusion_dim,
            freeze=freeze,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            hf_token=hf_token,
        )

        self.fusion = CrossViewFusion(dim=fusion_dim)

        self.state_head = nn.Linear(fusion_dim, len(TACTICAL_STATES))
        self.object_head = nn.Linear(fusion_dim, len(OBJECT_LABELS))
        self.relation_head = nn.Linear(fusion_dim, len(RELATION_LABELS))
        self.event_head = nn.Linear(fusion_dim, len(EVENT_LABELS))
        self.evidence_head = nn.Linear(fusion_dim, len(EVIDENCE_LEVELS))
        self.report_head = nn.Linear(fusion_dim, len(REPORT_CONTROLS))

    def forward(self, uav_pixel_values, ugv_pixel_values):
        uav_feat = self.encoder(uav_pixel_values)
        ugv_feat = self.encoder(ugv_pixel_values)

        fused = self.fusion(uav_feat, ugv_feat)

        state_logits = self.state_head(fused)
        evidence_logits = self.evidence_head(fused)
        report_logits = self.report_head(fused)

        state_prob = F.softmax(state_logits, dim=-1)
        evidence_prob = F.softmax(evidence_logits, dim=-1)
        report_prob = F.softmax(report_logits, dim=-1)

        confidence = state_prob.max(dim=-1).values
        uncertainty = 1.0 - confidence

        return {
            "head_type": "softmax",
            "state_logits": state_logits,
            "state_prob": state_prob,
            "evidence_logits": evidence_logits,
            "evidence_prob": evidence_prob,
            "report_logits": report_logits,
            "report_prob": report_prob,
            "object_logits": self.object_head(fused),
            "relation_logits": self.relation_head(fused),
            "event_logits": self.event_head(fused),
            "confidence": confidence,
            "uncertainty": uncertainty,
            "evidence_strength": torch.zeros_like(confidence),
        }


class FoundationEDLModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        fusion_dim: int = 256,
        freeze: bool = True,
        device: torch.device | None = None,
        use_amp: bool = True,
        amp_dtype=torch.float16,
        hf_token=None,
    ):
        super().__init__()

        self.encoder = FoundationEncoder(
            model_name=model_name,
            fusion_dim=fusion_dim,
            freeze=freeze,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            hf_token=hf_token,
        )

        self.fusion = CrossViewFusion(dim=fusion_dim)

        self.state_evidence_head = nn.Linear(fusion_dim, len(TACTICAL_STATES))
        self.object_head = nn.Linear(fusion_dim, len(OBJECT_LABELS))
        self.relation_head = nn.Linear(fusion_dim, len(RELATION_LABELS))
        self.event_head = nn.Linear(fusion_dim, len(EVENT_LABELS))
        self.evidence_head = nn.Linear(fusion_dim, len(EVIDENCE_LEVELS))
        self.report_head = nn.Linear(fusion_dim, len(REPORT_CONTROLS))

    def forward(self, uav_pixel_values, ugv_pixel_values):
        uav_feat = self.encoder(uav_pixel_values)
        ugv_feat = self.encoder(ugv_pixel_values)

        fused = self.fusion(uav_feat, ugv_feat)

        raw_state_evidence = self.state_evidence_head(fused)
        state_evidence = F.softplus(raw_state_evidence)
        state_alpha = state_evidence + 1.0
        state_strength = state_alpha.sum(dim=-1, keepdim=True)
        state_prob = state_alpha / state_strength

        evidence_logits = self.evidence_head(fused)
        report_logits = self.report_head(fused)

        evidence_prob = F.softmax(evidence_logits, dim=-1)
        report_prob = F.softmax(report_logits, dim=-1)

        confidence = state_prob.max(dim=-1).values

        # EDL epistemic-style uncertainty.
        # K / sum(alpha). Range is approximately (0, 1].
        uncertainty = len(TACTICAL_STATES) / state_strength.squeeze(-1)

        return {
            "head_type": "edl",
            "state_evidence": state_evidence,
            "state_alpha": state_alpha,
            "state_strength": state_strength.squeeze(-1),
            "state_logits": torch.log(state_prob + 1e-8),
            "state_prob": state_prob,
            "evidence_logits": evidence_logits,
            "evidence_prob": evidence_prob,
            "report_logits": report_logits,
            "report_prob": report_prob,
            "object_logits": self.object_head(fused),
            "relation_logits": self.relation_head(fused),
            "event_logits": self.event_head(fused),
            "confidence": confidence,
            "uncertainty": uncertainty,
            "evidence_strength": state_evidence.sum(dim=-1),
        }


# ============================================================
# Inference engine
# ============================================================

class TacticalInferenceEngine:
    def __init__(
        self,
        model_name: str = "facebook/dinov3-vits16-pretrain-lvd1689m",
        checkpoint_path: str | Path | None = None,
        fusion_dim: int = 256,
        force_cuda: bool = False,
        use_amp: bool = True,
        head_type: str = "auto",
    ):
        self.model_name = model_name
        self.device = get_device(force_cuda=force_cuda)
        self.use_amp = use_amp and self.device.type == "cuda"
        self.amp_dtype = torch.float16

        self.hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        token_path = Path.home() / ".cache" / "huggingface" / "token"

        if self.hf_token is None and token_path.exists():
            self.hf_token = token_path.read_text().strip()

        self.processor = load_processor(model_name, hf_token=self.hf_token)

        if checkpoint_path is None:
            checkpoint_path = self.find_checkpoint(model_name, head_type=head_type)

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        state = load_checkpoint_state(checkpoint_path, device=self.device)

        if head_type == "auto":
            self.head_type = infer_head_type_from_state_or_path(state, checkpoint_path)
        else:
            head_type = head_type.lower().strip()
            if head_type not in ["softmax", "edl"]:
                raise ValueError(f"head_type must be 'auto', 'softmax', or 'edl', got: {head_type}")
            self.head_type = head_type

        if self.head_type == "softmax":
            self.model = FoundationSoftmaxModel(
                model_name=model_name,
                fusion_dim=fusion_dim,
                freeze=True,
                device=self.device,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                hf_token=self.hf_token,
            ).to(self.device)

        elif self.head_type == "edl":
            self.model = FoundationEDLModel(
                model_name=model_name,
                fusion_dim=fusion_dim,
                freeze=True,
                device=self.device,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                hf_token=self.hf_token,
            ).to(self.device)

        else:
            raise RuntimeError(f"Unsupported head_type: {self.head_type}")

        self.model.load_state_dict(state, strict=True)
        self.model.eval()

        self.checkpoint_path = checkpoint_path

        print(f"[MODEL LOADED] {model_name}")
        print(f"[HEAD TYPE] {self.head_type}")
        print(f"[CHECKPOINT] {checkpoint_path}")
        print(f"[DEVICE] {self.device}")

    @staticmethod
    def find_checkpoint(model_name: str, head_type: str = "auto") -> Path:
        safe = safe_model_name(model_name)

        heads = []
        if head_type == "auto":
            # Prefer explicit local checkpoint if present.
            heads = ["edl", "softmax"]
        else:
            heads = [head_type]

        candidates = []

        for h in heads:
            candidates.extend([
                Path("./checkpoints") / f"best_{safe}_{h}.pt",
                Path("./battlefi_local_sim/checkpoints") / f"best_{safe}_{h}.pt",
                Path(".") / f"best_{safe}_{h}.pt",
                Path("./battlefield_edl_balanced_v2_top4_precision") / f"best_{safe}_{h}.pt",
                Path("./battlefield_edl_balanced_v2_8model_screening") / f"best_{safe}_{h}.pt",
                Path("./battlefi_best_and_results_only/battlefield_edl_balanced_v2_top4_precision") / f"best_{safe}_{h}.pt",
                Path("./battlefi_best_and_results_only/battlefield_edl_balanced_v2_8model_screening") / f"best_{safe}_{h}.pt",
            ])

        for p in candidates:
            if p.exists():
                return p

        for h in heads:
            hits = sorted(Path(".").rglob(f"best_{safe}_{h}.pt"))
            if hits:
                return hits[-1]

        raise FileNotFoundError(f"No best checkpoint found for {model_name}, head_type={head_type}")

    def preprocess_pair(self, uav_image: Image.Image, ugv_image: Image.Image):
        uav_image = uav_image.convert("RGB")
        ugv_image = ugv_image.convert("RGB")

        uav_inputs = self.processor(images=[uav_image], return_tensors="pt")
        ugv_inputs = self.processor(images=[ugv_image], return_tensors="pt")

        if "pixel_values" not in uav_inputs:
            raise KeyError("Processor output does not contain 'pixel_values' for UAV image.")

        if "pixel_values" not in ugv_inputs:
            raise KeyError("Processor output does not contain 'pixel_values' for UGV image.")

        uav_pixel_values = uav_inputs["pixel_values"].to(self.device, non_blocking=True)
        ugv_pixel_values = ugv_inputs["pixel_values"].to(self.device, non_blocking=True)

        return uav_pixel_values, ugv_pixel_values

    @torch.no_grad()
    def predict(self, uav_image: Image.Image, ugv_image: Image.Image):
        uav_pixel_values, ugv_pixel_values = self.preprocess_pair(uav_image, ugv_image)

        with torch.autocast(
            device_type="cuda",
            dtype=self.amp_dtype,
            enabled=(self.use_amp and self.device.type == "cuda"),
        ):
            out = self.model(uav_pixel_values, ugv_pixel_values)

        state_prob = out["state_prob"][0].detach().float().cpu()
        evidence_prob = out["evidence_prob"][0].detach().float().cpu()
        report_prob = out["report_prob"][0].detach().float().cpu()

        state_topk = torch.topk(state_prob, k=min(2, len(TACTICAL_STATES)))

        state_top1_conf = float(state_topk.values[0])
        state_top1_id = int(state_topk.indices[0])

        if len(state_topk.values) > 1:
            state_top2_conf = float(state_topk.values[1])
            state_top2_id = int(state_topk.indices[1])
            state_margin = state_top1_conf - state_top2_conf
        else:
            state_top2_conf = 0.0
            state_top2_id = state_top1_id
            state_margin = state_top1_conf

        evidence_id = int(evidence_prob.argmax())
        report_id = int(report_prob.argmax())

        raw_evidence_level = EVIDENCE_LEVELS[evidence_id]
        raw_report_control = REPORT_CONTROLS[report_id]

        confidence = state_top1_conf
        uncertainty = float(out["uncertainty"][0].detach().float().cpu())

        evidence_strength = float(out.get("evidence_strength", torch.tensor([0.0]))[0].detach().float().cpu())

        if "state_strength" in out:
            state_strength = float(out["state_strength"][0].detach().float().cpu())
        else:
            state_strength = 0.0

        calibrated = calibrate_decision(
            confidence=confidence,
            uncertainty=uncertainty,
            state_margin=state_margin,
            raw_evidence_level=raw_evidence_level,
            raw_report_control=raw_report_control,
            head_type=self.head_type,
        )

        result = {
            # Model/head metadata
            "head_type": self.head_type,

            # Main tactical-state prediction
            "tactical_state": TACTICAL_STATES[state_top1_id],
            "tactical_state_confidence": state_top1_conf,
            "tactical_state_top2": TACTICAL_STATES[state_top2_id],
            "tactical_state_top2_confidence": state_top2_conf,
            "state_margin": state_margin,

            # Raw auxiliary-head outputs
            "raw_evidence_level": raw_evidence_level,
            "raw_evidence_confidence": float(evidence_prob[evidence_id]),
            "raw_report_control": raw_report_control,
            "raw_report_confidence": float(report_prob[report_id]),

            # Calibrated report-level outputs
            "evidence_level": calibrated["evidence_level"],
            "report_control": calibrated["report_control"],
            "risk_level": calibrated["risk_level"],
            "calibration_status": calibrated["calibration_status"],
            "calibration_reason": calibrated["calibration_reason"],

            # Backward-compatible confidence fields
            "evidence_confidence": float(evidence_prob[evidence_id]),
            "report_confidence": float(report_prob[report_id]),
            "confidence": confidence,
            "uncertainty": uncertainty,

            # EDL / evidence fields
            "evidence_strength": evidence_strength,
            "state_strength": state_strength,

            # Full probability dictionaries
            "state_probs": {
                TACTICAL_STATES[i]: float(state_prob[i])
                for i in range(len(TACTICAL_STATES))
            },
            "evidence_probs": {
                EVIDENCE_LEVELS[i]: float(evidence_prob[i])
                for i in range(len(EVIDENCE_LEVELS))
            },
            "report_probs": {
                REPORT_CONTROLS[i]: float(report_prob[i])
                for i in range(len(REPORT_CONTROLS))
            },
        }

        if self.head_type == "edl":
            # Per-class evidence values for analysis.
            state_evidence = out["state_evidence"][0].detach().float().cpu()
            state_alpha = out["state_alpha"][0].detach().float().cpu()

            result["state_evidence"] = {
                TACTICAL_STATES[i]: float(state_evidence[i])
                for i in range(len(TACTICAL_STATES))
            }
            result["state_alpha"] = {
                TACTICAL_STATES[i]: float(state_alpha[i])
                for i in range(len(TACTICAL_STATES))
            }

        return result


# ============================================================
# Local sanity check
# ============================================================

if __name__ == "__main__":
    print("TacticalInferenceEngine has predict:", hasattr(TacticalInferenceEngine, "predict"))
    print("TACTICAL_STATES:", TACTICAL_STATES)
    print("EDL supported:", True)