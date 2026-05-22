# ============================================================
# explain_softmax_edl_showcase_LIMIT3.py
#
# Purpose:
#   Generate LLM-based explanation examples for 3 matched frames.
#
# Key idea:
#   Same image
#   + Softmax result
#   + EDL result
#   -> LLM explains the visual scene and naturally highlights
#      the core difference:
#
#      Softmax: top-1 probability based classification
#      EDL: evidence/uncertainty-aware conservative interpretation
#
# Default:
#   limit = 3
#
# Run:
#   python explain_softmax_edl_showcase_LIMIT3.py
#
# Without API:
#   python explain_softmax_edl_showcase_LIMIT3.py --fallback_only
# ============================================================

import os
import re
import json
import base64
import argparse
from pathlib import Path
from datetime import datetime

import pandas as pd
from PIL import Image


# ============================================================
# Defaults
# ============================================================

DEFAULT_COMPARE_CSV = Path(
    "./softmax_valtuned_edl_scan_compare_outputs/softmax_edl_frame_comparison.csv"
)

DEFAULT_IMAGE_ROOT = Path("./airsim_map_scan_outputs/frames")

DEFAULT_OUT_CSV = Path(
    "./softmax_valtuned_edl_scan_compare_outputs/softmax_edl_showcase_llm_limit3.csv"
)

DEFAULT_OUT_JSONL = Path(
    "./softmax_valtuned_edl_scan_compare_outputs/softmax_edl_showcase_llm_limit3.jsonl"
)

DEFAULT_LIMIT = 3

DEFAULT_MODEL = "gpt-4o-mini"


# ============================================================
# Logging
# ============================================================

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


# ============================================================
# Image helpers
# ============================================================

def resolve_image_path(row, image_root: Path):
    candidates = []

    for col in [
        "softmax_image_path",
        "edl_image_path",
        "image_path",
    ]:
        if col in row and pd.notna(row[col]):
            candidates.append(Path(str(row[col])))

    for col in [
        "softmax_image_name",
        "edl_image_name",
        "image_name",
    ]:
        if col in row and pd.notna(row[col]):
            candidates.append(image_root / str(row[col]))

    for p in candidates:
        if p.exists():
            return p

    # Windows path in CSV may be relative with backslashes.
    for p in candidates:
        p2 = Path(str(p).replace("\\", "/"))
        if p2.exists():
            return p2

        p3 = image_root / p2.name
        if p3.exists():
            return p3

    return None


def image_to_data_url(path: Path, max_size=1024):
    img = Image.open(path).convert("RGB")

    w, h = img.size
    scale = min(1.0, max_size / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))

    from io import BytesIO
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)

    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


# ============================================================
# Row extraction
# ============================================================

def get_value(row, col, default=""):
    if col not in row:
        return default
    val = row[col]
    if pd.isna(val):
        return default
    return val


def safe_float(x, default=None):
    try:
        if x == "":
            return default
        return float(x)
    except Exception:
        return default


def confidence_band(conf):
    if conf is None:
        return "unknown"
    if conf < 0.35:
        return "low"
    if conf < 0.60:
        return "moderate"
    if conf < 0.80:
        return "high"
    return "very_high"


def build_structured_inputs(row):
    softmax = {
        "tactical_state": str(get_value(row, "softmax_tactical_state")),
        "confidence": safe_float(get_value(row, "softmax_confidence")),
        "report_control": str(get_value(row, "softmax_report_control")),
        "state_margin": safe_float(get_value(row, "softmax_state_margin")),
        "top5_state_probs": str(get_value(row, "softmax_top5_state_probs")),
        "evidence_level": str(get_value(row, "softmax_evidence_level")),
        "risk_level": str(get_value(row, "softmax_risk_level")),
    }

    edl = {
        "tactical_state": str(get_value(row, "edl_tactical_state")),
        "confidence": safe_float(get_value(row, "edl_confidence")),
        "uncertainty": safe_float(get_value(row, "edl_uncertainty")),
        "report_control": str(get_value(row, "edl_report_control")),
        "state_margin": safe_float(get_value(row, "edl_state_margin")),
        "top5_state_probs": str(get_value(row, "edl_top5_state_probs")),
        "top5_state_evidence": str(get_value(row, "edl_top5_state_evidence")),
        "evidence_strength": safe_float(get_value(row, "edl_evidence_strength")),
        "evidence_level": str(get_value(row, "edl_evidence_level")),
        "risk_level": str(get_value(row, "edl_risk_level")),
    }

    comparison = {
        "same_tactical_state": bool(get_value(row, "same_tactical_state")),
        "same_report_control": bool(get_value(row, "same_report_control")),
        "softmax_confidence_band": confidence_band(softmax["confidence"]),
        "edl_confidence_band": confidence_band(edl["confidence"]),
    }

    return softmax, edl, comparison


# ============================================================
# Arbitration for showcase label only
# ============================================================

def choose_showcase_type(softmax, edl, comparison):
    """
    This is not a new tactical decision.
    It only labels why this example is useful for explanation.
    """
    if not comparison["same_tactical_state"]:
        return "model_disagreement"

    if (
        softmax["tactical_state"] == edl["tactical_state"]
        and softmax["report_control"] != edl["report_control"]
    ):
        return "same_state_different_report_control"

    if softmax["confidence"] is not None and softmax["confidence"] < 0.35:
        return "low_confidence_softmax"

    return "matched_decision"


# ============================================================
# Prompt
# ============================================================

def build_prompt(row, softmax, edl, comparison, showcase_type):
    image_name = str(
        get_value(row, "softmax_image_name")
        or get_value(row, "edl_image_name")
        or get_value(row, "image_name")
    )

    prompt = f"""
You are writing a Korean explanation for a tactical AI demo.

Important constraints:
- Do NOT make a new tactical decision.
- Do NOT override Softmax or EDL outputs.
- Explain the already-produced Softmax and EDL results.
- Use the image only to describe visible context and ambiguity.
- Do not claim that an enemy, weapon, person, or vehicle is definitely present unless it is visually obvious.
- Prefer cautious wording such as "확인하기 어렵다", "가능성이 있다", "시각적 근거가 제한적이다".
- Softmax uncertainty and EDL uncertainty are not the same scale. Do not directly compare their absolute values.
- The core contrast must be clear:
  Softmax mainly reflects top-1 probability among classes.
  EDL reflects prediction plus evidential/uncertainty-aware caution.
- Make confidence levels explicit:
  around 0.2~0.3 = 낮은 확신도,
  around 0.4~0.6 = 중간 수준 확신도,
  around 0.8~0.9 = 높은 확신도.

Image name:
{image_name}

Showcase type:
{showcase_type}

Softmax result:
{json.dumps(softmax, ensure_ascii=False, indent=2)}

EDL result:
{json.dumps(edl, ensure_ascii=False, indent=2)}

Comparison:
{json.dumps(comparison, ensure_ascii=False, indent=2)}

Write JSON only, in Korean, with exactly these keys:
{{
  "visual_scene_description_ko": "...",
  "softmax_result_explanation_ko": "...",
  "edl_result_explanation_ko": "...",
  "core_difference_explanation_ko": "...",
  "why_this_example_is_useful_ko": "...",
  "operator_facing_summary_ko": "..."
}}

Desired style:
- visual_scene_description_ko: describe the image in detail first. Mention buildings, fences, terrain, visibility, occlusion, static structures, and lack/presence of clear cues if visible.
- softmax_result_explanation_ko: explain only Softmax output. Explicitly mention confidence number and what that confidence level means.
- edl_result_explanation_ko: explain only EDL output. Explicitly mention confidence and uncertainty, but do not compare uncertainty scale directly to softmax.
- core_difference_explanation_ko: naturally explain Softmax vs EDL difference using this example.
- why_this_example_is_useful_ko: explain why this row is a good demo example.
- operator_facing_summary_ko: short operational sentence, cautious and non-decisive.
"""
    return prompt.strip()


# ============================================================
# Fallback explanation
# ============================================================

def fallback_explanation(row, softmax, edl, comparison, showcase_type):
    image_name = str(
        get_value(row, "softmax_image_name")
        or get_value(row, "edl_image_name")
        or get_value(row, "image_name")
    )

    s_conf = softmax["confidence"]
    e_conf = edl["confidence"]
    e_unc = edl["uncertainty"]

    s_band_ko = {
        "low": "낮은 확신도",
        "moderate": "중간 수준 확신도",
        "high": "높은 확신도",
        "very_high": "매우 높은 확신도",
        "unknown": "확인 불가",
    }[confidence_band(s_conf)]

    e_band_ko = {
        "low": "낮은 확신도",
        "moderate": "중간 수준 확신도",
        "high": "높은 확신도",
        "very_high": "매우 높은 확신도",
        "unknown": "확인 불가",
    }[confidence_band(e_conf)]

    if showcase_type == "model_disagreement":
        useful = (
            "이 예시는 같은 이미지에 대해 Softmax와 EDL이 서로 다른 tactical_state를 출력하기 때문에, "
            "단일 모델의 top-1 판단만으로 작전 결정을 내리기 어렵다는 점을 보여준다."
        )
    elif showcase_type == "same_state_different_report_control":
        useful = (
            "이 예시는 두 모델이 같은 tactical_state를 선택하더라도, report_control이 달라질 수 있음을 보여준다. "
            "즉 분류 결과와 보고 의사결정은 분리해서 해석해야 한다."
        )
    else:
        useful = (
            "이 예시는 confidence 수준을 통해 모델 판단이 확정적 판단인지, 추가 검토가 필요한 판단인지 설명하기에 적합하다."
        )

    return {
        "visual_scene_description_ko": (
            f"{image_name} 이미지는 전장 스캔 프레임으로, 구조물과 지형이 함께 보이는 장면이다. "
            "제공된 이미지 기준으로는 명확한 인원, 무기, 또는 적대 행위를 단정하기 어렵고, "
            "시각적 단서가 제한적일 수 있으므로 모델 출력의 확신도와 보고 제어를 함께 해석해야 한다."
        ),
        "softmax_result_explanation_ko": (
            f"Softmax는 {softmax['tactical_state']}를 top-1 상태로 예측했고, "
            f"confidence는 {s_conf:.3f}로 {s_band_ko}에 해당한다. "
            f"이는 Softmax가 여러 후보 중 해당 클래스를 가장 높게 보았다는 뜻이지, "
            f"그 판단을 확정 보고할 만큼 충분히 강하다는 뜻은 아니다. "
            f"Softmax report_control은 {softmax['report_control']}이다."
        ),
        "edl_result_explanation_ko": (
            f"EDL은 {edl['tactical_state']}를 예측했고, confidence는 {e_conf:.3f}로 {e_band_ko}에 해당한다. "
            f"또한 EDL은 evidential uncertainty={e_unc:.3f}를 함께 제공한다. "
            f"이 uncertainty는 Softmax의 1-confidence와 직접 같은 척도가 아니며, "
            f"EDL 판단의 증거 기반 보수성을 해석하는 보조 신호로 보는 것이 적절하다. "
            f"EDL report_control은 {edl['report_control']}이다."
        ),
        "core_difference_explanation_ko": (
            "이 예시에서 Softmax는 주로 top-1 class probability에 기반해 가장 가능성이 높은 tactical_state를 제시한다. "
            "반면 EDL은 tactical_state와 함께 evidence 및 uncertainty 신호를 제공하여, "
            "그 예측을 실제 보고로 올릴 만큼 충분한 근거가 있는지까지 더 보수적으로 해석할 수 있게 한다."
        ),
        "why_this_example_is_useful_ko": useful,
        "operator_facing_summary_ko": (
            "현재 프레임은 모델 확신도와 증거 수준을 함께 고려해 해석해야 하며, "
            "불확실하거나 모델 간 차이가 있는 경우 추가 정찰 중심의 보수적 운용이 적절하다."
        ),
    }


# ============================================================
# OpenAI call
# ============================================================

def call_llm_with_image(client, model, image_data_url, prompt):
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": prompt,
                    },
                    {
                        "type": "input_image",
                        "image_url": image_data_url,
                    },
                ],
            }
        ],
        max_output_tokens=900,
    )

    text = response.output_text.strip()

    # Extract JSON if the model wraps it accidentally.
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        text = m.group(0)

    return json.loads(text)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare_csv", type=str, default=str(DEFAULT_COMPARE_CSV))
    parser.add_argument("--image_root", type=str, default=str(DEFAULT_IMAGE_ROOT))
    parser.add_argument("--out_csv", type=str, default=str(DEFAULT_OUT_CSV))
    parser.add_argument("--out_jsonl", type=str, default=str(DEFAULT_OUT_JSONL))
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--fallback_only", action="store_true")
    args = parser.parse_args()

    compare_csv = Path(args.compare_csv)
    image_root = Path(args.image_root)
    out_csv = Path(args.out_csv)
    out_jsonl = Path(args.out_jsonl)

    log("=" * 90)
    log("SOFTMAX/EDL SHOWCASE LLM EXPLANATION STARTED")
    log(f"COMPARE_CSV={compare_csv.resolve()}")
    log(f"IMAGE_ROOT={image_root.resolve()}")
    log(f"OUT_CSV={out_csv.resolve()}")
    log(f"LIMIT={args.limit}")
    log(f"FALLBACK_ONLY={args.fallback_only}")

    if not compare_csv.exists():
        raise FileNotFoundError(f"compare_csv not found: {compare_csv}")

    if not image_root.exists():
        raise FileNotFoundError(f"image_root not found: {image_root}")

    df = pd.read_csv(compare_csv)

    if args.limit and args.limit > 0:
        df = df.head(args.limit).copy()

    client = None
    if not args.fallback_only:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is not set. "
                "Use --fallback_only to run without API."
            )
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    if out_jsonl.exists():
        out_jsonl.unlink()

    for idx, row in df.iterrows():
        image_path = resolve_image_path(row, image_root)

        if image_path is None:
            log(f"[WARN] image not found for row={idx}")
            continue

        softmax, edl, comparison = build_structured_inputs(row)
        showcase_type = choose_showcase_type(softmax, edl, comparison)

        if args.fallback_only:
            explanation = fallback_explanation(row, softmax, edl, comparison, showcase_type)
        else:
            image_data_url = image_to_data_url(image_path)
            prompt = build_prompt(row, softmax, edl, comparison, showcase_type)

            try:
                explanation = call_llm_with_image(
                    client=client,
                    model=args.model,
                    image_data_url=image_data_url,
                    prompt=prompt,
                )
            except Exception as e:
                log(f"[WARN] LLM failed row={idx}: {repr(e)}")
                explanation = fallback_explanation(row, softmax, edl, comparison, showcase_type)

        out_row = {
            "row_index": idx,
            "image_name": image_path.name,
            "image_path_resolved": str(image_path),
            "input_mode": get_value(row, "softmax_input_mode", ""),

            "softmax_tactical_state": softmax["tactical_state"],
            "softmax_confidence": softmax["confidence"],
            "softmax_confidence_band": confidence_band(softmax["confidence"]),
            "softmax_report_control": softmax["report_control"],

            "edl_tactical_state": edl["tactical_state"],
            "edl_confidence": edl["confidence"],
            "edl_confidence_band": confidence_band(edl["confidence"]),
            "edl_uncertainty": edl["uncertainty"],
            "edl_report_control": edl["report_control"],

            "same_tactical_state": comparison["same_tactical_state"],
            "same_report_control": comparison["same_report_control"],
            "showcase_type": showcase_type,

            **explanation,
        }

        rows.append(out_row)

        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")

        log(
            f"[{len(rows)}/{len(df)}] image={image_path.name} "
            f"showcase={showcase_type} "
            f"soft={softmax['tactical_state']}({softmax['confidence']:.3f}) "
            f"edl={edl['tactical_state']}({edl['confidence']:.3f})"
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    log("=" * 90)
    log("SOFTMAX/EDL SHOWCASE LLM EXPLANATION FINISHED")
    log(f"OUT_CSV={out_csv.resolve()}")
    log(f"OUT_JSONL={out_jsonl.resolve()}")
    log(f"ROWS={len(out_df)}")


if __name__ == "__main__":
    main()