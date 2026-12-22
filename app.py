"""
🍕 Food Calorie Estimator — Gradio App
=======================================

A two-stage AI pipeline:
  1. CLIP (zero-shot vision)  → identify the food in the photo
  2. Linear Regression model  → predict calories from nutrition values

Why CLIP instead of a fixed classifier (e.g. Food-101)?
  CLIP can recognize ANY food we describe in plain English, with no
  retraining. We give it ~230 curated food prompts, encode them once,
  cache the embeddings on disk, and from then on every photo is just
  one image-encode + a dot product.

Pipeline at inference time:
  photo  ─► CLIP image encoder ─► 512-d image vector
                                    │
                       (cosine similarity vs cached text vectors)
                                    │
                              ┌─────┴─────┐
                              ▼           ▼
                        food label   →   USDA row (nutrition values)
                                              │
                                              ▼
                                  StandardScaler → Linear Regression
                                              │
                                              ▼
                                       Calories prediction
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from foods_catalog import FOODS_CATALOG, get_clip_prompts, get_display_names

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
#  Paths & constants
# ─────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
MODEL_PATH  = BASE_DIR / "models" / "best_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
INFO_PATH   = BASE_DIR / "models" / "model_info.json"
CSV_PATH    = BASE_DIR / "data" / "processed" / "nutrition_clean.csv"
CACHE_PATH  = BASE_DIR / "models" / "clip_text_embeddings.npy"
CACHE_KEY_PATH = CACHE_PATH.with_suffix(".key")

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"  # ~150 MB, free-tier friendly

FEATURES = [
    "protein", "fat", "carbohydrate", "fiber", "sugars", "sodium",
    "saturated_fatty_acids", "monounsaturated_fatty_acids",
    "polyunsaturated_fatty_acids",
]

# ─────────────────────────────────────────────────────────────
#  Load ML artifacts
# ─────────────────────────────────────────────────────────────
print("📦 Loading ML model + scaler …")
ml_model  = joblib.load(MODEL_PATH)
scaler    = joblib.load(SCALER_PATH)
with open(INFO_PATH) as f:
    model_info = json.load(f)

print("📊 Loading USDA dataset …")
df_foods = pd.read_csv(CSV_PATH)
df_foods["name_lower"] = df_foods["name"].str.lower()
available_features = [f for f in FEATURES if f in df_foods.columns]

# ─────────────────────────────────────────────────────────────
#  Load CLIP (downloads weights from Hugging Face on first run)
# ─────────────────────────────────────────────────────────────
print(f"🤖 Loading CLIP model ({CLIP_MODEL_ID}) …")
device      = "cuda" if torch.cuda.is_available() else "cpu"
clip_model  = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device).eval()
clip_proc   = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)

# ─────────────────────────────────────────────────────────────
#  Encode catalog text (once, then cache to disk)
#  ‑ shape: (N_foods, 512)
# ─────────────────────────────────────────────────────────────
def _encode_text(prompts: list[str]) -> torch.Tensor:
    """Run prompts through the text tower + projection, return L2-normed (N, 512)."""
    inputs = clip_proc(text=prompts, return_tensors="pt",
                       padding=True, truncation=True).to(device)
    out      = clip_model.text_model(**inputs).pooler_output         # (N, 512)
    out      = clip_model.text_projection(out)                       # (N, 512)
    return out / out.norm(dim=-1, keepdim=True)


def _encode_image(pil_image: Image.Image) -> torch.Tensor:
    """Run image through the vision tower + projection, return L2-normed (1, 512)."""
    inputs = clip_proc(images=[pil_image], return_tensors="pt").to(device)
    out      = clip_model.vision_model(**inputs).pooler_output       # (1, 512)
    out      = clip_model.visual_projection(out)                     # (1, 512)
    return out / out.norm(dim=-1, keepdim=True)


def build_text_embeddings() -> np.ndarray:
    with torch.no_grad():
        return _encode_text(get_clip_prompts()).cpu().numpy()


def _catalog_key() -> str:
    """Fingerprint of the model + every prompt, so any catalog edit rebuilds the cache."""
    blob = CLIP_MODEL_ID + "\n" + "\n".join(get_clip_prompts())
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_or_build_text_embeddings() -> np.ndarray:
    key = _catalog_key()
    if CACHE_PATH.exists() and CACHE_KEY_PATH.exists() and CACHE_KEY_PATH.read_text().strip() == key:
        print(f"✅ Loading cached text embeddings → {CACHE_PATH.name}")
        return np.load(CACHE_PATH)
    print("🔨 Computing text embeddings (catalog new or changed) …")
    emb = build_text_embeddings()
    try:
        np.save(CACHE_PATH, emb)
        CACHE_KEY_PATH.write_text(key)
        print(f"💾 Cached → {CACHE_PATH.name}")
    except OSError as exc:  # read-only filesystem on some hosts: keep going in memory
        print(f"⚠️  Could not write cache ({exc}); using in-memory embeddings")
    return emb


text_embeddings = load_or_build_text_embeddings()

print(f"🚀 Ready! catalog={len(FOODS_CATALOG)} foods | features={len(available_features)}")


# ─────────────────────────────────────────────────────────────
#  Step 1 — Identify the food in the image (CLIP zero-shot)
# ─────────────────────────────────────────────────────────────
def classify_image(pil_image: Image.Image, top_k: int = 5):
    """Return list of (catalog_index, similarity, display_name) sorted by score."""
    with torch.no_grad():
        image_vec = _encode_image(pil_image).cpu().numpy()[0]   # (512,)

    sims  = text_embeddings @ image_vec                          # (N,)
    order = np.argsort(-sims)[:top_k]
    names = get_display_names()
    return [(int(i), float(sims[i]), names[i]) for i in order]


# ─────────────────────────────────────────────────────────────
#  Step 2 — Find the best USDA row for an identified food
#
#  USDA names look like   "Apples, raw"   or   "Pasta, cooked, whole-wheat".
#  A naive `contains` match returns junk first ("Vinegar, red wine" for
#  "wine"), so we score every candidate and pick the most plausible one.
# ─────────────────────────────────────────────────────────────
_BAD_QUALIFIERS = (
    "flour", "oil,", "extract", "powder", "dry mix", "unprepared",
    "concentrate", "syrup", "paste", "snacks,", "candies,", "frosting",
    "pie filling", "vinegar", "babyfood", "infant formula", "seed",
    "shortening", "fat,", "sauce,", "spread", "topping",
)
_GOOD_QUALIFIERS = ("raw", "cooked", "fresh", "boiled", "roasted", "grilled")


def _score_row(name: str, query: str) -> float:
    n, q = name.lower(), query.lower()
    parts    = [p.strip() for p in n.split(",")]
    q_first  = q.split(",")[0].strip()

    score = 0.0
    if parts[0] == q_first:                       # query IS the food category → best
        score += 14
    elif n.startswith(q_first + ","):             # category match without comma yet
        score += 12
    elif n.startswith(q_first + " "):             # category as first word
        score += 10
    elif n.startswith(q):                         # generic prefix
        score += 6
    else:
        score += 2                                # plain contains (last resort)

    for bad in _BAD_QUALIFIERS:
        if bad in n:
            score -= 6

    for good in _GOOD_QUALIFIERS:
        if good in parts:
            score += 3
            break

    score -= 0.4 * len(parts)                     # prefer simpler names
    return score


def find_usda_row(catalog_index: int):
    """Score every candidate row; return the best match or None."""
    for term in FOODS_CATALOG[catalog_index][2]:
        candidates = df_foods[
            df_foods["name_lower"].str.contains(term.lower(), na=False, regex=False)
        ]
        if len(candidates) == 0:
            continue
        scores      = candidates["name"].map(lambda n: _score_row(n, term))
        best_idx    = scores.idxmax()
        return df_foods.loc[best_idx], term
    return None, None


# ─────────────────────────────────────────────────────────────
#  Step 3 — Run the trained ML model on the food's nutrition
#           ⚠️  CRITICAL: scale inputs before predicting!
#           Linear Regression was trained on StandardScaler-ed data.
# ─────────────────────────────────────────────────────────────
def predict_calories_from_row(row) -> float:
    raw    = np.array([float(row.get(f, 0) or 0) for f in available_features])
    scaled = scaler.transform(raw.reshape(1, -1))
    pred   = ml_model.predict(scaled)[0]
    return max(0.0, float(pred))


# ─────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────
def calorie_level(cal: float) -> tuple[str, str]:
    """(emoji_label, description) based on calories per 100 g."""
    if cal < 100:   return "🟢", "Low calorie"
    if cal < 200:   return "🟡", "Moderate"
    if cal < 350:   return "🟠", "High calorie"
    return                "🔴", "Very high calorie"


def build_result_markdown(*, image_idx, image_score, top_predictions,
                          usda_row, search_term, calories):
    name      = FOODS_CATALOG[image_idx][1]
    confidence = max(0.0, min(1.0, image_score))   # cosine ∈ [-1, 1]; clamp

    p   = float(usda_row.get("protein", 0) or 0)
    f   = float(usda_row.get("fat", 0) or 0)
    c   = float(usda_row.get("carbohydrate", 0) or 0)
    fb  = float(usda_row.get("fiber", 0) or 0)
    s   = float(usda_row.get("sugars", 0) or 0)
    na  = float(usda_row.get("sodium", 0) or 0)

    emoji, level_text = calorie_level(calories)

    # alternative top-3 from CLIP (excluding the chosen one)
    alts = [pred for pred in top_predictions if pred[0] != image_idx][:3]
    alt_lines = "\n".join(
        f"{i}. **{n}** &nbsp;·&nbsp; similarity {sc:.3f}"
        for i, (_, sc, n) in enumerate(alts, 1)
    ) or "*(no alternatives)*"

    return f"""
## 🍽️ {name}

**Identified by:** CLIP zero-shot vision &nbsp;·&nbsp; **Similarity:** `{image_score:.3f}`
**USDA match:** *{usda_row['name']}* (searched “{search_term}”)

---

### {emoji} {level_text}
# `{calories:.1f}` kcal &nbsp;<sub>per 100 g</sub>

---

### 📊 Nutritional breakdown (per 100 g)

| Nutrient            | Amount |
|---------------------|--------|
| 🥩  Protein          | **{p:.1f} g** |
| 🧈  Fat              | **{f:.1f} g** |
| 🍞  Carbohydrate     | **{c:.1f} g** |
| 🌾  Fiber            | **{fb:.1f} g** |
| 🍬  Sugars           | **{s:.1f} g** |
| 🧂  Sodium           | **{na:.0f} mg** |

### 🧮 Where the calories come from

| Macro    | Grams × kcal/g | Calories |
|----------|----------------|----------|
| Protein  | {p:.1f} × 4     | **{p*4:.0f}** kcal |
| Fat      | {f:.1f} × 9     | **{f*9:.0f}** kcal |
| Carbs    | {c:.1f} × 4     | **{c*4:.0f}** kcal |
| **ML model prediction** |     | **{calories:.1f}** kcal |

---

### 🤖 Other things this could be

{alt_lines}

---

<sub>**Vision:** {CLIP_MODEL_ID} &nbsp;·&nbsp;
**Calorie predictor:** {model_info['best_model']} &nbsp;·&nbsp;
**R² = {model_info['r2_score']:.4f}** &nbsp;·&nbsp;
**MAE = {model_info['mae']:.2f} kcal**</sub>
"""


# ─────────────────────────────────────────────────────────────
#  Main inference function called by the Gradio button
# ─────────────────────────────────────────────────────────────
def analyze_food(image):
    if image is None:
        return "## ⚠️ Please upload a food photo first."

    pil_img         = Image.fromarray(image).convert("RGB")
    top_predictions = classify_image(pil_img, top_k=5)

    # Walk the top predictions until we find one matched in USDA
    chosen = None
    for idx, score, name in top_predictions:
        row, term = find_usda_row(idx)
        if row is not None:
            chosen = (idx, score, name, row, term)
            break

    if chosen is None:
        previews = "\n".join(
            f"- **{n}** &nbsp;·&nbsp; sim `{s:.3f}`"
            for _, s, n in top_predictions
        )
        return (
            "## ❓ Couldn't match the food to our nutrition database\n\n"
            f"**CLIP top guesses:**\n{previews}\n\n"
            "Try a clearer photo or a more common food (pizza, sushi, "
            "salad, fruit, sandwich, …)."
        )

    idx, score, name, row, term = chosen
    if score < 0.20:
        # CLIP can match anything — refuse if confidence is very low
        return (
            f"## ⚠️ Low confidence ({score:.3f})\n\n"
            f"Best guess was **{name}**, but I'm not sure this is food. "
            "Please upload a clearer photo of a single dish."
        )

    calories = predict_calories_from_row(row)
    return build_result_markdown(
        image_idx       = idx,
        image_score     = score,
        top_predictions = top_predictions,
        usda_row        = row,
        search_term     = term,
        calories        = calories,
    )


# ─────────────────────────────────────────────────────────────
#  Gradio UI
# ─────────────────────────────────────────────────────────────
INTRO_MD = """
# 🍕 Food Calorie Estimator
### 📸 Snap a food photo → 🤖 AI identifies it → 🧮 ML model predicts calories

Built on **two AI models working together**:
1. **CLIP** *(OpenAI)* — zero-shot vision, recognizes ~230 common foods
2. **Linear Regression** *(scikit-learn)* — trained on **8,789** USDA foods,
   reaches **R² = 0.9947 / MAE = 6.42 kcal**
"""

ABOUT_MD = """
### 🧪 How it works

**Stage 1 — Vision (CLIP zero-shot)**
We embed your photo into a 512-d vector using OpenAI's CLIP, then compute
cosine similarity against the cached embeddings of ~230 food prompts.
The highest-scoring food becomes our hypothesis.

**Stage 2 — Calories (Linear Regression)**
We look up the matching USDA entry, scale its 9 macronutrients with the same
`StandardScaler` we trained with, and feed it to our Linear Regression model.

### 📚 ML pipeline (per the NTI Creativa task)
- `01_data_acquisition.ipynb` — USDA dataset from Kaggle
- `02_preprocessing_eda.ipynb` — clean + visualize
- `03_model_training.ipynb`   — 4 models, 5-fold CV, GridSearch
- `04_evaluation_results.ipynb` — feature importance, residuals, recommendation
"""

with gr.Blocks(
    title = "🍕 Food Calorie Estimator",
    theme = gr.themes.Soft(primary_hue="orange", secondary_hue="amber"),
    css   = """
        .gradio-container {max-width: 1200px !important; margin: auto;}
        #intro h1 {margin-bottom: 0;}
        #result-box {min-height: 400px;}
    """,
) as demo:

    gr.Markdown(INTRO_MD, elem_id="intro")

    with gr.Row():
        # ── LEFT: image input ──────────────────────────
        with gr.Column(scale=1):
            image_input = gr.Image(
                label  = "📸 Upload a food photo",
                type   = "numpy",
                height = 380,
                sources= ["upload", "clipboard", "webcam"],
            )
            with gr.Row():
                analyze_btn = gr.Button("🔍 Analyze food", variant="primary", size="lg", scale=3)
                clear_btn   = gr.Button("🗑️ Clear",                       size="lg", scale=1)

            gr.Markdown(
                "**💡 Tip:** works best on a clear photo of a single dish."
            )

            with gr.Accordion("📚 How it works", open=False):
                gr.Markdown(ABOUT_MD)

        # ── RIGHT: result ──────────────────────────────
        with gr.Column(scale=1):
            output = gr.Markdown(
                value      = "*Upload a photo and click **Analyze food** ↑*",
                elem_id    = "result-box",
            )

    # Footer
    gr.Markdown(
        """
        ---
        **🗃️ Data:** USDA FoodData Central (8,789 foods)&nbsp; · &nbsp;
        **🤖 Vision:** openai/clip-vit-base-patch32 &nbsp; · &nbsp;
        **📈 Calorie model:** Linear Regression — R²=0.9947, MAE=6.42 kcal &nbsp; · &nbsp;
        Built by **Abdulkader Tamer** for **NTI Creativa 2025**
        """
    )

    # ── Wiring ─────────────────────────────────────────
    analyze_btn.click(fn=analyze_food, inputs=[image_input], outputs=[output],
                      show_progress="full")
    image_input.change(fn=analyze_food, inputs=[image_input], outputs=[output],
                       show_progress="full")
    clear_btn.click(
        fn=lambda: (None, "*Upload a photo and click **Analyze food** ↑*"),
        outputs=[image_input, output],
    )


if __name__ == "__main__":
    demo.launch()
