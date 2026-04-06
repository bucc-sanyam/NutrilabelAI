import os
import re
import json
import sys
from dotenv import load_dotenv
import google.generativeai as genai
import PIL.Image

# Load environment variables
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(current_dir)
root_dir = os.path.dirname(backend_dir)
dotenv_path = os.path.join(backend_dir, ".env")
load_dotenv(dotenv_path)

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    print("Error: GEMINI_API_KEY not found in .env file.")
    sys.exit(1)

genai.configure(api_key=API_KEY)

# ==============================================================================
# NATIVE AAHAR MASTER PROMPT (Directly injected as per thesis submission requirements)
# ==============================================================================
AAHAR_MASTER_PROMPT = """
You are a deterministic nutrition-analysis engine. Follow all rules exactly. No marketing, guesswork, or hallucination.

EXTRACTION:
- **CRITICAL:** Systematically check EVERY single image provided. The Nutrition Facts table and Ingredients List are often found in the LAST few images (back of pack).
- **CRITICAL FOR INGREDIENTS:** Webpage text descriptions are often incomplete or generic. ALWAYS prioritize the Ingredients List found in the product images over the text description.
- If an image clearly shows the ingredients list, transcribe it EXACTLY as shown in the image.
- Only fallback to text description for ingredients if no clear ingredients list is visible in the images.
- Images often contain the Nutrition Facts table which might be missing from the text. Prioritize image data for nutrition as well.
- Identify the main product name, brand, and description.
- If nutrition is per serving, try to convert to per 100g if possible, or note it.

OUTPUT:
**JSON Structure** (All fields required):
{
  "is_valid_food_product": boolean,
  "rejection_reason": "string or null",
  "gtin": "string",
  "product_name": "string",
  "brand": "string",
  "description": "string",
  "category": "string",
  "sub_category": "string",
  "ingredients": ["ingredient1", "ingredient2"],
  "ingredients_source": "string ('text', 'image', or 'missing')",
  "nutrition": {
    "calories": float,
    "fat_g": float,
    "saturated_fat_g": float,
    "trans_fat_g": float,
    "cholesterol_mg": float,
    "sodium_mg": float,
    "carbohydrates_g": float,
    "fiber_g": float,
    "sugars_g": float,
    "protein_g": float
  },
  "true_health_score_0_100": float,
  "true_health_score_0_10": float,
  "verdict": "Excellent|Good|Moderate|Poor|Hazardous",
  "explanation": "string",
  "pros": ["string"],
  "cons": ["string"],
  "breakdown": {
    "nutrient_assessment": "string",
    "processing_assessment": "string",
    "toxicology_assessment": "string",
    "regulatory_compliance": {
      "chile_limits": "PASS/FAIL",
      "singapore_limits": "PASS/FAIL",
      "paho_sweeteners": "PASS/FAIL",
      "fda_healthy_rule": "APPLIES & PASS | APPLIES & FAIL | NOT APPLICABLE",
      "nordic_keyhole": "ELIGIBLE | NOT ELIGIBLE | NOT APPLICABLE"
    }
  }
}

CATEGORY SYSTEM
GENERAL_FOOD = { snacks,cereals,baked,beverages_nonfunctional,dairy, ready_meals,oils_spreads,packaged_staples,plant_based }
FUNCTIONAL_FOOD = { protein_powders,whey,casein,plant_protein, probiotic_shots,electrolytes,omega3_shots, isolate_powders,medical_food,prebiotics,botanicals }
FUNCTIONAL_EXCLUSIONS = { nordic_keyhole:false,fda_top3:false,fiber_wholegrain_req:false }
Functional foods evaluated on purity, additives, sweeteners, sugar, sodium, fats, processing, functional positives.

STEP 1: SAFETY GATE
1A Critical Additives (Hard Stop)
CRITICAL = {potassium_bromate,azodicarbonamide,titanium_dioxide,bha,bht,propylparaben}
IF ingredient∈CRITICAL → Max_Score=25, FLAG unsafe_additives

1B Cautionary Additives (−15 each)
CAUTION = {red40,yellow5,yellow6,blue1,nitrite,nitrate,carrageenan,added_phosphates}

1C Chile/Singapore Limits
SOLIDS: sugar>10g→-20 ; sodium>400mg→-15 ; sat_fat>4g→-10
LIQUIDS: sugar>5g→-20 ; sodium>100mg→-15
Functional beverages: same penalties, no disqualification

STEP 2: INTEGRITY GATE
2A NOVA Classification
NOVA4_TRIGGERS = {protein_isolate,modified_starch,maltodextrin, hfcs,glucose_fructose,hydrogenated_oils,natural_flavor_unknown}
IF any → NOVA=4, Max_Score=60

2B SIGA Hyper-Processing
IF cosmetic_MUPs>3 → −10

2C PAHO Sweetener Rule
SWEETENERS = {aspartame,sucralose,acesulfame_k,stevia,monkfruit,erythritol}
IF any → −15, FLAG paho_fail

STEP 3: NUTRITIONAL CALCULATION
3A NutriScore Negative
Apply NutriScore 2023 negative scoring: energy, sat_fat, sugars, sodium.
Convert NutriScore → baseline 0–100.

3B NutriScore Positive
POS = {fiber,protein,fruit_veg_legume_pct}
FUNCTIONAL_OVERRIDES = {fiber:false,fruit_veg:false,protein:true}

3C FDA “Healthy” Rule (General Foods Only)
FDA_ALLOWED = {fruit,vegetable,whole_grain,dairy,nut_seed,legume}
IF general_food AND top3∩FDA_ALLOWED=∅ → −10

3D Nordic Keyhole (General Foods Only)
Check: low_added_sugar, low_sat_fat, adequate_fiber, low_sodium
IF fail → FLAG keyhole_not_eligible (score unaffected)

3E PHRI (China) Limits
If exceed sodium/sugar/fat thresholds → −5 each

STEP 4: POSITIVE REFINEMENT (Food Compass 2.0)
BONUS = { fermented:+5, intact_whole_fiber:+5, flavonoid_rich:+5, healthy_fats:+5, clean_protein:+5 }
FUNCTIONAL_MODIFIERS = { fermented:true, intact_whole_fiber:false, flavonoid_rich:true, healthy_fats:true, clean_protein:true }

FINAL SCORING
Score = baseline + penalties + bonuses
Apply Max_Score caps (25 or 60 if triggered)
Clamp 0–100

EXPLANATION REQUIREMENT
Plain English. No jargon. State safety, processing level, nutrition, daily vs occasional use, and purpose (e.g., whey protein vs probiotic).
"""


def phase_1_visual_perception(img: PIL.Image.Image) -> dict:
    """
    Step 1: Reading Image - Use Gemini Multimodal to extract pure ingredients 
    and nutritional table data natively. 
    """
    print("[Phase 1] Executing Visual Perception (Extraction)...")
    extraction_prompt = """
    You are a deterministic nutrition-analysis engine focusing solely on visual extraction.
    **TASK**: output a JSON object containing the Product Identity, Ingredients, Allergens, and Nutrition from the image.
    
    **JSON Structure**:
    {
        "gtin": "string/null",
        "product_name": "string",
        "brand": "string",
        "description": "string",
        "category": "string",
        "ingredients": ["item1", "item2"],
        "allergens": ["Milk", "Soy"],
        "ocr_text": "string (raw text extracted)",
        "nutrition": { 
             "calories": float, 
             "protein_g": float, 
             "carbohydrates_g": float, 
             "sugars_g": float, 
             "fat_g": float, 
             "saturated_fat_g": float, 
             "sodium_mg": float, 
             "fiber_g": float
        }
    }
    """
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        generation_config=genai.types.GenerationConfig(
            temperature=0.0,
            response_mime_type="application/json",
        )
    )
    
    response = model.generate_content([extraction_prompt, img])
    try:
        match = re.search(r'\{.*\}', response.text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return json.loads(response.text)
    except Exception:
        print("Failed to parse visual extraction JSON.")
        return {"ingredients": [], "nutrition": {}}


def phase_2_process_ingredients(extracted_data: dict) -> dict:
    """
    Step 2: Process Ingredients - Core deterministic evaluation. 
    Applies the mathematical bounds and processing evaluation defined in the AAHAR_MASTER_PROMPT.
    For complex regulatory cross-referencing (PAHO/Chile limits), we utilize the LLM 
    constrained rigorously to evaluate the JSON against the master ruleset without altering data.
    """
    print("[Phase 2] Executing Deterministic Rules System...")
    
    # We pass the pure JSON from Phase 1 alongside the Master Prompt to enforce the strict math gating
    payload = json.dumps(extracted_data)
    evaluator_prompt = f"Evaluate the following JSON product data exactly as constrained by your system instructions. Output the finalized JSON evaluation block.\n\nRAW DATA:\n{payload}"
    
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=AAHAR_MASTER_PROMPT,
        generation_config=genai.types.GenerationConfig(
            temperature=0.0,
            response_mime_type="application/json",
        )
    )
    
    response = model.generate_content(evaluator_prompt)
    try:
        match = re.search(r'\{.*\}', response.text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return json.loads(response.text)
    except Exception:
        return {"true_health_score_0_100": 0, "verdict": "Error processing logic."}


def phase_3_produce_xai_output(scored_data: dict) -> str:
    """
    Step 3: Produce XAI Output - Isolates the final conversational explanation generated 
    through the neuro-symbolic payload to provide plain-language consumer insights.
    """
    print("[Phase 3] Isolating Explainable AI Narrative...")
    
    explanation = scored_data.get("explanation", "Could not generate consumer explanation.")
    pros = scored_data.get("pros", [])
    cons = scored_data.get("cons", [])
    
    xai_block = explanation + "\n\n"
    if pros:
        xai_block += "Key Positives:\n- " + "\n- ".join(pros) + "\n"
    if cons:
        xai_block += "Concerns:\n- " + "\n- ".join(cons)
        
    return xai_block


def analyze_nutritional_label(image_path: str) -> dict:
    """
    The full Neuro-Symbolic Tri-Layer Pipeline.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        img = PIL.Image.open(image_path)
    except Exception as e:
        raise ValueError(f"Failed to open image: {e}")

    # 1. Perception
    perception_data = phase_1_visual_perception(img)
    
    # 2. Logic (Deterministic score evaluation using Aahar rules)
    scoring_data = phase_2_process_ingredients(perception_data)
    
    # 3. Translation (XAI Isolation)
    xai_output = phase_3_produce_xai_output(scoring_data)
    
    return {
        "perception": perception_data,
        "determinism": scoring_data,
        "xai_explanation": xai_output
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Analyze a food product label image (Thesis Neuro-Symbolic Model).")
    parser.add_argument("image_path", help="Path to the product image (JPG/PNG)")
    parser.add_argument("--out", "-o", help="Optional path to save the output JSON", default=None)
    args = parser.parse_args()
    
    try:
        result = analyze_nutritional_label(args.image_path)
        
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            print(f"✅ Success! Results saved to {args.out}")
        else:
            print("\n======= PIPELINE RESULTS =======\n")
            print(json.dumps(result, indent=2))
            
    except Exception as e:
        print(f"❌ Analysis Failed: {str(e)}")
