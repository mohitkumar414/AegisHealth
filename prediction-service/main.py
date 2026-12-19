from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
import os
import json
import re
import time
from dotenv import load_dotenv

try:
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types
except Exception:
    genai_errors = None
    genai_types = None

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite",)
GEMINI_MAX_RETRIES_PER_MODEL = 2
GEMINI_BACKOFF_BASE_SECONDS = 0.5

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r"(?i)([?&](?:key|api_key|token|access_token)=)[^&\s'\"]+"),
    re.compile(r"(?i)((?:authorization|x-goog-api-key)\s*[:=]\s*)[^\s,;'\"]+"),
)

def _build_network_error_types() -> tuple:
    err_types = [TimeoutError, ConnectionError]
    for mod_name, attr_name in (
        ("httpx2", "HTTPError"),
        ("httpx", "HTTPError"),
        ("requests.exceptions", "RequestException"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[attr_name])
            exc_cls = getattr(mod, attr_name, None)
            if isinstance(exc_cls, type) and issubclass(exc_cls, BaseException):
                err_types.append(exc_cls)
        except Exception:
            pass
    return tuple(err_types)

_NETWORK_ERROR_TYPES = _build_network_error_types()

def _load_local_env():
    """Load root .env only for local development, resolved relative to main.py."""
    if os.environ.get("RENDER"):
        return
    root_env_path = Path(__file__).resolve().parent.parent / ".env"
    if root_env_path.is_file():
        load_dotenv(dotenv_path=root_env_path, override=False)

_load_local_env()

# Initialize FastAPI App
app = FastAPI(
    title="AegisHealthAI AI Prediction Service",
    description="FastAPI AI microservice leveraging keyword-based clinical retrieval and Gemini API."
)

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Gemini configure
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
gemini_client = None

def _get_gemini_models() -> List[str]:
    """Return ordered, deduplicated Gemini models from environment config with stable defaults."""
    primary = (os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    raw_fallbacks = os.environ.get("GEMINI_FALLBACK_MODELS")
    if raw_fallbacks is None:
        fallbacks = list(DEFAULT_GEMINI_FALLBACK_MODELS)
    else:
        fallbacks = [m.strip() for m in raw_fallbacks.split(",") if m.strip()]

    models: List[str] = []
    for model_name in [primary, *fallbacks]:
        if model_name and model_name not in models:
            models.append(model_name)
    return models

def _sanitize_error_message(message: Optional[str], max_length: int = 300) -> str:
    """Redact secrets, keys, and headers and clamp length before logging."""
    if not message:
        return "No provider message."
    sanitized = str(message)
    for env_var in ("GEMINI_API_KEY", "OPENAI_API_KEY", "DATABASE_URL"):
        secret_val = os.environ.get(env_var)
        if secret_val:
            sanitized = sanitized.replace(secret_val, "[REDACTED]")
    for key_val in (GEMINI_API_KEY, OPENAI_API_KEY):
        if key_val:
            sanitized = sanitized.replace(key_val, "[REDACTED]")
    sanitized = _SECRET_PATTERNS[0].sub("[REDACTED_KEY]", sanitized)
    sanitized = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]", sanitized)
    sanitized = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", sanitized)
    sanitized = _SECRET_PATTERNS[3].sub(r"\1[REDACTED]", sanitized)
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length] + "..."
    return sanitized or "No provider message."

def _build_generate_config(config_input: Any) -> Any:
    """Convert dict config inputs into typed GenerateContentConfig when available."""
    if config_input is None:
        return None
    if genai_types is not None:
        if isinstance(config_input, genai_types.GenerateContentConfig):
            return config_input
        if isinstance(config_input, dict):
            return genai_types.GenerateContentConfig(**config_input)
    return config_input

def _json_generate_config() -> Any:
    """Return typed JSON-mode GenerateContentConfig (or dict fallback if types unavailable)."""
    if genai_types is not None:
        return genai_types.GenerateContentConfig(response_mime_type="application/json")
    return {"response_mime_type": "application/json"}

def _classify_gemini_error(exc: Exception) -> Dict[str, Any]:
    """Classify Gemini errors into a category with retry and fallback policy."""
    http_status = getattr(exc, "code", None)
    if not isinstance(http_status, int):
        http_status = None
    api_status = getattr(exc, "status", None)
    raw_message = getattr(exc, "message", None)
    msg_lower = (str(raw_message) if raw_message else "").lower()

    is_api_error = bool(genai_errors) and isinstance(exc, genai_errors.APIError)
    is_client_error = bool(genai_errors) and isinstance(exc, genai_errors.ClientError)
    is_server_error = bool(genai_errors) and isinstance(exc, genai_errors.ServerError)

    auth_markers = (
        "api_key_invalid",
        "invalid_api_key",
        "api key not valid",
        "invalid api key",
        "api key expired",
        "permission denied",
        "permission_denied",
        "unauthenticated",
    )

    if is_client_error or is_server_error or is_api_error:
        if (
            http_status in (401, 403)
            or api_status in ("UNAUTHENTICATED", "PERMISSION_DENIED")
            or (http_status == 400 and any(marker in msg_lower for marker in auth_markers))
        ):
            return {
                "category": "auth_error",
                "http_status": http_status,
                "api_status": api_status,
                "message": _sanitize_error_message(raw_message),
                "retry_same_model": False,
                "try_next_model": False,
            }

        if (
            http_status == 404
            or api_status == "NOT_FOUND"
            or (
                "model" in msg_lower
                and (
                    "not found" in msg_lower
                    or "no longer available" in msg_lower
                    or "deprecated" in msg_lower
                )
            )
        ):
            return {
                "category": "model_unavailable",
                "http_status": http_status,
                "api_status": api_status,
                "message": _sanitize_error_message(raw_message),
                "retry_same_model": False,
                "try_next_model": True,
            }

        if http_status == 429 or api_status == "RESOURCE_EXHAUSTED":
            return {
                "category": "rate_limit",
                "http_status": http_status,
                "api_status": api_status,
                "message": _sanitize_error_message(raw_message),
                "retry_same_model": True,
                "try_next_model": True,
            }

        if is_server_error or (http_status is not None and 500 <= http_status < 600):
            return {
                "category": "server_error",
                "http_status": http_status,
                "api_status": api_status,
                "message": _sanitize_error_message(raw_message),
                "retry_same_model": True,
                "try_next_model": True,
            }

        if is_client_error or (http_status is not None and 400 <= http_status < 500):
            return {
                "category": "invalid_request",
                "http_status": http_status,
                "api_status": api_status,
                "message": _sanitize_error_message(raw_message),
                "retry_same_model": False,
                "try_next_model": False,
            }

        return {
            "category": "api_error",
            "http_status": http_status,
            "api_status": api_status,
            "message": _sanitize_error_message(raw_message),
            "retry_same_model": False,
            "try_next_model": True,
        }

    if isinstance(exc, _NETWORK_ERROR_TYPES):
        return {
            "category": "network_error",
            "http_status": None,
            "api_status": None,
            "message": type(exc).__name__,
            "retry_same_model": True,
            "try_next_model": True,
        }

    return {
        "category": "unexpected_error",
        "http_status": None,
        "api_status": None,
        "message": type(exc).__name__,
        "retry_same_model": False,
        "try_next_model": True,
    }

if GEMINI_API_KEY:
    try:
        from google import genai
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        print(f"Gemini client initialized (models: {', '.join(_get_gemini_models())}).")
    except Exception as e:
        print(f"Warning: Failed to initialize Gemini client ({type(e).__name__}).")
else:
    print("Warning: GEMINI_API_KEY is not configured.")

# OpenAI configure (optional fallback)
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
openai_client = None
if OPENAI_API_KEY:
    try:
        import openai
        openai_client = openai.OpenAI(api_key=OPENAI_API_KEY)
        print("OpenAI client initialized.")
    except Exception as e:
        print(f"Warning: Failed to initialize OpenAI client ({type(e).__name__}).")

def _call_gemini(prompt_text, **gen_kwargs):
    raw_config = gen_kwargs.pop("config", None) or gen_kwargs.pop("generation_config", None)
    config = _build_generate_config(raw_config)

    # 1. Try configured Gemini models in order
    gemini_models = _get_gemini_models()

    last_exception = None
    if gemini_client:
        max_attempts = GEMINI_MAX_RETRIES_PER_MODEL + 1
        for model_name in gemini_models:
            stop_all_models = False
            for attempt in range(max_attempts):
                try:
                    print(
                        f"Attempting Gemini generation with model: {model_name} "
                        f"(attempt {attempt + 1}/{max_attempts})..."
                    )
                    return gemini_client.models.generate_content(
                        model=model_name,
                        contents=prompt_text,
                        config=config
                    )
                except Exception as e:
                    last_exception = e
                    info = _classify_gemini_error(e)
                    print(
                        f"Gemini error | model={model_name} "
                        f"| category={info['category']} "
                        f"| http_status={info['http_status']} "
                        f"| api_status={info['api_status']} "
                        f"| attempt={attempt + 1}/{max_attempts} "
                        f"| message={info['message']}"
                    )
                    if info["retry_same_model"] and attempt < GEMINI_MAX_RETRIES_PER_MODEL:
                        delay = GEMINI_BACKOFF_BASE_SECONDS * (2 ** attempt)
                        time.sleep(delay)
                        continue
                    if not info["try_next_model"]:
                        print(
                            f"Gemini error is non-retryable ({info['category']}). "
                            "Stopping further Gemini model attempts."
                        )
                        stop_all_models = True
                    break
            if stop_all_models:
                break

    # 2. Fall back to OpenAI GPT only if explicitly configured
    if openai_client:
        print("Falling back to OpenAI GPT models...")
        gpt_models = ["gpt-4o-mini", "gpt-4o"]
        is_json_mode = (
            (isinstance(raw_config, dict) and raw_config.get("response_mime_type") == "application/json")
            or getattr(config, "response_mime_type", None) == "application/json"
        )
        for gpt_model in gpt_models:
            try:
                print(f"Attempting OpenAI generation with model: {gpt_model}...")
                kwargs = {
                    "model": gpt_model,
                    "messages": [{"role": "user", "content": prompt_text}],
                }
                if is_json_mode:
                    kwargs["response_format"] = {"type": "json_object"}

                chat_completion = openai_client.chat.completions.create(**kwargs)

                # Wrap in mock object to match Gemini's return structure
                class MockGeminiResponse:
                    def __init__(self, text):
                        self.text = text

                content = chat_completion.choices[0].message.content if chat_completion.choices else ""
                return MockGeminiResponse(content or "")
            except Exception as e:
                print(f"OpenAI model {gpt_model} failed ({type(e).__name__}).")
                last_exception = e
                continue

    # If configured AI providers failed (or none were configured)
    if last_exception:
        raise last_exception
    raise RuntimeError("No AI model client is configured. Set GEMINI_API_KEY.")

def clean_and_parse_json(text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("Empty response from AI model.")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        # Remove starting ```json or ```
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
        # Remove ending ```
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx > start_idx:
            return json.loads(cleaned[start_idx:end_idx + 1])
        raise

# Clinical specialist categories
SPECIALIST_MAPPING = {
    "Cardiovascular": "Cardiologist",
    "Respiratory": "Pulmonologist",
    "Neurological": "Neurologist",
    "Dermatological": "Dermatologist",
    "Digestive": "Gastroenterologist",
    "General": "General Physician"
}

# Mapping specific disease specialist strings to our target specialist categories
SPECIALIST_CLEANUP = {
    "Cardiology": "Cardiologist",
    "Pulmonology": "Pulmonologist",
    "Neurology": "Neurologist",
    "Dermatology": "Dermatologist",
    "Gastroenterology": "Gastroenterologist",
    "Internal Medicine": "General Physician",
    "General Physician": "General Physician",
    "Infectious Diseases": "General Physician",
    "Endocrinology": "General Physician",
    "Orthopedics": "General Physician"
}

# Comprehensive 132 symptoms checklist tags matching Kaggle Dataset
symptoms_list = [
    "itching", "skin_rash", "nodal_skin_eruptions", "continuous_sneezing", "shivering", "chills", "joint_pain",
    "stomach_pain", "acidity", "ulcers_on_tongue", "vomiting", "burning_micturition", "spotting_urination",
    "fatigue", "weight_gain", "anxiety", "cold_hands_and_feets", "mood_swings", "weight_loss", "restlessness",
    "lethargy", "patches_in_throat", "irregular_sugar_level", "cough", "high_fever", "sunken_eyes", "breathlessness",
    "sweating", "dehydration", "indigestion", "headache", "yellowish_skin", "dark_urine", "nausea", "loss_of_appetite",
    "pain_behind_the_eyes", "back_pain", "constipation", "abdominal_pain", "diarrhoea", "mild_fever", "yellowing_of_eyes",
    "acute_liver_failure", "fluid_overload", "swelling_of_stomach", "swelled_lymph_nodes", "malaise",
    "blurred_and_distorted_vision", "phlegm", "throat_irritation", "redness_of_eyes", "sinus_pressure", "runny_nose",
    "congestion", "chest_pain", "weakness_in_limbs", "fast_heart_rate", "pain_during_bowel_movements",
    "pain_in_anal_region", "bloody_stool", "irritation_in_anus", "neck_pain", "dizziness", "cramps", "bruising",
    "obesity", "swollen_legs", "swollen_blood_vessels", "puffy_face_and_eyes", "enlarged_thyroid", "brittle_nails",
    "swollen_extremeties", "excessive_hunger", "extra_marital_contacts", "drying_of_peels_and_cutis", "throat_pain",
    "internal_itching", "toxic_look_typhos", "depression", "irritability", "muscle_pain", "altered_sensorium",
    "red_spots_over_body", "belly_pain", "abnormal_menstruation", "dischromic_patches", "watering_from_eyes",
    "increased_appetite", "polyuria", "family_history", "mucoid_sputum", "rusty_sputum", "lack_of_concentration",
    "visual_disturbances", "receiving_blood_transfusion", "receiving_unsterile_injections", "coma",
    "stomach_bleeding", "distention_of_abdomen", "history_of_alcohol_consumption", "fluid_overload_1",
    "blood_in_sputum", "prominent_veins_on_calf", "palpitations", "painful_walking", "pus_filled_pimples",
    "blackheads", "scurring", "skin_peeling", "silver_like_dusting", "small_dents_in_nails", "inflammatory_nails",
    "blister", "red_sore_around_nose", "yellow_crust_ooze", "scabs", "neck_stiffness", "muscle_weakness",
    "stiff_joints", "movement_stiffness", "spinning_movements", "loss_of_balance", "unsteadiness", "weakness_of_one_body_side",
    "loss_of_smell", "bladder_discomfort", "foul_smell_of_urine", "continuous_feel_of_urination", "passage_of_gases",
    "internal_itching_1", "toxic_look_typhos_1", "altered_sensorium_1"
]

# Static Medical Knowledge base of 41 diseases with description, specialist mapping and precautions
DISEASES_KB = {
    "Fungal infection": {
        "specialist": "Dermatologist",
        "description": "A skin infection caused by a fungus, leading to itching, redness, skin peeling, and dischromic patches.",
        "precautions": ["bath twice", "use dettol or antiseptic", "keep infected area dry", "use clean towels"]
    },
    "Allergy": {
        "specialist": "Pulmonologist",
        "description": "An immune system reaction to a foreign substance, causing sneezing, shivering, chills, and watering from eyes.",
        "precautions": ["avoid allergen exposure", "use nasal spray", "keep surroundings dust-free", "consult a doctor if severe"]
    },
    "GERD": {
        "specialist": "Gastroenterologist",
        "description": "Gastroesophageal reflux disease, causing stomach pain, acidity, ulcers on tongue, vomiting, and chest pain.",
        "precautions": ["avoid fatty foods", "do not lie down after eating", "avoid alcohol", "eat smaller meals"]
    },
    "Chronic cholestasis": {
        "specialist": "Gastroenterologist",
        "description": "A liver condition with blocked bile flow, presenting with itching, vomiting, yellowish skin, and yellowing of eyes.",
        "precautions": ["eat low-fat diet", "avoid alcohol", "take prescribed vitamins", "stay hydrated"]
    },
    "Drug Reaction": {
        "specialist": "Dermatologist",
        "description": "An adverse response to a medication, causing skin rash, itching, stomach pain, and spotting urination.",
        "precautions": ["stop taking offending drug", "seek medical attention immediately", "use cold compress", "take antihistamine"]
    },
    "Peptic ulcer disease": {
        "specialist": "Gastroenterologist",
        "description": "Sores developing on the lining of the stomach or small intestine, causing vomiting, indigestion, and abdominal pain.",
        "precautions": ["avoid spicy food", "eat smaller frequent meals", "limit alcohol", "do not skip meals"]
    },
    "AIDS": {
        "specialist": "General Physician",
        "description": "Acquired immunodeficiency syndrome, causing severe immune system damage, muscle wasting, patches in throat, and high fever.",
        "precautions": ["take anti-retroviral therapy (ART)", "use protection", "eat nutritious food", "avoid infections"]
    },
    "Diabetes": {
        "specialist": "General Physician",
        "description": "A chronic metabolic disease marked by high blood glucose levels, causing fatigue, weight loss, polyuria, and irregular sugar levels.",
        "precautions": ["monitor blood glucose regularly", "low carbohydrate diet", "exercise daily", "take prescribed insulin/medications"]
    },
    "Gastroenteritis": {
        "specialist": "Gastroenterologist",
        "description": "Infection and inflammation of the digestive tract, presenting with vomiting, dehydration, and severe diarrhoea.",
        "precautions": ["drink plenty of fluids (ORS)", "eat bland foods", "wash hands thoroughly", "avoid dairy products"]
    },
    "Bronchial Asthma": {
        "specialist": "Pulmonologist",
        "description": "A chronic respiratory condition causing airway inflammation and breathlessness, cough, and fatigue.",
        "precautions": ["keep inhaler handy", "avoid dust/smoke", "monitor breathing patterns", "stay warm in cold weather"]
    },
    "Hypertension": {
        "specialist": "Cardiologist",
        "description": "High blood pressure, increasing the risk of heart disease, causing headache, chest pain, and dizziness.",
        "precautions": ["reduce sodium intake", "exercise regularly", "manage stress", "take anti-hypertensive pills"]
    },
    "Migraine": {
        "specialist": "Neurologist",
        "description": "A neurological condition causing severe recurring headaches, visual disturbances, and sensory sensitivity.",
        "precautions": ["avoid trigger foods", "rest in dark quiet room", "stay hydrated", "manage sleep schedule"]
    },
    "Cervical spondylosis": {
        "specialist": "Neurologist",
        "description": "Age-related wear and tear affecting the spinal disks in the neck, causing neck pain, dizziness, and back pain.",
        "precautions": ["do neck exercises", "use ergonomic pillows", "maintain good posture", "avoid heavy lifting"]
    },
    "Paralysis (brain hemorrhage)": {
        "specialist": "Neurologist",
        "description": "Loss of voluntary muscle function in one or more parts of the body due to bleeding in the brain, presenting with weakness of one side.",
        "precautions": ["seek immediate emergency care", "monitor blood pressure", "undergo physiotherapy", "take prescribed anticoagulants"]
    },
    "Jaundice": {
        "specialist": "Gastroenterologist",
        "description": "Yellowing of the skin and eyes caused by high bilirubin levels, leading to dark urine, fatigue, and itching.",
        "precautions": ["eat light low-fat meals", "drink boiled water", "complete bed rest", "avoid alcohol"]
    },
    "Malaria": {
        "specialist": "General Physician",
        "description": "A mosquito-borne infectious disease causing fever, chills, sweating, headache, and severe muscle pain.",
        "precautions": ["take prescribed anti-malarial course", "use mosquito nets", "avoid standing water", "keep hydrated"]
    },
    "Chicken pox": {
        "specialist": "Dermatologist",
        "description": "A highly contagious viral infection causing an itchy blister-like rash, high fever, and fatigue.",
        "precautions": ["do not scratch blisters", "isolate from others", "use calamine lotion", "wear loose cotton clothes"]
    },
    "Dengue": {
        "specialist": "General Physician",
        "description": "A mosquito-borne viral disease causing high fever, joint pain, muscle pain, and red spots over the body.",
        "precautions": ["drink plenty of fluids", "take paracetamol (avoid aspirin/ibuprofen)", "rest completely", "use mosquito repellent"]
    },
    "Typhoid": {
        "specialist": "Gastroenterologist",
        "description": "A bacterial infection spread through contaminated food/water, causing high fever, chills, and abdominal pain.",
        "precautions": ["take complete antibiotic course", "eat easily digestible warm food", "drink boiled/bottled water", "wash hands regularly"]
    },
    "Hepatitis A": {
        "specialist": "Gastroenterologist",
        "description": "Highly contagious liver infection spread via contaminated food/water, causing yellowish skin, vomiting, and joint pain.",
        "precautions": ["avoid alcohol", "eat small nutritious meals", "wash hands before eating", "rest well"]
    },
    "Hepatitis B": {
        "specialist": "Gastroenterologist",
        "description": "Serious liver infection transmitted via body fluids, leading to fatigue, dark urine, and itching.",
        "precautions": ["take prescribed antiviral medications", "do not share personal care items", "avoid alcohol", "regular liver checkups"]
    },
    "Hepatitis C": {
        "specialist": "Gastroenterologist",
        "description": "An infectious liver disease transmitted through blood, presenting with fatigue and yellowing of skin and eyes.",
        "precautions": ["take complete antiviral course", "avoid alcohol", "eat balanced meals", "regular checkups"]
    },
    "Hepatitis D": {
        "specialist": "Gastroenterologist",
        "description": "A liver disease occurring only in people already infected with Hepatitis B, presenting with joint pain and dark urine.",
        "precautions": ["regular liver function monitoring", "avoid alcohol", "take prescribed antivirals", "maintain hygiene"]
    },
    "Hepatitis E": {
        "specialist": "Gastroenterologist",
        "description": "Liver inflammation transmitted mainly through contaminated drinking water, causing yellowish skin and dark urine.",
        "precautions": ["drink safe pure water", "avoid raw/uncooked meat", "rest completely", "avoid alcohol"]
    },
    "Alcoholic hepatitis": {
        "specialist": "Gastroenterologist",
        "description": "Liver inflammation caused by excessive alcohol consumption, leading to vomiting, yellow skin, and abdominal swelling.",
        "precautions": ["completely stop drinking alcohol", "eat high-protein diet", "take prescribed liver supplements", "exercise moderately"]
    },
    "Tuberculosis": {
        "specialist": "Pulmonologist",
        "description": "A serious infectious bacterial disease affecting the lungs, causing persistent cough, chest pain, and blood in sputum.",
        "precautions": ["complete full DOTS treatment", "wear face mask in public", "stay in well-ventilated rooms", "eat high-protein diet"]
    },
    "Common Cold": {
        "specialist": "Pulmonologist",
        "description": "A viral infection of the upper respiratory tract, causing continuous sneezing, chills, cough, and runny nose.",
        "precautions": ["drink warm water and herbal teas", "steam inhalation", "salt water gargles", "rest well"]
    },
    "Pneumonia": {
        "specialist": "Pulmonologist",
        "description": "An infection inflaming the air sacs in one or both lungs, causing chills, cough, and breathlessness.",
        "precautions": ["take prescribed antibiotics/antivirals", "stay warm", "drink warm fluids", "rest and isolate"]
    },
    "Dimorphic hemmorhoids(piles)": {
        "specialist": "Gastroenterologist",
        "description": "Swollen veins in the anus and lower rectum, causing pain during bowel movements, constipation, and bleeding.",
        "precautions": ["eat high-fiber diet", "drink plenty of water", "avoid straining during bowel movements", "take sitz baths"]
    },
    "Heart attack": {
        "specialist": "Cardiologist",
        "description": "A medical emergency where blood flow to the heart muscle is blocked, causing chest pain, breathlessness, and sweating.",
        "precautions": ["call ambulance immediately", "chew aspirin if advised", "stay calm and rest", "perform CPR if trained and necessary"]
    },
    "Varicose veins": {
        "specialist": "General Physician",
        "description": "Gnarled, enlarged veins, most commonly appearing in the legs, causing leg cramps, bruising, and swelling.",
        "precautions": ["avoid prolonged standing/sitting", "elevate legs when resting", "wear compression stockings", "exercise regularly"]
    },
    "Hypothyroidism": {
        "specialist": "General Physician",
        "description": "Underactive thyroid gland producing insufficient hormones, causing fatigue, weight gain, and depression.",
        "precautions": ["take thyroid hormone daily", "maintain a healthy weight", "monitor thyroid levels", "eat fiber-rich foods"]
    },
    "Hyperthyroidism": {
        "specialist": "General Physician",
        "description": "Overactive thyroid gland producing excess thyroid hormones, causing weight loss, fast heart rate, and sweating.",
        "precautions": ["take anti-thyroid pills", "reduce caffeine and stimulants", "regular blood checks", "eat calcium-rich foods"]
    },
    "Hypoglycemia": {
        "specialist": "General Physician",
        "description": "Abnormally low blood sugar level, causing anxiety, sweating, headache, and palpitations.",
        "precautions": ["eat sugar/candy immediately if levels drop", "consume balanced frequent meals", "monitor sugar levels", "carry glucose tablets"]
    },
    "Osteoarthristis": {
        "specialist": "Neurologist",
        "description": "Degenerative joint disease causing joint pain, stiffness, and painful walking.",
        "precautions": ["do low-impact joint exercises", "maintain healthy body weight", "apply hot/cold packs", "take prescribed pain relievers"]
    },
    "Arthritis": {
        "specialist": "Neurologist",
        "description": "Inflammation of one or more joints, causing pain, movement stiffness, and muscle weakness.",
        "precautions": ["do gentle stretches", "protect joints from strain", "eat anti-inflammatory foods", "take prescribed DMARDs"]
    },
    "(vertigo) Paroymsal Positional Vertigo": {
        "specialist": "Neurologist",
        "description": "A sensation of spinning or dizziness caused by inner ear disturbances, leading to loss of balance.",
        "precautions": ["perform Epley maneuver", "avoid sudden head movements", "sit down immediately when dizzy", "keep surroundings safe and clear"]
    },
    "Acne": {
        "specialist": "Dermatologist",
        "description": "A skin condition causing pimples, skin rash, blackheads, and scurring.",
        "precautions": ["wash face twice daily", "do not squeeze pimples", "use non-comedogenic cosmetics", "avoid oily foods"]
    },
    "Urinary tract infection": {
        "specialist": "General Physician",
        "description": "An infection in any part of the urinary system, causing burning micturition and bladder discomfort.",
        "precautions": ["drink plenty of water", "maintain perineal hygiene", "urinate after intercourse", "take complete antibiotic course"]
    },
    "Psoriasis": {
        "specialist": "Dermatologist",
        "description": "A skin disease causing red, itchy scaly patches, skin peeling, and silver-like dusting.",
        "precautions": ["keep skin moisturized", "avoid skin triggers/stress", "spend moderate time in sun", "use prescribed ointments"]
    },
    "Impetigo": {
        "specialist": "Dermatologist",
        "description": "A highly contagious skin infection causing red sores and blisters, typically around the nose and mouth.",
        "precautions": ["clean sores with warm soap water", "apply antibiotic ointment", "wash hands frequently", "do not share towels/clothes"]
    }
}

def _sanitize_db_url_for_psycopg2(db_url: str) -> str:
    """Strip Prisma-only query parameters (e.g. ?schema=public) unsupported by libpq/psycopg2."""
    parsed = urlparse(db_url)
    if not parsed.query:
        return db_url
    filtered_params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k.lower() != "schema"]
    return urlunparse(parsed._replace(query=urlencode(filtered_params)))

def get_db_connection():
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        print("Warning: DATABASE_URL is not configured. Using internal disease knowledge base.")
        return None
    try:
        import psycopg2
        conn = psycopg2.connect(_sanitize_db_url_for_psycopg2(db_url), connect_timeout=5)
        return conn
    except Exception as e:
        print(f"Warning: Failed to connect to PostgreSQL ({type(e).__name__}).")
        return None

@app.on_event("startup")
def startup_event():
    # Synchronize database content once on startup
    print("Syncing medical records with PostgreSQL...")
    db_conn = get_db_connection()
    db_diseases = {}

    if db_conn:
        cursor = None
        try:
            cursor = db_conn.cursor()
            # Attempt to retrieve diseases from PostgreSQL
            cursor.execute("SELECT name, description, precautions, specialist FROM \"Disease\";")
            rows = cursor.fetchall()
            for r in rows:
                name, description, precautions, specialist = r
                db_diseases[name] = {
                    "description": description or "",
                    "precautions": precautions or [],
                    "specialist": specialist or "General Physician"
                }
            print(f"Synchronized {len(db_diseases)} diseases from PostgreSQL.")
        except Exception as e:
            print(f"Error fetching diseases from database ({type(e).__name__}). Falling back to internal dictionary.")
            db_diseases = {}
        finally:
            if cursor:
                try:
                    cursor.close()
                except Exception:
                    pass
            try:
                db_conn.close()
            except Exception:
                pass

    if db_diseases:
        DISEASES_KB.update(db_diseases)

def retrieve_matching_diseases(query_str: str, limit: int = 5) -> str:
    """
    Lightweight keyword-based disease retrieval using DISEASES_KB.
    """
    if not query_str or not query_str.strip() or limit <= 0:
        return ""

    normalized_query = query_str.lower().replace("_", " ")
    stop_words = {
        "a", "an", "the", "and", "or", "of", "in", "on", "with", "to", "for",
        "is", "are", "was", "were", "be", "has", "have", "had", "i", "my",
        "me", "feel", "feeling", "having", "symptoms", "symptom", "mild", "severe"
    }
    raw_tokens = re.findall(r"[a-z0-9]+", normalized_query)
    keywords = [t for t in raw_tokens if len(t) >= 2 and t not in stop_words]
    if not keywords:
        keywords = [t for t in raw_tokens if len(t) >= 2]
    if not keywords:
        return ""

    unique_keywords = list(dict.fromkeys(keywords))

    scored_matches = []
    for name, info in DISEASES_KB.items():
        name_lower = name.lower()
        desc_lower = str(info.get("description", "")).lower()
        spec_lower = str(info.get("specialist", "")).lower()
        precautions = info.get("precautions", [])
        prec_str = ", ".join(precautions) if isinstance(precautions, list) else str(precautions)
        prec_lower = prec_str.lower()

        combined_text = f"{name_lower} {desc_lower} {spec_lower} {prec_lower}"
        combined_tokens = set(re.findall(r"[a-z0-9]+", combined_text))

        score = 0
        for kw in unique_keywords:
            if kw in name_lower:
                score += 3
            elif kw in combined_tokens:
                score += 2
            elif len(kw) >= 4 and kw in combined_text:
                score += 1

        if score > 0:
            scored_matches.append((score, name, info, prec_str))

    scored_matches.sort(key=lambda x: x[0], reverse=True)

    lines = []
    for score, name, info, prec_str in scored_matches[:limit]:
        lines.append(
            f"Disease: {name}. Keyword score: {score}. Description: {info.get('description', '')}. "
            f"Specialist: {info.get('specialist', 'General Physician')}. Precautions: {prec_str}"
        )

    return "\n".join(lines)

class PredictRequest(BaseModel):
    symptoms_text: str = ""
    symptoms_tags: List[str] = []

class DiseasePrediction(BaseModel):
    disease: str
    confidence: float
    severity: str
    emergency_warning: Optional[str] = None
    specialist: str
    description: str
    precautions: List[str]

class PredictResponse(BaseModel):
    success: bool
    follow_up_required: bool
    follow_up_question: Optional[str] = None
    predictions: List[DiseasePrediction] = []
    disclaimer: str
    model_used: str = "AI"

class FollowUpRequest(BaseModel):
    symptoms_text: str = ""
    symptoms_tags: List[str] = []
    history: List[Dict[str, str]] = []

class FollowUpResponse(BaseModel):
    question: str

class RecommendationRequest(BaseModel):
    disease: str

class RecommendationResponse(BaseModel):
    specialty: str
    specialist: str

def _unavailable_prediction() -> PredictResponse:
    """
    Safe unavailable response when AI models are unavailable or exhausted.
    """
    print("WARNING: AI models unavailable/exhausted. Returning unavailable response.")
    return PredictResponse(
        success=False,
        follow_up_required=True,
        follow_up_question=None,
        predictions=[],
        disclaimer="Disclaimer: This prediction is for informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment. AI prediction service is currently unavailable.",
        model_used="Unavailable"
    )

@app.get("/")
@app.get("/health")
def health_check():
    return {"status": "ok", "service": "AegisHealthAI Prediction Service"}

@app.get("/symptoms")
def get_symptoms():
    return {"symptoms": symptoms_list}

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    print("\n--- NEW AI PREDICTION REQUEST ---")
    print("Symptoms text length:", len(request.symptoms_text))
    print("Selected tags count:", len(request.symptoms_tags))

    if not request.symptoms_text.strip() and not request.symptoms_tags:
        raise HTTPException(status_code=400, detail="Symptoms inputs cannot be empty.")

    # 1. Query keyword-based retrieval to find matching diseases from DISEASES_KB
    query_terms = []
    if request.symptoms_text:
        query_terms.append(request.symptoms_text)
    if request.symptoms_tags:
        query_terms.append(" ".join(request.symptoms_tags))

    query_str = " ".join(query_terms)
    context_text = retrieve_matching_diseases(query_str, limit=5)
    prompt_context = context_text if context_text else "No direct keyword matches found in the local clinical knowledge base."

    # 2. Check AI provider availability
    if not gemini_client and not openai_client:
        print("WARNING: No AI client initialized. Returning unavailable response.")
        return _unavailable_prediction()

    # Build prompt
    prompt = f"""
You are a highly experienced clinical diagnostic AI system.
You will evaluate the patient's symptoms against a medical knowledge base of known diseases and output your assessment in a strict JSON format.

Available context of matched diseases from our clinical database:
{prompt_context}

Patient inputs:
- Stated symptoms (Free text): {request.symptoms_text}
- Checked symptoms: {', '.join(request.symptoms_tags)}

Your task is to analyze these symptoms and respond with:
1. "follow_up_required": true/false. If symptoms are extremely vague (e.g., just "fatigue" or "cough"), set this to true and provide an intelligent follow-up question in "follow_up_question". If symptoms are clear enough to make a tentative diagnostic list, set this to false.
2. "predictions": A list of top 3 possible diseases. For each disease, provide:
   - "disease": The name of the disease.
   - "confidence": A confidence score between 0.0 and 1.0.
   - "severity": "Low", "Medium", or "High".
   - "emergency_warning": A warning string if the disease is highly severe or life-threatening (e.g., "Immediate medical attention is required"). Otherwise null.
   - "specialist": One of: "Cardiologist", "Pulmonologist", "Neurologist", "Dermatologist", "Gastroenterologist", "General Physician".
   - "description": A short explanation of the condition.
   - "precautions": A list of 3-4 self-care precautions.
3. "disclaimer": "This prediction is for informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment."

Output format:
Return ONLY a valid JSON object matching the schema below. Do not include markdown code block formatting (such as ```json) or any extra conversational text.
{{
  "follow_up_required": false,
  "follow_up_question": null,
  "predictions": [
    {{
      "disease": "Hypertension",
      "confidence": 0.85,
      "severity": "Medium",
      "emergency_warning": null,
      "specialist": "Cardiologist",
      "description": "High blood pressure is a common condition...",
      "precautions": ["reduce sodium intake", "exercise regularly", "manage stress"]
    }}
  ],
  "disclaimer": "This prediction is for informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment."
}}
"""

    # Try AI prediction; return unavailable response if all AI models are unavailable/exhausted
    ai_raw = None
    try:
        response = _call_gemini(prompt, config=_json_generate_config())
        ai_raw = response.text
    except Exception as e:
        info = _classify_gemini_error(e)
        print(
            f"AI prediction failed | category={info['category']} "
            f"| http_status={info['http_status']} "
            f"| api_status={info['api_status']}. Returning unavailable response."
        )

    if ai_raw is None:
        return _unavailable_prediction()

    try:
        result_json = clean_and_parse_json(ai_raw)
        print("AI response parsed successfully.")

        follow_up_req = bool(result_json.get("follow_up_required", False))
        raw_predictions = result_json.get("predictions", [])
        if not isinstance(raw_predictions, list):
            raw_predictions = []

        # Clean/normalize specialist name according to specifications
        normalized_predictions = []
        for p in raw_predictions:
            if not isinstance(p, dict) or not p.get("disease"):
                continue
            raw_spec = p.get("specialist", "General Physician")
            cleaned_spec = SPECIALIST_CLEANUP.get(raw_spec, raw_spec)
            if cleaned_spec not in SPECIALIST_MAPPING.values():
                cleaned_spec = "General Physician"
            p["specialist"] = cleaned_spec
            normalized_predictions.append(p)

        if not follow_up_req and not normalized_predictions:
            print("Warning: AI returned empty predictions without follow-up request.")
            return _unavailable_prediction()

        return PredictResponse(
            success=True,
            follow_up_required=follow_up_req,
            follow_up_question=result_json.get("follow_up_question"),
            predictions=normalized_predictions,
            disclaimer=(
                result_json.get("disclaimer")
                or "This prediction is for informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment."
            ),
            model_used="AI"
        )
    except Exception as e:
        print(f"Error parsing AI predictions ({type(e).__name__}).")
        return _unavailable_prediction()

@app.post("/follow-up-question", response_model=FollowUpResponse)
def follow_up_question(request: FollowUpRequest):
    print("\n--- DYNAMIC FOLLOW-UP QUESTION REQUEST ---")
    if not gemini_client and not openai_client:
        return FollowUpResponse(question="Could you please provide more details about the duration and intensity of your symptoms?")

    prompt = f"""
You are a medical diagnostic assistant. The patient is entering symptoms.
Stated symptoms: {request.symptoms_text}
Checked symptom tags: {', '.join(request.symptoms_tags)}
Chat history: {json.dumps(request.history)}

Generate a single intelligent, warm, clinical follow-up question to help narrow down the diagnosis. Do not include any explanations, greetings, or formatting, just the question.
"""
    try:
        response = _call_gemini(prompt)
        question = (response.text or "").strip()
        if not question:
            raise ValueError("Empty follow-up response.")
        return FollowUpResponse(question=question)
    except Exception as e:
        info = _classify_gemini_error(e)
        print(
            f"Error generating follow-up question | category={info['category']} "
            f"| http_status={info['http_status']} "
            f"| api_status={info['api_status']}."
        )
        return FollowUpResponse(question="Are you experiencing any other symptoms, such as fever, pain, or dizziness?")

@app.post("/doctor-recommendation", response_model=RecommendationResponse)
def doctor_recommendation(request: RecommendationRequest):
    disease = request.disease
    print("\n--- SPECIALIST DOCTOR RECOMMENDATION REQUEST ---")

    # 1. Resolve matching category specialist from knowledge base
    specialist = "General Physician"

    info = DISEASES_KB.get(disease)
    if not info and disease:
        disease_lower = disease.strip().lower()
        for kb_name, kb_info in DISEASES_KB.items():
            if kb_name.lower() == disease_lower:
                info = kb_info
                break
    if info:
        specialist = info.get("specialist", "General Physician")

    # Specialty reverse mapping to match our database DoctorSpecialization
    specialist_to_specialty = {
        "Cardiologist": "Cardiology",
        "Pulmonologist": "Pulmonology",
        "Neurologist": "Neurology",
        "Dermatologist": "Dermatology",
        "Gastroenterologist": "Gastroenterology",
        "General Physician": "Internal Medicine"
    }

    specialty = specialist_to_specialty.get(specialist, "Internal Medicine")

    return RecommendationResponse(
        specialty=specialty,
        specialist=specialist
    )

class ParsePrescriptionRequest(BaseModel):
    text: str

class ParsePrescriptionResponse(BaseModel):
    success: bool
    is_prescription: bool
    patient_name: Optional[str] = None
    doctor_name: Optional[str] = None
    disease: Optional[str] = None
    medications: List[str] = []
    symptoms: List[str] = []
    precautions: List[str] = []
    error: Optional[str] = None

@app.post("/parse-prescription", response_model=ParsePrescriptionResponse)
def parse_prescription(request: ParsePrescriptionRequest):
    print("\n--- NEW PRESCRIPTION OCR PARSING REQUEST ---")
    print("OCR Text Length:", len(request.text))
    
    if not request.text.strip():
        return ParsePrescriptionResponse(
            success=False,
            is_prescription=False,
            error="Input text is empty."
        )

    if not gemini_client and not openai_client:
        print("WARNING: No AI client initialized. Prescription parsing unavailable.")
        return ParsePrescriptionResponse(
            success=False,
            is_prescription=False,
            error="AI prescription parsing service is currently unavailable. Please try again later."
        )

    # Compile the list of diseases and symptoms for Gemini
    diseases_str = ", ".join(list(DISEASES_KB.keys()))
    symptoms_str = ", ".join(symptoms_list)

    prompt = f"""
You are a highly experienced clinical assistant. Analyze the raw OCR text extracted from a medical document and extract structured prescription information.

List of valid diseases in our catalog:
{diseases_str}

List of valid symptom tags in our catalog:
{symptoms_str}

Raw OCR text:
\"\"\"
{request.text}
\"\"\"

Your task is to:
1. Determine if this text represents a valid medical prescription (e.g., contains diagnostic notes, symptoms, medications, dosage directions, or doctor/patient names). If it does not appear to be a prescription, set "is_prescription" to false.
2. If it is a valid prescription:
   - Extract the patient's name (if mentioned, e.g. "Patient: Alex Rivera" -> "Alex Rivera").
   - Extract the prescribing doctor's name (e.g. "Dr. Rajesh Sharma" -> "Dr. Rajesh Sharma"). Ensure you include the prefix "Dr. ".
   - Identify the most likely disease diagnosis and map it EXACTLY to one of the valid diseases in the catalog list above (e.g., "Hypertension", "Diabetes", "Acne", "GERD", "Fungal infection", etc.). If no disease matches directly, choose the closest semantic match from the catalog.
   - Extract the list of medications with their dosage/instructions if present (e.g. ["Metformin 500mg -- twice daily"]).
   - Extract and map any mentioned symptoms to the valid symptom tags from the catalog list above. Only return tags that exist in the catalog list (e.g. ["cough", "chest_pain"]).
   - Extract a list of 3-4 precautions/lifestyle recommendations (either from the text or standard clinical recommendations for the diagnosed disease).

Respond ONLY with a valid JSON object matching the schema below. Do not include markdown code block formatting (like ```json) or any extra text.

Output Schema:
{{
  "is_prescription": true,
  "patient_name": "Patient Name or null",
  "doctor_name": "Doctor Name or null",
  "disease": "Exact Disease Name from catalog",
  "medications": ["Medication 1", "Medication 2"],
  "symptoms": ["symptom_tag_1", "symptom_tag_2"],
  "precautions": ["Precaution 1", "Precaution 2"]
}}
"""

    try:
        response = _call_gemini(prompt, config=_json_generate_config())
    except Exception as e:
        info = _classify_gemini_error(e)
        print(
            f"Error calling AI for prescription parsing | category={info['category']} "
            f"| http_status={info['http_status']} "
            f"| api_status={info['api_status']}."
        )
        return ParsePrescriptionResponse(
            success=False,
            is_prescription=False,
            error="AI prescription parsing failed. Please try again later."
        )

    try:
        result_json = clean_and_parse_json(response.text)
        print("OCR parse successful.")

        return ParsePrescriptionResponse(
            success=True,
            is_prescription=result_json.get("is_prescription", False),
            patient_name=result_json.get("patient_name"),
            doctor_name=result_json.get("doctor_name"),
            disease=result_json.get("disease"),
            medications=result_json.get("medications") or [],
            symptoms=result_json.get("symptoms") or [],
            precautions=result_json.get("precautions") or []
        )
    except Exception as e:
        print(f"Error parsing prescription response ({type(e).__name__}).")
        return ParsePrescriptionResponse(
            success=False,
            is_prescription=False,
            error="AI prescription parsing failed. Please try again later."
        )

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
