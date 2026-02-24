"""
AgriBot — Agricultural Disease Detection & Advisory Chatbot
============================================================
Multi-model pipeline:
  1. OpenAI  GPT-4o-mini        → image analysis  (vision)
  2. Google  Gemma-3-4B-IT      → image recognition (vision, Gemma-based)
  3. HF     AgriLlama 1B        → agricultural text-generation & advice
  4. Groq   Whisper-large-v3    → speech-to-text (voice input)
  5. Google  Gemini-3.1-Pro      → reasoning-powered disease prediction (via OpenRouter)
  6. Groq   Llama-3.3-70B       → multi-language translation

Flow:
  Audio ──► [Groq Whisper] ──► transcribed text ──┐
  Image ──► [OpenAI + Gemma + Gemini vision] ──► combined text description
       ──► AgriLlama_1B  ──► detailed diagnosis, causes, remedies,
                              solution steps & prevention plan
"""

import os
import json
import re
import base64
import threading
from collections.abc import Generator
from datetime import datetime
from pathlib import Path

import gradio as gr
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from groq import Groq
from huggingface_hub import InferenceClient
from openai import OpenAI

# ─── Load environment variables ─────────────────────────────────────
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# ─── Model identifiers ──────────────────────────────────────────────
OPENAI_VISION_MODEL = "gpt-4o-mini"                     # OpenAI vision
GEMMA_VISION_MODEL = "google/gemma-3-4b-it"              # Gemma 3 multimodal
AGRILLAMA_MODEL = "AnuradhaPoddar/AgriLlama_1B:featherless-ai"  # Agricultural LLM (via HF router)
GEMINI_MODEL = "google/gemini-3.1-pro-preview"           # Gemini reasoning (OpenRouter)

# ─── Initialise API clients ─────────────────────────────────────────
hf_client = InferenceClient(token=HF_TOKEN)

# HuggingFace router client for AgriLlama (OpenAI-compatible)
hf_router_client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_TOKEN or "dummy",
)

openai_client: OpenAI | None = None
if OPENAI_API_KEY:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)

groq_client: Groq | None = None
if GROQ_API_KEY:
    groq_client = Groq(api_key=GROQ_API_KEY)

openrouter_client: OpenAI | None = None
if OPENROUTER_API_KEY:
    openrouter_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )


# ══════════════════════════════════════════════════════════════════════
#  CONVERSATION MEMORY — persistent across sessions
# ══════════════════════════════════════════════════════════════════════

MEMORY_FILE = Path(__file__).parent / "memory.json"
MAX_MEMORY_ENTRIES = 50          # keep last N interactions
MAX_CONTEXT_ENTRIES = 10         # send last N as context to LLM


class ConversationMemory:
    """Persistent conversation memory stored as a JSON file.

    Each entry records:
      - timestamp
      - user_query  (text the farmer sent)
      - had_image   (whether an image was uploaded)
      - analyses     (image analysis summaries)
      - response     (AgriLlama advisory text)
    """

    def __init__(self, path: Path = MEMORY_FILE) -> None:
        self.path = path
        self.entries: list[dict] = []
        self._load()

    # ── persistence ─────────────────────────────────────────────────
    def _load(self) -> None:
        if self.path.exists():
            try:
                self.entries = json.loads(
                    self.path.read_text(encoding="utf-8")
                )
            except (json.JSONDecodeError, OSError):
                self.entries = []

    def _save(self) -> None:
        try:
            self.path.write_text(
                json.dumps(self.entries, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass  # non-critical — memory is best-effort

    # ── public API ──────────────────────────────────────────────────
    def add(self, user_query: str, had_image: bool,
            analyses: list[str], response: str) -> None:
        """Record one interaction."""
        self.entries.append({
            "timestamp": datetime.now().isoformat(),
            "user_query": user_query[:500],         # cap size
            "had_image": had_image,
            "analyses": [a[:300] for a in analyses],  # summaries only
            "response": response[:1500],
        })
        # Trim to MAX_MEMORY_ENTRIES
        if len(self.entries) > MAX_MEMORY_ENTRIES:
            self.entries = self.entries[-MAX_MEMORY_ENTRIES:]
        self._save()

    def get_context_messages(self) -> list[dict]:
        """Return past interactions formatted as chat messages for the LLM."""
        recent = self.entries[-MAX_CONTEXT_ENTRIES:]
        messages: list[dict] = []
        for entry in recent:
            user_part = entry.get("user_query", "")
            if entry.get("had_image"):
                user_part = f"[Image uploaded] {user_part}"
            messages.append({"role": "user", "content": user_part})
            messages.append({
                "role": "assistant",
                "content": entry.get("response", "")[:800],
            })
        return messages

    def get_summary(self) -> str:
        """Return a human-readable summary of memory contents."""
        if not self.entries:
            return "No past interactions stored yet."
        lines = [f"**{len(self.entries)}** past interaction(s) in memory:\n"]
        for i, e in enumerate(self.entries[-5:], 1):
            ts = e.get("timestamp", "?")[:16]
            q = e.get("user_query", "—")[:80]
            img = " 📷" if e.get("had_image") else ""
            lines.append(f"{i}. `{ts}`{img} — {q}")
        if len(self.entries) > 5:
            lines.insert(1, f"_(showing last 5 of {len(self.entries)})_\n")
        return "\n".join(lines)

    def clear(self) -> str:
        """Erase all stored memory."""
        self.entries = []
        self._save()
        return "🗑️ Memory cleared."


# Global memory instance
memory = ConversationMemory()

# ─── Prompt templates ───────────────────────────────────────────────

IMAGE_ANALYSIS_PROMPT = """\
You are an expert agricultural scientist. Analyse this image of a crop / plant
and describe everything you see in detail:

1. **Plant / Crop species** (if identifiable)
2. **Health status** — healthy, stressed, diseased, pest-damaged, nutrient-deficient
3. **Visible symptoms** — colour changes, spots, lesions, wilting, curling, mould, insects
4. **Severity** — mild / moderate / severe
5. **Possible disease or pest name** (if you can identify it)

Be thorough but concise.  Return ONLY the analysis, no disclaimers.
"""

AGRI_ADVICE_TEMPLATE = """\
You are AgriBot, an expert agricultural advisor.  Based on the analysis below,
provide a COMPREHENSIVE advisory response.

=== IMAGE ANALYSIS ===
{analysis}
=======================

{user_context}

Structure your response EXACTLY like this:

## 🔍 Detailed Diagnosis
Explain what disease / pest / deficiency has been identified. Describe the
pathogen or cause, the affected plant parts, and the stage of infection.

## ❓ Why This Occurred
Explain the ROOT CAUSES:
- Environmental factors (humidity, temperature, rainfall)
- Soil conditions (pH, drainage, nutrient levels)
- Pathogen / pest lifecycle and how it spreads
- Farming practices that may have contributed

## 💊 Remedies
Provide SPECIFIC treatments:
- **Chemical treatments**: fungicides / pesticides / fertilisers with names and dosage
- **Organic / biological treatments**: bio-agents, neem oil, compost tea, etc.
- **Application method**: foliar spray, soil drench, seed treatment, etc.

## 🛠️ How to Solve It — Step-by-Step Action Plan
1. **Immediate actions** (within 24-48 hours)
2. **Short-term treatments** (1-2 weeks)
3. **Long-term management** (rest of the season)

## 🛡️ How to Prevent It
- Crop rotation strategies
- Resistant / tolerant varieties to plant
- Soil management & sanitation practices
- Monitoring & early-warning techniques
- Optimal irrigation and fertilisation schedule

Be practical, specific, and actionable so a farmer can follow this advice directly.

"""

TEXT_ONLY_PROMPT = """\
You are AgriBot, an expert agricultural advisor.  A farmer asks:

{question}

Provide a comprehensive response covering:

## 🔍 Detailed Explanation
Explain the issue or topic in detail.

## ❓ Why This Occurs
Root causes and contributing factors.

## 💊 Remedies
Specific treatments, both chemical and organic.

## 🛠️ How to Solve It
Step-by-step action plan.

## 🛡️ How to Prevent It
Best farming practices and prevention strategies.

Be practical, specific, and actionable.
"""


# ══════════════════════════════════════════════════════════════════════
#  IMAGE ANALYSIS — OpenAI GPT-4o-mini
# ══════════════════════════════════════════════════════════════════════

def _encode_image_b64(image_path: str) -> tuple[str, str]:
    """Return (base64_data, mime_type) for an image file."""
    ext = Path(image_path).suffix.lower().lstrip(".")
    mime_map = {
        "jpg": "image/jpeg", "jpeg": "image/jpeg",
        "png": "image/png", "webp": "image/webp",
        "gif": "image/gif", "bmp": "image/bmp",
    }
    mime = mime_map.get(ext, "image/jpeg")
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return b64, mime


def analyze_image_openai(image_path: str) -> str:
    """Analyse a crop image with OpenAI GPT-4o-mini (vision)."""
    if not openai_client:
        return "[OpenAI analysis skipped — no API key configured]"
    try:
        b64, mime = _encode_image_b64(image_path)
        response = openai_client.chat.completions.create(
            model=OPENAI_VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": IMAGE_ANALYSIS_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime};base64,{b64}",
                            },
                        },
                    ],
                }
            ],
            max_tokens=1024,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:
        return f"[OpenAI analysis error: {exc}]"


# ══════════════════════════════════════════════════════════════════════
#  IMAGE ANALYSIS — Google Gemma-3-4B-IT  (via HF Inference API)
# ══════════════════════════════════════════════════════════════════════

def analyze_image_gemma(image_path: str) -> str:
    """Analyse a crop image with Google Gemma-3-4B-IT (vision)."""
    try:
        b64, mime = _encode_image_b64(image_path)
        response = hf_client.chat_completion(
            model=GEMMA_VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime};base64,{b64}",
                            },
                        },
                        {
                            "type": "text",
                            "text": IMAGE_ANALYSIS_PROMPT,
                        },
                    ],
                }
            ],
            max_tokens=1024,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:
        return f"[Gemma analysis error: {exc}]"


# ══════════════════════════════════════════════════════════════════════
#  IMAGE ANALYSIS — Gemini 3.1 Pro Preview (via OpenRouter, with reasoning)
# ══════════════════════════════════════════════════════════════════════

GEMINI_DISEASE_PROMPT = """\
You are an expert plant pathologist with decades of field experience.
Analyse this crop / plant image and predict the disease:

1. **Plant species** identified
2. **Disease name** (scientific and common name)
3. **Pathogen type** (fungal, bacterial, viral, pest, abiotic)
4. **Confidence level** (high / medium / low)
5. **Key visual evidence** that led to your diagnosis
6. **Disease stage** (early, intermediate, advanced)
7. **Similar diseases to rule out** (differential diagnosis)

Think step-by-step.  Be precise and scientific.
"""

GEMINI_CONFIRM_PROMPT = """\
Review your initial diagnosis carefully.  Consider:
- Could this be a different disease with similar symptoms?
- Are there any symptoms you may have overlooked?
- What is your final confirmed diagnosis and why?

Provide your FINAL confirmed prediction with reasoning.
"""


def analyze_image_gemini(image_path: str) -> str:
    """Analyse a crop image with Gemini 3.1 Pro Preview using multi-turn reasoning."""
    if not openrouter_client:
        return "[Gemini analysis skipped — no OPENROUTER_API_KEY configured]"
    try:
        b64, mime = _encode_image_b64(image_path)
        image_url = f"data:{mime};base64,{b64}"

        # ── First pass: initial diagnosis with reasoning ────────────
        response1 = openrouter_client.chat.completions.create(
            model=GEMINI_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": GEMINI_DISEASE_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url},
                        },
                    ],
                }
            ],
            max_tokens=1024,
            extra_body={"reasoning": {"enabled": True}},
        )

        first_msg = response1.choices[0].message
        first_content = first_msg.content or ""

        # Build multi-turn messages preserving reasoning_details
        assistant_msg: dict = {
            "role": "assistant",
            "content": first_content,
        }
        # Pass reasoning_details back if the model returned them
        reasoning_details = getattr(first_msg, "reasoning_details", None)
        if reasoning_details:
            assistant_msg["reasoning_details"] = reasoning_details

        # ── Second pass: confirm / refine with continued reasoning ──
        response2 = openrouter_client.chat.completions.create(
            model=GEMINI_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": GEMINI_DISEASE_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url},
                        },
                    ],
                },
                assistant_msg,
                {
                    "role": "user",
                    "content": GEMINI_CONFIRM_PROMPT,
                },
            ],
            max_tokens=1024,
            extra_body={"reasoning": {"enabled": True}},
        )

        confirmed = response2.choices[0].message.content or ""

        # Combine both passes for a thorough analysis
        result_parts = []
        if first_content:
            result_parts.append(f"**Initial Diagnosis:**\n{first_content}")
        if confirmed:
            result_parts.append(f"**Confirmed Prediction:**\n{confirmed}")

        return "\n\n".join(result_parts) if result_parts else first_content

    except Exception as exc:
        return f"[Gemini analysis error: {exc}]"


# ══════════════════════════════════════════════════════════════════════
#  TEXT GENERATION — AgriLlama 1B  (via HF Router, OpenAI-compatible)
# ══════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """\
You are AgriBot, an expert agricultural advisor with deep knowledge of crop
diseases, pests, soil science, and farming best practices.  You remember
previous conversations with this farmer and use that context to give
personalised, increasingly accurate advice.  When you notice patterns across
multiple queries (e.g. recurring diseases, same crop), proactively mention
them and adjust your recommendations.
"""


def generate_agrillama(prompt: str, memory_messages: list[dict] | None = None) -> str:
    """Generate advisory text with AgriLlama_1B via HuggingFace Router.

    Includes past conversation memory as multi-turn context.
    """
    try:
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]
        # Inject past memory as conversation turns
        if memory_messages:
            messages.extend(memory_messages)
        # Current user prompt
        messages.append({"role": "user", "content": prompt})

        completion = hf_router_client.chat.completions.create(
            model=AGRILLAMA_MODEL,
            messages=messages,
        )
        return completion.choices[0].message.content or ""
    except Exception as exc:
        return f"[AgriLlama generation error: {exc}]"


# ══════════════════════════════════════════════════════════════════════
#  SPEECH-TO-TEXT — Groq Whisper-large-v3
# ══════════════════════════════════════════════════════════════════════

def transcribe_audio(audio_path: str) -> str:
    """Transcribe an audio file to text using Groq Whisper-large-v3."""
    if not groq_client:
        return "[Speech-to-text unavailable — no GROQ_API_KEY configured]"
    if not audio_path or not os.path.exists(audio_path):
        return ""
    try:
        with open(audio_path, "rb") as audio_file:
            transcription = groq_client.audio.transcriptions.create(
                file=(os.path.basename(audio_path), audio_file.read()),
                model="whisper-large-v3",
                temperature=0,
                response_format="verbose_json",
            )
        return transcription.text or ""
    except Exception as exc:
        return f"[Transcription error: {exc}]"


# ══════════════════════════════════════════════════════════════════════
#  TRANSLATION — Groq Llama-3.3-70B-Versatile
# ══════════════════════════════════════════════════════════════════════

SUPPORTED_LANGUAGES = [
    "English (no translation)",
    "Tamil (தமிழ்)",
    "Telugu (తెలుగు)",
    "Hindi (हिंदी)",
    "Bengali (বাংলা)",
    "Marathi (मराठी)",
    "Gujarati (ગુજરાતી)",
    "Kannada (ಕನ್ನಡ)",
    "Malayalam (മലയാളം)",
    "Punjabi (ਪੰਜਾਬੀ)",
    "Odia (ଓଡ଼ିଆ)",
    "Urdu (اردو)",
    "Assamese (অসমীয়া)",
    "Spanish (Español)",
    "French (Français)",
    "Portuguese (Português)",
    "Arabic (العربية)",
    "Swahili (Kiswahili)",
    "Indonesian (Bahasa Indonesia)",
    "Thai (ไทย)",
    "Vietnamese (Tiếng Việt)",
    "Chinese (中文)",
    "Japanese (日本語)",
]


def translate_response(text: str, target_language: str) -> str:
    """Translate text to the target language using Groq Llama-3.3-70B-Versatile."""
    if not groq_client:
        return f"[Translation unavailable — no GROQ_API_KEY configured]\n\n{text}"
    try:
        lang_name = target_language.split(" (")[0]
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are a professional translator specialising in "
                        f"agricultural terminology. Translate the following "
                        f"text accurately into {lang_name}. Preserve all "
                        f"markdown formatting, headings (##), bullet points, "
                        f"bold text, and emojis exactly as they are. "
                        f"Do NOT add any commentary, preamble, or notes — "
                        f"return ONLY the translated text."
                    ),
                },
                {"role": "user", "content": text},
            ],
            max_tokens=4096,
        )
        return response.choices[0].message.content or text
    except Exception as exc:
        return f"[Translation error: {exc}]\n\n{text}"


# ══════════════════════════════════════════════════════════════════════
#  GOVERNMENT SCHEMES — Web Scraping
# ══════════════════════════════════════════════════════════════════════

SCHEMES_CACHE_FILE = Path(__file__).parent / "schemes_cache.json"
SCHEMES_CACHE_TTL = 3600 * 6  # refresh every 6 hours

# Sources to scrape
SCHEME_SOURCES = [
    {
        "name": "PM-KISAN",
        "url": "https://pmkisan.gov.in",
        "description": "Pradhan Mantri Kisan Samman Nidhi — ₹6,000/year direct income support to farmer families.",
        "category": "Income Support",
    },
    {
        "name": "PMFBY",
        "url": "https://pmfby.gov.in",
        "description": "Pradhan Mantri Fasal Bima Yojana — crop insurance scheme covering natural calamities, pests & diseases.",
        "category": "Crop Insurance",
    },
    {
        "name": "Soil Health Card",
        "url": "https://soilhealth.dac.gov.in",
        "description": "Free soil testing & nutrient recommendations. Get a Soil Health Card for your farm.",
        "category": "Soil & Nutrients",
    },
    {
        "name": "eNAM",
        "url": "https://enam.gov.in",
        "description": "Electronic National Agriculture Market — online trading portal for agricultural commodities.",
        "category": "Market Access",
    },
    {
        "name": "Kisan Credit Card (KCC)",
        "url": "https://www.nabard.org",
        "description": "Short-term credit for crop production, post-harvest, and consumption needs at subsidised interest rates.",
        "category": "Credit & Finance",
    },
    {
        "name": "RKVY — Rashtriya Krishi Vikas Yojana",
        "url": "https://rkvy.nic.in",
        "description": "State-driven scheme to boost public investment in agriculture and allied sectors.",
        "category": "Development",
    },
    {
        "name": "PKVY — Paramparagat Krishi Vikas Yojana",
        "url": "https://pgsindia-ncof.gov.in/PKVY/Index.aspx",
        "description": "Promotes organic farming through cluster approach with ₹50,000/ha support over 3 years.",
        "category": "Organic Farming",
    },
    {
        "name": "PMKSY — Pradhan Mantri Krishi Sinchayee Yojana",
        "url": "https://pmksy.gov.in",
        "description": "Per Drop More Crop — micro-irrigation (drip/sprinkler) subsidy up to 55-70%.",
        "category": "Irrigation",
    },
    {
        "name": "National Mission on Sustainable Agriculture",
        "url": "https://nmsa.dac.gov.in",
        "description": "Climate-resilient agriculture practices, rainfed area development, and soil health management.",
        "category": "Sustainability",
    },
    {
        "name": "Agriculture Infrastructure Fund",
        "url": "https://agriinfra.dac.gov.in",
        "description": "1 lakh crore financing for post-harvest management & community farming assets with 3% interest subvention.",
        "category": "Infrastructure",
    },
]


def _scrape_scheme_details(url: str, timeout: int = 10) -> dict:
    """Scrape a government scheme website for additional details."""
    info = {"headlines": [], "updates": [], "links": []}
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers, timeout=timeout, verify=False)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Extract headlines / important text from headings
        for tag in soup.find_all(["h1", "h2", "h3", "h4"], limit=8):
            text = tag.get_text(strip=True)
            if text and len(text) > 5:
                info["headlines"].append(text[:200])

        # Extract marquee / news / notification text
        for tag in soup.find_all(
            ["marquee", "li", "p", "span"],
            string=re.compile(
                r"(scheme|farmer|kisan|crop|subsid|benefit|apply|registr"
                r"|eligib|document|income|insur|loan|hectare|deadline)",
                re.IGNORECASE,
            ),
            limit=10,
        ):
            text = tag.get_text(strip=True)
            if text and 20 < len(text) < 500:
                info["updates"].append(text[:300])

        # Collect important links
        for a_tag in soup.find_all("a", href=True, limit=20):
            href = a_tag["href"]
            link_text = a_tag.get_text(strip=True)
            if link_text and any(
                kw in link_text.lower()
                for kw in [
                    "apply", "register", "download", "guideline",
                    "benefit", "status", "eligib", "form",
                ]
            ):
                full_url = href if href.startswith("http") else f"{url.rstrip('/')}/{href.lstrip('/')}"
                info["links"].append({"text": link_text[:100], "url": full_url})

    except Exception:
        pass  # scraping is best-effort
    return info


def _load_schemes_cache() -> dict | None:
    """Load cached scheme data if still fresh."""
    if SCHEMES_CACHE_FILE.exists():
        try:
            data = json.loads(SCHEMES_CACHE_FILE.read_text(encoding="utf-8"))
            cached_at = data.get("timestamp", 0)
            if datetime.now().timestamp() - cached_at < SCHEMES_CACHE_TTL:
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return None


def _save_schemes_cache(data: dict) -> None:
    """Save scheme data to cache."""
    try:
        data["timestamp"] = datetime.now().timestamp()
        SCHEMES_CACHE_FILE.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError:
        pass


def fetch_government_schemes(query: str = "") -> str:
    """Fetch and display government agriculture schemes for farmers.

    Scrapes official websites for the latest updates and returns
    a formatted markdown summary.
    """
    # Try cache first
    cached = _load_schemes_cache()
    if cached and not query:
        schemes_data = cached.get("schemes", [])
    else:
        schemes_data = []
        for scheme in SCHEME_SOURCES:
            entry = {
                "name": scheme["name"],
                "url": scheme["url"],
                "description": scheme["description"],
                "category": scheme["category"],
                "scraped": _scrape_scheme_details(scheme["url"]),
            }
            schemes_data.append(entry)
        _save_schemes_cache({"schemes": schemes_data})

    # Filter by query if provided
    if query:
        q = query.lower()
        schemes_data = [
            s for s in schemes_data
            if q in s["name"].lower()
            or q in s["description"].lower()
            or q in s["category"].lower()
            or any(q in h.lower() for h in s.get("scraped", {}).get("headlines", []))
            or any(q in u.lower() for u in s.get("scraped", {}).get("updates", []))
        ]

    if not schemes_data:
        return (
            f"No schemes found matching **\"{query}\"**. "
            "Try keywords like: insurance, credit, organic, irrigation, subsidy."
        )

    # Build formatted output
    parts = [
        "# 🏆 Government Agriculture Schemes for Farmers\n",
        f"_Found **{len(schemes_data)}** scheme(s)"
        + (f" matching \"{query}\"" if query else "")
        + f" — Last updated: {datetime.now().strftime('%d %b %Y, %H:%M')}_\n",
    ]

    for s in schemes_data:
        scraped = s.get("scraped", {})
        parts.append(f"\n---\n\n### 🏢 {s['name']}")
        parts.append(f"**Category:** {s['category']}")
        parts.append(f"**Website:** [{s['url']}]({s['url']})")
        parts.append(f"\n{s['description']}")

        # Scraped headlines
        headlines = scraped.get("headlines", [])
        if headlines:
            parts.append("\n**Latest Headlines:**")
            for h in headlines[:4]:
                parts.append(f"- {h}")

        # Scraped updates / news
        updates = scraped.get("updates", [])
        if updates:
            parts.append("\n**Key Information:**")
            for u in updates[:4]:
                parts.append(f"- {u}")

        # Important links
        links = scraped.get("links", [])
        if links:
            parts.append("\n**Quick Links:**")
            for lnk in links[:4]:
                parts.append(f"- [{lnk['text']}]({lnk['url']})")

    parts.append(
        "\n\n---\n_💡 Tip: Ask AgriBot for help understanding "
        "or applying to any of these schemes._"
    )
    return "\n".join(parts)


# Keywords that trigger automatic scheme lookup
_SCHEME_KEYWORDS = re.compile(
    r"\b(scheme|government|subsid|pm.?kisan|pmfby|insurance|credit|kcc"
    r"|loan|yojana|grant|benefit|sarkari|welfare|policy|nidhi|fasal"
    r"|organic.*farm|irrigation.*scheme|soil.*health.*card|enam"
    r"|rkvy|pkvy|pmksy|nmsa|infra.*fund|agri.*fund"
    r"|how.*apply|eligib|register.*scheme|government.*help"
    r"|financial.*assist|agricult.*scheme|farmer.*scheme)\b",
    re.IGNORECASE,
)


def _is_scheme_query(text: str) -> bool:
    """Detect whether the user is asking about government schemes."""
    return bool(_SCHEME_KEYWORDS.search(text))


def _extract_scheme_search_term(text: str) -> str:
    """Try to pull a useful search keyword from the user's message."""
    # Look for specific scheme names or categories the user mentioned
    specific = re.search(
        r"(insurance|credit|organic|irrigation|soil|market|enam"
        r"|subsid|infra|loan|kisan|fasal|pmfby|kcc|rkvy|pkvy|pmksy)",
        text, re.IGNORECASE,
    )
    return specific.group(0).lower() if specific else ""


# ══════════════════════════════════════════════════════════════════════
#  MAIN CHAT PIPELINE
# ══════════════════════════════════════════════════════════════════════

def process_message(
    user_text: str,
    image_path: str | None,
    history: list,
) -> Generator[str, None, None]:
    """
    End-to-end pipeline:
      image  ──► OpenAI + Gemma analysis  ──► AgriLlama advice
      text   ──► AgriLlama advice
    """
    # ── No input ────────────────────────────────────────────────────
    if not user_text and not image_path:
        yield (
            "👋 Welcome to **AgriBot**!\n\n"
            "Please upload a photo of your crop / plant, or type your "
            "agricultural question below to get started.\n\n"
            "💡 You can also ask about **government agriculture schemes** "
            "(e.g. \"What government schemes are available for crop insurance?\")."
        )
        return

    # ── GOVERNMENT SCHEMES (auto-detect) ────────────────────────────
    scheme_info: str = ""
    if user_text and _is_scheme_query(user_text):
        yield "🔍 **Searching government agriculture schemes…**"
        search_term = _extract_scheme_search_term(user_text)
        scheme_info = fetch_government_schemes(search_term)

    # ── IMAGE PATH ──────────────────────────────────────────────────
    analyses: list[str] = []
    if image_path:
        yield "🔄 **Analysing image with OpenAI GPT-4o-mini…**"

        openai_result = analyze_image_openai(image_path)
        if openai_result and not openai_result.startswith("["):
            analyses.append(
                f"### 🤖 OpenAI GPT-4o-mini Analysis\n{openai_result}"
            )

        yield "🔄 **Analysing image with Google Gemma-3-4B-IT…**"

        gemma_result = analyze_image_gemma(image_path)
        if gemma_result and not gemma_result.startswith("["):
            analyses.append(
                f"### 🔬 Google Gemma-3-4B-IT Analysis\n{gemma_result}"
            )

        yield "🔄 **Predicting disease with Gemini 3.1 Pro (reasoning)…**"

        gemini_result = analyze_image_gemini(image_path)
        if gemini_result and not gemini_result.startswith("["):
            analyses.append(
                f"### 🧠 Gemini 3.1 Pro Disease Prediction (with reasoning)\n{gemini_result}"
            )

        # Show analyses that failed (for transparency)
        if openai_result and openai_result.startswith("["):
            analyses.append(openai_result)
        if gemma_result and gemma_result.startswith("["):
            analyses.append(gemma_result)
        if gemini_result and gemini_result.startswith("["):
            analyses.append(gemini_result)

    # ── BUILD AGRILLAMA PROMPT ──────────────────────────────────────
    if analyses:
        combined = "\n\n".join(analyses)
        user_ctx = (
            f"**Farmer's additional note:** {user_text}" if user_text else ""
        )
        llm_prompt = AGRI_ADVICE_TEMPLATE.format(
            analysis=combined, user_context=user_ctx
        )
    else:
        llm_prompt = TEXT_ONLY_PROMPT.format(question=user_text)

    yield "🔄 **Generating agricultural advice with AgriLlama 1B…**"

    # Retrieve past memory for context
    mem_ctx = memory.get_context_messages()
    advice = generate_agrillama(llm_prompt, memory_messages=mem_ctx)

    # ── ASSEMBLE FINAL RESPONSE ─────────────────────────────────────
    parts: list[str] = []

    if analyses:
        parts.append("## 📸 Image Analysis Results\n")
        for a in analyses:
            parts.append(a)
        parts.append("\n---\n")

    parts.append("## 🌾 AgriLlama Advisory\n")
    parts.append(advice)

    # ── Append scraped government schemes if relevant ───────────────
    if scheme_info:
        parts.append("\n---\n")
        parts.append(scheme_info)

    final_response = "\n\n".join(parts)

    # ── Save to memory ──────────────────────────────────────────────
    memory.add(
        user_query=user_text or "(image only)",
        had_image=bool(image_path),
        analyses=analyses,
        response=final_response,
    )

    yield final_response


# ══════════════════════════════════════════════════════════════════════
#  GRADIO CHAT INTERFACE
# ══════════════════════════════════════════════════════════════════════

def chat_handler(
    message: dict,
    history: list,
    audio: str | None = None,
    language: str = "English (no translation)",
):
    """Gradio Chatbot handler — accepts text + optional image + optional audio + language."""
    text = message.get("text", "") or ""
    files = message.get("files", [])
    image_path = files[0] if files else None

    # ── Transcribe audio if provided ────────────────────────────────
    if audio:
        yield "🎙️ **Transcribing your voice with Whisper-large-v3…**"
        transcript = transcribe_audio(audio)
        if transcript and not transcript.startswith("["):
            text = f"{text} {transcript}".strip() if text else transcript
        elif transcript.startswith("["):
            yield transcript  # show error to user

    # ── Process through the main pipeline ───────────────────────────
    final_response = ""
    for chunk in process_message(text, image_path, history):
        final_response = chunk
        yield chunk

    # ── Translate if a non-English language is selected ───────────
    needs_translation = (
        language
        and language != "English (no translation)"
        and final_response
        and not final_response.startswith("👋")
    )
    if needs_translation:
        lang_name = language.split(" (")[0]
        yield f"🌐 **Translating response to {lang_name}…**"
        translated = translate_response(final_response, language)
        yield translated


CUSTOM_CSS = """
.gradio-container { max-width: 960px !important; margin: auto; }
"""

with gr.Blocks(title="🌾 AgriBot") as demo:
    gr.Markdown(
        """
# 🌾 AgriBot — Agricultural Disease Detection & Advisory Chatbot

"""
    )

    # ── Memory controls ─────────────────────────────────────────────
    with gr.Accordion("🧠 Conversation Memory", open=False):
        gr.Markdown(
            "AgriBot remembers past interactions to give better, "
            "personalised advice over time."
        )
        memory_display = gr.Markdown(value=memory.get_summary())
        with gr.Row():
            btn_refresh = gr.Button("🔄 Refresh Memory", size="sm")
            btn_clear = gr.Button("🗑️ Clear Memory", variant="stop", size="sm")

        def _refresh_memory():
            return memory.get_summary()

        def _clear_memory():
            memory.clear()
            return memory.get_summary()

        btn_refresh.click(fn=_refresh_memory, outputs=memory_display)
        btn_clear.click(fn=_clear_memory, outputs=memory_display)

    # ── Audio input for voice recording ─────────────────────────────
    audio_input = gr.Audio(
        sources=["microphone", "upload"],
        type="filepath",
        label="🎙️ Voice Input (optional) — record or upload audio",
    )

    # ── Language selector for translation ───────────────────────────
    language_selector = gr.Dropdown(
        choices=SUPPORTED_LANGUAGES,
        value="English (no translation)",
        label="🌐 Response Language — translate the advisory into your language",
        interactive=True,
    )

    chat = gr.ChatInterface(
        fn=chat_handler,
        multimodal=True,
        additional_inputs=[audio_input, language_selector],
        chatbot=gr.Chatbot(
            height=550,
            placeholder=(
                "📷 Upload a crop image, type, or record a voice message…"
            ),
        ),
        textbox=gr.MultimodalTextbox(
            placeholder="Describe your crop issue, upload an image, or use the mic above…",
            file_count="single",
            file_types=["image"],
        ),
    )

    gr.Markdown(
        """
---
<center>
Built by Team PRIONEX for the GenAI Hackathon ;
</center>
"""
    )

# ─── Launch ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7880,
        share=False,
        css=CUSTOM_CSS,
    )
