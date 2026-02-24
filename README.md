# 🌾 AgriBot — Agricultural Disease Detection & Advisory Chatbot

A multi-model AI chatbot that detects crop diseases from images and provides
comprehensive agricultural advice including diagnosis, causes, remedies,
solutions, and prevention strategies.

## Architecture

```
┌─────────────────┐     ┌──────────────────────┐
│   User uploads   │────►│  OpenAI GPT-4o-mini  │──┐
│   crop image     │     │  (image analysis)    │  │
└─────────────────┘     └──────────────────────┘  │  ┌─────────────────────┐
                                                   ├─►│  AgriLlama 1B       │──► Advisory
┌─────────────────┐     ┌──────────────────────┐  │  │  (text generation)  │    Response
│   User types     │────►│  Gemma-3-4B-IT       │──┘  └─────────────────────┘
│   question       │     │  (image recognition) │
└─────────────────┘     └──────────────────────┘
```

### Models Used

| Model                         | Provider             | Purpose                                                   |
| ----------------------------- | -------------------- | --------------------------------------------------------- |
| `gpt-4o-mini`                 | OpenAI               | Image analysis — detects diseases, pests, nutrient issues |
| `google/gemma-3-4b-it`        | Google (HuggingFace) | Image recognition — Gemma 3 with native vision            |
| `AnuradhaPoddar/AgriLlama_1B` | HuggingFace          | Agricultural text generation & advisory                   |

## Setup

### 1. Clone & Install

```bash
git clone <repo-url>
cd "genAi hackathon"
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # Linux/Mac

pip install -e .
```

### 2. Configure API Keys

Copy the example environment file and add your keys:

```bash
copy .env.example .env
```

Edit `.env` and fill in:

```env
OPENAI_API_KEY=sk-...         # https://platform.openai.com/api-keys
HF_API_TOKEN=hf_...           # https://huggingface.co/settings/tokens
```

> **Note:** The HuggingFace token needs **read** access. If using gated models,
> make sure you've accepted the model license on HuggingFace first.

### 3. Run

```bash
python main.py
```

Open your browser at **http://localhost:7860**

## Usage

- **Image mode:** Upload a photo of a diseased/affected crop and AgriBot will
  analyse it with both OpenAI and Gemma, then generate detailed advice.
- **Text mode:** Type your agricultural question directly.
- **Combined:** Upload an image AND add context ("These are my tomato plants
  after heavy rain").

## Response Format

Every response includes 5 detailed sections:

1. **🔍 Detailed Diagnosis** — what the issue is
2. **❓ Why This Occurred** — root causes and contributing factors
3. **💊 Remedies** — chemical and organic treatments with dosages
4. **🛠️ How to Solve It** — step-by-step action plan
5. **🛡️ How to Prevent It** — best practices for the future

## Tech Stack

- **Python 3.10+**
- **Gradio** — Chat UI with multimodal support
- **OpenAI API** — GPT-4o-mini vision
- **HuggingFace Inference API** — Gemma 3 + AgriLlama
- **python-dotenv** — Environment management

## License

Built for the GenAI Hackathon 2026.
