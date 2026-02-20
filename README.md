# MySarkar — FastAPI & ML/AI Services Documentation

> **Complete technical documentation of all AI/ML components, models, pipelines, and API endpoints.**

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [ML Model Inventory](#2-ml-model-inventory)
3. [FastAPI Application (app/main.py)](#3-fastapi-application)
4. [RAG Service — AI Chatbot Engine](#4-rag-service)
5. [OCR Pipeline — Document Intelligence](#5-ocr-pipeline)
6. [Translation Pipeline — IndicTrans2 + Gemini](#6-translation-pipeline)
7. [Hate Speech Detection — sklearn Classifier](#7-hate-speech-detection)
8. [Text-to-Speech Service — gTTS](#8-text-to-speech-service)
9. [Document Classification — SentenceTransformers](#9-document-classification)
10. [Geolocation Service](#10-geolocation-service)
11. [Backend ML — Vector Search & Eligibility AI](#11-backend-ml)
12. [Authentication — Shared JWT](#12-authentication)
13. [API Endpoint Reference](#13-api-endpoint-reference)
14. [Data Flow Diagrams](#14-data-flow-diagrams)
15. [Dependencies](#15-dependencies)

---

## 1. Architecture Overview

The ML/AI layer runs as a **FastAPI microservice** (default port 8000) that communicates with:

- The **Node.js backend** (port 5000) for scheme vector search
- The **React frontend** (port 3000) for user-facing AI features
- **External APIs**: Google Gemini, ipapi.co, OpenStreetMap Nominatim

```
┌─────────────────────────────────────────────────────────────────┐
│                     FastAPI AI Hub (Port 8000)                   │
│                                                                 │
│  ┌───────────┐  ┌──────────┐  ┌──────────────┐  ┌───────────┐ │
│  │ RAG       │  │ OCR      │  │ Translation  │  │ Hate      │ │
│  │ Service   │  │ Service  │  │ Service      │  │ Speech    │ │
│  │ (Gemini)  │  │(Tesseract│  │ (IndicTrans2 │  │ Detector  │ │
│  │           │  │ +OpenCV) │  │  + Gemini)   │  │ (sklearn) │ │
│  └─────┬─────┘  └────┬─────┘  └──────┬───────┘  └─────┬─────┘ │
│        │              │               │                │       │
│  ┌─────┴─────┐  ┌────┴─────┐  ┌──────┴───────┐  ┌─────┴─────┐ │
│  │ TTS       │  │ Doc      │  │ Location     │  │ File      │ │
│  │ Service   │  │ Classify │  │ Service      │  │ Handler   │ │
│  │ (gTTS)    │  │(SentTrans│  │ (ipapi+OSM)  │  │(SentTrans)│ │
│  └───────────┘  └──────────┘  └──────────────┘  └───────────┘ │
│                                                                 │
│  Shared JWT Auth (same secret as Node.js backend)              │
└─────────────────────────────────────────────────────────────────┘
         │                              │
         ▼                              ▼
┌─────────────────┐           ┌────────────────────┐
│ Node.js Backend │           │ MongoDB Atlas       │
│ (Vector Search  │           │ (schemes, users,    │
│  at port 5000)  │           │  applications)      │
└─────────────────┘           └────────────────────┘
```

---

## 2. ML Model Inventory

Every model actually loaded and used in the codebase:

| #   | Model                                        | Type                      | Parameters    | Location                                                                       | Purpose                                                                   |
| --- | -------------------------------------------- | ------------------------- | ------------- | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------- |
| 1   | **Google Gemini 1.5 Flash**                  | Large Language Model      | Cloud API     | `app/services/rag_service.py`, `backend/services/geminiEligibility.service.js` | RAG chatbot, eligibility quiz generation & evaluation, form-fill guidance |
| 2   | **Google Gemini 2.0 Flash Exp**              | Large Language Model      | Cloud API     | `app/services/translation_service.py`                                          | LLM-based English↔Indic translation                                       |
| 3   | **AI4Bharat IndicTrans2-indic-en-dist-200M** | Seq2Seq Transformer       | 200M          | `app/utils/translator.py`                                                      | Neural machine translation: Hindi/Bengali/Odia/Kannada → English          |
| 4   | **sentence-transformers/all-MiniLM-L6-v2**   | Sentence Embedding        | 22M           | `app/utils/file_handler.py`                                                    | Document semantic classification via cosine similarity                    |
| 5   | **Xenova/all-MiniLM-L6-v2**                  | Sentence Embedding (ONNX) | 22M           | `backend/controllers/scheme.controller.js`, `backend/utils/searchSchemes.js`   | Scheme text → 384-dim embeddings for MongoDB vector search                |
| 6   | **sklearn Classifier + TF-IDF Vectorizer**   | Traditional ML            | Pickle files  | `app/main.py`, `Hate-Speech/app.py`                                            | Binary hate speech classification                                         |
| 7   | **Tesseract OCR**                            | Computer Vision           | System binary | `app/services/ocr_service.py`, `app/utils/ocr_utils.py`                        | Document text extraction (English + Hindi + Bengali)                      |
| 8   | **gTTS (Google TTS)**                        | Text-to-Speech            | Cloud API     | `app/services/tts_service.py`                                                  | Audio generation in English, Hindi, Bengali                               |
| 9   | **Twilio Polly.Aditi / alice**               | Cloud TTS                 | Cloud API     | `ivrsystem/ivr_handler.py`                                                     | Hindi/English voice for IVR phone calls                                   |

---

## 3. FastAPI Application

**File:** `fastAPI/app/main.py`

### 3.1 Initialization Flow

```python
# 1. Create FastAPI app
app = FastAPI(title="AI Services API")

# 2. Add CORS middleware (all origins for dev)
app.add_middleware(CORSMiddleware, allow_origins=["*"], ...)

# 3. Include sub-routers
app.include_router(document_router)  # /documents
app.include_router(ocr_router)       # /ocr

# 4. Initialize singleton services
ocr_service = OCRService()
translation_service = TranslationService()
tts_service = TTSService()
rag_service = RAGService()

# 5. Load ML models (hate speech)
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# 6. Download NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
```

### 3.2 Top-Level Endpoints

| Method | Endpoint             | Request Body                                | Response                                  | ML Models Used                          |
| ------ | -------------------- | ------------------------------------------- | ----------------------------------------- | --------------------------------------- |
| `GET`  | `/`                  | —                                           | `"AI Services API is running"`            | None                                    |
| `POST` | `/chat`              | `ChatRequest {message, language}`           | `ChatResponse {response, audio_url, ...}` | Gemini 1.5 Flash (RAG)                  |
| `POST` | `/analyze-form`      | `AnalyzeFormRequest {image_data, language}` | `{extracted_text, form_help, audio}`      | Tesseract OCR + Gemini 1.5 Flash + gTTS |
| `POST` | `/generate-audio`    | `{text, language}`                          | `{audio: base64_mp3}`                     | gTTS                                    |
| `POST` | `/translate`         | `{text, language}`                          | `{translated_text}`                       | IndicTrans2 200M                        |
| `POST` | `/detect-hatespeech` | `{text}`                                    | `{prediction: 0/1}`                       | TF-IDF + sklearn classifier             |
| `GET`  | `/health`            | —                                           | `{status, services, version}`             | None                                    |
| `POST` | `/debug/token`       | `{token}`                                   | JWT payload                               | None (JWT decode)                       |

---

## 4. RAG Service — AI Chatbot Engine

**File:** `fastAPI/app/services/rag_service.py`
**Model:** Google Gemini 1.5 Flash
**Pattern:** Retrieval-Augmented Generation (RAG)

### 4.1 How It Works

```
User Query ("farmer loan scheme in West Bengal")
         │
         ▼
┌────────────────────────┐
│ 1. RETRIEVAL           │
│    Call Node.js backend │
│    POST /api/v1/        │
│    schemes/search       │
│    (vector search)      │
│                        │
│    Returns top 5       │
│    matching schemes    │
│    with cosine scores  │
└────────┬───────────────┘
         │
         ▼
┌────────────────────────┐
│ 2. CONTEXT BUILDING    │
│    Format schemes into │
│    text block +        │
│    hardcoded govt      │
│    knowledge base:     │
│    - Insurance         │
│    - Healthcare        │
│    - Education         │
│    - Employment        │
│    - Digital Services  │
│    - Financial Services│
│    - Social Welfare    │
└────────┬───────────────┘
         │
         ▼
┌────────────────────────┐
│ 3. GENERATION          │
│    Gemini 1.5 Flash    │
│    prompt:             │
│    "You are an Indian  │
│     Govt Services      │
│     Assistant.         │
│     Query: {query}     │
│     Schemes: {context} │
│     Respond with       │
│     helpful info."     │
└────────┬───────────────┘
         │
         ▼
     AI Response
```

### 4.2 Key Methods

| Method                                  | Purpose                          | Input                           | Output                                                               |
| --------------------------------------- | -------------------------------- | ------------------------------- | -------------------------------------------------------------------- |
| `search_schemes(message, language)`     | Main RAG entry point             | User message + language code    | AI-generated response string                                         |
| `generate_form_help(fields, language)`  | Form-filling guidance            | OCR-extracted fields + language | Step-by-step instructions                                            |
| `get_universal_help(message, language)` | Alias for `search_schemes`       | Same                            | Same                                                                 |
| `_get_vectorized_schemes(query)`        | Calls Node.js vector search      | Query string                    | List of matching schemes                                             |
| `_format_schemes_for_context(schemes)`  | Formats top 5 results            | Scheme list                     | Text block for prompt                                                |
| `_get_government_services_context()`    | Returns hardcoded knowledge base | —                               | Large context string                                                 |
| `_get_basic_schemes_data()`             | Fallback if vector search fails  | —                               | 5 major schemes (PM-KISAN, Ayushman Bharat, Mudra, MGNREGA, PM Awas) |

### 4.3 Fallback Strategy

```
Vector Search (Node.js backend)
    │
    ├── Success → Use retrieved schemes as context
    │
    └── Failure → Use hardcoded basic schemes data
                   (5 major schemes always available)
```

---

## 5. OCR Pipeline — Document Intelligence

### 5.1 OCR Service

**File:** `fastAPI/app/services/ocr_service.py`
**Model:** Tesseract OCR (system binary)

| Method                                | What It Does                                                                                  |
| ------------------------------------- | --------------------------------------------------------------------------------------------- |
| `extract_text_from_image(image_data)` | Decodes base64/bytes → PIL Image → preprocess → Tesseract → detect fields → classify document |
| `_preprocess_image(image)`            | OpenCV: grayscale + binary threshold. Fallback: PIL grayscale                                 |
| `_detect_form_fields(text)`           | Regex patterns for: name, email, phone, address, date, signature, amount                      |
| `classify_document(text)`             | Keyword-based classification: Aadhaar, PAN, Passport, DL, Voter ID, Birth Certificate         |

### 5.2 Advanced OCR Utils

**File:** `fastAPI/app/utils/ocr_utils.py`

| Function                      | Technique                                                                        |
| ----------------------------- | -------------------------------------------------------------------------------- |
| `_correct_orientation(image)` | Tesseract OSD (Orientation & Script Detection) → auto-rotate                     |
| `_preprocess_pil(image)`      | PIL: grayscale → `ImageEnhance.Contrast(2.0)` → binary threshold (150)           |
| `_preprocess_cv(image)`       | OpenCV: grayscale → `fastNlMeansDenoising(h=30)` → `adaptiveThreshold(GAUSSIAN)` |
| `preprocess_image(image)`     | Orchestrator: correct orientation → apply best available preprocessing           |
| `ocr_image(image)`            | Full pipeline: preprocess → `pytesseract.image_to_string(lang='eng+hin+ben')`    |
| `image_bytes_to_pil(data)`    | Converts base64 string or raw bytes to PIL Image                                 |

### 5.3 Complete OCR Flow

```
Image Input (base64 or file upload)
         │
         ▼
┌─────────────────────────┐
│ 1. DECODE & ORIENT      │
│    base64 → PIL Image   │
│    Tesseract OSD →      │
│    auto-rotate          │
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│ 2. PREPROCESS           │
│    OpenCV available?    │
│    ├── Yes: grayscale   │
│    │   → denoise        │
│    │   → adaptive       │
│    │     threshold      │
│    └── No: PIL          │
│        grayscale →      │
│        contrast → bin   │
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│ 3. OCR EXTRACTION       │
│    Tesseract with       │
│    lang='eng+hin+ben'   │
│    (English + Hindi +   │
│     Bengali support)    │
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│ 4. FIELD DETECTION      │
│    Regex NER:           │
│    - Name: /name\s*:/i  │
│    - Email: /@.+\./     │
│    - Phone: /\d{10}/    │
│    - Date: /\d{2}[/-]/  │
│    - Amount: /₹|rs/i    │
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│ 5. DOCUMENT CLASSIFY    │
│    Keyword matching:    │
│    "aadhaar"/"uid" →    │
│      aadhaar_card       │
│    "permanent account"  │
│      → pan_card         │
│    "passport" →         │
│      passport           │
│    etc.                 │
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│ 6. AI FORM HELP         │
│    Gemini 1.5 Flash     │
│    generates step-by-   │
│    step filling guide   │
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│ 7. TRANSLATE + TTS      │
│    Translate guide to   │
│    user's language →    │
│    Generate audio MP3   │
│    via gTTS             │
└─────────────────────────┘
```

---

## 6. Translation Pipeline

MySarkar uses **two separate translation systems** for different directions:

### 6.1 Neural Translation — IndicTrans2 (Indic → English)

**File:** `fastAPI/app/utils/translator.py`
**Model:** `ai4bharat/indictrans2-indic-en-dist-200M`
**Framework:** HuggingFace Transformers + IndicTransToolkit

```python
# Model loading
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit import IndicProcessor

tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indictrans2-indic-en-dist-200M", trust_remote_code=True)
model = AutoModelForSeq2SeqLM.from_pretrained("ai4bharat/indictrans2-indic-en-dist-200M", trust_remote_code=True)
ip = IndicProcessor(inference=True)
```

| Property                | Value                                                                             |
| ----------------------- | --------------------------------------------------------------------------------- |
| **Model Size**          | 200M parameters                                                                   |
| **Architecture**        | Seq2Seq Transformer                                                               |
| **Device**              | CUDA if available, else CPU                                                       |
| **Direction**           | Indic → English ONLY                                                              |
| **Beam Search**         | num_beams=4, max_length=256                                                       |
| **Supported Languages** | Hindi (`hin_Deva`), Bengali (`ben_Beng`), Odia (`ory_Orya`), Kannada (`kan_Knda`) |

**Translation Flow:**

```python
def translate_text(text, src_lang):
    # 1. Map language code: "hi" → "hin_Deva"
    # 2. Preprocess with IndicProcessor
    batch = ip.preprocess_batch([text], src_lang=lang_code, tgt_lang="eng_Latn")
    # 3. Tokenize
    inputs = tokenizer(batch, return_tensors="pt", padding=True).to(device)
    # 4. Generate with beam search
    outputs = model.generate(**inputs, num_beams=4, max_length=256)
    # 5. Decode
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    # 6. Postprocess
    result = ip.postprocess_batch(decoded, lang="eng_Latn")
    return result[0]
```

### 6.2 LLM Translation — Gemini 2.0 (Any → Any)

**File:** `fastAPI/app/services/translation_service.py`
**Model:** Google Gemini 2.0 Flash Exp

| Method                              | Purpose                                                                                     |
| ----------------------------------- | ------------------------------------------------------------------------------------------- |
| `translate_text(text, target_lang)` | Translates via Gemini prompt. Skips if target is English. Supports: English, Hindi, Bengali |
| `detect_language(text)`             | Asks Gemini to classify text as English/Hindi/Bengali                                       |

**When each system is used:**

- **IndicTrans2** → Called via `/translate` endpoint (neural, higher quality for Indic→EN)
- **Gemini 2.0** → Called internally by `TranslationService` class (flexible, any direction)

---

## 7. Hate Speech Detection

**Files:** `fastAPI/app/main.py` (API endpoint), `fastAPI/Hate-Speech/app.py` (standalone script)
**Models:** `vectorizer.pkl` (TF-IDF), `model.pkl` (sklearn classifier)

### 7.1 Preprocessing Pipeline

```python
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()                          # Step 1: Lowercase
    text = nltk.word_tokenize(text)              # Step 2: Tokenize
    text = [w for w in text if w.isalnum()]      # Step 3: Remove non-alphanumeric
    text = [w for w in text                      # Step 4: Remove stopwords
            if w not in stopwords.words('english')
            and w not in string.punctuation]
    text = [ps.stem(w) for w in text]            # Step 5: Porter stemming
    text = [w for w in text                      # Step 6: Remove noise tokens
            if w not in ['rt', 'http', 'like']]
    return " ".join(text)
```

### 7.2 Inference Pipeline

```
Input Text
    │
    ▼
transform_text()          ← NLTK tokenize + stem + clean
    │
    ▼
tfidf.transform([text])   ← Vectorize with loaded TF-IDF
    │
    ▼
model.predict(vector)     ← sklearn binary classification
    │
    ▼
Output: 1 = Hate Speech, 0 = Not Hate Speech
```

### 7.3 API Endpoint

```
POST /detect-hatespeech
Body: { "text": "some user input" }
Response: { "prediction": 0 }   // 0 = safe, 1 = hate
```

**Frontend Integration:** The `Community_CreatePost` component calls this endpoint before allowing any post to be published. If hate speech is detected, the post is blocked with a warning.

---

## 8. Text-to-Speech Service

**File:** `fastAPI/app/services/tts_service.py`
**Library:** gTTS (Google Text-to-Speech)

### 8.1 How It Works

```python
from gtts import gTTS
import base64, io

class TTSService:
    def text_to_speech(self, text, language="en"):
        text = text[:500]  # Truncate to 500 chars

        lang_map = {"en": "en", "hi": "hi", "bn": "bn"}
        lang_code = lang_map.get(language, "en")

        tts = gTTS(text=text, lang=lang_code)
        mp3_buffer = io.BytesIO()
        tts.write_to_fp(mp3_buffer)

        audio_base64 = base64.b64encode(mp3_buffer.getvalue()).decode()
        return f"data:audio/mp3;base64,{audio_base64}"
```

| Property          | Value                                             |
| ----------------- | ------------------------------------------------- |
| **Max Input**     | 500 characters                                    |
| **Languages**     | English (en), Hindi (hi), Bengali (bn)            |
| **Output Format** | Base64-encoded MP3 data URI                       |
| **Async Support** | `text_to_speech_async()` via `ThreadPoolExecutor` |

### 8.2 Where TTS is Used

1. **`/generate-audio`** endpoint — direct audio generation
2. **`/analyze-form`** endpoint — reads form-filling instructions aloud
3. **`/chat`** endpoint — optionally generates audio for AI responses

---

## 9. Document Classification — SentenceTransformers

**File:** `fastAPI/app/utils/file_handler.py`
**Model:** `sentence-transformers/all-MiniLM-L6-v2` (22M params, 384-dim)

### 9.1 Hybrid Classification Strategy

```
Document Text
    │
    ▼
┌──────────────────────┐
│ Stage 1: Keywords    │
│                      │
│ "aadhaar" → Aadhaar  │
│ "pan" → PAN Card     │
│ "passport" → Passport│
│ "driving" → DL       │
│ "voter" → Voter ID   │
│ "birth" → Birth Cert │
│                      │
│ Match found? ────────┼──── Yes → Return classification
│                      │
│ No match ↓           │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Stage 2: Semantic    │
│                      │
│ Embed document text  │
│ with MiniLM-L6-v2   │
│                      │
│ Compute cosine sim   │
│ against reference    │
│ descriptions:        │
│ - "Aadhaar card      │
│    identification"   │
│ - "PAN card tax"     │
│ - "Driving license"  │
│ - etc.               │
│                      │
│ Return highest       │
│ scoring category     │
└──────────────────────┘
```

### 9.2 Document Types Supported

| Type              | Keywords                            | Reference Description                       |
| ----------------- | ----------------------------------- | ------------------------------------------- |
| Aadhaar Card      | aadhaar, uid, unique identification | "Aadhaar card unique identification number" |
| PAN Card          | pan, permanent account, income tax  | "PAN card permanent account number tax"     |
| Driving License   | driving, license, motor vehicle     | "Driving license motor vehicle permit"      |
| Voter ID          | voter, election, electoral          | "Voter ID election commission card"         |
| Birth Certificate | birth, certificate, registration    | "Birth certificate registration document"   |
| Passport          | passport, travel, immigration       | "Passport travel identification document"   |

### 9.3 File Upload Flow

```
POST /documents/upload
    │
    ▼
Save file to: uploads/users/{user_id}/
    │
    ▼
Extract text (OCR for images, pdfplumber for PDFs)
    │
    ▼
Classify document type (keyword → semantic fallback)
    │
    ▼
Store metadata: {_id, user_id, filename, doc_type, extracted_text, created_at}
    │
    ▼
Return: document metadata
```

---

## 10. Geolocation Service

**File:** `fastAPI/app/services/location.py`

| Method                      | API                     | Purpose                                 |
| --------------------------- | ----------------------- | --------------------------------------- |
| `get_location_from_ip(ip)`  | `ipapi.co/{ip}/json/`   | IP → lat/lng/city/state/country/pincode |
| `reverse_geocode(lat, lng)` | OpenStreetMap Nominatim | Coordinates → full address              |

Used by the frontend's `LocationDetector` component to auto-fill user's state/district/pincode during profile setup.

---

## 11. Backend ML — Vector Search & Eligibility AI

These ML components run in the **Node.js backend**, not in FastAPI, but are critical to the ML pipeline:

### 11.1 Vector Search Engine

**Files:** `backend/utils/searchSchemes.js`, `backend/controllers/scheme.controller.js`
**Model:** `Xenova/all-MiniLM-L6-v2` (ONNX runtime in Node.js)

```javascript
// Embedding generation (runs locally in Node.js)
const { pipeline } = await import("@xenova/transformers");
const embedder = await pipeline(
  "feature-extraction",
  "Xenova/all-MiniLM-L6-v2",
);

async function getEmbeddings(text) {
  const output = await embedder(text, { pooling: "mean", normalize: true });
  return Array.from(output.data); // 384-dim float array
}

// MongoDB Atlas Vector Search
async function vectorSearch(queryText) {
  const queryEmbedding = await getEmbeddings(queryText);
  const results = await collection
    .aggregate([
      {
        $vectorSearch: {
          queryVector: queryEmbedding,
          path: "embedding",
          numCandidates: 200,
          limit: 5,
          index: "vector_index",
        },
      },
      {
        $project: { embedding: 0 }, // exclude large vector from results
      },
    ])
    .toArray();
  return results;
}
```

| Property             | Value                                                        |
| -------------------- | ------------------------------------------------------------ |
| **Embedding Model**  | Xenova/all-MiniLM-L6-v2 (ONNX)                               |
| **Vector Dimension** | 384                                                          |
| **Search Algorithm** | MongoDB Atlas `$vectorSearch` (approximate nearest neighbor) |
| **Candidates**       | 200                                                          |
| **Results**          | Top 5                                                        |
| **Collection**       | `unique_schemes` in `MyScheme` database                      |

### 11.2 Embedding Generation for Schemes

```javascript
// What text gets embedded (scheme.controller.js)
function buildTextForEmbedding(scheme) {
  return [
    scheme.name,
    scheme.acronym,
    scheme.overview,
    scheme.eligibility,
    scheme.benefits,
    scheme.documents,
    scheme.apply,
    scheme.tags?.join(", "),
    scheme.faq?.map((f) => `${f.question} ${f.answer}`).join(" "),
  ]
    .filter(Boolean)
    .join(" ");
}
```

### 11.3 AI-Powered Eligibility Engine

**File:** `backend/services/geminiEligibility.service.js`
**Model:** Google Gemini 1.5 Flash

**Two-Step Flow:**

```
Step 1: QUIZ GENERATION
─────────────────────────
Input: Scheme eligibility criteria text + scheme name
    │
    ▼
Gemini Prompt: "Generate exactly 5 specific yes/no questions
               based on these eligibility criteria: {criteria}
               for scheme: {schemeName}"
    │
    ▼
Output: { questions: ["Are you above 18?", "Is your annual income below ₹2L?", ...] }

Fallback: 5 generic questions if Gemini fails


Step 2: ELIGIBILITY EVALUATION
──────────────────────────────
Input: Questions + User's Y/N answers + Original eligibility criteria
    │
    ▼
Gemini Prompt: "Evaluate strictly based on criteria.
               Questions: {questions}
               Answers: {answers}
               Criteria: {criteria}
               Return: {eligible: bool, reason: string, score: number}"
    │
    ▼
Output: { eligible: true, reason: "Meets all criteria", score: 95 }

Fallback: Simple percentage scoring (≥80% yes = eligible)
```

### 11.4 Two-Stage Application Pipeline

```
┌─────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│ PreApplication   │────▶│   Application     │────▶│   Notification   │
│                 │     │                  │     │                  │
│ user            │     │ user             │     │ user             │
│ scheme          │     │ scheme           │     │ notification msg │
│ eligibilityStatus│    │ status: pending  │     │ auto-generated   │
│ aiResponse:     │     │ → under_review   │     │ on approve/reject│
│   eligible: T/F │     │ → approved       │     │                  │
│   reason: "..." │     │ → rejected       │     │                  │
│   score: 0-100  │     │ reviewedBy       │     │                  │
│ userAnswers     │     │ notes            │     │                  │
└─────────────────┘     └──────────────────┘     └──────────────────┘
```

---

## 12. Authentication — Shared JWT

**File:** `fastAPI/app/auth.py`

The FastAPI service shares the **same JWT secret** (`mysarkar_jwt_secret_key_2024`) as the Node.js backend, enabling seamless cross-service authentication.

```python
JWT_SECRET = "mysarkar_jwt_secret_key_2024"
ALGORITHM = "HS256"

async def verify_token(authorization: str = Header(...)):
    token = authorization.replace("Bearer ", "")
    payload = jwt.decode(token, JWT_SECRET, algorithms=[ALGORITHM])
    return {"user_id": payload["userId"], "role": payload["role"]}
```

| Function             | Purpose                           | Returns                  |
| -------------------- | --------------------------------- | ------------------------ |
| `verify_token()`     | FastAPI `Depends` — validates JWT | `{user_id, role}`        |
| `verify_user_only()` | Enforces `role == "user"`         | `{user_id, role}` or 403 |
| `get_current_user()` | Returns just the user_id          | `user_id` string         |

**Secured Endpoints:**

- `POST /documents/upload` → `verify_user_only` (users only, not admins)
- `GET /documents/` → `get_current_user` (ownership-scoped)
- `GET /documents/{id}/download` → `get_current_user` (ownership-verified)

---

## 13. API Endpoint Reference

### FastAPI Endpoints (Port 8000)

| Method | Endpoint                   | Auth       | ML Models                        | Input                    | Output                                                                        |
| ------ | -------------------------- | ---------- | -------------------------------- | ------------------------ | ----------------------------------------------------------------------------- |
| `GET`  | `/`                        | No         | —                                | —                        | Status string                                                                 |
| `POST` | `/chat`                    | No         | Gemini 1.5 Flash + Vector Search | `{message, language}`    | `{response, audio_url, suggested_actions, related_schemes, confidence_score}` |
| `POST` | `/analyze-form`            | No         | Tesseract OCR + Gemini + gTTS    | `{image_data, language}` | `{extracted_text, form_help, audio}`                                          |
| `POST` | `/generate-audio`          | No         | gTTS                             | `{text, language}`       | `{audio: "data:audio/mp3;base64,..."}`                                        |
| `POST` | `/translate`               | No         | IndicTrans2 200M                 | `{text, language}`       | `{translated_text}`                                                           |
| `POST` | `/detect-hatespeech`       | No         | TF-IDF + sklearn                 | `{text}`                 | `{prediction: 0/1}`                                                           |
| `GET`  | `/health`                  | No         | —                                | —                        | `{status, services[], version}`                                               |
| `POST` | `/debug/token`             | No         | —                                | `{token}`                | JWT payload                                                                   |
| `POST` | `/documents/upload`        | Yes (user) | Tesseract + SentenceTransformers | File upload              | Document metadata                                                             |
| `GET`  | `/documents/`              | Yes        | —                                | —                        | List of user's documents                                                      |
| `GET`  | `/documents/{id}/download` | Yes        | —                                | —                        | File download                                                                 |
| `POST` | `/ocr/extract`             | No         | Tesseract OCR                    | `{image_data, language}` | `{text, fields}`                                                              |
| `GET`  | `/ocr/health`              | No         | —                                | —                        | OCR service status                                                            |

### Backend ML Endpoints (Port 5000)

| Method | Endpoint                             | ML Models                                       | Purpose                       |
| ------ | ------------------------------------ | ----------------------------------------------- | ----------------------------- |
| `POST` | `/api/v1/schemes/search`             | Xenova/all-MiniLM-L6-v2 + MongoDB $vectorSearch | Semantic scheme search        |
| `GET`  | `/api/v1/eligibility/quiz/:schemeId` | Gemini 1.5 Flash                                | Generate AI eligibility quiz  |
| `POST` | `/api/v1/eligibility/check`          | Gemini 1.5 Flash                                | Evaluate quiz answers         |
| `POST` | `/api/v1/schemes`                    | Xenova/all-MiniLM-L6-v2                         | Auto-embed on scheme creation |
| `PUT`  | `/api/v1/schemes/:id`                | Xenova/all-MiniLM-L6-v2                         | Re-embed on scheme update     |

---

## 14. Data Flow Diagrams

### 14.1 Scheme Discovery Flow (End-to-End)

```
User types: "health insurance for farmer in Bengal"
    │
    ▼
[Frontend] SchemePage.jsx
    │  Uses LangChain + Gemini on client-side
    │  for query understanding
    │
    ▼
[Backend] POST /api/v1/schemes/search
    │  1. Embed query with Xenova/MiniLM-L6-v2 (384-dim)
    │  2. MongoDB Atlas $vectorSearch (200 candidates → top 5)
    │  3. Return schemes with cosine similarity scores
    │
    ▼
[Frontend] Displays scheme cards with match scores
    │
    ▼
User clicks "Check Eligibility"
    │
    ▼
[Backend] GET /api/v1/eligibility/quiz/:schemeId
    │  Gemini 1.5 Flash generates 5 Y/N questions
    │
    ▼
[Frontend] EligibilityCheckModal shows quiz with progress bar
    │  User answers 5 questions
    │
    ▼
[Backend] POST /api/v1/eligibility/check
    │  Gemini evaluates answers → {eligible, reason, score}
    │  Creates PreApplication record
    │
    ▼
If eligible → POST /api/v1/applications/after-eligibility
    │  Creates formal Application (status: pending)
    │
    ▼
[Admin Panel] govt_official reviews application
    │  PATCH /api/v1/applications/:id/status
    │  → approved / rejected
    │  → Auto-creates Notification for citizen
    │
    ▼
[Frontend] NotificationPanel shows alert (30s polling)
```

### 14.2 Document Intelligence Flow

```
User photographs a form
    │
    ▼
[Frontend] ScanPage.jsx → Camera/upload
    │
    ├──── POST /documents/upload (file saved to disk)
    │     │
    │     ├── OCR: Tesseract (eng+hin+ben)
    │     ├── Classify: Keywords → SentenceTransformer cosine sim
    │     └── Return metadata
    │
    └──── POST /analyze-form (base64 image)
          │
          ├── OCR: extract text + detect fields
          ├── RAG: Gemini generates form-filling guidance
          ├── Translate: to user's language
          └── TTS: generate audio instructions (gTTS → base64 MP3)
```

### 14.3 Community Moderation Flow

```
User writes a post
    │
    ▼
[Frontend] Community_CreatePost.jsx
    │
    ▼
POST /detect-hatespeech {text: post_content}
    │
    ├── transform_text(): NLTK tokenize → stem → clean
    ├── tfidf.transform(): Vectorize
    └── model.predict(): 0 or 1
         │
         ├── 0 (Safe) → POST /api/v1/posts (publish)
         │
         └── 1 (Hate) → Block post, show warning
```

### 14.4 IVR Call Flow

```
📞 Phone Call → Twilio → POST /webhook
    │
    ├── Language: Press 1=EN, 2=HI (DTMF)
    ├── Name: Voice recording (5s max)
    ├── Region: Press 1-5 (N/S/E/W/C)
    ├── Gender: Press 1-3 (M/F/Other)
    └── Category: Press 1-6 (Agriculture/Education/Healthcare/Employment/Housing/Women)
         │
         ▼
    Filter schemes: SCHEMES[category][region] + gender-aware injection
         │
         ▼
    TTS reads top 3 schemes (Polly.Aditi for Hindi, alice for English)
         │
         ▼
    SMS report → Admin phone (caller demographics + recommended schemes)
```

---

## 15. Dependencies

### FastAPI Service (`fastAPI/requirements.txt`)

| Package                 | Version | Purpose                                       |
| ----------------------- | ------- | --------------------------------------------- |
| `fastapi`               | latest  | ASGI web framework                            |
| `uvicorn`               | latest  | ASGI server                                   |
| `python-multipart`      | latest  | File upload support                           |
| `google-generativeai`   | latest  | Google Gemini API SDK                         |
| `gtts`                  | latest  | Google Text-to-Speech                         |
| `pytesseract`           | latest  | Tesseract OCR Python wrapper                  |
| `Pillow`                | latest  | Image processing                              |
| `opencv-python`         | latest  | Advanced image preprocessing                  |
| `requests`              | latest  | HTTP client                                   |
| `python-dotenv`         | latest  | Environment variable loading                  |
| `pydantic-settings`     | latest  | Settings management                           |
| `torch`                 | latest  | PyTorch (for IndicTrans2)                     |
| `transformers`          | latest  | HuggingFace Transformers                      |
| `IndicTransToolkit`     | latest  | AI4Bharat preprocessing                       |
| `sentencepiece`         | latest  | Tokenizer for IndicTrans2                     |
| `sentence-transformers` | latest  | Document classification embeddings            |
| `pdfplumber`            | latest  | PDF text extraction                           |
| `jwt` (PyJWT)           | latest  | JWT token verification                        |
| `nltk`                  | latest  | NLP preprocessing (tokenize, stem, stopwords) |
| `scikit-learn`          | latest  | Hate speech classifier (loaded from pickle)   |
| `langchain`             | latest  | LangChain framework                           |
| `langchain_groq`        | latest  | Groq LLM integration                          |
| `langchain_community`   | latest  | Community LangChain tools                     |

### Backend ML Dependencies (`backend/package.json`)

| Package                  | Version | Purpose                                       |
| ------------------------ | ------- | --------------------------------------------- |
| `@xenova/transformers`   | ^2.17   | Local ONNX transformer inference (embeddings) |
| `@google/generative-ai`  | ^0.24   | Gemini API for eligibility AI                 |
| `@huggingface/inference` | ^4      | HuggingFace inference API                     |
| `mongoose`               | ^8      | MongoDB ODM with vector search support        |

### IVR System (`ivrsystem/requirements.txt`)

| Package         | Version | Purpose         |
| --------------- | ------- | --------------- |
| `fastapi`       | latest  | Webhook server  |
| `uvicorn`       | latest  | ASGI server     |
| `twilio`        | latest  | Voice + SMS SDK |
| `python-dotenv` | latest  | Config loading  |
| `pydantic`      | latest  | Data models     |

---

## Summary: ML Pipeline Coverage

| User Need                   | ML Solution                    | Models                                | Files                                      |
| --------------------------- | ------------------------------ | ------------------------------------- | ------------------------------------------ |
| Find relevant schemes       | Vector semantic search         | Xenova/MiniLM + MongoDB $vectorSearch | `searchSchemes.js`, `scheme.controller.js` |
| Ask questions about schemes | RAG chatbot                    | Gemini 1.5 Flash + vector context     | `rag_service.py`                           |
| Check eligibility           | AI-generated quiz + evaluation | Gemini 1.5 Flash                      | `geminiEligibility.service.js`             |
| Scan documents              | OCR + classification           | Tesseract + SentenceTransformers      | `ocr_service.py`, `file_handler.py`        |
| Get form-filling help       | AI guidance + audio            | Gemini + gTTS                         | `rag_service.py`, `tts_service.py`         |
| Translate content           | Neural + LLM translation       | IndicTrans2 + Gemini 2.0              | `translator.py`, `translation_service.py`  |
| Moderate community          | Hate speech detection          | TF-IDF + sklearn                      | `main.py`, `Hate-Speech/app.py`            |
| Access via phone            | IVR with TTS                   | Twilio Polly/alice                    | `ivr_handler.py`                           |
| Detect location             | Geolocation APIs               | ipapi + Nominatim                     | `location.py`                              |
