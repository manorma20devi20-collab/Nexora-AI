import os
import time
import logging
import asyncio
import re
from contextlib import asynccontextmanager
from typing import Optional

import edge_tts

from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from google import genai
from openai import AsyncOpenAI

# ============================================================
# JARVIS AI - UNIVERSAL FUTURISTIC AI WEB APPLICATION
# ============================================================

APP_NAME = "JARVIS"
VERSION = "1.0.0"
START_TIME = time.time()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("JARVIS")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL", "gemini-2.5-flash"
)

GROQ_MODEL = os.getenv(
    "GROQ_MODEL", "llama-3.3-70b-versatile"
)

OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL", "deepseek/deepseek-r1:free"
)

NVIDIA_MODEL = os.getenv(
    "NVIDIA_MODEL", "meta/llama-3.3-70b-instruct"
)

CEREBRAS_MODEL = os.getenv(
    "CEREBRAS_MODEL", "llama-3.3-70b"
)

MAX_PROMPT_LENGTH = 12000
REQUEST_TIMEOUT = 35


# ============================================================
# APPLICATION LIFECYCLE
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("%s online. Version %s", APP_NAME, VERSION)
    yield
    logger.info("%s shutting down.", APP_NAME)


app = FastAPI(
    title="JARVIS AI",
    description="Universal futuristic AI assistant",
    version=VERSION,
    lifespan=lifespan
)


# ============================================================
# REQUEST MODELS
# ============================================================

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_PROMPT_LENGTH)
    language: str = "auto"


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: str = "hi-IN-MadhurNeural"


# ============================================================
# PROVIDER CONFIGURATION
# ============================================================

PROVIDERS = {
    "groq": {
        "environment": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model": GROQ_MODEL
    },

    "openrouter": {
        "environment": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "model": OPENROUTER_MODEL
    },

    "nvidia": {
        "environment": "NVIDIA_API_KEY",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": NVIDIA_MODEL
    },

    "cerebras": {
        "environment": "CEREBRAS_API_KEY",
        "base_url": "https://api.cerebras.ai/v1",
        "model": CEREBRAS_MODEL
    }
}


def get_provider_key(provider, supplied_keys):

    header_key = supplied_keys.get(provider)

    if header_key:
        return header_key

    config = PROVIDERS.get(provider)

    if config:
        return os.getenv(config["environment"])

    return None


async def call_openai_provider(
    provider: str,
    messages: list,
    supplied_keys: dict
):

    config = PROVIDERS[provider]

    key = get_provider_key(provider, supplied_keys)

    if not key:
        raise RuntimeError("API key not configured")

    client = AsyncOpenAI(
        api_key=key,
        base_url=config["base_url"],
        timeout=REQUEST_TIMEOUT,
        max_retries=0
    )

    try:

        response = await client.chat.completions.create(
            model=config["model"],
            messages=messages,
            temperature=0.6,
            max_tokens=1500
        )

        result = response.choices[0].message.content

        if not result:
            raise RuntimeError("Empty AI response")

        return result

    finally:
        await client.close()


async def call_gemini(messages, supplied_keys):

    key = (
        supplied_keys.get("gemini")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )

    if not key:
        raise RuntimeError("Gemini API key not configured")

    client = genai.Client(api_key=key)

    prompt = "\n\n".join(
        f"{item['role'].upper()}: {item['content']}"
        for item in messages
    )

    try:

        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            ),
            timeout=REQUEST_TIMEOUT
        )

        if not response.text:
            raise RuntimeError("Empty Gemini response")

        return response.text

    finally:
        await client.aio.aclose()


# ============================================================
# AUTOMATIC AI FALLBACK ROUTER
# ============================================================

async def generate_ai_response(message, supplied_keys):

    language_instruction = (
        "Detect the language of the user's message. "
        "Reply naturally in the same language. "
        "If the user writes Hindi, reply in Hindi. "
        "If English, reply in English. "
        "You are JARVIS, a helpful futuristic AI assistant. "
        "Be accurate, friendly, and concise."
    )

    messages = [
        {
            "role": "system",
            "content": language_instruction
        },
        {
            "role": "user",
            "content": message
        }
    ]

    providers = [
        "gemini",
        "groq",
        "cerebras",
        "openrouter",
        "nvidia"
    ]

    errors = []

    for provider in providers:

        try:

            if provider == "gemini":

                result = await call_gemini(
                    messages,
                    supplied_keys
                )

            else:

                result = await call_openai_provider(
                    provider,
                    messages,
                    supplied_keys
                )

            logger.info(
                "AI response generated by %s",
                provider
            )

            return {
                "success": True,
                "assistant": APP_NAME,
                "provider": provider,
                "response": result
            }

        except Exception as exc:

            error = str(exc)

            errors.append({
                "provider": provider,
                "error": error[:250]
            })

            logger.warning(
                "%s failed: %s",
                provider,
                error
            )

    return {
        "success": False,
        "assistant": APP_NAME,
        "provider": None,
        "response": (
            "All configured AI providers are unavailable. "
            "Please check your API keys, quotas and network."
        ),
        "errors": errors
    }


# ============================================================
# API ENDPOINTS
# ============================================================

@app.get("/api/health")
async def health():

    return {
        "status": "online",
        "assistant": APP_NAME,
        "version": VERSION,
        "uptime": round(time.time() - START_TIME, 2),
        "available_providers": [
            name
            for name, config in PROVIDERS.items()
            if os.getenv(config["environment"])
        ] + (
            ["gemini"]
            if os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            else []
        )
    }


@app.get("/api/telemetry")
async def telemetry():

    return {
        "status": "online",
        "uptime": round(time.time() - START_TIME, 1),
        "server": "Render",
        "version": VERSION,
        "timestamp": time.time()
    }


@app.post("/api/chat")
async def chat(
    request: ChatRequest,
    x_gemini_key: Optional[str] = Header(None),
    x_groq_key: Optional[str] = Header(None),
    x_openrouter_key: Optional[str] = Header(None),
    x_nvidia_key: Optional[str] = Header(None),
    x_cerebras_key: Optional[str] = Header(None)
):

    supplied_keys = {
        "gemini": x_gemini_key,
        "groq": x_groq_key,
        "openrouter": x_openrouter_key,
        "nvidia": x_nvidia_key,
        "cerebras": x_cerebras_key
    }

    try:

        result = await generate_ai_response(
            request.message,
            supplied_keys
        )

        if not result["success"]:
            return JSONResponse(
                status_code=503,
                content=result
            )

        return result

    except Exception:

        logger.exception("Chat endpoint error")

        raise HTTPException(
            status_code=500,
            detail="Internal AI service error"
        )


# ============================================================
# NATURAL VOICE ENGINE
# ============================================================

ALLOWED_VOICES = {
    "hi-IN-MadhurNeural",
    "hi-IN-SwaraNeural",
    "en-US-AndrewNeural"
}


def detect_voice(text):

    hindi_pattern = re.search(
        r"[\u0900-\u097F]",
        text
    )

    return (
        "hi-IN-MadhurNeural"
        if hindi_pattern
        else "en-US-AndrewNeural"
    )


@app.post("/api/tts")
async def text_to_speech(request: TTSRequest):

    voice = request.voice

    if voice not in ALLOWED_VOICES:
        voice = detect_voice(request.text)

    try:

        communicator = edge_tts.Communicate(
            text=request.text,
            voice=voice,
            rate="+0%",
            volume="+0%",
            pitch="+0Hz"
        )

        async def audio_stream():

            async for chunk in communicator.stream():

                if chunk["type"] == "audio":

                    yield chunk["data"]

        return StreamingResponse(
            audio_stream(),
            media_type="audio/mpeg",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": 'inline; filename="jarvis.mp3"'
            }
        )

    except Exception:

        logger.exception("TTS generation failed")

        raise HTTPException(
            status_code=502,
            detail="Voice generation failed"
        )


# ============================================================
# JARVIS FUTURISTIC WEB HUD
# ============================================================

HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
 content="width=device-width, initial-scale=1, maximum-scale=1">

<meta name="theme-color" content="#050508">

<title>JARVIS | Autonomous Intelligence</title>

<style>

:root {
    --bg:#050508;
    --panel:rgba(13,16,27,.88);
    --cyan:#00f3ff;
    --red:#ff1e38;
    --purple:#873bff;
    --text:#e9faff;
    --muted:#77929e;
    --glow:0 0 15px rgba(0,243,255,.35);
}

* {
    box-sizing:border-box;
    margin:0;
    padding:0;
}

body {
    background:var(--bg);
    color:var(--text);
    font-family:Inter,Segoe UI,Arial,sans-serif;
    min-height:100vh;
    overflow-x:hidden;
    background-image:
      linear-gradient(rgba(0,243,255,.025) 1px,transparent 1px),
      linear-gradient(90deg,rgba(0,243,255,.025) 1px,transparent 1px);
    background-size:45px 45px;
    transition:background .3s;
}

body::before {
    content:"";
    position:fixed;
    inset:0;
    pointer-events:none;
    background:radial-gradient(
        ellipse at center,
        transparent 10%,
        rgba(0,0,0,.8) 100%
    );
}

body.overdrive {
    --cyan:#ff1e38;
    --purple:#ff003c;
    --glow:0 0 25px rgba(255,0,40,.5);
}

header {
    position:relative;
    z-index:2;
    display:flex;
    justify-content:space-between;
    align-items:center;
    padding:18px 5%;
    border-bottom:1px solid rgba(0,243,255,.2);
    background:rgba(5,5,8,.9);
    backdrop-filter:blur(15px);
}

.brand {
    display:flex;
    align-items:center;
    gap:12px;
}

.brand-icon {
    width:40px;
    height:40px;
    border:2px solid var(--cyan);
    border-radius:50%;
    display:grid;
    place-items:center;
    color:var(--cyan);
    font-weight:900;
    box-shadow:var(--glow);
}

.brand h1 {
    letter-spacing:5px;
    font-size:22px;
}

.brand small {
    display:block;
    color:var(--muted);
    font-size:9px;
    letter-spacing:3px;
    margin-top:3px;
}

.status {
    font-size:11px;
    letter-spacing:2px;
    color:#65ffb5;
}

.status::before {
    content:"●";
    margin-right:8px;
    text-shadow:0 0 10px #65ffb5;
}

.layout {
    position:relative;
    z-index:1;
    width:min(1400px,96%);
    margin:25px auto;
    display:grid;
    grid-template-columns:250px 1fr 250px;
    gap:22px;
}

.panel {
    background:var(--panel);
    border:1px solid rgba(0,243,255,.25);
    box-shadow:var(--glow);
    border-radius:12px;
    padding:18px;
    backdrop-filter:blur(15px);
}

.panel-title {
    font-size:11px;
    color:var(--cyan);
    letter-spacing:3px;
    margin-bottom:20px;
}

.metric {
    margin:18px 0;
}

.metric-row {
    display:flex;
    justify-content:space-between;
    font-size:11px;
    margin-bottom:8px;
}

.metric-value {
    color:var(--cyan);
}

.progress {
    height:4px;
    background:#172331;
    border-radius:5px;
    overflow:hidden;
}

.progress span {
    display:block;
    height:100%;
    width:0;
    background:var(--cyan);
    box-shadow:var(--glow);
    transition:width .4s;
}

.center {
    display:flex;
    flex-direction:column;
    align-items:center;
    justify-content:center;
    min-height:520px;
    text-align:center;
}

.core {
    width:min(340px,75vw);
    aspect-ratio:1;
    position:relative;
    display:grid;
    place-items:center;
    margin:15px auto 30px;
}

.core svg {
    width:100%;
    height:100%;
    overflow:visible;
    filter:drop-shadow(0 0 10px var(--cyan));
}

.ring {
    transform-origin:100px 100px;
    animation:rotate 16s linear infinite;
}

.ring.reverse {
    animation-direction:reverse;
    animation-duration:11s;
}

.ring.fast {
    animation-duration:5s;
}

.core-center {
    position:absolute;
    width:36%;
    height:36%;
    border:2px solid var(--cyan);
    border-radius:50%;
    display:grid;
    place-items:center;
    background:radial-gradient(
        circle,
        rgba(0,243,255,.25),
        rgba(0,0,0,.95)
    );
    box-shadow:0 0 30px var(--cyan);
    font-size:32px;
    color:white;
    animation:pulse 2s infinite;
}

@keyframes rotate {
    to {transform:rotate(360deg)}
}

@keyframes pulse {
    0%,100% {transform:scale(1);opacity:1}
    50% {transform:scale(1.09);opacity:.7}
}

.listening .core-center {
    animation:pulse .5s infinite;
}

.thinking .ring {
    animation-duration:1.5s;
}

.speaking .core-center {
    animation:pulse .35s infinite;
}

.overdrive .core svg {
    filter:drop-shadow(0 0 20px #ff003c);
}

.overdrive .core-center {
    border-color:#ff003c;
    box-shadow:0 0 45px #ff003c;
    color:#ff1e38;
}

.overdrive .ring {
    animation-duration:2s;
}

h2 {
    font-size:20px;
    letter-spacing:5px;
}

.subtitle {
    font-size:10px;
    color:var(--muted);
    letter-spacing:3px;
    margin-top:10px;
}

.controls {
    display:flex;
    flex-wrap:wrap;
    justify-content:center;
    gap:10px;
    margin-top:22px;
}

button {
    cursor:pointer;
    border:1px solid var(--cyan);
    background:rgba(0,243,255,.07);
    color:var(--cyan);
    padding:12px 17px;
    border-radius:7px;
    font-size:11px;
    letter-spacing:1px;
    transition:.25s;
}

button:hover {
    background:var(--cyan);
    color:#000;
    box-shadow:var(--glow);
}

button.active {
    background:var(--red);
    color:white;
    border-color:var(--red);
}

.chat {
    width:min(720px,95%);
    margin:0 auto 30px;
    position:relative;
    z-index:2;
}

.chat-window {
    height:190px;
    overflow-y:auto;
    padding:15px;
    margin-bottom:12px;
    border:1px solid rgba(0,243,255,.2);
    border-radius:10px;
    background:rgba(0,0,0,.35);
    text-align:left;
}

.message {
    font-size:13px;
    line-height:1.7;
    margin-bottom:12px;
    overflow-wrap:anywhere;
}

.message.user {
    color:var(--cyan);
}

.message.ai {
    color:#fff;
}

.input-row {
    display:flex;
    gap:8px;
}

input,select {
    min-width:0;
    width:100%;
    padding:14px;
    border:1px solid rgba(0,243,255,.3);
    border-radius:7px;
    outline:none;
    background:#0b111c;
    color:white;
}

input:focus,select:focus {
    border-color:var(--cyan);
}

.settings {
    display:none;
    position:fixed;
    z-index:20;
    inset:0;
    background:rgba(0,0,0,.8);
    backdrop-filter:blur(8px);
    align-items:center;
    justify-content:center;
    padding:15px;
}

.settings.show {
    display:flex;
}

.settings-box {
    width:min(500px,100%);
    max-height:90vh;
    overflow-y:auto;
    padding:25px;
    border:1px solid var(--cyan);
    border-radius:12px;
    background:#080d17;
    box-shadow:var(--glow);
}

.settings-box h2 {
    margin-bottom:20px;
}

.field {
    margin:15px 0;
}

.field label {
    display:block;
    font-size:11px;
    color:var(--cyan);
    margin-bottom:8px;
}

.field small {
    display:block;
    color:var(--muted);
    font-size:10px;
    margin-top:5px;
}

.switch-row {
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:10px;
    font-size:12px;
    margin:16px 0;
}

input[type=range] {
    padding:0;
    accent-color:var(--cyan);
}

.footer {
    text-align:center;
    color:#526b78;
    font-size:9px;
    letter-spacing:2px;
    padding:20px;
}

@media(max-width:900px) {
    .layout {
        grid-template-columns:1fr 1fr;
    }

    .center {
        grid-column:1/-1;
        grid-row:1;
        min-height:450px;
    }
}

@media(max-width:600px) {
    header {
        padding:14px;
    }

    .brand h1 {
        font-size:18px;
    }

    .layout {
        grid-template-columns:1fr;
        width:94%;
    }

    .center {
        grid-column:1;
        grid-row:1;
        min-height:400px;
    }

    .panel {
        padding:15px;
    }

    .input-row {
        flex-wrap:wrap;
    }

    .input-row button {
        flex:1;
    }
}

</style>
</head>

<body>

<header>

    <div class="brand">
        <div class="brand-icon">J</div>

        <div>
            <h1>JARVIS</h1>
            <small>AUTONOMOUS INTELLIGENCE</small>
        </div>
    </div>

    <div class="status" id="connection">
        CONNECTING
    </div>

</header>


<main class="layout">

    <!-- LEFT TELEMETRY -->

    <aside class="panel">

        <div class="panel-title">SYSTEM TELEMETRY</div>

        <div class="metric">
            <div class="metric-row">
                <span>SERVER STATUS</span>
                <span class="metric-value" id="serverStatus">--</span>
            </div>
        </div>

        <div class="metric">
            <div class="metric-row">
                <span>UPTIME</span>
                <span class="metric-value" id="uptime">--</span>
            </div>
        </div>

        <div class="metric">
            <div class="metric-row">
                <span>AI ENGINE</span>
                <span class="metric-value" id="brain">AUTO</span>
            </div>
        </div>

        <div class="metric">
            <div class="metric-row">
                <span>VOICE ENGINE</span>
                <span class="metric-value">EDGE TTS</span>
            </div>
        </div>

        <div class="panel-title" style="margin-top:30px">
            INTERFACE CONTROL
        </div>

        <div class="field">
            <label>HUD BRIGHTNESS</label>
            <input type="range"
                   min="30"
                   max="120"
                   value="100"
                   id="brightness">
        </div>

        <div class="switch-row">
            <span>SCI-FI SOUND EFFECTS</span>
            <input type="checkbox" id="sound" checked>
        </div>

        <div class="switch-row">
            <span>VOICE RESPONSE</span>
            <input type="checkbox" id="voiceEnabled" checked>
        </div>

    </aside>


    <!-- CENTER CORE -->

    <section class="center" id="coreArea">

        <div class="core">

            <svg viewBox="0 0 200 200">

                <defs>
                    <radialGradient id="energy">
                        <stop offset="0%" stop-color="#ffffff"/>
                        <stop offset="35%" stop-color="#00f3ff"/>
                        <stop offset="100%" stop-color="#071323"/>
                    </radialGradient>
                </defs>

                <circle cx="100" cy="100" r="95"
                        fill="none"
                        stroke="var(--cyan)"
                        stroke-width=".5"
                        stroke-dasharray="3 7"/>

                <g class="ring">
                    <circle cx="100" cy="100" r="80"
                            fill="none"
                            stroke="var(--cyan)"
                            stroke-width="2"
                            stroke-dasharray="65 12 5 12"/>

                    <path d="M100 15 L110 30 L100 45 L90 30 Z"
                          fill="var(--cyan)"/>

                    <path d="M100 185 L110 170 L100 155 L90 170 Z"
                          fill="var(--cyan)"/>
                </g>

                <g class="ring reverse">
                    <circle cx="100" cy="100" r="65"
                            fill="none"
                            stroke="var(--purple)"
                            stroke-width="2"
                            stroke-dasharray="5 5"/>

                    <path d="M100 35 L135 100 L100 165 L65 100 Z"
                          fill="none"
                          stroke="var(--cyan)"
                          stroke-width="1.5"/>
                </g>

                <g class="ring fast">
                    <circle cx="100" cy="100" r="48"
                            fill="none"
                            stroke="var(--cyan)"
                            stroke-width="2"
                            stroke-dasharray="20 8"/>
                </g>

                <circle cx="100" cy="100" r="35"
                        fill="url(#energy)"
                        opacity=".85"/>

            </svg>

            <div class="core-center" id="coreCenter">
                J
            </div>

        </div>

        <h2 id="state">SYSTEM ONLINE</h2>

        <div class="subtitle" id="substate">
            AWAITING YOUR COMMAND
        </div>

        <div class="controls">

            <button id="micButton" onclick="toggleMic()">
                🎙 ACTIVATE MIC
            </button>

            <button onclick="toggleOverdrive()" id="overdriveButton">
                🔴 MANGEKYOU MODE
            </button>

            <button onclick="openSettings()">
                ⚙ SETTINGS
            </button>

        </div>

    </section>


    <!-- RIGHT SETTINGS -->

    <aside class="panel">

        <div class="panel-title">VOICE CONFIGURATION</div>

        <div class="field">
            <label>LANGUAGE / VOICE</label>

            <select id="voiceSelect">
                <option value="hi-IN-MadhurNeural">
                    Hindi Male
                </option>

                <option value="hi-IN-SwaraNeural">
                    Hindi Female
                </option>

                <option value="en-US-AndrewNeural">
                    English Male
                </option>
            </select>
        </div>

        <div class="panel-title" style="margin-top:30px">
            AI CONNECTIONS
        </div>

        <div class="metric">
            <div class="metric-row">
                <span>GOOGLE GEMINI</span>
                <span class="metric-value">AUTO</span>
            </div>
        </div>

        <div class="metric">
            <div class="metric-row">
                <span>GROQ</span>
                <span class="metric-value">AUTO</span>
            </div>
        </div>

        <div class="metric">
            <div class="metric-row">
                <span>OPENROUTER</span>
                <span class="metric-value">AUTO</span>
            </div>
        </div>

        <div class="metric">
            <div class="metric-row">
                <span>NVIDIA NIM</span>
                <span class="metric-value">AUTO</span>
            </div>
        </div>

        <div class="metric">
            <div class="metric-row">
                <span>CEREBRAS</span>
                <span class="metric-value">AUTO</span>
            </div>
        </div>

        <button style="width:100%;margin-top:20px"
                onclick="openSettings()">
            CONFIGURE API KEYS
        </button>

    </aside>

</main>


<!-- CHAT -->

<section class="chat">

    <div class="chat-window" id="chatWindow">

        <div class="message ai">
            JARVIS: Systems initialized. Hello! How can I assist you?
        </div>

    </div>

    <div class="input-row">

        <input
            id="messageInput"
            placeholder="Type a message to Jarvis..."
            autocomplete="off"
        >

        <button onclick="sendMessage()">
            SEND
        </button>

    </div>

</section>


<!-- SETTINGS MODAL -->

<div class="settings" id="settings">

    <div class="settings-box">

        <h2>JARVIS CONFIGURATION</h2>

        <p class="subtitle">
            API KEYS ARE STORED IN THIS BROWSER
        </p>

        <div class="field">
            <label>GOOGLE GEMINI API KEY</label>
            <input type="password" id="geminiKey"
                   placeholder="Gemini API key">
        </div>

        <div class="field">
            <label>GROQ API KEY</label>
            <input type="password" id="groqKey"
                   placeholder="Groq API key">
        </div>

        <div class="field">
            <label>OPENROUTER API KEY</label>
            <input type="password" id="openrouterKey"
                   placeholder="OpenRouter API key">
        </div>

        <div class="field">
            <label>NVIDIA API KEY</label>
            <input type="password" id="nvidiaKey"
                   placeholder="NVIDIA API key">
        </div>

        <div class="field">
            <label>CEREBRAS API KEY</label>
            <input type="password" id="cerebrasKey"
                   placeholder="Cerebras API key">
        </div>

        <div class="field">
            <small>
                Keys are sent to this application's backend
                when you send a message. Do not use this
                application on an untrusted shared device.
            </small>
        </div>

        <button style="width:100%" onclick="saveSettings()">
            SAVE SETTINGS
        </button>

        <button style="width:100%;margin-top:10px"
                onclick="closeSettings()">
            CLOSE
        </button>

    </div>

</div>


<footer class="footer">
    JARVIS AUTONOMOUS INTELLIGENCE · UNIVERSAL HUD · VERSION 1.0
</footer>


<script>

// ==========================================================
// JARVIS FRONTEND ENGINE
// ==========================================================

const $ = id => document.getElementById(id);

let recognition = null;
let listening = false;
let overdrive = false;
let audioContext = null;

const coreArea = $("coreArea");


// ==========================================================
// AUDIO EFFECTS
// ==========================================================

function playTone(frequency=440,duration=.15) {

    if (!$("sound").checked) return;

    try {

        audioContext ||= new (
            window.AudioContext ||
            window.webkitAudioContext
        )();

        if (audioContext.state === "suspended") {
            audioContext.resume();
        }

        const oscillator = audioContext.createOscillator();
        const gain = audioContext.createGain();

        oscillator.type = "sine";
        oscillator.frequency.value = frequency;

        gain.gain.setValueAtTime(
            0.08,
            audioContext.currentTime
        );

        gain.gain.exponentialRampToValueAtTime(
            0.001,
            audioContext.currentTime + duration
        );

        oscillator.connect(gain);
        gain.connect(audioContext.destination);

        oscillator.start();
        oscillator.stop(
            audioContext.currentTime + duration
        );

    } catch (error) {
        console.warn("Audio unavailable",error);
    }
}


// ==========================================================
// HUD STATES
// ==========================================================

function setState(name,subtitle) {

    $("state").textContent = name;
    $("substate").textContent = subtitle;

    coreArea.classList.remove(
        "listening",
        "thinking",
        "speaking"
    );

    if (name === "LISTENING") {
        coreArea.classList.add("listening");
    }

    if (name === "THINKING") {
        coreArea.classList.add("thinking");
    }

    if (name === "SPEAKING") {
        coreArea.classList.add("speaking");
    }
}


// ==========================================================
// SETTINGS
// ==========================================================

const keyFields = {
    geminiKey:"jarvis_gemini",
    groqKey:"jarvis_groq",
    openrouterKey:"jarvis_openrouter",
    nvidiaKey:"jarvis_nvidia",
    cerebrasKey:"jarvis_cerebras"
};

function loadSettings() {

    for (const [field,key] of Object.entries(keyFields)) {

        $(field).value = localStorage.getItem(key) || "";

    }

    $("voiceSelect").value =
        localStorage.getItem("jarvis_voice")
        || "hi-IN-MadhurNeural";

}

function saveSettings() {

    for (const [field,key] of Object.entries(keyFields)) {

        const value = $(field).value.trim();

        if (value) {
            localStorage.setItem(key,value);
        } else {
            localStorage.removeItem(key);
        }

    }

    localStorage.setItem(
        "jarvis_voice",
        $("voiceSelect").value
    );

    $("brain").textContent = "CONFIGURED";

    closeSettings();

    playTone(800,.2);

}

function openSettings() {

    $("settings").classList.add("show");

}

function closeSettings() {

    $("settings").classList.remove("show");

}


// ==========================================================
// CHAT INTERFACE
// ==========================================================

function addMessage(type,text) {

    const message = document.createElement("div");

    message.className = "message " + type;

    message.textContent =
        (type === "user" ? "YOU: " : "JARVIS: ") + text;

    $("chatWindow").appendChild(message);

    $("chatWindow").scrollTop =
        $("chatWindow").scrollHeight;

}

function getKeys() {

    return {
        gemini:localStorage.getItem("jarvis_gemini") || "",
        groq:localStorage.getItem("jarvis_groq") || "",
        openrouter:localStorage.getItem("jarvis_openrouter") || "",
        nvidia:localStorage.getItem("jarvis_nvidia") || "",
        cerebras:localStorage.getItem("jarvis_cerebras") || ""
    };

}

async function sendMessage(customMessage=null) {

    const message = (
        customMessage ?? $("messageInput").value
    ).trim();

    if (!message) return;

    $("messageInput").value = "";

    addMessage("user",message);

    setState("THINKING","PROCESSING YOUR REQUEST");

    playTone(600,.12);

    const keys = getKeys();

    try {

        const response = await fetch("/api/chat",{

            method:"POST",

            headers:{
                "Content-Type":"application/json",

                "X-Gemini-Key":keys.gemini,
                "X-Groq-Key":keys.groq,
                "X-Openrouter-Key":keys.openrouter,
                "X-Nvidia-Key":keys.nvidia,
                "X-Cerebras-Key":keys.cerebras
            },

            body:JSON.stringify({
                message:message,
                language:"auto"
            })

        });

        const data = await response.json();

        if (!response.ok || !data.success) {

            throw new Error(
                data.response || "AI request failed"
            );

        }

        $("brain").textContent =
            String(data.provider).toUpperCase();

        addMessage("ai",data.response);

        setState("SPEAKING","GENERATING VOICE RESPONSE");

        playTone(850,.15);

        if ($("voiceEnabled").checked) {

            await speakResponse(data.response);

        }

        setState("SYSTEM ONLINE","AWAITING YOUR COMMAND");

    } catch (error) {

        addMessage(
            "ai",
            "Connection error: " + error.message
        );

        setState("CONNECTION ERROR","CHECK API CONFIGURATION");

    }

}


// ==========================================================
// VOICE OUTPUT
// ==========================================================

async function speakResponse(text) {

    const voice = $("voiceSelect").value;

    try {

        const response = await fetch("/api/tts",{

            method:"POST",

            headers:{
                "Content-Type":"application/json"
            },

            body:JSON.stringify({
                text:text,
                voice:voice
            })

        });

        if (!response.ok) {
            throw new Error("TTS unavailable");
        }

        const audioBlob = await response.blob();

        const url = URL.createObjectURL(audioBlob);

        const audio = new Audio(url);

        audio.onended = () => {

            URL.revokeObjectURL(url);

            setState(
                "SYSTEM ONLINE",
                "AWAITING YOUR COMMAND"
            );

        };

        audio.onerror = () => {

            URL.revokeObjectURL(url);

            setState(
                "SYSTEM ONLINE",
                "VOICE PLAYBACK UNAVAILABLE"
            );

        };

        await audio.play();

    } catch (error) {

        console.warn("Voice playback failed",error);

        setState("SYSTEM ONLINE","AWAITING YOUR COMMAND");

    }

}


// ==========================================================
// BROWSER SPEECH RECOGNITION
// ==========================================================

const SpeechRecognition =
    window.SpeechRecognition ||
    window.webkitSpeechRecognition;

if (SpeechRecognition) {

    recognition = new SpeechRecognition();

    recognition.continuous = true;

    recognition.interimResults = false;

    recognition.lang = "hi-IN";

    recognition.onresult = event => {

        const result =
            event.results[event.results.length-1];

        if (!result.isFinal) return;

        const transcript =
            result[0].transcript.trim();

        if (!transcript) return;

        const normalized = transcript.toLowerCase();

        if (
            normalized.includes("hey jarvis") ||
            normalized.includes("हे जार्विस")
        ) {

            const command = transcript
                .replace(/hey jarvis/ig,"")
                .replace(/हे जार्विस/ig,"")
                .trim();

            if (command) {

                sendMessage(command);

            } else {

                setState(
                    "LISTENING",
                    "JARVIS IS LISTENING"
                );

                playTone(1000,.2);

            }

            return;

        }

        if (!listening) return;

        sendMessage(transcript);

    };

    recognition.onerror = event => {

        console.warn("Speech recognition:",event.error);

    };

    recognition.onend = () => {

        if (listening) {

            try {
                recognition.start();
            } catch (error) {
                console.warn(error);
            }

        }

    };

}


function toggleMic() {

    if (!recognition) {

        alert(
            "Speech recognition is not supported by this browser. Try a supported browser with microphone permission."
        );

        return;

    }

    if (!listening) {

        listening = true;

        recognition.lang =
            $("voiceSelect").value.startsWith("en")
            ? "en-US"
            : "hi-IN";

        try {

            recognition.start();

            $("micButton").textContent = "■ STOP LISTENING";

            $("micButton").classList.add("active");

            setState(
                "LISTENING",
                'SAY "HEY JARVIS"'
            );

            playTone(900,.2);

        } catch (error) {

            listening = false;

            console.warn(error);

        }

    } else {

        listening = false;

        recognition.stop();

        $("micButton").textContent = "🎙 ACTIVATE MIC";

        $("micButton").classList.remove("active");

        setState(
            "SYSTEM ONLINE",
            "MICROPHONE DISABLED"
        );

    }

}


// ==========================================================
// MANGEKYOU SHARINGAN MODE
// ==========================================================

function toggleOverdrive() {

    overdrive = !overdrive;

    document.body.classList.toggle(
        "overdrive",
        overdrive
    );

    $("overdriveButton").classList.toggle(
        "active",
        overdrive
    );

    if (overdrive) {

        $("state").textContent =
            "MANGEKYOU ACTIVATED";

        $("substate").textContent =
            "CRIMSON OVERDRIVE MODE";

        playTone(180,.5);

        setTimeout(
            () => playTone(320,.4),
            150
        );

        setTimeout(
            () => playTone(600,.3),
            300
        );

    } else {

        $("state").textContent =
            "SYSTEM ONLINE";

        $("substate").textContent =
            "AWAITING YOUR COMMAND";

        playTone(440,.3);

    }

}


// ==========================================================
// KEYBOARD SHORTCUTS
// ==========================================================

$("messageInput").addEventListener(
    "keydown",
    event => {

        if (event.key === "Enter") {

            sendMessage();

        }

    }
);


// ==========================================================
// LIVE SERVER TELEMETRY
// ==========================================================

async function updateTelemetry() {

    try {

        const response = await fetch(
            "/api/telemetry",
            {cache:"no-store"}
        );

        const data = await response.json();

        $("serverStatus").textContent =
            data.status.toUpperCase();

        $("uptime").textContent =
            Math.floor(data.uptime) + " SEC";

        $("connection").textContent =
            "SERVER ONLINE";

    } catch (error) {

        $("connection").textContent =
            "SERVER OFFLINE";

        $("serverStatus").textContent =
            "OFFLINE";

    }

}

setInterval(updateTelemetry,5000);


// ==========================================================
// HUD BRIGHTNESS
// ==========================================================

$("brightness").addEventListener(
    "input",
    event => {

        const value = Number(event.target.value);

        document.body.style.filter =
            `brightness(${value/100})`;

    }
);


// ==========================================================
// INITIALIZATION
// ==========================================================

loadSettings();

updateTelemetry();

setState(
    "SYSTEM ONLINE",
    "AWAITING YOUR COMMAND"
);

</script>

</body>
</html>
"""


# ============================================================
# FRONTEND ROUTE
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def home():

    return HTMLResponse(
        content=HTML_PAGE,
        headers={
            "Cache-Control": "no-store"
        }
    )


# ============================================================
# FAVICON
# ============================================================

@app.get("/favicon.ico")
async def favicon():

    svg = """
    <svg xmlns="http://www.w3.org/2000/svg"
         viewBox="0 0 100 100">
      <circle cx="50" cy="50" r="44"
              fill="#050508"
              stroke="#00f3ff"
              stroke-width="5"/>
      <path d="M30 70 V30 H48 L70 70 V30"
            fill="none"
            stroke="#00f3ff"
            stroke-width="7"/>
    </svg>
    """

    from fastapi.responses import Response

    return Response(
        content=svg,
        media_type="image/svg+xml"
    )


# ============================================================
# ROOT HEALTH CHECK
# ============================================================

@app.get("/robots.txt")
async def robots():

    from fastapi.responses import PlainTextResponse

    return PlainTextResponse(
        "User-agent: *\nAllow: /\n"
    )


# ============================================================
# END OF JARVIS APPLICATION
# ============================================================