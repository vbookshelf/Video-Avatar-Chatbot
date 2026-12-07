"""
Talking-head chatbot — Flask backend.

Each turn:
    1. Qwen (OpenRouter chat completions, thinking off) writes ONE sentence.
    2. The sentence is shown in the chat straight away (status "text_ready").
    3. The sentence + the fixed avatar image go to a video model on OpenRouter's
       async video API, which animates the avatar saying it.

The browser never sees the API key: it POSTs /api/chat, then polls
/api/status/<job_id> through  thinking -> text_ready -> completed.
"""

import base64
import io
import os
import re
import struct
import threading
import time
import traceback
import uuid
import webbrowser
from functools import lru_cache

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from openai import OpenAI
from PIL import Image

load_dotenv(os.path.expanduser("my-api-keys.env"))
load_dotenv()
API_KEY = os.getenv("OPENROUTER_API_KEY")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AVATAR_PATH = os.path.join(BASE_DIR, "static", "avatar.png")
OUTPUT_DIR = os.path.join(BASE_DIR, "static", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__)

# ─── Model config (swap the video model here as faster ones appear) ────────
CHAT_MODEL = {
    "model_id": "qwen/qwen3.5-flash-02-23",
    "display_name": "Qwen3.5 Flash",
    "provider": "alibaba",  # pinned, no fallbacks; set to None to let OpenRouter pick
}
VIDEO_MODEL = {
    "model_id": "x-ai/grok-imagine-video-1.5-lite",
    "display_name": "Grok Imagine Video 1.5 Lite",
}
VIDEO_URL = "https://openrouter.ai/api/v1/videos"
RESOLUTION = "480p"
ASPECT_RATIO = "9:16"

CHARS_PER_SECOND = 13  # conservative speaking rate
MAX_CHARS = 180        # most speech that fits in 15 s
MIN_DURATION_S, MAX_DURATION_S = 1, 15
MAX_INPUT_CHARS = 500
MAX_HISTORY_MESSAGES = 16
POLL_INTERVAL_S = 3
JOB_TIMEOUT_S = 600

SYSTEM_PROMPT = (
    "You are a friendly, warm avatar chatting with someone. Reply with exactly ONE "
    "short sentence (under 150 characters) of plain spoken text. No emoji, no "
    "markdown, no lists, no stage directions, and never more than one sentence."
)

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=API_KEY or "missing")

STATE_LOCK = threading.Lock()  # guards HISTORY, JOBS, BUSY
HISTORY = []                   # [{"role", "content"}] — completed turns only
JOBS = {}
BUSY = False                   # one turn at a time (a turn = chat call + video job)


# ─── Helpers ───────────────────────────────────────────────────────────────
def clamp_reply(text):
    """Make model output safe to speak: strip emoji/markdown, keep the first
    sentence, cap at MAX_CHARS."""
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", text or "")
    text = re.sub(r"[*_`#>~]", "", text)
    text = " ".join(text.split())
    if text:
        text = re.split(r"(?<=[.!?])\s+", text)[0]
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS].rsplit(" ", 1)[0].rstrip(",;:-") + "."
    return text


def duration_for(script):
    secs = -(-len(script) // CHARS_PER_SECOND) + 1
    return max(MIN_DURATION_S, min(MAX_DURATION_S, secs))


def build_prompt(script):
    spoken = script.replace('"', "'")
    return (
        "Static medium close-up of the person in the reference image, facing "
        "the camera and speaking directly to the viewer with natural lip-sync, "
        "subtle head movement and friendly expressions. Keep the face, hair, "
        "clothing and background identical to the image. No music or sound "
        f'effects. The person says: "{spoken}"'
    )


@lru_cache(maxsize=1)
def avatar_data_url():
    """Centre-crop the avatar to 9:16 (anchored to the top to keep the head)."""
    img = Image.open(AVATAR_PATH).convert("RGB")
    w, h = img.size
    target = 9 / 16
    if w / h > target:
        new_w = int(h * target)
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    else:
        img = img.crop((0, 0, w, int(w / target)))
    img.thumbnail((1080, 1920))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def auth_headers():
    return {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}


def set_job(job_id, **fields):
    with STATE_LOCK:
        JOBS[job_id].update(fields)


# ─── Step 1: Qwen writes one sentence ──────────────────────────────────────
def ask_qwen(user_text):
    with STATE_LOCK:
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT}]
            + HISTORY[-MAX_HISTORY_MESSAGES:]
            + [{"role": "user", "content": user_text}]
        )
    extra_body = {"reasoning": {"enabled": False}}
    if CHAT_MODEL.get("provider"):
        extra_body["provider"] = {"order": [CHAT_MODEL["provider"]], "allow_fallbacks": False}
    resp = client.chat.completions.create(
        model=CHAT_MODEL["model_id"],
        messages=messages,
        temperature=0.7,
        max_tokens=60,
        extra_body=extra_body,
    )
    reply = clamp_reply(resp.choices[0].message.content)
    if not reply:
        raise RuntimeError("The chat model returned an empty reply.")
    cost = getattr(resp.usage, "cost", None) if resp.usage else None
    return reply, cost


# ─── Step 2: the video model animates it ───────────────────────────────────
def mp4_duration(path):
    """Actual length in seconds, read from the mp4's mvhd box (no ffprobe needed).
    Returns None if it can't be parsed."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        i = data.index(b"mvhd", data.index(b"moov")) + 4  # i -> version byte
        if data[i] == 1:
            timescale, duration = struct.unpack(">IQ", data[i + 20:i + 32])
        else:
            timescale, duration = struct.unpack(">II", data[i + 12:i + 20])
        return duration / timescale
    except Exception:  # noqa: BLE001
        return None


def render_video(job_id, reply):
    payload = {
        "model": VIDEO_MODEL["model_id"],
        "prompt": build_prompt(reply),
        "resolution": RESOLUTION,
        "aspect_ratio": ASPECT_RATIO,
        "duration": duration_for(reply),
        "frame_images": [{
            "type": "image_url",
            "image_url": {"url": avatar_data_url()},
            "frame_type": "first_frame",
        }],
    }
    resp = requests.post(VIDEO_URL, headers=auth_headers(), json=payload, timeout=60)
    if resp.status_code >= 300:
        hint = " (insufficient credits?)" if resp.status_code == 402 else ""
        raise RuntimeError(f"Video API HTTP {resp.status_code}{hint}: {resp.text[:600]}")
    data = resp.json()
    remote_id, polling_url = data["id"], data["polling_url"]
    if polling_url.startswith("/"):
        polling_url = "https://openrouter.ai" + polling_url

    started = time.monotonic()
    while True:
        if time.monotonic() - started > JOB_TIMEOUT_S:
            raise TimeoutError(f"No video after {JOB_TIMEOUT_S}s")
        time.sleep(POLL_INTERVAL_S)
        poll = requests.get(polling_url, headers=auth_headers(), timeout=30)
        poll.raise_for_status()
        info = poll.json()
        status = info.get("status")
        if status == "completed":
            break
        if status in ("failed", "cancelled", "expired"):
            raise RuntimeError(f"Video job {status}: {info.get('error', 'unknown error')}")
    render_s = time.monotonic() - started

    urls = info.get("unsigned_urls") or []
    content_url = urls[0] if urls else f"{VIDEO_URL}/{remote_id}/content"
    video = requests.get(content_url, headers=auth_headers(), timeout=120)
    video.raise_for_status()
    filename = f"{job_id}.mp4"
    with open(os.path.join(OUTPUT_DIR, filename), "wb") as f:
        f.write(video.content)
    actual_s = mp4_duration(os.path.join(OUTPUT_DIR, filename))
    return filename, render_s, (info.get("usage") or {}).get("cost"), actual_s


def run_turn(job_id, user_text):
    global BUSY
    try:
        t0 = time.monotonic()
        try:
            reply, chat_cost = ask_qwen(user_text)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            set_job(job_id, status="failed", error=f"Chat model error: {e}")
            return
        with STATE_LOCK:
            HISTORY.extend([
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": reply},
            ])
        set_job(job_id, status="text_ready", reply=reply,
                chat_time_s=round(time.monotonic() - t0, 1), chat_cost=chat_cost)
        try:
            filename, render_s, video_cost, actual_s = render_video(job_id, reply)
        except Exception as e:  # noqa: BLE001 — the text reply stays in the chat
            traceback.print_exc()
            set_job(job_id, status="video_failed", error=str(e))
            return
        set_job(job_id, status="completed", video_url=f"/static/outputs/{filename}",
                video_time_s=round(render_s, 2), video_cost=video_cost,
                duration_s=round(actual_s, 2) if actual_s else duration_for(reply))
    finally:
        with STATE_LOCK:
            BUSY = False


# ─── Routes ────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template(
        "index.html",
        chat_model=CHAT_MODEL,
        video_model=VIDEO_MODEL,
        resolution=RESOLUTION,
        aspect_ratio=ASPECT_RATIO,
        max_input=MAX_INPUT_CHARS,
        has_key=bool(API_KEY),
    )


@app.route("/api/chat", methods=["POST"])
def api_chat():
    global BUSY
    if not API_KEY:
        return jsonify({"error": "No OpenRouter API key is set."}), 500
    text = ((request.get_json(silent=True) or {}).get("text") or "").strip()
    if not text:
        return jsonify({"error": "Type a message first."}), 400
    if len(text) > MAX_INPUT_CHARS:
        return jsonify({"error": f"Keep messages under {MAX_INPUT_CHARS} characters."}), 400
    job_id = uuid.uuid4().hex[:12]
    with STATE_LOCK:
        if BUSY:
            return jsonify({"error": "Still working on the previous message."}), 409
        BUSY = True
        JOBS[job_id] = {"status": "thinking"}
    threading.Thread(target=run_turn, args=(job_id, text), daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>")
def api_status(job_id):
    with STATE_LOCK:
        job = JOBS.get(job_id)
        return jsonify(dict(job)) if job else (jsonify({"error": "Unknown job"}), 404)


@app.route("/api/reset", methods=["POST"])
def api_reset():
    with STATE_LOCK:
        HISTORY.clear()
    return jsonify({"ok": True})


PORT = 5000


def open_browser():
    webbrowser.open(f"http://localhost:{PORT}")


if __name__ == "__main__":
    if not os.environ.get("WERKZEUG_RUN_MAIN"):
        threading.Timer(1.0, open_browser).start()
    app.run(debug=True, port=PORT, threaded=True)
