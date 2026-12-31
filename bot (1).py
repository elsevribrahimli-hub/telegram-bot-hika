#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Telegram AI bot (Gemini, pulsuz limit) — uzun polling rejimi.

Sənə lazım olan 2 açar (.env faylında və ya hosting-in environment variables hissəsində):
  TELEGRAM_BOT_TOKEN  — @BotFather-dan alınır
  GEMINI_API_KEY      — https://aistudio.google.com/apikey  (pulsuz)

Bot özü: /start, /help, /reset əmrləri + sərbəst mətnə Gemini cavabı.
Hər istifadəçinin söhbət tarixçəsi yadda saxlanılır (history.json), /reset ilə təmizlənir.
Render kimi pulsuz hosting-lər PORT gözlədiyi üçün kiçik health-server də açılır.
"""

import asyncio
import json
import logging
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, MessageHandler, filters

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
except Exception:
    pass  # dotenv olmasa da, real environment variable-lar işləyir

# ---------------------------------------------------------------------------
# Konfiqurasiya
# ---------------------------------------------------------------------------
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv(
    "GOOGLE_API_KEY", ""
).strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
PORT = int(os.getenv("PORT", "0") or "0")  # Render bunu təyin edir
HISTORY_FILE = Path(__file__).with_name("history.json")
MAX_HISTORY_TURNS = 20  # son 20 cavab cütü saxlanılır (limitlərə görə)

SYSTEM_PROMPT = (
    "Sən Azərbaycan dilində danışan köməkçi Telegram botsan. "
    "Cavabları Azərbaycan dilində, aydın və yığcam yaz. "
    "Kod lazım olanda qısa izah + kod bloku ver. "
    "İstifadəçi başqa dildə yazsa, onun dilində cavab ver."
)

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s", level=logging.INFO
)
log = logging.getLogger("telegram-bot")

# ---------------------------------------------------------------------------
# Gemini müştərisi
# ---------------------------------------------------------------------------
_gemini_client = None


def _get_client():
    global _gemini_client
    if _gemini_client is None:
        from google import genai  # SDK lazy import — xəta mesajı daha aydın olur

        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


def gemini_reply(history: list[dict]) -> str:
    """Sinxron Gemini çağırışı (to_thread ilə async handler-dən çağırılır)."""
    from google import genai
    from google.genai import types

    client = _get_client()
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=history,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    text = (resp.text or "").strip()
    return text or "Bağışla, boş cavab gəldi. Bir də yaza bilərsən?"


# ---------------------------------------------------------------------------
# Tarixçənin saxlanılması
# ---------------------------------------------------------------------------
_histories: dict[int, list[dict]] = {}
_histories_lock = threading.Lock()


def load_histories() -> None:
    if HISTORY_FILE.exists():
        try:
            raw = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            for k, v in raw.items():
                _histories[int(k)] = v
        except Exception as exc:  # pozulmuş fayl botu yıxmasın
            log.warning("history.json oxuna bilmədi: %s", exc)


def save_histories() -> None:
    try:
        data = {str(k): v for k, v in _histories.items()}
        HISTORY_FILE.write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    except Exception as exc:
        log.warning("history.json yazıla bilmədi: %s", exc)


def trim_history(hist: list[dict]) -> list[dict]:
    """Son MAX_HISTORY_TURNS cüt (user+model) saxla."""
    limit = MAX_HISTORY_TURNS * 2
    return hist[-limit:] if len(hist) > limit else hist


# ---------------------------------------------------------------------------
# Yardımçı: uzun mətnləri Telegram limitinə (4096) görə böl
# ---------------------------------------------------------------------------
def split_text(text: str, limit: int = 4000) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current = ""
    for para in text.split("\n"):
        while len(para) > limit:  # tək sətir limiti aşırsa kəs
            if current:
                chunks.append(current)
                current = ""
            chunks.append(para[:limit])
            para = para[limit:]
        if len(current) + len(para) + 1 > limit:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n{para}" if current else para
    if current.strip():
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# Əmrlər
# ---------------------------------------------------------------------------
START_TEXT = (
    "Salam! 👋 Mən sənin AI köməkçinəm (Gemini ilə işləyirəm).\n\n"
    "Mənə sərbəst yaza bilərsən — sual, mətn, kod, tərcümə, fikir... "
    "Söhbət yaddaşım var, əvvəl dediklərini xatırlayıram.\n\n"
    "Əmrlər:\n"
    "/help — kömək\n"
    "/reset — söhbət tarixçəsini təmizlə"
)

HELP_TEXT = (
    "Necə işləyirəm:\n"
    "• Yaz, cavab verim. Uzun mövzuda ardıcıl yaza bilərsən — konteksti saxlayıram.\n"
    "• /reset — yaddaşı sıfırla (yeni mövzu başlayanda faydalıdır).\n"
    "/start — başlanğıc mesajı\n"
    "/help — bu mesaj"
)


async def cmd_start(update, context):
    await update.effective_message.reply_text(START_TEXT)


async def cmd_help(update, context):
    await update.effective_message.reply_text(HELP_TEXT)


async def cmd_reset(update, context):
    chat_id = update.effective_chat.id
    with _histories_lock:
        _histories.pop(chat_id, None)
        save_histories()
    await update.effective_message.reply_text(
        "Söhbət tarixçəsi təmizləndi. 🧹 Yeni mövzu başlaya bilərik."
    )


async def on_message(update, context):
    msg = update.effective_message
    text = (msg.text or "").strip()
    if not text:
        return
    chat_id = update.effective_chat.id

    try:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    except Exception:
        pass

    with _histories_lock:
        history = _histories.get(chat_id, [])
    history = history + [{"role": "user", "parts": [{"text": text}]}]

    try:
        answer = await asyncio.to_thread(gemini_reply, history)
    except Exception as exc:
        log.exception("Gemini xətası")
        hint = ""
        if "API key" in str(exc) or "API_KEY" in str(exc):
            hint = " (Açar səhvdir — GEMINI_API_KEY-i yoxla.)"
        if "NOT_FOUND" in str(exc) or "404" in str(exc):
            hint += " (Model köhnəlib — Render-də GEMINI_MODEL dəyərini yenilə.)"
        await msg.reply_text(
            f"Bağışla, cavab alına bilmədi: {exc}{hint}\nBir az sonra yenə yoxla."
        )
        return

    with _histories_lock:
        _histories[chat_id] = trim_history(
            history + [{"role": "model", "parts": [{"text": answer}]}]
        )
        save_histories()

    try:
        for part in split_text(answer):
            await msg.reply_text(part)
    except Exception:
        log.exception("Telegram-a göndərmə xətası")
        await msg.reply_text("Cavabı göndərə bilmədim, bir də yoxla.")


# ---------------------------------------------------------------------------
# Health-server (Render pulsuz planı PORT istəyir)
# ---------------------------------------------------------------------------
class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (stdlib adı)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"OK")

    def log_message(self, *args):  # səssiz ol
        pass


def start_health_server() -> None:
    if PORT > 0:
        server = ThreadingHTTPServer(("0.0.0.0", PORT), _HealthHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        log.info("Health-server port %s üzərində açıldı", PORT)


# ---------------------------------------------------------------------------
# Keep-alive: Render-in pulsuz planı HTTP trafiki olmayan servisi yatızdırır.
# Bot özünün public ünvanını vaxtaşırı ping edir ki, yuxuya getməsin.
# Render ünvanı avtomatik RENDER_EXTERNAL_URL dəyişənində verir.
# ---------------------------------------------------------------------------
def keepalive_loop(url: str, first_delay: float = 60.0, interval: float = 600.0) -> None:
    delay = first_delay
    while True:
        time.sleep(delay)
        delay = interval
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                resp.read(16)
            log.info("Keep-alive ping OK: %s", url)
        except Exception as exc:
            log.warning("Keep-alive ping xətası (%s): %s", url, exc)


def start_keepalive() -> None:
    url = (
        os.getenv("KEEPALIVE_URL", "").strip()
        or os.getenv("RENDER_EXTERNAL_URL", "").strip()
    )
    if url:
        threading.Thread(target=keepalive_loop, args=(url,), daemon=True).start()
        log.info("Keep-alive başladı: %s (hər 10 dəqiqə)", url)
    else:
        log.info("Keep-alive söndürülüdür (RENDER_EXTERNAL_URL yoxdur)")


# ---------------------------------------------------------------------------
# Əsas
# ---------------------------------------------------------------------------
def main() -> None:
    missing = []
    if not TELEGRAM_TOKEN:
        missing.append("TELEGRAM_BOT_TOKEN  (@BotFather-dan)")
    if not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY  (https://aistudio.google.com/apikey)")
    if missing:
        print("Açarlar çatmır. .env faylına bunları əlavə et (və ya env kimi təyin et):")
        for m in missing:
            print("  -", m)
        print("Nümunə: .env.example faylına bax.")
        raise SystemExit(1)

    load_histories()
    start_health_server()
    start_keepalive()

    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))

    log.info("Bot işə başladı (model: %s). Dayandırmaq üçün Ctrl+C.", GEMINI_MODEL)
    app.run_polling()


if __name__ == "__main__":
    main()
