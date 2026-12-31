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
import io
import json
import logging
import mimetypes
import os
import re
import tempfile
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
TELEGRAM_FILE_LIMIT = 20 * 1024 * 1024  # botlar 20 MB-dan böyük fayl endirə bilmir
INLINE_LIMIT = 15 * 1024 * 1024  # bundan böyük fayl Files API ilə göndərilir
DRIVE_DOWNLOAD_BASE = "https://drive.usercontent.google.com/download"
MAX_DRIVE_BYTES = 500 * 1024 * 1024  # Drive linkindən endirmə limiti (təhlükəsizlik)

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


def _wait_file_active(client, file_obj):
    """Files API faylı ACTIVE olana qədər gözləyir (ləğv olunarsa xəta)."""
    for _ in range(90):  # ~3 dəqiqə emal gözlə
        state = getattr(getattr(file_obj, "state", None), "name", None)
        if state in (None, "ACTIVE"):
            return file_obj
        if state == "FAILED":
            raise RuntimeError("Fayl Gemini-də emal olunmadı (FAILED).")
        time.sleep(2)
        file_obj = client.files.get(name=file_obj.name)
    raise RuntimeError("Faylın emalı vaxtında başa çatmadı.")


def gemini_analyze_media(data: bytes, mime_type: str, prompt: str) -> str:
    """Video/şəkil/səs faylını Gemini-yə göndərib analizini qaytarır (sinxron).

    Kiçik fayllar inline göndərilir; böyük videolar Files API ilə yüklənir
    və emal olunana qədər gözlənilir.
    """
    from google import genai
    from google.genai import types

    client = _get_client()
    if len(data) <= INLINE_LIMIT:
        part = types.Part.from_bytes(data=data, mime_type=mime_type)
    else:
        uploaded = client.files.upload(
            file=io.BytesIO(data),
            config=types.UploadFileConfig(
                mime_type=mime_type, display_name="telegram-media"
            ),
        )
        file_obj = _wait_file_active(client, uploaded)
        part = types.Part.from_uri(
            file_uri=file_obj.uri, mime_type=file_obj.mime_type or mime_type
        )
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[part, prompt],
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    text = (resp.text or "").strip()
    return text or "Bağışla, fayldan məzmun çıxara bilmədim."


YOUTUBE_RE = re.compile(
    r"https?://(?:www\.)?(?:youtube\.com/(?:watch\?v=|shorts/|embed/|live/)"
    r"[\w-]+|youtu\.be/[\w-]+)[^\s]*"
)


def _find_youtube_url(text: str):
    """Mətndən ilk YouTube linkini tapır: (url, qalan mətn) və ya None."""
    m = YOUTUBE_RE.search(text or "")
    if not m:
        return None
    url = m.group(0).rstrip(".,!?;:)]")
    rest = (text[: m.start()] + " " + text[m.end():]).strip()
    return url, rest


def gemini_analyze_youtube(url: str, prompt: str) -> str:
    """YouTube linkini birbaşa Gemini-yə verir (video public olmalıdır)."""
    from google import genai
    from google.genai import types

    client = _get_client()
    part = types.Part(file_data=types.FileData(file_uri=url))
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[part, prompt],
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    text = (resp.text or "").strip()
    return text or "Bağışla, videodan məzmun çıxara bilmədim."


# ---------------------------------------------------------------------------
# Google Drive linkindən fayl endirmə ("anyone with the link" faylları)
# ---------------------------------------------------------------------------
DRIVE_RE = re.compile(
    r"drive\.google\.com/(?:file/d/|open\?id=|uc\?[^ \t]*?[?&]id=)"
    r"([\w-]{10,})|drive\.usercontent\.google\.com/download\?id=([\w-]{10,})"
)


def _find_drive_id(text: str):
    """Mətndən ilk Google Drive fayl ID-sini tapır: (file_id, qalan mətn) və ya None."""
    m = DRIVE_RE.search(text or "")
    if not m:
        return None
    file_id = m.group(1) or m.group(2)
    rest = (text[: m.start()] + " " + text[m.end():]).strip()
    # uc?export=download&id=... forması halda linkin davamını da təmizlə
    rest = re.sub(r"drive\.google\.com/\S*", " ", rest).strip()
    return file_id, rest


def _sniff_mime(path: str, filename: str | None = None) -> str:
    """Fayl adından/magic-bytes-dən mime tipini təyin edir."""
    guessed = mimetypes.guess_type(filename or "")[0]
    if guessed and guessed != "application/octet-stream":
        return guessed
    with open(path, "rb") as f:
        head = f.read(16)
    if len(head) >= 8 and head[4:8] == b"ftyp":
        return "video/mp4"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    if head.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG"):
        return "image/png"
    if head.startswith(b"%PDF"):
        return "application/pdf"
    if head.startswith(b"OggS"):
        return "audio/ogg"
    if head.startswith(b"ID3") or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "audio/mpeg"
    return guessed or "application/octet-stream"


def _default_prompt_for_mime(mime_type: str) -> str:
    if mime_type.startswith("video/"):
        return DEFAULT_MEDIA_PROMPTS["video"]
    if mime_type.startswith("image/"):
        return DEFAULT_MEDIA_PROMPTS["image"]
    if mime_type.startswith("audio/"):
        return DEFAULT_MEDIA_PROMPTS["audio"]
    return DEFAULT_MEDIA_PROMPTS["document"]


def download_drive_file(file_id: str, dest_path: str,
                        base_url: str = DRIVE_DOWNLOAD_BASE):
    """Public Drive faylını dest_path-ə axınla endirir.

    Qaytarır: (mime_type, filename). Xətalarda RuntimeError qaldırır.
    """
    url = f"{base_url}?id={file_id}&export=download&confirm=t"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    total = 0
    with urllib.request.urlopen(req, timeout=120) as resp:
        ctype = resp.headers.get_content_type() if resp.headers else ""
        cdispo = resp.headers.get("Content-Disposition", "") if resp.headers else ""
        filename = None
        m = re.search(r"filename\*?=([^;]+)", cdispo or "")
        if m:
            raw = m.group(1).strip().strip('"')
            if "''" in raw:  # filename*=UTF-8''%E2%82%AC...
                raw = raw.split("''", 1)[1]
            from urllib.parse import unquote

            filename = unquote(raw)
        with open(dest_path, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DRIVE_BYTES:
                    raise RuntimeError(
                        f"Fayl çox böyükdür (limit {MAX_DRIVE_BYTES // (1024 * 1024)} MB)."
                    )
                out.write(chunk)
    if total == 0:
        raise RuntimeError("Fayl boş endirildi.")
    # HTML cavabı = Drive-ın təsdiq/virus-yoxlama səhifəsi (link açıq deyil və ya limit)
    with open(dest_path, "rb") as f:
        head = f.read(512).lower()
    if b"<html" in head or b"virus" in head and b"scan" in head:
        raise RuntimeError(
            "Drive faylı birbaşa endirilə bilmədi. Faylı 'Anyone with the link' "
            "edin, yaxud daha kiçik versiya göndər."
        )
    mime = _sniff_mime(dest_path, filename)
    if ctype and ctype not in ("application/octet-stream", "text/html"):
        mime = ctype
    return mime, filename


def gemini_analyze_local_file(path: str, mime_type: str, prompt: str,
                              display_name: str = "drive-media") -> str:
    """Lokal faylı Files API ilə Gemini-yə göndərib analizini qaytarır (sinxron)."""
    from google import genai
    from google.genai import types

    client = _get_client()
    uploaded = client.files.upload(
        file=path,
        config=types.UploadFileConfig(mime_type=mime_type, display_name=display_name),
    )
    file_obj = _wait_file_active(client, uploaded)
    part = types.Part.from_uri(
        file_uri=file_obj.uri, mime_type=file_obj.mime_type or mime_type
    )
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[part, prompt],
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    text = (resp.text or "").strip()
    return text or "Bağışla, fayldan məzmun çıxara bilmədim."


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
    "• Video, şəkil, səs yazısı və sənəd də göndərə bilərsən — onları da "
    "oxuyub analiz edirəm (20 MB-a qədər fayllar).\n"
    "• Böyük video üçün YouTube linki göndər (public video olmalıdır) — "
    "onu da analiz edirəm.\n"
    "• Google Drive linki də göndərə bilərsən (fayl 'Anyone with the link' "
    "olmalıdır) — onu da endirib analiz edirəm.\n"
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

    drv = _find_drive_id(text)
    if drv:
        file_id, rest = drv
        notice = await msg.reply_text(
            "☁️ Google Drive linkini qəbul etdim, faylı endirib analiz edirəm... "
            "böyük fayllarda bir neçə dəqiqə çəkə bilər."
        )
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix="drive_", suffix=".bin")
            os.close(fd)
            await context.bot.send_chat_action(
                chat_id=chat_id, action=ChatAction.TYPING
            )
            mime_type, filename = await asyncio.to_thread(
                download_drive_file, file_id, tmp_path
            )
            prompt = rest.strip() or _default_prompt_for_mime(mime_type)
            answer = await asyncio.to_thread(
                gemini_analyze_local_file,
                tmp_path,
                mime_type,
                prompt,
                (filename or "drive-media")[:100],
            )
        except Exception as exc:
            log.exception("Drive analizi xətası")
            await notice.edit_text(
                f"Bağışla, Drive faylını analiz edə bilmədim: {exc}"
                f"{_error_hint(exc)}\n(Qeyd: fayl 'Anyone with the link' "
                "olmalıdır. Hesabının şifrəsi lazım deyil — heç kimə vermə.)"
            )
            return
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        with _histories_lock:
            label = f"[Google Drive faylı: {filename or file_id}]" + (
                f" {rest}" if rest else ""
            )
            _histories[chat_id] = trim_history(
                _histories.get(chat_id, [])
                + [
                    {"role": "user", "parts": [{"text": label}]},
                    {"role": "model", "parts": [{"text": answer}]},
                ]
            )
            save_histories()
        try:
            await notice.delete()
        except Exception:
            pass
        try:
            for part in split_text(answer):
                await msg.reply_text(part)
        except Exception:
            log.exception("Telegram-a göndərmə xətası")
            await msg.reply_text("Cavabı göndərə bilmədim, bir də yoxla.")
        return

    yt = _find_youtube_url(text)
    if yt:
        url, rest = yt
        prompt = rest.strip() or DEFAULT_MEDIA_PROMPTS["video"]
        notice = await msg.reply_text(
            "▶️ YouTube videosunu qəbul etdim, baxıram... bir qədər gözlə."
        )
        try:
            answer = await asyncio.to_thread(gemini_analyze_youtube, url, prompt)
        except Exception as exc:
            log.exception("YouTube analizi xətası")
            await notice.edit_text(
                f"Bağışla, YouTube videosunu analiz edə bilmədim: {exc}"
                f"{_error_hint(exc)}\n(Qeyd: video public olmalıdır, "
                "unlisted/private link Gemini tərəfindən oxuna bilmir.)"
            )
            return
        with _histories_lock:
            label = f"[YouTube videosu: {url}]" + (f" {rest}" if rest else "")
            _histories[chat_id] = trim_history(
                _histories.get(chat_id, [])
                + [
                    {"role": "user", "parts": [{"text": label}]},
                    {"role": "model", "parts": [{"text": answer}]},
                ]
            )
            save_histories()
        try:
            await notice.delete()
        except Exception:
            pass
        try:
            for part in split_text(answer):
                await msg.reply_text(part)
        except Exception:
            log.exception("Telegram-a göndərmə xətası")
            await msg.reply_text("Cavabı göndərə bilmədim, bir də yoxla.")
        return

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
# Media mesajları: video / şəkil / səs / sənəd analizi
# ---------------------------------------------------------------------------
DEFAULT_MEDIA_PROMPTS = {
    "video": (
        "Bu videonu diqqətlə izlə və Azərbaycan dilində ətraflı analiz et: "
        "videoda nə baş verir, kimlər/nələr görünür, danışma və ya səs varsa "
        "məzmunu, əsas məqamlar və nəticə."
    ),
    "image": (
        "Bu şəkildə nə görünür? Azərbaycan dilində ətraflı təsvir və analiz et. "
        "Şəkildə mətn varsa, onu da oxuyub yaz."
    ),
    "audio": (
        "Bu səs yazısını dinlə və məzmununu Azərbaycan dilində yaz. "
        "Əsas məqamları ayrıca qeyd et."
    ),
    "document": (
        "Bu sənədin məzmununu oxu və Azərbaycan dilində ətraflı izah et: "
        "nədir, əsas məqamları nələrdir."
    ),
}


def _media_info(msg):
    """Mesajdan (kind, file_id, mime_type, file_size, file_name) və ya None qaytar."""
    video = getattr(msg, "video", None)
    if video is not None:
        return ("video", video.file_id, video.mime_type or "video/mp4",
                video.file_size, getattr(video, "file_name", None))
    note = getattr(msg, "video_note", None)
    if note is not None:
        return ("video", note.file_id, "video/mp4", note.file_size, None)
    photo = getattr(msg, "photo", None)
    if photo:
        p = photo[-1]  # ən böyük ölçüsü götür
        return ("image", p.file_id, "image/jpeg", p.file_size, None)
    voice = getattr(msg, "voice", None)
    if voice is not None:
        return ("audio", voice.file_id, voice.mime_type or "audio/ogg",
                voice.file_size, None)
    audio = getattr(msg, "audio", None)
    if audio is not None:
        return ("audio", audio.file_id, audio.mime_type or "audio/mpeg",
                audio.file_size, getattr(audio, "file_name", None))
    doc = getattr(msg, "document", None)
    if doc is not None:
        mime = (
            doc.mime_type
            or mimetypes.guess_type(doc.file_name or "")[0]
            or "application/octet-stream"
        )
        if mime.startswith("video/"):
            kind = "video"
        elif mime.startswith("image/"):
            kind = "image"
        elif mime.startswith("audio/"):
            kind = "audio"
        else:
            kind = "document"
        return (kind, doc.file_id, mime, doc.file_size, doc.file_name)
    return None


def _error_hint(exc: Exception) -> str:
    hint = ""
    s = str(exc)
    if "API key" in s or "API_KEY" in s:
        hint = " (Açar səhvdir — GEMINI_API_KEY-i yoxla.)"
    if "NOT_FOUND" in s or "404" in s:
        hint += " (Model köhnəlib — Render-də GEMINI_MODEL dəyərini yenilə.)"
    return hint


async def on_media(update, context):
    msg = update.effective_message
    info = _media_info(msg)
    if info is None:
        return
    kind, file_id, mime_type, file_size, _file_name = info
    chat_id = update.effective_chat.id

    if file_size and file_size > TELEGRAM_FILE_LIMIT:
        mb = file_size / (1024 * 1024)
        await msg.reply_text(
            f"Bu fayl çox böyükdür ({mb:.1f} MB). Telegram botları 20 MB-dan "
            "böyük fayl endirə bilmir. Zəhmət olmasa daha kiçik və ya "
            "qısaldılmış versiya göndər."
        )
        return

    caption = (getattr(msg, "caption", None) or "").strip()
    prompt = caption or DEFAULT_MEDIA_PROMPTS.get(kind, DEFAULT_MEDIA_PROMPTS["document"])

    try:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    except Exception:
        pass
    notice = await msg.reply_text("📥 Faylı qəbul etdim, baxıram... bir qədər gözlə.")

    try:
        tg_file = await context.bot.get_file(file_id)
        data = bytes(await tg_file.download_as_bytearray())
        if not data:
            raise RuntimeError("Fayl boşdur / endirilə bilmədi.")
        if len(data) > TELEGRAM_FILE_LIMIT:
            await notice.edit_text(
                "Bu fayl çox böyükdür, Telegram botu endirə bilmədi. "
                "Daha kiçik və ya qısaldılmış versiya göndər."
            )
            return
        answer = await asyncio.to_thread(gemini_analyze_media, data, mime_type, prompt)
    except Exception as exc:
        log.exception("Media analizi xətası")
        await notice.edit_text(
            f"Bağışla, faylı analiz edə bilmədim: {exc}{_error_hint(exc)}"
        )
        return

    with _histories_lock:
        label = f"[{kind} faylı" + (f": {caption}]" if caption else "]")
        _histories[chat_id] = trim_history(
            _histories.get(chat_id, [])
            + [
                {"role": "user", "parts": [{"text": label}]},
                {"role": "model", "parts": [{"text": answer}]},
            ]
        )
        save_histories()

    try:
        await notice.delete()
    except Exception:
        pass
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
    app.add_handler(
        MessageHandler(
            filters.VIDEO
            | filters.VIDEO_NOTE
            | filters.PHOTO
            | filters.VOICE
            | filters.AUDIO
            | filters.Document.ALL,
            on_media,
        )
    )
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))

    log.info("Bot işə başladı (model: %s). Dayandırmaq üçün Ctrl+C.", GEMINI_MODEL)
    app.run_polling()


if __name__ == "__main__":
    main()
