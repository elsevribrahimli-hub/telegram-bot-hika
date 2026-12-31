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

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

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
# YouTube yükləmə paketi: dərin video analizi + təsdiq + upload
# Açarlar Render-də: YT_CLIENT_ID / YT_CLIENT_SECRET / YT_REFRESH_TOKEN
# (şifrə heç vaxt lazım deyil — bot yalnız tokenlərlə işləyir)
# ---------------------------------------------------------------------------
YT_CLIENT_ID = os.getenv("YT_CLIENT_ID", "").strip()
YT_CLIENT_SECRET = os.getenv("YT_CLIENT_SECRET", "").strip()
YT_REFRESH_TOKEN = os.getenv("YT_REFRESH_TOKEN", "").strip()
YT_CATEGORY_ID = os.getenv("YT_CATEGORY_ID", "24").strip()  # 24 = Entertainment

# remi-kailli/blender-procedural-animation-skill repo-sundakı 13 skill-dən
# video analizinə aid 11 prinsip (distillə):
VIDEO_RUBRIC = [
    "1. Qarmaq (procedural-blender-animation): ilk 3 saniyədə tamaşaçını tutan görüntü/hərəkət varmı?",
    "2. Hekayə qövsü (three-d-staging): başlanğıc-gərginlik-kulminasiya-sonluq aydın qurulubmu?",
    "3. Kamera və kadr (three-d-mise-en-scene): kompozisiya, kəsimlər, bucaqlar məqsədəuyğundurmu?",
    "4. Ritm və temp (three-d-motion-principles): hərəkət/kəsim ritmi, dinamika ilə sakitliyin balansı.",
    "5. Performans oxunaqlılığı (three-d-body-animation): bədən dili, jestlər aydın görünürmü?",
    "6. Üz və hissələr (three-d-face-modeling): üz ifadələri hekayəni çatdırırmı?",
    "7. Əl və təmaslar (three-d-hands-contacts): əşyalarla təmaslar düzgündürmü (sürüşmə, keçmə varmı)?",
    "8. İşıq və rəng (three-d-lookdev): səhnə oxunaqlıdır, kontrast və palitra yerindədir?",
    "9. Səs və danışma: nitq aydın eşidilirmi, musiqi/səs balansı, mətn oxunaqlığı?",
    "10. Keyfiyyət yoxlaması (three-d-quality-review): bulanıqlıq, artifact, kadrdan çıxma və digər səhvlər.",
    "11. Montaj və final (three-d-finishing): son kadr tamaşaçıda təəssürat saxlayırmı, texniki format uyğundurmu?",
]


def build_package_prompt(extra_instruction: str = "") -> str:
    """Videonu 11 meyarla analiz edib YouTube paketi çıxaran tapşırıq mətni."""
    rubric = "\n".join(VIDEO_RUBRIC)
    prompt = (
        "Sən peşəkar video analitiki və YouTube prodüserisən. Videonu "
        "aşağıdakı 11 meyarla dərin analiz et:\n"
        f"{rubric}\n\n"
        "Cavabı Azərbaycan dilində, DƏQİQ bu formatda ver (formatdan kənara çıxma):\n"
        "ANALIZ: <2-4 cümlə ümumi analiz: məzmun, əsas məqamlar, güclü və zəif tərəflər>\n"
        "BASLIQ: <ən yaxşı 1 başlıq, 100 simvoldan qısa, maraqlı və dəqiq>\n"
        "ALTERNATIV: <alternativ başlıq 1> | <alternativ başlıq 2>\n"
        "ACIQLAMA: <YouTube açıqlaması: 3-6 cümlə təsvir, sonda hashtaglar>\n"
        "TEQLER: <vergüllə ayrılmış 10-15 teq, kiçik hərflərlə, boşluksuz>\n"
        "QAPAQ: <qapaq (thumbnail) konsepti 1-2 cümlə: hansı kadr, hansı mətn, hansı rənglər>"
    )
    if extra_instruction:
        prompt += f"\nİstifadəçinin əlavə istəyi: {extra_instruction}"
    return prompt


def parse_package(text: str) -> dict:
    """Gemini-nin paket cavabını sahələrə ayırır (tolerant parser)."""
    pkg = {"analiz": "", "basliq": "", "alternativler": [], "aciqlama": "",
           "teqler": [], "qapaq": ""}
    current = None
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        upper = line.upper()
        field = None
        for key, marker in (("analiz", "ANALIZ:"), ("basliq", "BASLIQ:"),
                            ("alternativler", "ALTERNATIV:"), ("aciqlama", "ACIQLAMA:"),
                            ("teqler", "TEQLER:"), ("qapaq", "QAPAQ:")):
            if upper.startswith(marker):
                field = key
                value = line[len(marker):].strip()
                break
        if field:
            current = field
            if field == "alternativler":
                pkg[field] = [p.strip() for p in value.split("|") if p.strip()]
            elif field == "teqler":
                pkg[field] = [p.strip().lstrip("#") for p in value.split(",") if p.strip()]
            else:
                pkg[field] = value
        elif current in ("analiz", "aciqlama", "qapaq") and line:
            pkg[current] = (pkg[current] + " " + line).strip()
    return pkg


def format_package(pkg: dict) -> str:
    """Paketi istifadəçiyə bir mətnlə təqdim edir."""
    lines = ["🎬 **Video paketi hazırdır**", ""]
    if pkg.get("analiz"):
        lines += [f"🔍 **Analiz:** {pkg['analiz']}", ""]
    if pkg.get("basliq"):
        lines += [f"📌 **Başlıq:** {pkg['basliq']}"]
    if pkg.get("alternativler"):
        alts = " | ".join(pkg["alternativler"])
        lines += [f"✏️ Alternativlər: {alts}"]
    lines.append("")
    if pkg.get("aciqlama"):
        lines += [f"📝 **Açıqlama:**\n{pkg['aciqlama']}", ""]
    if pkg.get("teqler"):
        tags = " ".join(f"#{t.replace(' ', '')}" for t in pkg["teqler"])
        lines += [f"🏷️ {tags}", ""]
    if pkg.get("qapaq"):
        lines += [f"🖼️ **Qapaq ideyası:** {pkg['qapaq']}"]
    return "\n".join(lines).strip()


def extract_frame(video_path: str, out_path: str) -> bool:
    """Videodan qapaq üçün bir çərçivə çıxarır (seek ilə, yaddaşı şişirmədən)."""
    reader = None
    try:
        import imageio  # v2 API: get_reader seek dəstəkləyir

        reader = imageio.get_reader(video_path)
        meta = reader.get_meta_data() or {}
        fps = float(meta.get("fps", 0) or 0)
        duration = float(meta.get("duration", 0) or 0)
        if fps <= 0:
            fps = 25.0
        candidates = []
        if duration > 0:
            candidates += [duration * 0.25, min(2.0, duration * 0.1), duration * 0.5]
        candidates.append(0.5)
        for ts in candidates:
            try:
                frame = reader.get_data(int(fps * ts))
                imageio.imwrite(out_path, frame)
                return os.path.exists(out_path) and os.path.getsize(out_path) > 0
            except Exception:
                continue
        return False
    except Exception:
        log.exception("Çərçivə çıxarma xətası")
        return False
    finally:
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass


def youtube_configured() -> bool:
    return bool(YT_CLIENT_ID and YT_CLIENT_SECRET and YT_REFRESH_TOKEN)


def _youtube_service():
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = Credentials(
        token=None,
        refresh_token=YT_REFRESH_TOKEN,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=YT_CLIENT_ID,
        client_secret=YT_CLIENT_SECRET,
    )
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def upload_to_youtube(video_path: str, meta: dict, frame_path: str | None = None,
                      mime_type: str = "video/mp4", progress_cb=None) -> str:
    """Videonu YouTube-a (Public) yükləyir, video_id qaytarır (sinxron)."""
    from googleapiclient.http import MediaFileUpload

    service = _youtube_service()
    title = (meta.get("title") or "Yeni video")[:100]
    description = (meta.get("description") or "")[:4900]
    tags = [t for t in (meta.get("tags") or [])][:15]
    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": YT_CATEGORY_ID,
        },
        "status": {"privacyStatus": "public", "selfDeclaredMadeForKids": False},
    }
    media = MediaFileUpload(video_path, mimetype=mime_type,
                            chunksize=8 * 1024 * 1024, resumable=True)
    request = service.videos().insert(
        part="snippet,status", body=body, media_body=media
    )
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status is not None and progress_cb:
            try:
                progress_cb(int(status.progress() * 100))
            except Exception:
                pass
    video_id = response["id"]
    if frame_path and os.path.exists(frame_path):
        try:
            service.thumbnails().set(
                videoId=video_id,
                media_body=MediaFileUpload(frame_path, mimetype="image/jpeg"),
            ).execute()
        except Exception as exc:  # kanal təsdiqsizdirsə qapaq rədd oluna bilər
            log.warning("Qapaq qoyula bilmədi (%s) — video yenə də yükləndi: %s", video_id, exc)
    return video_id


_pending_uploads: dict[int, dict] = {}


def _clear_pending(chat_id: int) -> None:
    item = _pending_uploads.pop(chat_id, None)
    if item:
        for p in (item.get("path"), item.get("frame_path")):
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


async def _start_package_flow(msg, chat_id: int, video_path: str, mime_type: str,
                              caption: str, source_label: str, notice=None):
    """Video üçün dərin analiz paketi hazırlayıb təsdiq düymələri ilə göndərir.

    video_path-ın sahibliyi bu funksiyaya keçir: səhv/ləğv zamanı silinir,
    təsdiqdən sonra _clear_pending silir.
    """
    _clear_pending(chat_id)
    if notice is None:
        notice = await msg.reply_text(
            "🔍 Videonu dərin analiz edirəm (11 meyar)... bir qədər gözlə."
        )
    try:
        prompt = build_package_prompt(caption)
        raw = await asyncio.to_thread(
            gemini_analyze_local_file, video_path, mime_type, prompt, "video-package"
        )
        pkg = parse_package(raw)
        if not pkg["basliq"]:
            pkg["basliq"] = caption or "Yeni video"
        if not pkg["aciqlama"]:
            pkg["aciqlama"] = pkg["analiz"]
    except Exception as exc:
        log.exception("Paket hazırlama xətası")
        if os.path.exists(video_path):
            try:
                os.unlink(video_path)
            except OSError:
                pass
        try:
            await notice.edit_text(
                f"Bağışla, paket hazırlana bilmədi: {exc}{_error_hint(exc)}"
            )
        except Exception:
            pass
        return

    frame_path = None
    fd, frame_path = tempfile.mkstemp(prefix="thumb_", suffix=".jpg")
    os.close(fd)
    try:
        ok = await asyncio.to_thread(extract_frame, video_path, frame_path)
    except Exception:
        ok = False
    if not ok:
        try:
            os.unlink(frame_path)
        except OSError:
            pass
        frame_path = None

    tags = pkg["teqler"]
    if not tags and pkg["aciqlama"]:
        tags = [w.lstrip("#") for w in pkg["aciqlama"].split() if w.startswith("#")][:15]
    _pending_uploads[chat_id] = {
        "path": video_path,
        "frame_path": frame_path,
        "mime_type": mime_type,
        "title": pkg["basliq"],
        "description": pkg["aciqlama"],
        "tags": tags,
    }

    with _histories_lock:
        _histories[chat_id] = trim_history(
            _histories.get(chat_id, [])
            + [
                {"role": "user", "parts": [{"text": source_label}]},
                {"role": "model", "parts": [{"text": raw}]},
            ]
        )
        save_histories()

    try:
        await notice.delete()
    except Exception:
        pass

    if frame_path:
        try:
            with open(frame_path, "rb") as fh:
                await msg.reply_photo(
                    photo=fh, caption="🖼️ Qapaq variantı (videodan çərçivə)"
                )
        except Exception:
            log.exception("Qapaq göndərmə xətası")

    buttons = InlineKeyboardMarkup(
        [[
            InlineKeyboardButton("✅ YouTube-a yüklə (Public)", callback_data="yt_ok"),
            InlineKeyboardButton("❌ Ləğv et", callback_data="yt_cancel"),
        ]]
    )
    await msg.reply_text(
        format_package(pkg) + "\n\n❓ Bu paketlə YouTube-a yükləyim?", reply_markup=buttons
    )


async def on_yt_callback(update, context):
    query = update.callback_query
    await query.answer()
    chat_id = update.effective_chat.id

    if query.data == "yt_cancel":
        _clear_pending(chat_id)
        try:
            await query.edit_message_text("❌ Yükləmə ləğv edildi. Fayl silindi.")
        except Exception:
            pass
        return

    meta = _pending_uploads.get(chat_id)
    if not meta:
        await query.answer(
            "Paket tapılmadı — vaxtı keçib olar. Videonu yenidən göndər.",
            show_alert=True,
        )
        return

    if not youtube_configured():
        await query.edit_message_text(
            "⚠️ YouTube hələ qurulmayıb. Lazımdır: YT_CLIENT_ID, YT_CLIENT_SECRET, "
            "YT_REFRESH_TOKEN (Render → Environment). Addım-addım təlimat README-dədir "
            "('YouTube avtomatik yükləmə' bölməsi). Paket yadda saxlanıldı — "
            "açarları əlavə edib düyməni yenidən bas."
        )
        return

    buttons = InlineKeyboardMarkup(
        [[
            InlineKeyboardButton("✅ YouTube-a yüklə (Public)", callback_data="yt_ok"),
            InlineKeyboardButton("❌ Ləğv et", callback_data="yt_cancel"),
        ]]
    )
    try:
        await query.edit_message_text("⏳ YouTube-a yükləyirəm... (0%)")
    except Exception:
        pass

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def _prog(p):
        loop.call_soon_threadsafe(queue.put_nowait, p)

    task = asyncio.create_task(asyncio.to_thread(
        upload_to_youtube, meta["path"], meta, meta.get("frame_path"),
        meta.get("mime_type", "video/mp4"), _prog,
    ))
    last = -1
    while not task.done():
        try:
            p = await asyncio.wait_for(queue.get(), timeout=1.0)
        except asyncio.TimeoutError:
            continue
        if p != last and (p - last >= 5 or p >= 100):
            last = p
            try:
                await query.edit_message_text(f"⏳ YouTube-a yükləyirəm... ({p}%)")
            except Exception:
                pass

    try:
        video_id = task.result()
    except Exception as exc:
        log.exception("YouTube upload xətası")
        extra = ""
        if "quota" in str(exc).lower():
            extra = "\n(Qeyd: gündəlik YouTube limiti dolub ola bilər — təqribən 6 video/gün.)"
        try:
            await query.edit_message_text(
                f"Bağışla, yükləmə alınmadı: {exc}{_error_hint(exc)}{extra}",
                reply_markup=buttons,
            )
        except Exception:
            pass
        return

    title = meta.get("title", "")
    _clear_pending(chat_id)
    try:
        await query.edit_message_text(
            f"✅ Yükləndi! (Public)\nBaşlıq: {title}\n🔗 https://youtu.be/{video_id}"
        )
    except Exception:
        pass
    with _histories_lock:
        _histories[chat_id] = trim_history(
            _histories.get(chat_id, [])
            + [{"role": "model", "parts": [{"text": f"[Video YouTube-a yükləndi: https://youtu.be/{video_id}]"}]}]
        )
        save_histories()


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
    "• Video göndərsən, dərin analizdən sonra YouTube paketi (başlıq, "
    "açıqlama, teqlər, qapaq) hazırlayıb soruşuram; '✅ Yüklə' bassan "
    "YouTube-a (Public) gedir.\n"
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
    _clear_pending(chat_id)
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
            if mime_type.startswith("video/") and not rest.strip():
                await _start_package_flow(
                    msg, chat_id, tmp_path, mime_type, "",
                    f"[Google Drive video: {filename or file_id}]", notice=notice,
                )
                tmp_path = None  # sahibliyi paket axınına ötürdük
                return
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
        prompt = rest.strip() or build_package_prompt()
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
        if kind == "video":
            if "mp4" in mime_type:
                suffix = ".mp4"
            elif "webm" in mime_type:
                suffix = ".webm"
            elif "quicktime" in mime_type:
                suffix = ".mov"
            else:
                suffix = ".bin"
            fd, vpath = tempfile.mkstemp(prefix="video_", suffix=suffix)
            os.write(fd, data)
            os.close(fd)
            await _start_package_flow(
                msg, chat_id, vpath, mime_type, caption, "[video faylı]", notice=notice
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
    app.add_handler(CallbackQueryHandler(on_yt_callback, pattern=r"^yt_(ok|cancel)$"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))

    log.info("Bot işə başladı (model: %s). Dayandırmaq üçün Ctrl+C.", GEMINI_MODEL)
    app.run_polling()


if __name__ == "__main__":
    main()
