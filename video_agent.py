import json
import os
import re
import shutil
import subprocess
import time
import wave
from datetime import datetime
from typing import TypeVar

import numpy as np
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)

# --- Налаштування ---
INPUT_VIDEO = os.getenv("INPUT_VIDEO", "input.mp4")
SUBWAY_VIDEO = os.getenv("SUBWAY_VIDEO", "subway.mp4")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "clips")
LANGUAGE = os.getenv("LANGUAGE", "ru")  # "ru" або "en"
FPS = 60

ADD_SUBTITLES = True
ADD_TOP_HOOK = True
DYNAMIC_TOP_MOTION = True
CHECK_TIKTOK_SAFETY = True
SAVE_ASS_FILES = False

MIN_CLIPS_COUNT = 6
MIN_CLIP_SEC = 90
MAX_CLIP_SEC = 180

SERIES_FOLDERS = {
    "Кухня": "Кухня",
    "Интерны": "Интерны",
    "Молодёжка": "Молодёжка",
    "Другое": "Другое",
}

EXCLUDED_RANGES: list[tuple[str, str]] = []

TOP_SCALE = 1.43
TOP_SPEED = 1.04
TOP_SHIFT_DOWN_PX = 140

BOTTOM_SCALE = 1.63
SUBWAY_START_SEC = 20

SUB_POS_X = 540
SUB_POS_Y = 905
SUB_FONT_NAME = "Arial Black"
SUB_FONT_SIZE = 72
SUB_OUTLINE = 5
SUB_SHADOW = 2
EASE_IN_ACCEL = 1.8

HOOK_POS_X = 540
HOOK_POS_Y = 110
HOOK_OFFSCREEN_Y = -150
HOOK_SLIDE_IN_MS = 400
HOOK_HOLD_UNTIL_MS = 5000
HOOK_SLIDE_OUT_MS = 400
HOOK_FONT_SIZE = 44
HOOK_OUTLINE = 4
HOOK_SHADOW = 2

COLOR_SATURATION = 1.03
COLOR_EXPOSURE = 0.02
COLOR_CONTRAST = 0.98
COLOR_HIGHLIGHT = 0.01
COLOR_SHADOW = -0.01

WORDS_CACHE = "transcript_words.json"
GEMINI_MODELS = [
    os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    "gemini-2.5-flash-lite",
]


class Clip(BaseModel):
    start: str = Field(description="Час початку кліпу у форматі ГГ:ХХ:СС")
    end: str = Field(description="Час кінця кліпу у форматі ГГ:ХХ:СС")
    title: str = Field(description="Коротке ім'я файлу латиницею без пробілів")
    hook: str = Field(description="Короткий заголовок-інтрига строго на русском языке (до 6 слов)")


class ClipList(BaseModel):
    clips: list[Clip]


class SeriesDetection(BaseModel):
    series: str = Field(description="Один из вариантов: Кухня, Интерны, Молодёжка, Другое")


class ClipSafetyVerdict(BaseModel):
    index: int = Field(description="Номер кліпу (1..N)")
    allowed: bool = Field(description="True — проходить перевірку, False — є ризик")
    reason: str = Field(description="Коротка причина")


class BatchSafetyVerdict(BaseModel):
    verdicts: list[ClipSafetyVerdict]


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Не задано змінну середовища GEMINI_API_KEY.")
    return genai.Client(api_key=api_key)


def call_gemini_structured(
    client: genai.Client,
    prompt: str,
    schema: type[T],
    temperature: float = 0.2,
    max_output_tokens: int = 4096,
    retries_per_model: int = 3,
) -> T | None:
    last_err: Exception | None = None
    for model_name in GEMINI_MODELS:
        for attempt in range(1, retries_per_model + 1):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                    ),
                )
                if resp and resp.parsed:
                    return resp.parsed
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if "404" in msg or "NOT_FOUND" in msg:
                    break
                transient = any(k in msg.lower() for k in ("503", "429", "unavailable", "overloaded"))
                if transient and attempt < retries_per_model:
                    time.sleep(5 * attempt)
                    continue
                break
    if last_err is not None:
        raise RuntimeError(f"Помилка запиту до Gemini: {last_err}") from last_err
    return None


def time_to_sec(t_str: str) -> float:
    parts = [float(x) for x in t_str.strip().split(":")]
    if len(parts) == 3:
        h, m, s = parts
        return h * 3600 + m * 60 + s
    if len(parts) == 2:
        m, s = parts
        return m * 60 + s
    return float(parts[0])


def sec_to_hms(sec: float) -> str:
    total_sec = max(0, int(sec))
    m, s = divmod(total_sec, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def sec_to_ass_time(sec: float) -> str:
    cs_total = max(0, int(round(sec * 100)))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    seconds, centis = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def clean_word(raw_word: str) -> str:
    return re.sub(r"[^\w\s]", "", raw_word, flags=re.UNICODE).replace("_", "").strip()


def clean_hook_text(raw_hook: str) -> str:
    txt = re.sub(r"[\r\n]+", " ", raw_hook or "").replace("{", "").replace("}", "").strip()
    if re.search(r"[іїєґІЇЄҐ]", txt):
        return "Что будет дальше в этой сцене"
    words = txt.split()
    return " ".join(words[:6]) if words else "Что будет дальше в этой сцене"


def normalize_series_name(raw_name: str) -> str:
    val = (raw_name or "").strip().lower()
    if any(k in val for k in ("кухн", "kuhnya", "kitchen", "барин", "виктор", "лавро")):
        return "Кухня"
    if any(k in val for k in ("интерн", "інтерн", "intern", "быков", "биков", "лобанов")):
        return "Интерны"
    if any(k in val for k in ("молод", "molod", "макеев", "васгин", "васьгин", "костров", "медведи")):
        return "Молодёжка"
    return "Другое"


def detect_series_name(client: genai.Client, video_path: str, transcript: str) -> str:
    sample_text = (transcript or "")[:4000]
    prompt = (
        "Определи сериал по расшифровке: Кухня, Интерны, Молодёжка или Другое.\n"
        f"Файл: {os.path.basename(video_path)}\n"
        f"Текст:\n{sample_text}"
    )
    try:
        parsed = call_gemini_structured(client, prompt, SeriesDetection, temperature=0.1, max_output_tokens=128)
        if parsed and parsed.series:
            return normalize_series_name(parsed.series)
    except RuntimeError:
        pass
    return normalize_series_name(f"{os.path.basename(video_path)} {sample_text}")


def get_video_signature(video_path: str) -> dict:
    st = os.stat(video_path)
    return {
        "name": os.path.basename(video_path),
        "size": st.st_size,
        "mtime": round(st.st_mtime, 6),
        "language": LANGUAGE,
    }


def build_atempo_chain(speed: float) -> str:
    if abs(speed - 1.0) < 1e-4:
        return "anull"
    factors = []
    rem = speed
    while rem > 2.0:
        factors.append(2.0)
        rem /= 2.0
    while rem < 0.5:
        factors.append(0.5)
        rem /= 0.5
    factors.append(rem)
    return ",".join(f"atempo={f:.4f}" for f in factors)


def normalize_clip_duration(clip: Clip) -> Clip:
    start_sec = time_to_sec(clip.start)
    end_sec = max(start_sec + MIN_CLIP_SEC, min(start_sec + MAX_CLIP_SEC, time_to_sec(clip.end)))
    return Clip(start=sec_to_hms(start_sec), end=sec_to_hms(end_sec), title=clip.title, hook=clip.hook)


def overlaps_excluded(start_sec: float, end_sec: float, ex_secs: list[tuple[float, float]]) -> bool:
    return any(start_sec < ee and end_sec > es for es, ee in ex_secs)


def extract_clip_transcript_slice(words: list[dict], start_sec: float, end_sec: float) -> str:
    sliced = [w["word"] for w in words if w["end"] >= start_sec and w["start"] <= end_sec]
    return " ".join(sliced[:450]) if sliced else "(немає розпізнаних слів у цьому інтервалі)"


def ensure_min_clips(
    clips: list[Clip],
    words: list[dict],
    excluded_ranges: list[tuple[str, str]] | None = None,
) -> list[Clip]:
    ex_secs = [(time_to_sec(s), time_to_sec(e)) for s, e in (excluded_ranges or [])]
    normalized = [
        normalize_clip_duration(c)
        for c in clips
        if not overlaps_excluded(time_to_sec(c.start), time_to_sec(c.end), ex_secs)
    ]

    next_start = time_to_sec(normalized[-1].end) + 5 if normalized else 0.0
    idx = len(normalized) + 1
    safety = 0
    while len(normalized) < MIN_CLIPS_COUNT and safety < 200:
        safety += 1
        end_sec = next_start + 120.0
        if not overlaps_excluded(next_start, end_sec, ex_secs):
            normalized.append(
                Clip(
                    start=sec_to_hms(next_start),
                    end=sec_to_hms(end_sec),
                    title=f"extra_segment_{idx}",
                    hook="Что будет дальше в этой сцене",
                )
            )
            idx += 1
        next_start = end_sec + 5.0
    return normalized


def moderate_clips_for_tiktok(client: genai.Client, clips: list[Clip], words: list[dict], series_name: str = "") -> list[Clip]:
    if not CHECK_TIKTOK_SAFETY or not clips:
        return clips

    items_payload = [
        f"{idx}. [{c.start} - {c.end}] Хук: {clean_hook_text(c.hook)}\n   Текст: {extract_clip_transcript_slice(words, time_to_sec(c.start), time_to_sec(c.end))}"
        for idx, c in enumerate(clips, 1)
    ]
    series_ctx = f"Сериал: {series_name}." if series_name and series_name != "Другое" else ""
    prompt = (
        f"Проверь фрагменты перед TikTok. {series_ctx}\n"
        "Разрешай сценарный конфликт, сарказм и характер персонажей. Запрещай (allowed=false) только "
        "жестокость/насилие, травлю/угрозы, 18+/наркотики/криминал, личные данные/мошенничество.\n"
        + "\n".join(items_payload)
    )
    try:
        parsed = call_gemini_structured(client, prompt, BatchSafetyVerdict, temperature=0.2, max_output_tokens=4096)
    except RuntimeError:
        return clips

    if not parsed or not parsed.verdicts:
        return clips

    verdicts_map = {v.index: v for v in parsed.verdicts}
    safe_clips = [c for idx, c in enumerate(clips, 1) if verdicts_map.get(idx, ClipSafetyVerdict(index=idx, allowed=True, reason="")).allowed]
    return safe_clips or clips


def extract_audio_wav(video_path: str, wav_path: str = "temp_audio.wav") -> None:
    cmd = ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav_path]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def load_wav_as_float32(wav_path: str) -> np.ndarray:
    with wave.open(wav_path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_video_words(video_path: str) -> tuple[str, list[dict]]:
    current_sig = get_video_signature(video_path)
    words_data: list[dict] | None = None

    if os.path.exists(WORDS_CACHE):
        try:
            with open(WORDS_CACHE, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, dict) and cached.get("source_signature") == current_sig:
                words_data = cached.get("words", [])
        except Exception:
            words_data = None

    if words_data is None:
        wav_file = "temp_audio.wav"
        extract_audio_wav(video_path, wav_file)
        try:
            audio_data = load_wav_as_float32(wav_file)
            model = WhisperModel("small", device="cpu", compute_type="int8")
            segments, _ = model.transcribe(audio_data, language=LANGUAGE, vad_filter=True, word_timestamps=True)
            words_data = []
            for seg in segments:
                items = seg.words or [type("W", (), {"start": seg.start, "end": seg.end, "word": w})() for w in seg.text.split()]
                for w in items:
                    cleaned = clean_word(w.word)
                    if cleaned:
                        words_data.append({"start": float(w.start), "end": float(w.end), "word": cleaned})
            with open(WORDS_CACHE, "w", encoding="utf-8") as f:
                json.dump({"source_signature": current_sig, "words": words_data}, f, ensure_ascii=False, indent=2)
        finally:
            if os.path.exists(wav_file):
                os.remove(wav_file)

    grouped_lines, chunk, chunk_start = [], [], None
    for item in words_data:
        if chunk_start is None:
            chunk_start = item["start"]
        chunk.append(item["word"])
        if len(chunk) >= 12:
            grouped_lines.append(f"[{sec_to_hms(chunk_start)}] {' '.join(chunk)}")
            chunk, chunk_start = [], None
    if chunk and chunk_start is not None:
        grouped_lines.append(f"[{sec_to_hms(chunk_start)}] {' '.join(chunk)}")

    transcript = "\n".join(grouped_lines)
    with open("transcript.txt", "w", encoding="utf-8") as f:
        f.write(transcript)
    return transcript, words_data


def build_clip_ass(words: list[dict], clip_start: float, clip_end: float, ass_path: str, hook_text: str = "", speed: float = 1.0, fps: int = 60) -> bool:
    safe_speed = max(0.1, speed)
    clip_dur = max(0.1, (clip_end - clip_start) / safe_speed)

    raw_items = [
        [max(0.0, (w["start"] - clip_start) / safe_speed), min(clip_dur, (w["end"] - clip_start) / safe_speed), w["word"]]
        for w in words
        if w["end"] > clip_start and w["start"] < clip_end
    ]
    raw_items.sort(key=lambda x: x[0])

    clean_items = []
    for idx, (st, en, word_txt) in enumerate(raw_items):
        if clean_items and st < clean_items[-1][1]:
            st = clean_items[-1][1]
        if idx + 1 < len(raw_items):
            en = min(en, max(st, raw_items[idx + 1][0]))
        en = min(clip_dur, max(st + 0.05, en))
        if en > st + 0.04:
            clean_items.append((st, en, word_txt))

    hook_clean = clean_hook_text(hook_text) if ADD_TOP_HOOK else ""
    if not clean_items and not hook_clean:
        return False

    frame_ms = 1000.0 / max(1, fps)
    f2_ms = max(12, int(round(2 * frame_ms)))
    f4_ms = max(f2_ms + 12, int(round(4 * frame_ms)))

    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{SUB_FONT_NAME},{SUB_FONT_SIZE},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{SUB_OUTLINE},{SUB_SHADOW},2,20,20,20,1\n"
        f"Style: TopHook,{SUB_FONT_NAME},{HOOK_FONT_SIZE},&H0000FFFF,&H0000FFFF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,{HOOK_OUTLINE},{HOOK_SHADOW},8,40,40,20,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events = []
    if hook_clean:
        slide_in = max(50, HOOK_SLIDE_IN_MS)
        hold_until = max(slide_in + 100, HOOK_HOLD_UNTIL_MS)
        slide_out = max(50, HOOK_SLIDE_OUT_MS)
        hook_end_ass = sec_to_ass_time(min(clip_dur, (hold_until + slide_out) / 1000.0))
        hook_anim = (
            f"{{\\an8\\move({HOOK_POS_X},{HOOK_OFFSCREEN_Y},{HOOK_POS_X},{HOOK_POS_Y},0,{slide_in})"
            f"\\t({hold_until},{hold_until + slide_out},\\move({HOOK_POS_X},{HOOK_POS_Y},{HOOK_POS_X},{HOOK_OFFSCREEN_Y}))}}"
        )
        events.append(f"Dialogue: 1,0:00:00.00,{hook_end_ass},TopHook,,0,0,0,,{hook_anim}{hook_clean}")

    for st, en, word_txt in clean_items:
        word_dur_ms = max(20, int(round((en - st) * 1000)))
        t_up = max(6, word_dur_ms // 2) if word_dur_ms < f4_ms else f2_ms
        t_down = max(t_up + 6, word_dur_ms) if word_dur_ms < f4_ms else f4_ms
        anim = (
            f"{{\\an2\\pos({SUB_POS_X},{SUB_POS_Y})\\fscx0\\fscy0"
            f"\\t(0,{t_up},{EASE_IN_ACCEL},\\fscx115\\fscy115)"
            f"\\t({t_up},{t_down},{EASE_IN_ACCEL},\\fscx100\\fscy100)}}"
        )
        events.append(f"Dialogue: 0,{sec_to_ass_time(st)},{sec_to_ass_time(en)},Default,,0,0,0,,{anim}{word_txt}")

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events) + "\n")
    return True


def escape_ffmpeg_subtitle_path(path: str) -> str:
    return os.path.abspath(path).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def find_highlights_with_gemini(
    client: genai.Client,
    transcript: str,
    words: list[dict],
    excluded_ranges: list[tuple[str, str]] | None = None,
    series_name: str = "",
) -> list[Clip]:
    excluded_str = ", ".join(f"{s}-{e}" for s, e in (excluded_ranges or [])) or "немає"
    series_hint = f"Сериал: {series_name}." if series_name and series_name != "Другое" else ""
    prompt = (
        f"Выбери минимум {MIN_CLIPS_COUNT} фрагментов (90–180 сек) для вертикального сплит-скрина. {series_hint}\n"
        f"Исключить интервалы: {excluded_str}. Заголовок hook — до 6 слов на русском.\n"
        f"Транскрипция:\n{transcript}"
    )
    parsed = call_gemini_structured(client, prompt, ClipList, temperature=0.6, max_output_tokens=8192)
    if not parsed or not parsed.clips:
        raise RuntimeError("Gemini не повернув список кліпів.")
    base_clips = ensure_min_clips(parsed.clips, words, excluded_ranges)
    checked_clips = moderate_clips_for_tiktok(client, base_clips, words, series_name=series_name)
    return ensure_min_clips(checked_clips, words, excluded_ranges)


def cut_split_screen_clips(main_video: str, subway_video: str, clips: list[Clip], words: list[dict], series_name: str = "Другое") -> str:
    folder_name = SERIES_FOLDERS.get(series_name, SERIES_FOLDERS["Другое"])
    batch_dir = os.path.join(OUTPUT_DIR, folder_name, datetime.now().strftime("%Y-%m-%d_%H-%M"))
    os.makedirs(batch_dir, exist_ok=True)

    has_subway = os.path.exists(subway_video)
    atempo_filter = build_atempo_chain(TOP_SPEED)
    color_filter = (
        f"eq=saturation={COLOR_SATURATION}:brightness={COLOR_EXPOSURE}:contrast={COLOR_CONTRAST},"
        f"colorbalance=rs={COLOR_SHADOW}:gs={COLOR_SHADOW}:bs={COLOR_SHADOW}:"
        f"rh={COLOR_HIGHLIGHT}:gh={COLOR_HIGHLIGHT}:bh={COLOR_HIGHLIGHT}"
    )
    shift_y = max(0, min(450, TOP_SHIFT_DOWN_PX))
    crop_h = f"min(ih\\,960-{shift_y})"
    dyn_scale = f"{TOP_SCALE}*(1+0.025*sin(2*PI*t/18))" if DYNAMIC_TOP_MOTION else f"{TOP_SCALE}"
    dyn_x = "max(0\\,(iw-1080)/2 + 18*sin(2*PI*t/14))" if DYNAMIC_TOP_MOTION else "max(0\\,(iw-1080)/2)"

    top_chain = (
        f"setpts=PTS/{TOP_SPEED},fps={FPS},{color_filter},"
        f"scale='1080*{dyn_scale}':-1:eval=frame,crop=1080:{crop_h}:{dyn_x}:max(0\\,(ih-{crop_h})/2):exact=0,"
        f"pad=1080:960:(ow-iw)/2:{shift_y}:black,setsar=1"
    )

    for i, clip in enumerate(clips, 1):
        start_sec = time_to_sec(clip.start)
        end_sec = time_to_sec(clip.end)
        raw_dur = max(1.0, end_sec - start_sec)
        out_dur = max(1.0, raw_dur / TOP_SPEED)

        safe_title = re.sub(r"[^A-Za-z0-9_]", "_", clip.title).strip("_") or f"clip_{i}"
        base_name = f"{i:03d}_{datetime.now().strftime('%H-%M')}_{safe_title}"
        out_file = os.path.join(batch_dir, f"{base_name}.mp4")
        ass_file = os.path.join(batch_dir, f"{base_name}.ass")

        has_subs = build_clip_ass(words, start_sec, end_sec, ass_file, hook_text=clip.hook, speed=TOP_SPEED, fps=FPS)
        burn_subs = (ADD_SUBTITLES or ADD_TOP_HOOK) and has_subs

        if has_subway:
            filter_complex = (
                f"[0:v]{top_chain}[top];"
                f"[1:v]fps={FPS},scale=iw*{BOTTOM_SCALE}:-1,crop=1080:960:(iw-1080)/2:(ih-960)/2,setsar=1[bot];"
                f"[top][bot]vstack=inputs=2[stacked];[0:a?]{atempo_filter}[aout]"
            )
            if burn_subs:
                filter_complex += f";[stacked]subtitles='{escape_ffmpeg_subtitle_path(ass_file)}'[vout]"
                v_map = "[vout]"
            else:
                v_map = "[stacked]"
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start_sec), "-t", str(raw_dur), "-i", main_video,
                "-ss", str(SUBWAY_START_SEC), "-stream_loop", "-1", "-t", str(out_dur), "-i", subway_video,
                "-filter_complex", filter_complex, "-map", v_map, "-map", "[aout]?",
                "-c:v", "libx264", "-r", str(FPS), "-crf", "20", "-preset", "fast", "-c:a", "aac", "-b:a", "192k",
                out_file,
            ]
        else:
            vf_chain = f"setpts=PTS/{TOP_SPEED},fps={FPS},crop=ih*9/16:ih:(iw-ih*9/16)/2:0,{color_filter}"
            if burn_subs:
                vf_chain += f",subtitles='{escape_ffmpeg_subtitle_path(ass_file)}'"
            cmd = [
                "ffmpeg", "-y", "-ss", str(start_sec), "-t", str(raw_dur), "-i", main_video,
                "-vf", vf_chain, "-af", atempo_filter,
                "-c:v", "libx264", "-r", str(FPS), "-crf", "20", "-preset", "fast", "-c:a", "aac", "-b:a", "192k",
                out_file,
            ]

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if not SAVE_ASS_FILES and os.path.exists(ass_file):
            os.remove(ass_file)

    return batch_dir


if __name__ == "__main__":
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg не знайдено у PATH.")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    gemini_client = get_gemini_client()
    transcript_text, word_items = transcribe_video_words(INPUT_VIDEO)
    detected_series = detect_series_name(gemini_client, INPUT_VIDEO, transcript_text)
    clips = find_highlights_with_gemini(gemini_client, transcript_text, word_items, EXCLUDED_RANGES, series_name=detected_series)
    result_dir = cut_split_screen_clips(INPUT_VIDEO, SUBWAY_VIDEO, clips, word_items, series_name=detected_series)
    print(f"Готово: {result_dir}")