"""On-demand prerecorded Nova-3 transcription of an audio-only master proxy."""

import os
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path
from typing import Any

from apps.api.db.connection import StudioDatabase
from core.process_utils import hidden_subprocess_kwargs
from core.vsr_cloud.rate_card import deepgram_cost_usd


def _client(key: str) -> Any:
    try:
        from deepgram import DeepgramClient
    except ImportError:
        raise RuntimeError("Falta deepgram-sdk. Se requiere el extra deepgram.") from None
    try:
        return DeepgramClient(api_key=key)
    except Exception:
        raise RuntimeError("No se pudo iniciar Deepgram") from None


def _extract(source: Path, wav: Path) -> float:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav),
        ],
        check=True,
        capture_output=True,
        **hidden_subprocess_kwargs(),
    )
    with wave.open(str(wav)) as audio:
        return audio.getnframes() / audio.getframerate()


def _stamp(ms: int, fmt: str) -> str:
    seconds, millis = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    sep = "," if fmt == "srt" else "."
    return f"{hours:02}:{minutes:02}:{seconds:02}{sep}{millis:03}"


def _cues(results: Any, duration: float) -> list[tuple[int, int, str]]:
    phrases = results.utterances or [results.channels[0].alternatives[0]]
    cues = []
    end_ms = 0
    for phrase in sorted(phrases, key=lambda p: getattr(p, "start", 0)):
        words = getattr(phrase, "words", None) or [phrase]
        groups: list[list[Any]] = []
        for word in words:
            token = (
                getattr(word, "punctuated_word", None)
                or getattr(word, "word", None)
                or phrase.transcript
            )
            token = " ".join(token.split()).replace("-->", "→")
            if not token:
                continue
            if (
                groups
                and len(textwrap.wrap(groups[-1][2] + " " + token, 42)) <= 2
                and word.end - groups[-1][0] <= 6
            ):
                groups[-1][1] = word.end
                groups[-1][2] += " " + token
            else:
                groups.append([word.start, word.end, token])
        for start, end, line in groups:
            start_ms = max(end_ms, round(start * 1000))
            stop = round(min(end, duration) * 1000)
            if stop <= start_ms:
                continue
            lines = textwrap.wrap(line, 42)
            count = (len(lines) + 1) // 2
            for i in range(count):
                left = start_ms + (stop - start_ms) * i // count
                right = start_ms + (stop - start_ms) * (i + 1) // count
                if right > left:
                    cues.append((left, right, "\n".join(lines[i * 2 : i * 2 + 2])))
            end_ms = stop
    if not cues:
        raise ValueError("Sin fragmentos de voz con tiempos válidos")
    return cues


def generate_subtitles(
    master: Path,
    *,
    db: StudioDatabase,
    api_key: str,
    language: str = "es",
    song_id: str | None = None,
    formats: tuple[str, ...] = ("srt", "vtt"),
) -> dict[str, Any]:
    if not master.is_file() or not api_key or not formats or not set(formats) <= {"srt", "vtt"}:
        raise ValueError("Faltan el máster, formatos válidos o la clave Deepgram")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav = Path(tmp.name)
    try:
        duration = _extract(master, wav)
        cost = deepgram_cost_usd(duration, language)
        reservation = db.reserve_provider("deepgram", cost)
        charged = 0.0
        try:
            client = _client(api_key)
            with wav.open("rb") as stream:
                try:
                    response = client.listen.v1.media.transcribe_file(
                        request=stream,
                        model="nova-3",
                        language=language,
                        smart_format=True,
                        punctuate=True,
                        utterances=True,
                        request_options={"max_retries": 0},
                    )
                except Exception:
                    raise RuntimeError("Falló la transcripción de Deepgram") from None
                charged = cost
        finally:
            db.settle_provider(reservation, charged, duration_s=duration, song_id=song_id)
    finally:
        wav.unlink(missing_ok=True)

    cues = _cues(response.results, duration)
    summary = dict(
        duration_sec=duration,
        estimated_usd=cost,
        segment_count=len(cues),
        language=language,
        srt_path=None,
        vtt_path=None,
    )
    with tempfile.TemporaryDirectory(dir=master.parent) as folder:
        for fmt in dict.fromkeys(formats):
            target = master.with_suffix("." + fmt)
            temp = Path(folder) / (target.name + ".tmp")
            data = "WEBVTT\n\n" if fmt == "vtt" else ""
            for index, (start, end, line) in enumerate(cues, 1):
                data += f"{index}\n{_stamp(start, fmt)} --> {_stamp(end, fmt)}\n{line}\n\n"
            payload = data.encode("utf-8")
            if temp.write_bytes(payload) != len(payload) or temp.stat().st_size != len(payload):
                raise OSError("Subtítulos incompletos")
            os.replace(temp, target)
            summary[fmt + "_path"] = str(target)
    return summary
