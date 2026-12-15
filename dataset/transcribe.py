#!/usr/bin/env python3
"""Transcribe the Sri Lankan Tamil clips (no diarization, no speaker labels).

Each clip (10-15 s) is sent to gpt-transcribe in one call. The clips of a recording are
transcribed in order, and the source title plus the text of the previous clip are sent as
context, which helps with names and code-switching. Different recordings run in parallel.
Resumable: clips that already have a transcript are skipped.

Output: processed/transcripts/<source_id>/<clip_id>.json and processed/transcripts.jsonl.

    python dataset/transcribe.py all
    python dataset/transcribe.py transcribe --workers 16
    python dataset/transcribe.py export
    python dataset/transcribe.py all --limit 3          # try it on 3 recordings first
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import random
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
SR = 16_000
URL = "https://api.openai.com/v1/audio/transcriptions"
log = logging.getLogger("transcribe")

# Context for gpt-transcribe. Written the way Sri Lankan Tamil is spoken, with English
# words left in Latin script, so the model keeps that style.
DEFAULT_PROMPT = (
    "இலங்கைத் தமிழ் உரையாடல், யாழ்ப்பாணம், மட்டக்களப்பு, கொழும்பு. "
    "இண்டைக்கு நாங்கள் ஒரு interesting topic பற்றிக் கதைக்கப் போறம். "
    "Actually அது வந்து, நான் சொன்னது சரிதானே? Okay, அப்ப start பண்ணுவம்."
)


def db(work: Path):
    con = sqlite3.connect(work / "state.sqlite")
    con.row_factory = sqlite3.Row
    return con


def sources_with_clips(work: Path, only: str | None, limit: int | None):
    sql = (
        "SELECT s.id, s.title, s.channel, COUNT(*) n FROM clips c JOIN sources s ON s.num=c.source_num "
        + ("WHERE s.id=? " if only else "")
        + "GROUP BY s.id ORDER BY s.num"
    )
    rows = db(work).execute(sql, (only,) if only else ()).fetchall()
    return rows[:limit] if limit else rows


def script_label(text: str) -> str | None:
    """tamil / tamil_english / english, from the scripts used in the transcript."""
    tamil = len(re.findall(r"[஀-௿]+", text))
    latin = len(re.findall(r"[A-Za-z]{2,}", text))
    if not tamil and not latin:
        return None
    if not tamil:
        return "english"
    return "tamil_english" if latin / (tamil + latin) >= 0.05 or latin >= 2 else "tamil"


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------
class OpenAI:
    def __init__(self, args):
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key:
            sys.exit("OPENAI_API_KEY is not set in .env")
        self.args = args
        self.languages = [x for x in args.languages.split(",") if x] if args.languages else []
        self.local = threading.local()
        self.lock = threading.Lock()
        self.audio_seconds = 0.0

    def session(self):
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
            self.local.s.headers["Authorization"] = f"Bearer {self.key}"
        return self.local.s

    def transcribe(self, audio: np.ndarray, prompt: str) -> str:
        buf = io.BytesIO()
        sf.write(buf, audio, SR, format="FLAC", subtype="PCM_16")
        data = buf.getvalue()
        for attempt in range(8):
            fields = [("model", self.args.model), ("response_format", "json")]
            if prompt:
                fields.append(("prompt", prompt[-900:]))
            fields += [("languages[]", x) for x in self.languages]
            try:
                r = self.session().post(
                    URL, data=fields, files={"file": ("audio.flac", data, "audio/flac")}, timeout=180
                )
            except requests.RequestException as e:
                log.warning("network error (%s), retrying", e)
                time.sleep(min(2**attempt, 60) + random.random())
                continue
            if r.status_code == 400 and self.languages and "language" in r.text.lower():
                with self.lock:
                    if self.languages:
                        log.warning("API rejected languages=%s (%s); continuing without it", self.languages, r.text[:200])
                        self.languages = []
                continue
            if r.status_code in (408, 409, 429, 500, 502, 503, 504):
                time.sleep(min(2**attempt, 60) + random.random())
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            with self.lock:
                self.audio_seconds += len(audio) / SR
            return (r.json().get("text") or "").strip()
        raise RuntimeError("API still failing after retries")


def transcribe_clip(api: OpenAI, args, clip: dict, prompt: str) -> dict:
    audio, sr = sf.read(clip["path"], dtype="float32", always_2d=False)
    assert sr == SR, f"{clip['path']}: expected {SR} Hz"
    text = api.transcribe(audio, prompt) if len(audio) >= 0.3 * SR else ""
    return {
        "clip_id": clip["id"], "source_id": clip["source_id"], "file_name": clip["file_name"],
        "duration": round(len(audio) / SR, 3), "text": text,
        "code_switch": script_label(text), "model": args.model,
    }  # fmt: skip


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def transcribe(work: Path, args):
    api = OpenAI(args)
    out_dir = work / "processed" / "transcripts"
    con = db(work)
    jobs = []  # one job per recording: its clips in order
    for src in sources_with_clips(work, args.source, args.limit):
        context = f"{args.prompt or DEFAULT_PROMPT} {src['title'] or ''}".strip()
        clips = [
            {**dict(c), "source_id": src["id"], "path": work / "processed" / c["file_name"]}
            for c in con.execute(
                "SELECT c.id, c.file_name, c.start, c.end FROM clips c JOIN sources s ON s.num=c.source_num "
                "WHERE s.id=? ORDER BY c.start",
                (src["id"],),
            )
        ]
        todo = sum(not (out_dir / src["id"] / f"{c['id']}.json").exists() for c in clips)
        if todo:
            jobs.append((src["id"], context, clips, todo))
    total = sum(j[3] for j in jobs)
    log.info("transcribing %d clips from %d recordings with %s", total, len(jobs), args.model)

    counts = {"done": 0, "failed": 0}
    lock = threading.Lock()
    begin = time.time()

    def one_source(source_id, context, clips, _todo):
        previous = ""
        for clip in clips:
            out = out_dir / source_id / f"{clip['id']}.json"
            if out.exists():
                previous = json.loads(out.read_text(encoding="utf-8")).get("text") or ""
                continue
            try:
                result = transcribe_clip(api, args, clip, f"{context} {previous}".strip())
                write_json(out, result)
                previous = result["text"]
                key = "done"
            except Exception as e:
                log.warning("%s failed: %s", clip["id"], str(e)[:300])
                previous = ""
                key = "failed"
            with lock:
                counts[key] += 1
                n = counts["done"] + counts["failed"]
                if n % 200 == 0:
                    log.info(
                        "%d/%d clips, %.1f h of audio sent, %.0f s", n, total,
                        api.audio_seconds / 3600, time.time() - begin,
                    )  # fmt: skip

    with ThreadPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(one_source, *j) for j in jobs]):
            f.result()
    log.info("transcribed %d clips, %d failed (run again to retry them)", counts["done"], counts["failed"])


def export(work: Path):
    out_dir = work / "processed" / "transcripts"
    path = work / "processed" / "transcripts.jsonl"
    n = 0
    with open(path.with_suffix(".tmp"), "w", encoding="utf-8") as f:
        for p in sorted(out_dir.glob("*/*.json")):
            f.write(json.dumps(json.loads(p.read_text(encoding="utf-8")), ensure_ascii=False) + "\n")
            n += 1
    path.with_suffix(".tmp").replace(path)
    log.info("%d transcripts in %s", n, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["all", "transcribe", "export"])
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--source", help="only this source id")
    p.add_argument("--limit", type=int, help="only the first N recordings")
    p.add_argument("--model", default="gpt-transcribe", help="OpenAI transcription model")
    p.add_argument("--languages", default="ta,en", help="language hint; empty to disable")
    p.add_argument("--prompt", help="replace the default context prompt")
    p.add_argument("--workers", type=int, default=8, help="recordings transcribed in parallel")
    args = p.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    log.setLevel(logging.INFO)
    work = args.work.resolve()
    if not (work / "state.sqlite").exists():
        sys.exit(f"{work / 'state.sqlite'} not found; run podcast_pipeline.py first")
    if args.command in ("all", "transcribe"):
        transcribe(work, args)
    export(work)


if __name__ == "__main__":
    main()
