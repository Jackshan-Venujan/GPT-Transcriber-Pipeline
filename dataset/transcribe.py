#!/usr/bin/env python3
"""Transcribe the Sri Lankan Tamil clips with speaker labels.

Two steps, both resumable:

1. diarize (local GPU, pyannote): "who spoke when" over each WHOLE recording in
   processed/sources/, with no fixed speaker limit (--max-speakers, default 20). Running it
   over the whole recording, not clip by clip, means SPK_03 is the same person in every
   clip of that recording.

2. transcribe (OpenAI API): each clip is split at the speaker changes found in step 1 and
   each speaker turn is transcribed with gpt-transcribe. The source title and the text
   just before it are sent as context, which helps with names and code-switching.

   --backend diarize uses gpt-4o-transcribe-diarize instead (one call per clip, its
   segments are matched to the step 1 speakers by overlap). OpenAI shuts that model down
   on 26 Feb 2027.

Output: processed/transcripts/<source_id>/<clip_id>.json, processed/transcripts.jsonl and
processed/diarization/<source_id>.json.

    python dataset/transcribe.py all
    python dataset/transcribe.py diarize --max-speakers 25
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


# ---------------------------------------------------------------------------
# Step 1: diarization
# ---------------------------------------------------------------------------
def load_diarizer(name: str):
    import torch
    from pyannote.audio import Pipeline

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set in .env (needed for the pyannote model)")
    try:
        pipe = Pipeline.from_pretrained(name, token=token)  # pyannote.audio 4
    except TypeError:
        pipe = Pipeline.from_pretrained(name, use_auth_token=token)  # pyannote.audio 3
    if pipe is None:
        sys.exit(f"Could not load {name}. Accept its terms at https://huggingface.co/{name} first.")
    if torch.cuda.is_available():
        pipe.to(torch.device("cuda"))
    else:
        log.warning("no CUDA GPU; diarization on the CPU will be slow")
    return pipe


def turns_of(annotation) -> list[list]:
    return [
        [round(t.start, 3), round(t.end, 3), str(spk)]
        for t, _, spk in annotation.itertracks(yield_label=True)
    ]


def diarize(work: Path, args):
    import torch

    out_dir = work / "processed" / "diarization"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in sources_with_clips(work, args.source, args.limit) if not (out_dir / f"{r['id']}.json").exists()]
    if not todo:
        log.info("diarization: nothing to do")
        return
    pipe = load_diarizer(args.diarization_model)
    for k, r in enumerate(todo, 1):
        audio_path = work / "processed" / "sources" / f"{r['id']}.flac"
        if not audio_path.exists():
            log.warning("%s: no source audio (run the pipeline with --keep-source-audio); skipped", r["id"])
            continue
        t = time.time()
        audio, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        options = {"max_speakers": args.max_speakers}
        if args.min_speakers:
            options["min_speakers"] = args.min_speakers
        out = pipe({"waveform": torch.from_numpy(audio)[None], "sample_rate": sr}, **options)
        regular = getattr(out, "speaker_diarization", out)
        exclusive = getattr(out, "exclusive_speaker_diarization", None) or regular
        names = {}  # pyannote labels -> SPK_00, SPK_01 ... in order of first appearance
        for _, _, spk in regular.itertracks(yield_label=True):
            names.setdefault(spk, f"SPK_{len(names):02d}")
        result = {
            "source_id": r["id"], "model": args.diarization_model, "num_speakers": len(names),
            "turns": [[s, e, names[x]] for s, e, x in turns_of(regular)],
            "exclusive": [[s, e, names.get(x, x)] for s, e, x in turns_of(exclusive)],
        }  # fmt: skip
        tmp = out_dir / f"{r['id']}.tmp"
        tmp.write_text(json.dumps(result), encoding="utf-8")
        tmp.replace(out_dir / f"{r['id']}.json")
        log.info(
            "[%d/%d] %s: %d speakers, %.0f min in %.0f s", k, len(todo), r["id"], len(names),
            len(audio) / sr / 60, time.time() - t,
        )  # fmt: skip


# ---------------------------------------------------------------------------
# Speaker turns inside one clip
# ---------------------------------------------------------------------------
def clip_turns(turns, start: float, end: float, min_turn: float = 0.6):
    """Speaker turns covering the clip end to end, in clip time: [(start, end, speaker)].

    Very short turns are merged into a neighbour (they are usually backchannels like "ம்"
    or diarization noise, and too short to transcribe alone). Boundaries are moved to the
    middle of the gap between turns so no audio is lost.
    """
    dur = end - start
    t = sorted(
        (max(s, start) - start, min(e, end) - start, spk)
        for s, e, spk in turns
        if e > start and s < end and min(e, end) - max(s, start) > 0.05
    )
    if not t:
        return [(0.0, dur, None)]
    merged = [list(t[0])]
    for s, e, spk in t[1:]:
        if e <= merged[-1][1] and spk != merged[-1][2]:
            continue  # a short interjection inside another speaker's turn (overlapped speech)
        if spk == merged[-1][2]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e, spk])
    while len(merged) > 1:
        lengths = [e - s for s, e, _ in merged]
        i = int(np.argmin(lengths))
        if lengths[i] >= min_turn:
            break
        # give the short turn to the longer neighbour
        j = i - 1 if i == len(merged) - 1 or (i > 0 and lengths[i - 1] >= lengths[i + 1]) else i + 1
        a, b = sorted((i, j))
        merged[a] = [min(merged[a][0], merged[b][0]), max(merged[a][1], merged[b][1]), merged[j][2]]
        del merged[b]
        # neighbours may now share a speaker
        k = 1
        while k < len(merged):
            if merged[k][2] == merged[k - 1][2]:
                merged[k - 1][1] = max(merged[k - 1][1], merged[k][1])
                del merged[k]
            else:
                k += 1
    out = []
    for k, (s, e, spk) in enumerate(merged):
        a = 0.0 if k == 0 else (merged[k - 1][1] + s) / 2
        b = dur if k == len(merged) - 1 else (e + merged[k + 1][0]) / 2
        out.append((round(max(a, 0.0), 3), round(min(max(b, a), dur), 3), spk))
    return out


def overlap_seconds(turns, start: float, end: float) -> float:
    """Time in the clip where two or more speakers talk at once."""
    events = []
    for s, e, _ in turns:
        s, e = max(s, start), min(e, end)
        if e > s:
            events += [(s, 1), (e, -1)]
    total, active, last = 0.0, 0, start
    for x, d in sorted(events):
        if active >= 2:
            total += x - last
        active, last = active + d, x
    return round(total, 2)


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
# Step 2: transcription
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

    def post(self, fields: list[tuple[str, str]], audio: np.ndarray) -> dict:
        buf = io.BytesIO()
        sf.write(buf, audio, SR, format="FLAC", subtype="PCM_16")
        data = buf.getvalue()
        for attempt in range(8):
            send = list(fields)
            if self.languages and self.args.backend == "gpt-transcribe":
                send += [("languages[]", x) for x in self.languages]
            try:
                r = self.session().post(
                    URL, data=send, files={"file": ("audio.flac", data, "audio/flac")}, timeout=180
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
            return r.json()
        raise RuntimeError("API still failing after retries")

    def transcribe(self, audio: np.ndarray, prompt: str) -> str:
        fields = [("model", self.args.model), ("response_format", "json")]
        if prompt:
            fields.append(("prompt", prompt[-900:]))
        return (self.post(fields, audio).get("text") or "").strip()

    def diarized(self, audio: np.ndarray) -> list[dict]:
        fields = [
            ("model", "gpt-4o-transcribe-diarize"),
            ("response_format", "diarized_json"),
            ("chunking_strategy", "auto"),
        ]
        return self.post(fields, audio).get("segments") or []


def transcribe_clip(api: OpenAI, args, clip: dict, dia: dict, context: str) -> dict:
    audio, sr = sf.read(clip["path"], dtype="float32", always_2d=False)
    assert sr == SR, f"{clip['path']}: expected {SR} Hz"
    dur = len(audio) / SR
    turns = clip_turns(dia["exclusive"], clip["start"], clip["end"])
    prefix = f"{clip['source_id']}_"
    segments = []
    if args.backend == "gpt-transcribe":
        prompt = context
        for s, e, spk in turns:
            piece = audio[int(s * SR) : int(e * SR)]
            if len(piece) < 0.3 * SR:
                continue
            text = api.transcribe(piece, prompt)
            if text:
                segments.append({"speaker": prefix + (spk or "UNKNOWN"), "start": s, "end": e, "text": text})
                prompt = f"{context} {text}"
    else:
        for seg in api.diarized(audio):
            s, e = float(seg.get("start", 0)), float(seg.get("end", dur))
            # the speaker from step 1 that overlaps this segment most
            best, spk = 0.0, None
            for a, b, x in turns:
                ov = min(b, e) - max(a, s)
                if ov > best:
                    best, spk = ov, x
            text = (seg.get("text") or "").strip()
            if text:
                segments.append({"speaker": prefix + (spk or "UNKNOWN"), "start": round(s, 3),
                                 "end": round(e, 3), "text": text})  # fmt: skip
    text = " ".join(x["text"] for x in segments)
    return {
        "clip_id": clip["id"], "source_id": clip["source_id"], "file_name": clip["file_name"],
        "duration": round(dur, 3), "text": text, "segments": segments,
        "speakers": sorted({x["speaker"] for x in segments}),
        "num_speakers": len({x["speaker"] for x in segments}),
        "overlap_seconds": overlap_seconds(dia["turns"], clip["start"], clip["end"]),
        "code_switch": script_label(text),
        "backend": args.backend if args.backend != "gpt-transcribe" else args.model,
    }  # fmt: skip


def transcribe(work: Path, args):
    api = OpenAI(args)
    dia_dir, out_dir = work / "processed" / "diarization", work / "processed" / "transcripts"
    con = db(work)
    jobs = []
    for src in sources_with_clips(work, args.source, args.limit):
        dia_path = dia_dir / f"{src['id']}.json"
        if not dia_path.exists():
            log.warning("%s: not diarized yet, skipped", src["id"])
            continue
        dia = json.loads(dia_path.read_text(encoding="utf-8"))
        context = f"{DEFAULT_PROMPT if not args.prompt else args.prompt} {src['title'] or ''}".strip()
        for c in con.execute(
            "SELECT c.id, c.file_name, c.start, c.end FROM clips c JOIN sources s ON s.num=c.source_num "
            "WHERE s.id=? ORDER BY c.start",
            (src["id"],),
        ):
            out = out_dir / src["id"] / f"{c['id']}.json"
            if out.exists():
                continue
            clip = {**dict(c), "source_id": src["id"], "path": work / "processed" / c["file_name"]}
            jobs.append((clip, dia, context, out))
    log.info("transcribing %d clips with %s", len(jobs), args.backend if args.backend != "gpt-transcribe" else args.model)
    if args.backend == "diarize":
        log.warning("gpt-4o-transcribe-diarize is deprecated; OpenAI shuts it down on 26 Feb 2027")

    def one(clip, dia, context, out):
        result = transcribe_clip(api, args, clip, dia, context)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(out)

    done = failed = 0
    begin = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(one, *j) for j in jobs]
        for f in as_completed(futures):
            try:
                f.result()
                done += 1
            except Exception as e:
                failed += 1
                log.warning("clip failed: %s", str(e)[:300])
            if (done + failed) % 200 == 0:
                log.info(
                    "%d/%d clips, %.1f h of audio sent, %.0f s", done + failed, len(jobs),
                    api.audio_seconds / 3600, time.time() - begin,
                )  # fmt: skip
    log.info("transcribed %d clips, %d failed (run again to retry them)", done, failed)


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
    p.add_argument("command", choices=["all", "diarize", "transcribe", "export"])
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--source", help="only this source id")
    p.add_argument("--limit", type=int, help="only the first N recordings")
    p.add_argument("--diarization-model", default="pyannote/speaker-diarization-community-1")
    p.add_argument("--max-speakers", type=int, default=20)
    p.add_argument("--min-speakers", type=int)
    p.add_argument("--backend", choices=["gpt-transcribe", "diarize"], default="gpt-transcribe")
    p.add_argument("--model", default="gpt-transcribe", help="model for the gpt-transcribe backend")
    p.add_argument("--languages", default="ta,en", help="language hint for gpt-transcribe; empty to disable")
    p.add_argument("--prompt", help="replace the default context prompt")
    p.add_argument("--workers", type=int, default=8, help="parallel API requests")
    args = p.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    log.setLevel(logging.INFO)
    work = args.work.resolve()
    if not (work / "state.sqlite").exists():
        sys.exit(f"{work / 'state.sqlite'} not found; run podcast_pipeline.py first")
    if args.command in ("all", "diarize"):
        diarize(work, args)
    if args.command in ("all", "transcribe"):
        transcribe(work, args)
    if args.command in ("all", "transcribe", "export"):
        export(work)


if __name__ == "__main__":
    main()
