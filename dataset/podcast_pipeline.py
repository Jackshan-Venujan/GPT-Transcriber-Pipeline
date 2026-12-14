#!/usr/bin/env python3
"""Build a Sri Lankan Tamil speech dataset from podcasts and YouTube.

Pure Tamil and Tamil-English code-switched speech are both kept. Pure English and other
languages are dropped.

Stages run at the same time, connected by bounded queues:

    download (threads) -> decode (ffmpeg processes) -> GPU (one thread) -> write (threads)

The GPU stage does speech detection, segmentation, duplicate detection, language
identification and music detection. Clips are only ever cut inside a pause. If speech
runs on without a usable pause, it is dropped, never cut.

Sri Lankan only: Whisper cannot tell Sri Lankan Tamil from Indian Tamil, so this is
enforced by the source. With --strict (the default) only sources from trusted channels are
processed: the channels and feeds listed in sources.yaml, plus channels you approve with
the `channels` command. Search results are only candidates until approved.

Progress is kept in <work>/state.sqlite. A source is committed only after all of its
clips are on disk, so the pipeline can be stopped at any time and run again to resume.

    python dataset/podcast_pipeline.py discover
    python dataset/podcast_pipeline.py channels            # writes work/channel_review.csv
    python dataset/podcast_pipeline.py channels --apply    # reads your y/n answers back
    python dataset/podcast_pipeline.py run --target-hours 100
    python dataset/podcast_pipeline.py run --work work/test --quick --time-limit 60
    python dataset/podcast_pipeline.py status
    python dataset/podcast_pipeline.py upload
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import queue
import random
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
SR = 16_000
log = logging.getLogger("pipeline")

# Place names, broadcasters and words that point to Sri Lanka / India. Used only to suggest
# channels for review; the decision is yours.
SL_HINTS = re.compile(
    r"sri\s*lanka|srilanka|\blanka|இலங்கை|ஈழ|eelam|jaffna|யாழ்|batticaloa|batti\b|மட்டக்களப்பு|"
    r"trinco|திருகோணமலை|vavuniya|வவுனியா|mannar|மன்னார்|kilinochchi|கிளிநொச்சி|mullaitivu|"
    r"முல்லைத்தீவு|colombo|கொழும்பு|kandy|கண்டி|hatton|nuwara|மலையக|up.?country|ampara|அம்பாறை|"
    r"kalmunai|கல்முனை|vasantham|வசந்தம்|shakthi|சக்தி|\bslt\b|வன்னி|vanni",
    re.I,
)
IN_HINTS = re.compile(
    r"tamil\s*nadu|தமிழ்நாடு|tamilnadu|chennai|சென்னை|madurai|மதுரை|coimbatore|கோவை|kollywood|"
    r"vijay\s*tv|sun\s*tv|zee\s*tamil|tirunelveli|trichy|salem|puducherry|pondicherry|\bdmk\b|\badmk\b",
    re.I,
)


@dataclass(frozen=True)
class Config:
    # Clip length, including padding (seconds)
    min_clip: float = 10.0
    max_clip: float = 15.0
    # Pauses
    min_cut_pause: float = 0.35  # a clip may only start or end in a pause at least this long
    max_inner_pause: float = 1.0  # a longer pause is never kept inside a clip
    max_pad: float = 0.35  # most silence kept at each end (at most half the pause)
    min_pause_drop_db: float = 12.0  # the pause must be this much quieter than the speech
    # Quality
    min_snr_db: float = 15.0
    min_level_db: float = -45.0
    max_clipped: float = 0.001
    min_speech_ratio: float = 0.75
    # Cuts need a background well below the speech, so music under this score is faint
    max_music: float = 0.60
    # Language (Whisper language-ID probabilities, per clip)
    min_tamil: float = 0.50  # p(ta) at or above this: Tamil (code-switched if p(en) is notable)
    min_tamil_mixed: float = 0.15  # below min_tamil, still kept as Tamil-English if p(ta) >= this
    min_tamil_english: float = 0.80  # ... and p(ta) + p(en) >= this
    mixed_english: float = 0.20  # p(en) at or above this marks a Tamil clip as code-switched
    min_source_tamil: float = 0.50  # share of a source's clips that must be Tamil / Tamil-English
    # Source length (seconds)
    min_source: float = 180
    max_source: float = 3 * 3600
    # Diversity: largest share of the target from one channel / one recording
    channel_share: float = 0.05
    source_share: float = 0.01
    feed_episodes: int = 40  # newest episodes taken per podcast feed
    batch: int = 64
    lid_model: str = "/home/venujan/projects/GPT_Transcriber/models/whisper-large-v3-turbo"
    music_model: str = "MIT/ast-finetuned-audioset-10-10-0.4593"

    def for_category(self, category: str) -> Config:
        """Acted dialogue has longer pauses between lines than conversation."""
        if category == "drama":
            return replace(self, max_inner_pause=1.5, min_speech_ratio=0.6)
        return self


def language_label(p_ta: float, p_en: float, cfg: Config) -> str | None:
    """'tamil', 'tamil_english' or None (not kept)."""
    if p_ta >= cfg.min_tamil:
        return "tamil_english" if p_en >= cfg.mixed_english else "tamil"
    if p_ta >= cfg.min_tamil_mixed and p_ta + p_en >= cfg.min_tamil_english:
        return "tamil_english"
    return None


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
VAD_HOP = 512  # samples (32 ms)
FRAME = VAD_HOP / SR


def speech_regions(prob: np.ndarray, on=0.5, off=0.35, min_gap=0.1, min_speech=0.1):
    """Speech probability per frame -> list of (start, end) in seconds."""
    regions, start = [], None
    for i, p in enumerate(prob):
        if start is None and p >= on:
            start = i
        elif start is not None and p < off:
            regions.append([start * FRAME, i * FRAME])
            start = None
    if start is not None:
        regions.append([start * FRAME, len(prob) * FRAME])
    merged: list[list[float]] = []
    for r in regions:
        if merged and r[0] - merged[-1][1] < min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(s, e) for s, e in merged if e - s >= min_speech]


def segment(regions, level_db: np.ndarray, total: float, cfg: Config):
    """Choose clips made of whole speech regions, cutting only in real pauses.

    Dynamic programming maximises the speech kept, and prefers longer pauses as
    boundaries because those are the most likely sentence ends.
    Returns a list of (start, end) in seconds.
    """
    n = len(regions)
    if not n:
        return []
    starts = [r[0] for r in regions]
    ends = [r[1] for r in regions]
    # gap[i] is the pause before region i; gap[n] is the one after the last region
    gap = [starts[0], *(starts[i] - ends[i - 1] for i in range(1, n)), total - ends[-1]]

    def region_level(i):
        a, b = int(starts[i] / FRAME), int(ends[i] / FRAME) + 1
        return float(np.percentile(level_db[a:b], 75)) if a < len(level_db) else -100.0

    levels = [region_level(i) for i in range(n)]

    def cut_points(i):
        """Where the clip before pause i may end and the clip after it may start, or None.

        Each is the quietest spot in its half of the pause. The frames on both sides of
        the cut must be quiet too, so a trailing or leading sound is never clipped.
        """
        if gap[i] < cfg.min_cut_pause:
            return None, None
        a = round((0.0 if i == 0 else ends[i - 1]) / FRAME)
        b = min(round((total if i == n else starts[i]) / FRAME), len(level_db))
        # compare with the quieter neighbour, so soft speech is not mistaken for a pause
        speech = min(levels[j] for j in (i - 1, i) if 0 <= j < n)
        limit = max(speech - cfg.min_pause_drop_db, -65.0)
        if b - a < 6 or float(np.median(level_db[a:b])) > limit:
            return None, None
        reach = min(round(cfg.max_pad / FRAME), (b - a) // 2)

        def quietest(frames, before, after):
            noise = {f: level_db[max(f - before, 0) : f + after].max() for f in frames}
            f = min(noise, key=noise.get)
            return f * FRAME if noise[f] <= limit else None

        return (
            quietest(range(a + 2, a + reach + 1), 2, 1) if i else None,
            quietest(range(b - reach, b - 1), 1, 2) if i < n else None,
        )

    cuts = [cut_points(i) for i in range(n + 1)]
    clip_end = [c[0] for c in cuts]
    clip_start = [c[1] for c in cuts]
    best = [0.0] * (n + 1)
    back: list[int | None] = [None] * (n + 1)  # clip start region, None = region skipped
    for j in range(1, n + 1):
        best[j] = best[j - 1]
        if clip_end[j] is None:
            continue
        for i in range(j - 1, -1, -1):
            if i < j - 1 and gap[i + 1] > cfg.max_inner_pause:
                break
            if clip_end[j] - starts[i] > cfg.max_clip:
                break
            if clip_start[i] is None:
                continue
            length = clip_end[j] - clip_start[i]
            if not cfg.min_clip <= length <= cfg.max_clip:
                continue
            score = best[i] + length + 3 * (min(gap[i], 1.0) + min(gap[j], 1.0))
            if score > best[j]:
                best[j], back[j] = score, i
    clips, j = [], n
    while j > 0:
        i = back[j]
        if i is None:
            j -= 1
        else:
            clips.append((clip_start[i], clip_end[j]))
            j = i
    return clips[::-1]


# ---------------------------------------------------------------------------
# Duplicate detection (spectral-peak fingerprints)
# ---------------------------------------------------------------------------
FP_HOP = 256


def spectral_peaks(wave):
    """Torch waveform -> (frame, bin, strength) arrays of local spectral maxima, time-ordered."""
    import torch
    import torch.nn.functional as F

    out = []
    block, margin = 600 * SR // FP_HOP * FP_HOP, 32 * FP_HOP
    window = torch.hann_window(1024, device=wave.device)
    for a in range(0, len(wave), block):
        lo = max(0, a - margin)
        x = wave[lo : a + block + margin]
        if len(x) < 2048:
            continue
        s = torch.stft(x, 1024, FP_HOP, window=window, return_complex=True).abs()[8:256]
        s = (s + 1e-5).log()
        peak = (s == F.max_pool2d(s[None], (31, 13), 1, (15, 6))[0]) & (s > s.mean() + 1)
        t, f = peak.T.nonzero(as_tuple=True)
        strength = s[f, t]
        t = t + lo // FP_HOP
        keep = (t >= a // FP_HOP) & (t < (a + block) // FP_HOP)
        out.append([v[keep].cpu().numpy() for v in (t, f, strength)])
    if not out:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    return tuple(np.concatenate(v) for v in zip(*out))


def fingerprint(peaks, start: float, end: float, per_second=8, fan=4):
    """Fingerprint of one clip: int64 array [hashes, frames], frames counted from source start."""
    t, f, s = peaks
    a, b = np.searchsorted(t, [start * SR / FP_HOP, end * SR / FP_HOP])
    t, f, s = t[a:b], f[a:b], s[a:b]
    keep = np.sort(np.argsort(-s)[: int((end - start) * per_second)])
    t, f = t[keep].astype(np.int64), f[keep].astype(np.int64)
    hashes, frames = [], []
    for k in range(1, fan + 1):
        if len(t) <= k:
            break
        dt = t[k:] - t[:-k]
        ok = (dt > 0) & (dt < 64)
        hashes.append((f[:-k] << 14 | f[k:] << 6 | dt)[ok])
        frames.append(t[:-k][ok])
    if not hashes:
        return np.zeros((2, 0), np.int64)
    return np.stack([np.concatenate(hashes), np.concatenate(frames)])


class FingerprintIndex:
    """Sorted arrays of hash -> (source number, frame)."""

    def __init__(self):
        self.h = self.v = np.zeros(0, np.int64)

    def add(self, items):
        """items: iterable of (source number, fingerprint)"""
        items = [(n, fp) for n, fp in items if fp.shape[1]]
        if not items:
            return
        h = np.concatenate([self.h, *(fp[0] for _, fp in items)])
        v = np.concatenate([self.v, *((n << 24) | fp[1] for n, fp in items)])
        order = np.argsort(h, kind="stable")
        self.h, self.v = h[order], v[order]

    def matches(self, fp, before_frame: int | None = None) -> float:
        """Largest share of fp's hashes found elsewhere at one consistent time offset."""
        if not len(self.h) or fp.shape[1] < 20:
            return 0.0
        a, b = np.searchsorted(self.h, fp[0], "left"), np.searchsorted(self.h, fp[0], "right")
        count = np.minimum(b - a, 200)
        if not count.sum():
            return 0.0
        which = np.repeat(np.arange(len(count)), count)
        pos = np.repeat(a, count) + np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        v, q = self.v[pos], fp[1][which]
        if before_frame is not None:  # same recording: only look at earlier audio
            ok = (v & 0xFFFFFF) < before_frame
            v, q = v[ok], q[ok]
            if not len(v):
                return 0.0
        # (source, offset) packed in one number; neighbouring offsets are pooled
        key = (v >> 24 << 26) + (v & 0xFFFFFF) - q + (1 << 25)
        offsets, votes = np.unique(key, return_counts=True)
        best = votes.copy()
        near = np.diff(offsets) == 1
        best[:-1][near] += votes[1:][near]
        return float(best.max() / fp.shape[1])


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
CLIP_COLUMNS = (
    "id, source_num, file_name, start, end, duration, snr_db, tamil_prob, english_prob, language, "
    "music_prob, fingerprint"
)


class State:
    """SQLite checkpoint. One connection behind a lock, so every thread can use it."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS sources(
                num INTEGER PRIMARY KEY, id TEXT UNIQUE, kind TEXT, url TEXT, media_url TEXT,
                title TEXT, channel TEXT, channel_key TEXT, category TEXT,
                duration REAL, license TEXT, trusted INTEGER DEFAULT 0,
                status TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0, note TEXT);
            CREATE TABLE IF NOT EXISTS clips(
                id TEXT PRIMARY KEY, source_num INTEGER, file_name TEXT, start REAL, end REAL,
                duration REAL, snr_db REAL, tamil_prob REAL, english_prob REAL, language TEXT,
                music_prob REAL, fingerprint BLOB);
        """)

    def query(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def write(self, sql, args=()):
        with self.lock, self.db:
            self.db.execute(sql, args)

    def add_sources(self, rows):
        with self.lock, self.db:
            before = self.db.total_changes
            self.db.executemany(
                "INSERT OR IGNORE INTO sources(id,kind,url,media_url,title,channel,channel_key,category,duration,trusted)"
                " VALUES(:id,:kind,:url,:media_url,:title,:channel,:channel_key,:category,:duration,:trusted)",
                rows,
            )
            added = self.db.total_changes - before
            # a source found by search first may later come from a trusted list
            self.db.executemany(
                "UPDATE sources SET trusted=1 WHERE id=:id AND :trusted=1", [r for r in rows if r["trusted"]]
            )
            return added

    def finish(self, num, status, note="", clips=()):
        """Record a source and all of its clips in one transaction."""
        with self.lock, self.db:
            self.db.executemany(f"INSERT OR REPLACE INTO clips({CLIP_COLUMNS}) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", clips)
            self.db.execute("UPDATE sources SET status=?, note=? WHERE num=?", (status, note, num))


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
class YtLogger:
    def debug(self, msg): ...
    def info(self, msg): ...
    def warning(self, msg): ...
    def error(self, msg): ...


def youtube_entries(target: str, limit: int, category: str, trusted: bool):
    import yt_dlp

    opts = {"extract_flat": "in_playlist", "quiet": True, "logger": YtLogger(), "playlistend": limit}
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(target, download=False)
    # a single video URL gives the video itself instead of a list of entries
    entries = info.get("entries") if "entries" in info else [info]
    for e in entries or []:
        if not e or not e.get("duration") or e.get("live_status") in ("is_live", "is_upcoming"):
            continue
        # Search results sometimes lack the channel; fetch_youtube fills it in later
        channel = e.get("channel") or e.get("uploader") or info.get("channel") or ""
        yield {
            "id": f"yt_{e['id']}", "kind": "youtube", "media_url": None,
            "url": f"https://www.youtube.com/watch?v={e['id']}",
            "title": e.get("title") or "", "channel": channel,
            "channel_key": e.get("channel_id") or info.get("channel_id") or channel or e["id"],
            "category": category, "duration": float(e["duration"]), "trusted": int(trusted),
        }  # fmt: skip


def parse_duration(text: str | None) -> float | None:
    try:
        seconds = 0.0
        for part in (text or "").strip().split(":"):
            seconds = seconds * 60 + float(part)
        return seconds or None
    except ValueError:
        return None


def feed_entries(feed: str, limit: int, trusted: bool):
    r = requests.get(feed, timeout=30)
    r.raise_for_status()
    channel = ET.fromstring(r.content).find("channel")
    if channel is None:
        return
    show = (channel.findtext("title") or feed).strip()
    for item in channel.findall("item")[:limit]:
        enclosure = item.find("enclosure")
        media = enclosure.get("url") if enclosure is not None else None
        if not media or (enclosure.get("type") or "audio").startswith("video"):
            continue
        duration = item.findtext("{http://www.itunes.com/dtds/podcast-1.0.dtd}duration")
        yield {
            "id": "pod_" + hashlib.sha1(media.encode()).hexdigest()[:12], "kind": "podcast",
            "url": (item.findtext("link") or media).strip(), "media_url": media,
            "title": (item.findtext("title") or "").strip(), "channel": show,
            "channel_key": feed, "category": "conversation", "duration": parse_duration(duration),
            "trusted": int(trusted),
        }  # fmt: skip


AUDIO_EXTENSIONS = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus", ".wma", ".webm", ".mp4", ".mkv", ".mov", ".avi"}
YOUTUBE_ID = re.compile(r"(?:v=|youtu\.be/|shorts/|live/)([\w-]{11})")


def local_entries(folder: str, category: str):
    """Audio and video files in a folder (and its subfolders) on this computer."""
    root = Path(folder).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"folder not found: {root}")
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS)
    for p in files:
        p = p.resolve()
        yield {
            "id": "loc_" + hashlib.sha1(str(p).lower().encode()).hexdigest()[:12], "kind": "local",
            "url": str(p), "media_url": str(p), "title": p.stem, "channel": p.parent.name,
            "channel_key": f"local:{p.parent}", "category": category, "duration": None, "trusted": 1,
        }  # fmt: skip


def add_manual(state: State, sources: dict, cfg: Config):
    """Videos, playlists and local folders you listed by hand. Always trusted, never filtered by title."""
    known = {r["url"] for r in state.query("SELECT url FROM sources")}
    jobs = []
    for category, urls in (sources.get("youtube_videos") or {}).items():
        for url in urls or []:
            m = YOUTUBE_ID.search(url)
            watch = m and f"https://www.youtube.com/watch?v={m.group(1)}"
            if watch in known:
                # already known, maybe found first by a search: your list makes it trusted
                state.write("UPDATE sources SET trusted=1, category=? WHERE url=?", (category, watch))
                continue
            jobs.append((youtube_entries, url, 1000, category, True))
    for category, folders in (sources.get("local_folders") or {}).items():
        jobs += [(local_entries, f, category) for f in folders or []]
    rows = []
    for fn, *args in jobs:
        try:
            rows += [r for r in fn(*args) if r["duration"] is None or r["duration"] >= cfg.min_source]
        except Exception as e:
            log.warning("could not add %s: %s", args[0], str(e)[:200])
    if rows:
        added = state.add_sources(rows)
        if added:
            log.info("added %d sources you listed in sources.yaml", added)


def podcast_feeds(term: str):
    """Apple Podcasts search in the Sri Lankan store."""
    r = requests.get(
        "https://itunes.apple.com/search",
        params={"term": term, "media": "podcast", "entity": "podcast", "limit": 100, "country": "LK"},
        timeout=30,
    )
    r.raise_for_status()
    return [x["feedUrl"] for x in r.json()["results"] if x.get("feedUrl")]


def discover(state: State, sources: dict, cfg: Config, quick: bool):
    exclude = re.compile("|".join(sources.get("exclude_titles") or ["$^"]), re.I)
    queries = {c: list(q) for c, q in (sources.get("youtube_queries") or {}).items()}
    channels = sources.get("youtube_channels") or {}
    searches = list(sources.get("podcast_searches") or [])
    trusted_feeds = set(sources.get("podcast_feeds") or [])
    per_query = 60
    if quick:
        queries = {c: q[:3] for c, q in queries.items()}
        searches, per_query = searches[:1], 15

    def attempt(fn, *args):
        try:
            return list(fn(*args))
        except Exception as e:
            log.warning("discovery failed for %s: %s", args[0], str(e)[:150])
            return []

    with ThreadPoolExecutor(8) as pool:
        found = {f for r in pool.map(lambda t: attempt(podcast_feeds, t), searches) for f in r}
        feeds = sorted(found | trusted_feeds)
        if quick:
            feeds = feeds[:10]
        jobs = [pool.submit(attempt, feed_entries, f, cfg.feed_episodes, f in trusted_feeds) for f in feeds]
    with ThreadPoolExecutor(3) as pool:  # few at a time, to stay polite to YouTube
        targets = [(f"ytsearch{per_query}:{q}", per_query, c, False) for c, qs in queries.items() for q in qs]
        targets += [(url, 100, c, True) for c, urls in channels.items() for url in urls or []]
        jobs += [pool.submit(attempt, youtube_entries, *t) for t in targets]
    rows = [
        r
        for j in jobs
        for r in j.result()
        if not exclude.search(r["title"]) and not exclude.search(r["channel"])
        and (r["duration"] is None or cfg.min_source <= r["duration"] <= cfg.max_source)
    ]  # fmt: skip
    added = state.add_sources(rows)
    apply_channel_lists(state, sources)
    h = state.query(
        "SELECT COALESCE(SUM(CASE WHEN trusted=1 THEN duration END),0)/3600 t, "
        "COALESCE(SUM(CASE WHEN trusted=0 THEN duration END),0)/3600 u FROM sources WHERE status='pending'"
    )[0]
    log.info(
        "discovery: %d new sources; waiting: %.0f h from trusted channels, %.0f h from channels not yet "
        "reviewed (run the `channels` command)", added, h["t"], h["u"],
    )  # fmt: skip


def apply_channel_lists(state: State, sources: dict):
    """approved_channels / blocked_channels in sources.yaml: channel id, channel name or feed URL."""
    for key, sql in (
        ("approved_channels", "UPDATE sources SET trusted=1 WHERE channel_key=? OR lower(channel)=lower(?)"),
        (
            "blocked_channels",
            "UPDATE sources SET status='rejected', note='blocked channel' "
            "WHERE status='pending' AND (channel_key=? OR lower(channel)=lower(?))",
        ),
    ):
        for c in sources.get(key) or []:
            state.write(sql, (str(c), str(c)))


# ---------------------------------------------------------------------------
# Channel review (keeps the dataset Sri Lankan)
# ---------------------------------------------------------------------------
def review_channels(work: Path, state: State, apply: bool):
    path = work / "channel_review.csv"
    if apply:
        if not path.exists():
            sys.exit(f"{path} does not exist; run `channels` first")
        approved = rejected = 0
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                answer = (r.get("approve") or "").strip().lower()
                if answer in ("y", "yes", "1"):
                    state.write("UPDATE sources SET trusted=1 WHERE channel_key=?", (r["channel_key"],))
                    approved += 1
                elif answer in ("n", "no", "0"):
                    state.write(
                        "UPDATE sources SET status='rejected', note='not Sri Lankan' "
                        "WHERE channel_key=? AND status='pending'",
                        (r["channel_key"],),
                    )
                    rejected += 1
        log.info("%d channels approved, %d rejected", approved, rejected)
        return
    rows = state.query(
        "SELECT channel_key, channel, category, kind, COUNT(*) n, COALESCE(SUM(duration),0)/3600 h, "
        "group_concat(title, ' || ') titles FROM sources WHERE trusted=0 AND status='pending' "
        "GROUP BY channel_key ORDER BY h DESC"
    )
    out = []
    for r in rows:
        text = f"{r['channel']} || {r['titles']}"
        sl, india = len(SL_HINTS.findall(text)), len(IN_HINTS.findall(text))
        out.append({
            "approve": "", "suggest": "yes" if sl and not india else ("no" if india else "check"),
            "sri_lanka_hints": sl, "india_hints": india, "channel": r["channel"], "kind": r["kind"],
            "category": r["category"], "videos": r["n"], "hours": round(r["h"], 1),
            "channel_url": (f"https://www.youtube.com/channel/{r['channel_key']}"
                            if r["kind"] == "youtube" and str(r["channel_key"]).startswith("UC") else r["channel_key"]),
            "sample_titles": " || ".join((r["titles"] or "").split(" || ")[:5])[:400],
            "channel_key": r["channel_key"],
        })  # fmt: skip
    out.sort(key=lambda r: ({"yes": 0, "check": 1, "no": 2}[r["suggest"]], -r["hours"]))
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig so Excel shows Tamil
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["approve", "channel_key"])
        w.writeheader()
        w.writerows(out)
    log.info(
        "%d channels to review in %s. Put y or n in the 'approve' column (listen to a video when unsure), "
        "save, then run: channels --apply", len(out), path,
    )  # fmt: skip


# ---------------------------------------------------------------------------
# GPU stage
# ---------------------------------------------------------------------------
class GpuModels:
    def __init__(self, cfg: Config):
        import torch
        from silero_vad import load_silero_vad
        from transformers import (
            ASTForAudioClassification,
            WhisperFeatureExtractor,
            WhisperForConditionalGeneration,
        )

        if not torch.cuda.is_available():
            sys.exit("No CUDA GPU available")
        self.torch, self.cfg, self.batch = torch, cfg, cfg.batch
        self.vad = load_silero_vad().to("cuda")
        # LANGUAGE CHECK DISABLED: sources are hand-picked Tamil + English videos, so the
        # Whisper language-ID model is not loaded. Uncomment these lines (and the block in
        # analyse()) to turn the check back on.
        # self.features = WhisperFeatureExtractor.from_pretrained(cfg.lid_model)
        # self.whisper = (
        #     WhisperForConditionalGeneration.from_pretrained(cfg.lid_model, dtype=torch.float16).to("cuda").eval()
        # )
        # languages = self.whisper.generation_config.lang_to_id
        # self.language_ids = torch.tensor(list(languages.values()), device="cuda")
        # self.tamil = list(languages).index("<|ta|>")
        # self.english = list(languages).index("<|en|>")
        self.ast = (
            ASTForAudioClassification.from_pretrained(cfg.music_model, dtype=torch.float16).to("cuda").eval()
        )
        self.music = self.ast.config.label2id["Music"]

    def speech_probability(self, wave) -> np.ndarray:
        """Run the detector over many one-minute windows at once, each with a 2 s run-in."""
        torch = self.torch
        body, run_in = 1875, 63  # frames
        frames = -(-len(wave) // VAD_HOP)
        windows = -(-frames // body)
        x = torch.zeros((windows * body + run_in) * VAD_HOP, device="cuda")
        x[run_in * VAD_HOP : run_in * VAD_HOP + len(wave)] = wave
        x = x.unfold(0, (body + run_in) * VAD_HOP, body * VAD_HOP)
        self.vad.reset_states()
        out = [
            self.vad(x[:, i * VAD_HOP : (i + 1) * VAD_HOP], SR)[:, 0] for i in range(body + run_in)
        ]
        self.vad.reset_states()
        return torch.stack(out, 1)[:, run_in:].reshape(-1)[:frames].float().cpu().numpy()

    def batched(self, fn, items) -> np.ndarray:
        """Run fn over batches, halving the batch size if the GPU runs out of memory."""
        out, i = [], 0
        while i < len(items):
            try:
                out.append(fn(items[i : i + self.batch]).float().cpu().numpy())
                i += self.batch
            except self.torch.cuda.OutOfMemoryError:
                if self.batch == 1:
                    raise
                self.batch //= 2
                self.torch.cuda.empty_cache()
                log.warning("GPU out of memory, batch size now %d", self.batch)
        return np.concatenate(out) if out else np.zeros((0, 2))

    def language_probability(self, clips) -> np.ndarray:
        """Returns an array of shape (clips, 2): p(Tamil), p(English)."""
        torch = self.torch

        def run(batch):
            x = self.features(batch, sampling_rate=SR, return_tensors="pt", device="cuda").input_features
            start = torch.full((len(batch), 1), self.whisper.config.decoder_start_token_id, device="cuda")
            logits = self.whisper(x.to("cuda", torch.float16), decoder_input_ids=start).logits[:, -1]
            p = logits.float()[:, self.language_ids].softmax(-1)
            return p[:, [self.tamil, self.english]]

        return self.batched(run, clips)

    def music_probability(self, wave, spans) -> np.ndarray:
        """Highest music score over the first and last 10 seconds of each clip."""
        import torchaudio

        torch = self.torch
        size = int(10.24 * SR)

        def features(start):
            x = wave[start : start + size][None]
            f = torchaudio.compliance.kaldi.fbank(
                x, htk_compat=True, sample_frequency=SR, use_energy=False, window_type="hanning",
                num_mel_bins=128, dither=0.0, frame_shift=10,
            )[:1024]  # fmt: skip
            f = torch.nn.functional.pad(f, (0, 0, 0, 1024 - len(f)))
            return (f + 4.2677393) / (4.5689974 * 2)

        def run(starts):
            x = torch.stack([features(s) for s in starts]).half()
            return self.ast(x).logits.float().sigmoid()[:, self.music]

        starts = [s for a, b in spans for s in (a, max(a, b - size))]
        return self.batched(run, starts).reshape(-1, 2).max(1)


def frame_levels(wave) -> np.ndarray:
    """Level in dBFS of every 32 ms frame."""
    import torch

    x = torch.nn.functional.pad(wave, (0, -len(wave) % VAD_HOP)).view(-1, VAD_HOP)
    return (10 * (x.square().mean(1) + 1e-10).log10()).cpu().numpy()


def analyse(pcm: np.ndarray, models: GpuModels, index: FingerprintIndex, cfg: Config):
    """Returns (accepted clips as dicts, Counter of reasons clips were dropped, speech seconds)."""
    torch = models.torch
    dropped: Counter = Counter()
    with torch.inference_mode():
        wave = torch.tensor(pcm).to("cuda").float() / 32768
        prob = models.speech_probability(wave)
        level = frame_levels(wave)
        regions = speech_regions(prob)
        speech = sum(e - s for s, e in regions)
        candidates = []
        for s, e in segment(regions, level, len(pcm) / SR, cfg):
            fa, fb = int(s / FRAME), int(e / FRAME) + 1
            lv, talking = level[fa:fb], prob[fa:fb] >= 0.5
            loud = float(np.percentile(lv, 90))
            snr = loud - max(float(np.percentile(lv, 5)), -90.0)
            x = pcm[int(s * SR) : int(e * SR)]
            if loud < cfg.min_level_db:
                dropped["too quiet"] += 1
            elif (np.abs(x.astype(np.int32)) >= 32700).mean() > cfg.max_clipped:
                dropped["clipped"] += 1
            elif snr < cfg.min_snr_db:
                dropped["noisy"] += 1
            elif talking.mean() < cfg.min_speech_ratio:
                dropped["too much silence"] += 1
            else:
                candidates.append({"start": s, "end": e, "snr": snr, "pcm": x})

        # Duplicates: against everything accepted so far, and earlier audio in this recording
        peaks = spectral_peaks(wave)
        own, unique = FingerprintIndex(), []
        for c in candidates:
            c["fp"] = fingerprint(peaks, c["start"], c["end"])
        own.add((0, c["fp"]) for c in candidates)
        for c in candidates:
            earlier = int((c["start"] - 1) * SR / FP_HOP)
            if index.matches(c["fp"]) > DUPLICATE or own.matches(c["fp"], earlier) > DUPLICATE:
                dropped["duplicate"] += 1
            else:
                unique.append(c)
        if not unique:
            return [], dropped, speech

        # LANGUAGE CHECK DISABLED: every clip is kept as "tamil_english" without asking a model.
        # To turn it back on, uncomment this block and the model loading in GpuModels.__init__,
        # and use the commented loop below instead of the active one.
        # lang = models.language_probability([c["pcm"].astype(np.float32) / 32768 for c in unique])
        # labels = [language_label(float(ta), float(en), cfg) for ta, en in lang]
        # if np.mean([lb is not None for lb in labels]) < cfg.min_source_tamil:
        #     dropped["source not Tamil"] += len(unique)
        #     return [], dropped, speech
        music = models.music_probability(
            wave, [(int(c["start"] * SR), int(c["end"] * SR)) for c in unique]
        )
    accepted = []
    # for c, (ta, en), label, mu in zip(unique, lang, labels, music):
    #     if label is None:
    #         dropped["English" if en >= 0.5 else "not Tamil"] += 1
    #     elif mu > cfg.max_music:
    #         dropped["music"] += 1
    #     else:
    #         accepted.append({**c, "tamil": float(ta), "english": float(en), "language": label, "music": float(mu)})
    for c, mu in zip(unique, music):
        if mu > cfg.max_music:
            dropped["music"] += 1
        else:
            accepted.append({**c, "tamil": None, "english": None, "language": "tamil_english", "music": float(mu)})
    return accepted, dropped, speech


# Share of matching hashes. On real recordings, re-encoded copies scored 0.18 or more and
# unrelated audio 0.012 or less.
DUPLICATE = 0.08


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class Stopped(Exception):
    pass


class Skip(Exception):
    """The source is unusable; do not retry."""


class Blocked(Exception):
    """YouTube is refusing requests; not the fault of this source."""


@dataclass
class Stats:
    downloaded: int = 0
    failed: int = 0
    audio_seconds: float = 0.0  # audio analysed in this run
    gpu_seconds: float = 0.0
    dropped: Counter = field(default_factory=Counter)


class Pipeline:
    def __init__(self, work: Path, cfg: Config, args, shares: dict[str, float]):
        self.work, self.cfg, self.args = work, cfg, args
        self.raw, self.clips = work / "raw", work / "processed" / "clips"
        self.source_audio = work / "processed" / "sources"
        for d in (self.raw, self.clips, self.source_audio):
            d.mkdir(parents=True, exist_ok=True)
        self.state = State(work / "state.sqlite")
        self.target = args.target_hours * 3600
        self.stop = threading.Event()  # no new work; cancel downloads
        self.enough = threading.Event()  # target reached
        self.stats = Stats()
        self.lock = threading.Lock()
        self.in_flight: dict[int, sqlite3.Row] = {}  # by source number
        self.decoded: queue.Queue = queue.Queue(maxsize=4)
        self.finished: queue.Queue = queue.Queue(maxsize=8)
        self.decode_slots = threading.Semaphore(args.decoders)
        self.youtube_failures = self.youtube_pauses = 0
        self.youtube_paused_until = 0.0
        self.errors: list[BaseException] = []
        self.accepted: defaultdict[str, float] = defaultdict(float)
        for r in self.state.query(
            "SELECT channel_key k, SUM(c.duration) d FROM clips c JOIN sources s ON s.num=c.source_num GROUP BY k"
        ):
            self.accepted[r["k"]] = r["d"]
        self.total = sum(self.accepted.values())
        self.shares = shares
        self.by_category: defaultdict[str, float] = defaultdict(float)
        for r in self.state.query(
            "SELECT category k, SUM(c.duration) d FROM clips c JOIN sources s ON s.num=c.source_num GROUP BY k"
        ):
            self.by_category[r["k"]] = r["d"]
        # Small targets would otherwise make the per-channel limits absurdly small
        self.channel_cap = max(self.target * cfg.channel_share, 600)
        self.source_cap = max(self.target * cfg.source_share, 300)

    def stopping(self):
        return self.stop.is_set() or self.enough.is_set()

    # ---- scheduling
    def next_source(self):
        """A pending source from the least-used channel. Returns (row or None, any left)."""
        with self.lock:
            sql = "SELECT * FROM sources WHERE status='pending'"
            if self.args.strict:
                sql += " AND trusted=1"
            rows = self.state.query(sql)
            busy = Counter(r["channel_key"] for r in self.in_flight.values())
            active = Counter(r["category"] for r in self.in_flight.values())
            paused = time.time() < self.youtube_paused_until
            left, ready = False, []
            for r in rows:
                if r["num"] in self.in_flight or self.accepted[r["channel_key"]] >= self.channel_cap:
                    continue
                left = True
                if not (paused and r["kind"] == "youtube"):
                    ready.append(r)
            if not ready:
                return None, left

            def filled(category):
                """How far along a category is, counting work in progress as 5 minutes each."""
                return (self.by_category[category] + 300 * active[category]) / self.shares.get(category, 0.01)

            row = min(
                ready,
                key=lambda r: (
                    r["attempts"],
                    filled(r["category"]),
                    busy[r["channel_key"]],
                    self.accepted[r["channel_key"]],
                    random.Random(r["id"]).random(),
                ),
            )
            self.in_flight[row["num"]] = row
            return dict(row), True

    def release(self, num):
        with self.lock:
            self.in_flight.pop(num, None)

    # ---- download + decode
    def fetch_youtube(self, row) -> Path:
        import yt_dlp

        def hook(_):
            if self.stopping():
                raise Stopped

        def allowed(info, *, incomplete=False):
            if not incomplete and self.args.cc_only and "creative commons" not in (info.get("license") or "").lower():
                return "not Creative Commons"

        opts = {
            "format": "bestaudio/best", "outtmpl": str(self.raw / f"{row['id']}.%(ext)s"),
            "quiet": True, "noprogress": True, "logger": YtLogger(), "progress_hooks": [hook],
            "match_filter": allowed, "noplaylist": True, "retries": 5, "fragment_retries": 5,
            "socket_timeout": 30, "sleep_interval_requests": 0.5,
        }  # fmt: skip
        try:
            with yt_dlp.YoutubeDL(opts) as y:
                info = y.extract_info(row["url"], download=True)
        except Stopped:
            raise
        except Exception as e:
            if self.stopping():
                raise Stopped from e
            text = str(e)
            if re.search(r"not a bot|HTTP Error 429|rate.?limit", text, re.I):
                raise Blocked(text) from e
            if re.search(r"private video|video unavailable|not available|been removed|members|confirm your age|copyright", text, re.I):
                raise Skip(text[:200]) from e
            raise
        files = (info or {}).get("requested_downloads")
        if not files:
            raise Skip("not Creative Commons" if self.args.cc_only else "nothing downloaded")
        row["channel"] = info.get("channel") or row["channel"]
        row["channel_key"] = info.get("channel_id") or row["channel_key"]
        self.state.write(
            "UPDATE sources SET license=?, channel=?, channel_key=? WHERE num=?",
            (info.get("license"), row["channel"], row["channel_key"], row["num"]),
        )
        return Path(files[0]["filepath"])

    def fetch_podcast(self, row) -> Path:
        if self.args.cc_only:
            raise Skip("podcast licence unknown")
        path = self.raw / f"{row['id']}.audio"
        part = path.with_suffix(".part")
        with requests.get(row["media_url"], stream=True, timeout=30) as r:
            if r.status_code in (403, 404, 410):
                raise Skip(f"HTTP {r.status_code}")
            r.raise_for_status()
            size = 0
            with open(part, "wb") as f:
                for block in r.iter_content(1 << 20):
                    if self.stopping():
                        raise Stopped
                    size += len(block)
                    if size > 600 << 20:
                        raise Skip("file larger than 600 MB")
                    f.write(block)
        part.replace(path)
        return path

    def fetch_local(self, row) -> Path:
        if self.args.cc_only:
            raise Skip("local file licence unknown")
        path = Path(row["media_url"])
        if not path.exists():
            raise Skip("file no longer exists")
        return path

    def decode(self, path: Path) -> np.ndarray:
        with self.decode_slots:
            r = subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                 "-t", str(self.cfg.max_source), "-f", "s16le", "-"],
                capture_output=True, check=False,
            )  # fmt: skip
        pcm = np.frombuffer(r.stdout, np.int16)
        if len(pcm) < self.cfg.min_source * SR:
            if path.resolve().parent == self.raw.resolve():  # never delete your own local files
                path.unlink(missing_ok=True)
            if r.returncode:
                raise RuntimeError("ffmpeg: " + r.stderr.decode(errors="replace")[:200])
            raise Skip("too short")
        return pcm

    def download_worker(self):
        while not self.stopping():
            row, left = self.next_source()
            if row is None:
                with self.lock:
                    idle = not self.in_flight
                if not left and idle:
                    return
                self.stop.wait(1)
                continue
            num, handed_over = row["num"], False
            try:
                done = [p for p in self.raw.glob(f"{row['id']}.*") if p.suffix not in (".part", ".ytdl")]
                path = done[0] if done else getattr(self, f"fetch_{row['kind']}")(row)
                if row["kind"] == "youtube" and not done:
                    self.youtube_failures = 0
                pcm = self.decode(path)
                with self.lock:
                    self.stats.downloaded += 1
                self.decoded.put((row, pcm))
                handed_over = True
            except Stopped:
                pass
            except Skip as e:
                self.state.finish(num, "skipped", str(e))
            except Blocked as e:
                self.youtube_blocked(str(e))
            except Exception as e:
                with self.lock:
                    self.stats.failed += 1
                status = "failed" if row["attempts"] >= 2 else "pending"
                self.state.write(
                    "UPDATE sources SET attempts=attempts+1, status=?, note=? WHERE num=?",
                    (status, str(e)[:300], num),
                )
                log.warning("%s: %s", row["id"], str(e)[:200])
            finally:
                if not handed_over:
                    self.release(num)

    def youtube_blocked(self, message):
        """Back off when YouTube limits us, and carry on with podcasts meanwhile."""
        with self.lock:
            self.youtube_failures += 1
            if self.youtube_failures < 3 or time.time() < self.youtube_paused_until:
                return
            self.youtube_failures = 0
            self.youtube_pauses += 1
            wait = min(15 * 2 ** (self.youtube_pauses - 1), 120)
            self.youtube_paused_until = time.time() + wait * 60
        log.warning("YouTube is limiting requests, pausing it for %d min: %s", wait, message[:150])

    # ---- GPU
    def gpu_worker(self, models: GpuModels):
        index = FingerprintIndex()
        index.add(
            (r["source_num"], np.frombuffer(r["fingerprint"], np.int64).reshape(2, -1))
            for r in self.state.query("SELECT source_num, fingerprint FROM clips")
        )
        while (item := self.decoded.get()) is not None:
            row, pcm = item
            if self.enough.is_set():
                self.release(row["num"])
                continue
            t = time.time()
            try:
                clips, dropped, speech = analyse(pcm, models, index, self.cfg.for_category(row["category"]))
            except Exception as e:
                log.exception("%s: analysis failed", row["id"])
                self.state.finish(row["num"], "failed", f"analysis: {e}"[:300])
                self.release(row["num"])
                continue
            with self.lock:
                room = min(
                    self.source_cap,
                    self.channel_cap - self.accepted[row["channel_key"]],
                    self.target - self.total,
                )
                kept, seconds = [], 0.0
                for c in clips:
                    if seconds >= room:
                        dropped["over diversity limit"] += 1
                        continue
                    kept.append(c)
                    seconds += c["end"] - c["start"]
                self.accepted[row["channel_key"]] += seconds
                self.by_category[row["category"]] += seconds
                self.total += seconds
                self.stats.audio_seconds += len(pcm) / SR
                self.stats.gpu_seconds += time.time() - t
                self.stats.dropped.update(dropped)
                if self.total >= self.target:
                    self.enough.set()
            index.add((row["num"], c["fp"]) for c in kept)
            mixed = sum(c["language"] == "tamil_english" for c in kept)
            log.info(
                "%s  %-12s %5.1f min -> %3d clips (%.1f min, %d code-switched)  dropped: %s  | %s",
                row["id"], row["category"], len(pcm) / SR / 60, len(kept), seconds / 60, mixed,
                ", ".join(f"{k} {v}" for k, v in dropped.most_common()) or "none", row["channel"][:40],
            )  # fmt: skip
            self.finished.put((row, kept, dropped, speech, pcm if kept else None))

    # ---- write
    def write_worker(self):
        import soundfile as sf

        def save(path: Path, pcm):
            tmp = path.with_suffix(".tmp")
            sf.write(tmp, pcm, SR, format="FLAC", subtype="PCM_16")
            tmp.replace(path)

        with ThreadPoolExecutor(self.args.writers) as pool:
            while (item := self.finished.get()) is not None:
                row, clips, dropped, speech, source_pcm = item
                folder = self.clips / row["id"]
                folder.mkdir(exist_ok=True)
                rows, jobs = [], []
                if source_pcm is not None and self.args.keep_source_audio:
                    # the whole recording, needed to label speakers consistently across clips
                    jobs.append(pool.submit(save, self.source_audio / f"{row['id']}.flac", source_pcm))
                for c in clips:
                    name = f"{row['id']}_{int(c['start'] * 1000):08d}"
                    jobs.append(pool.submit(save, folder / f"{name}.flac", c["pcm"]))
                    rows.append((
                        name, row["num"], f"clips/{row['id']}/{name}.flac", round(c["start"], 3),
                        round(c["end"], 3), round(len(c["pcm"]) / SR, 3), round(c["snr"], 1),
                        # tamil/english are None while the language check is disabled
                        None if c["tamil"] is None else round(c["tamil"], 3),
                        None if c["english"] is None else round(c["english"], 3), c["language"],
                        round(c["music"], 3), c["fp"].tobytes(),
                    ))  # fmt: skip
                for j in jobs:
                    j.result()
                note = json.dumps({"speech_seconds": round(speech), "dropped": dropped})
                self.state.finish(row["num"], "done", note, rows)
                self.release(row["num"])

    # ---- monitoring
    def monitor(self, done: threading.Event):
        import psutil
        import pynvml

        pynvml.nvmlInit()
        gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        begin, last = time.time(), 0.0
        path = self.work / "monitor.csv"
        new = not path.exists()
        psutil.cpu_percent()
        with open(path, "a", newline="") as f:
            out = csv.writer(f)
            if new:
                out.writerow("time gpu_pct vram_gb cpu_pct ram_pct in_flight gpu_queue hours_kept realtime_x".split())
            peak = 0
            while not done.wait(1):
                peak = max(peak, pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu)
                if time.time() - last < self.args.monitor_every:
                    continue
                last = time.time()
                vram = pynvml.nvmlDeviceGetMemoryInfo(gpu).used / 2**30
                cpu, ram = psutil.cpu_percent(), psutil.virtual_memory().percent
                speed = self.stats.audio_seconds / (last - begin)
                out.writerow([int(last), peak, f"{vram:.1f}", cpu, ram, len(self.in_flight),
                              self.decoded.qsize(), f"{self.total / 3600:.3f}", f"{speed:.0f}"])  # fmt: skip
                f.flush()
                log.info(
                    "[monitor] kept %.2f / %g h | %.0fx real time | GPU peak %d%%, %.1f GB | CPU %.0f%% | "
                    "RAM %.0f%% | %d sources in progress",
                    self.total / 3600, self.target / 3600, speed, peak, vram, cpu, ram, len(self.in_flight),
                )  # fmt: skip
                peak = 0

    def guarded(self, fn, *args):
        """Run a stage; if it crashes, stop everything instead of hanging the other stages."""
        try:
            fn(*args)
        except BaseException as e:
            log.exception("%s crashed", fn.__name__)
            self.errors.append(e)
            self.stop.set()
            if fn != self.download_worker:
                os._exit(1)  # finished sources are committed, so a restart resumes cleanly

    def run(self):
        if self.total >= self.target:
            log.info("target already reached: %.2f hours", self.total / 3600)
            return
        if self.args.strict and not self.state.query("SELECT 1 FROM sources WHERE trusted=1 AND status='pending' LIMIT 1"):
            log.warning(
                "no pending sources from trusted Sri Lankan channels. Add channels to sources.yaml, or run "
                "`channels` and `channels --apply` to approve ones found by search"
            )
            return
        log.info("loading models")
        models = GpuModels(self.cfg)
        done = threading.Event()
        thread = lambda fn, *a: threading.Thread(target=self.guarded, args=(fn, *a), daemon=True)  # noqa: E731
        gpu, writer = thread(self.gpu_worker, models), thread(self.write_worker)
        watch = thread(self.monitor, done)
        downloads = [thread(self.download_worker) for _ in range(self.args.downloads)]
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, lambda *_: self.stop.set())
        begin = time.time()
        log.info("starting with %.2f of %g hours", self.total / 3600, self.target / 3600)
        for t in (gpu, writer, watch, *downloads):
            t.start()
        while any(t.is_alive() for t in downloads):
            if self.args.time_limit and time.time() - begin > self.args.time_limit and not self.stop.is_set():
                log.info("time limit reached, finishing what is already downloaded")
                self.stop.set()
            time.sleep(0.2)
        self.decoded.put(None)
        gpu.join()
        self.finished.put(None)
        writer.join()
        done.set()
        watch.join()
        s, took = self.stats, time.time() - begin
        log.info(
            "ran %.0f s: %d sources, %.1f h of audio analysed, %.0f s on the GPU, %d download errors",
            took, s.downloaded, s.audio_seconds / 3600, s.gpu_seconds, s.failed,
        )  # fmt: skip
        log.info("clips dropped: %s", dict(s.dropped.most_common()))
        if self.errors:
            sys.exit("A stage crashed, see the log")
        if not self.stopping():
            log.warning("sources ran out before the target: add more to sources.yaml and run again")


# ---------------------------------------------------------------------------
# Metadata, status, upload
# ---------------------------------------------------------------------------
def metadata(state: State) -> list[dict]:
    return [
        dict(r)
        for r in state.query(
            "SELECT c.id clip_id, s.id source_id, c.file_name, c.duration, s.url source_url, "
            "s.title source_title, s.channel, s.kind source_type, s.category, s.license, "
            "c.start start_time, c.end end_time, c.snr_db, c.language, c.tamil_prob, c.english_prob, "
            "c.music_prob FROM clips c JOIN sources s ON s.num=c.source_num ORDER BY c.id"
        )
    ]


def add_transcripts(work: Path, rows: list[dict]) -> int:
    """Adds text and speaker segments from processed/transcripts/ (written by transcribe.py)."""
    found = 0
    for r in rows:
        path = work / "processed" / "transcripts" / r["source_id"] / f"{r['clip_id']}.json"
        t = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        found += bool(t)
        r["text"] = t.get("text")
        r["speaker_segments"] = json.dumps(t.get("segments") or [], ensure_ascii=False)
        r["num_speakers"] = t.get("num_speakers")
        r["code_switch"] = t.get("code_switch")
    return found


def write_metadata(work: Path, state: State):
    rows = metadata(state)
    add_transcripts(work, rows)
    path = work / "processed" / "metadata.jsonl"
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    log.info("%d clips listed in %s", len(rows), path)


def status(state: State):
    for r in state.query(
        "SELECT status, trusted, COUNT(*) n, SUM(duration)/3600 h FROM sources GROUP BY status, trusted"
    ):
        who = "trusted" if r["trusted"] else "unreviewed"
        print(f"sources {r['status']:8} {who:10} {r['n']:6}  {r['h'] or 0:8.1f} h")
    r = state.query(
        "SELECT COUNT(*) n, COALESCE(SUM(duration),0)/3600 h, MIN(duration) a, AVG(duration) m, MAX(duration) b FROM clips"
    )[0]
    if r["n"]:
        print(f"clips {r['n']}, {r['h']:.2f} h, length min/mean/max {r['a']:.1f}/{r['m']:.1f}/{r['b']:.1f} s")
        for c in state.query("SELECT language, SUM(duration)/3600 h FROM clips GROUP BY language"):
            print(f"  {c['language']:14} {c['h']:6.2f} h")
        for c in state.query(
            "SELECT s.category, SUM(c.duration)/3600 h, COUNT(DISTINCT s.channel_key) n FROM clips c "
            "JOIN sources s ON s.num=c.source_num GROUP BY s.category ORDER BY h DESC"
        ):
            print(f"  {c['category']:14} {c['h']:6.2f} h from {c['n']} channels")
        for c in state.query(
            "SELECT s.channel, SUM(c.duration)/3600 h FROM clips c JOIN sources s ON s.num=c.source_num "
            "GROUP BY s.channel_key ORDER BY h DESC LIMIT 15"
        ):
            print(f"  {c['h']:6.2f} h  {c['channel']}")


CARD = """

# Sri Lankan Tamil podcast speech

{hours:.2f} hours of Sri Lankan Tamil speech in {clips:,} clips of 10-15 seconds, from {sources}
recordings by {channels} Sri Lankan podcast shows and YouTube channels. 16 kHz mono FLAC.
Both pure Tamil ({tamil_hours:.1f} h) and Tamil-English code-switched speech
({mixed_hours:.1f} h) are included. {transcribed:,} clips have automatic transcripts with speaker labels.

Clips start and end in pauses found by voice activity detection. Clips that were noisy, clipped,
duplicated, had music, were English only or were not recognised as Tamil were removed
automatically. Sources were limited to channels reviewed as Sri Lankan.

| Column | Description |
|---|---|
| `audio` | The clip |
| `clip_id`, `source_id`, `file_name` | Identifiers |
| `duration` | Length in seconds |
| `source_url`, `source_title`, `channel`, `source_type` | Where the clip came from |
| `category` | `conversation`, `everyday`, `drama`, `news` or `meetings` |
| `license` | Licence stated by YouTube; empty when none is stated |
| `start_time`, `end_time` | Position in the source recording, in seconds |
| `snr_db` | Estimated speech level above background |
| `language` | `tamil` or `tamil_english`, from automatic language identification |
| `tamil_prob`, `english_prob`, `music_prob` | Automatic language and music scores |
| `text` | Automatic transcript (Tamil script, English words in Latin script) |
| `speaker_segments` | JSON list of `{{speaker, start, end, text}}`; speaker ids are consistent within a recording |
| `num_speakers` | Speakers heard in the clip |
| `code_switch` | `tamil`, `tamil_english` or `english`, from the script of the transcript |

The recordings belong to their creators. An empty `license` means no reuse licence was stated.
Transcripts and speaker labels are automatic and contain errors.
"""


def upload(work: Path, state: State, repo: str):
    from datasets import Audio, Dataset, Value
    from huggingface_hub import DatasetCard, HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set in .env")
    rows = metadata(state)
    if not rows:
        sys.exit("There are no clips to upload")
    transcribed = add_transcripts(work, rows)
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(repo).private:
        sys.exit(f"{repo} is public. This pipeline only uploads to private datasets.")
    for r in rows:
        r["audio"] = str(work / "processed" / r["file_name"])
        r["file_name"] = Path(r["file_name"]).name
    columns = ["audio", *(k for k in rows[0] if k != "audio")]
    ds = Dataset.from_dict({k: [r[k] for r in rows] for k in columns})
    for name in ("license", "text", "code_switch"):  # all-empty columns need a type
        ds = ds.cast_column(name, Value("string"))
    for name in ("tamil_prob", "english_prob"):  # empty while the language check is disabled
        ds = ds.cast_column(name, Value("float32"))
    ds = ds.cast_column("num_speakers", Value("int32"))
    ds = ds.cast_column("audio", Audio(sampling_rate=SR))
    ds.push_to_hub(repo, private=True, token=token, max_shard_size="500MB")
    card = DatasetCard.load(repo, token=token)
    card.data.language = ["ta", "en"]
    card.data.task_categories = ["automatic-speech-recognition"]
    card.text = CARD.format(
        hours=sum(r["duration"] for r in rows) / 3600, clips=len(rows),
        sources=len({r["source_url"] for r in rows}), channels=len({r["channel"] for r in rows}),
        tamil_hours=sum(r["duration"] for r in rows if r["language"] == "tamil") / 3600,
        mixed_hours=sum(r["duration"] for r in rows if r["language"] == "tamil_english") / 3600,
        transcribed=transcribed,
    )  # fmt: skip
    card.push_to_hub(repo, token=token)
    log.info("uploaded %d clips to https://huggingface.co/datasets/%s (private)", len(rows), repo)


def lock_exclusive(f):
    """Raise OSError if another process holds the lock. Works on Linux and Windows."""
    try:
        import fcntl
    except ImportError:
        import msvcrt

        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "discover", "channels", "status", "upload"])
    p.add_argument("--work", type=Path, default=ROOT / "work", help="folder for data and progress")
    p.add_argument("--target-hours", type=float, default=100)
    p.add_argument("--time-limit", type=float, help="stop after this many seconds (model loading not counted)")
    p.add_argument("--quick", action="store_true", help="search only a few sources, for testing")
    p.add_argument("--cc-only", action="store_true", help="only YouTube videos marked Creative Commons")
    p.add_argument(
        "--strict", action=argparse.BooleanOptionalAction, default=True,
        help="only process trusted (Sri Lankan) channels; --no-strict also takes unreviewed search results",
    )  # fmt: skip
    p.add_argument("--apply", action="store_true", help="channels: read the answers in channel_review.csv")
    p.add_argument(
        "--keep-source-audio", action=argparse.BooleanOptionalAction, default=True,
        help="also save each whole recording (needed by transcribe.py for consistent speaker labels)",
    )  # fmt: skip
    p.add_argument("--upload", action="store_true", help="upload when the run ends")
    p.add_argument("--repo", default="HelaAI/srilankan-tamil-speech")
    p.add_argument("--downloads", type=int, default=6, help="parallel downloads")
    p.add_argument("--decoders", type=int, default=6, help="parallel ffmpeg processes")
    p.add_argument("--writers", type=int, default=12, help="parallel FLAC writers")
    p.add_argument("--monitor-every", type=float, default=10, help="seconds between monitor lines")
    args = p.parse_args()

    load_dotenv(ROOT / ".env")
    # yt-dlp looks for deno on PATH; it is installed next to this Python
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(), logging.FileHandler(work / "pipeline.log", encoding="utf-8")],
    )  # fmt: skip
    log.setLevel(logging.INFO)
    cfg = Config()

    if args.command == "status":
        return status(State(work / "state.sqlite"))
    with open(work / ".lock", "w") as lock:
        try:
            lock_exclusive(lock)
        except OSError:
            sys.exit(f"Another pipeline is already running in {work}")
        if args.command == "upload":
            return upload(work, State(work / "state.sqlite"), args.repo)
        sources = yaml.safe_load((ROOT / "dataset" / "sources.yaml").read_text(encoding="utf-8"))
        if args.command == "channels":
            state = State(work / "state.sqlite")
            apply_channel_lists(state, sources)
            return review_channels(work, state, args.apply)
        pipeline = Pipeline(work, cfg, args, sources.get("category_shares") or {})
        known = pipeline.state.query("SELECT COUNT(*) n FROM sources WHERE status='pending'")[0]["n"]
        if args.command == "discover" or not known:
            discover(pipeline.state, sources, cfg, args.quick)
        add_manual(pipeline.state, sources, cfg)
        if args.command == "run":
            apply_channel_lists(pipeline.state, sources)
            pipeline.run()
            write_metadata(work, pipeline.state)
            status(pipeline.state)
            if args.upload:
                upload(work, pipeline.state, args.repo)


if __name__ == "__main__":
    main()
