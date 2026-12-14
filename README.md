# GPT Transcriber: Sri Lankan Tamil speech dataset builder

This project builds a **Sri Lankan Tamil speech dataset** (pure Tamil and Tamil–English code-switched)
from YouTube vlogs, podcasts, conversations and your own recordings. It then transcribes the clips,
with speaker labels.

```
 YouTube / podcasts / local files
            │  (yt-dlp, ffmpeg)
            ▼
 1. podcast_pipeline.py run ── GPU: speech detection → 10–15 s clips cut at pauses
            │                       → drop duplicates, music, noise, English/other languages
            ▼
    work/processed/clips/*.flac  +  metadata.jsonl
            │
            ▼
 2. transcribe.py all ──────── GPU: who spoke when (pyannote)
            │                  API: text for each speaker turn (OpenAI)
            ▼
    work/processed/transcripts.jsonl
            │
            ▼
 3. podcast_pipeline.py upload ─ (optional) private dataset on Hugging Face
```

Hugging Face is **not** a data source. The audio only comes from the sources you list. The Hugging Face
token is used to download the speaker-diarization model and, if you choose to, to upload the finished
dataset.

---

## 1. Requirements

| What | Notes |
|---|---|
| WSL2 with Ubuntu | Run every command in an **Ubuntu (WSL) terminal**, not PowerShell |
| NVIDIA GPU with CUDA | Works on a 6 GB laptop GPU (the language-ID model peaks at about 2.6 GB) |
| Python 3.12 | Included with Ubuntu 24.04 |
| ffmpeg | `sudo apt install ffmpeg` |
| Disk space | About 2 GB for models, plus space for audio (keep 100+ GB free for big runs) |
| Hugging Face account | For the diarization model (free) |
| OpenAI API key | For transcription (paid, billed per audio minute) |

---

## 2. One-time setup

### 2.1 Create the Python environment

```bash
cd ~/projects/GPT_Transcriber
python3 -m venv ~/venvs/gpt_transcriber
source ~/venvs/gpt_transcriber/bin/activate
pip install --upgrade pip

# 1) PyTorch with CUDA first (cu128 suits current drivers; check yours with `nvidia-smi`)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# 2) Everything else
pip install -r requirements.txt
```

Check that the GPU is visible:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # should print ... True
```

### 2.2 Language-ID model (Whisper large-v3-turbo)

The pipeline uses Whisper only to tell **which language** each clip is in. It reads the model from
`models/whisper-large-v3-turbo/`. If that folder is missing, create it from OpenAI's `large-v3-turbo.pt`,
placed in the project root:

```bash
python convert_whisper_pt.py large-v3-turbo.pt models/whisper-large-v3-turbo
```

The script fetches only the small tokenizer and config files from Hugging Face. The weights come from
your `.pt` file. The model path is set in `dataset/podcast_pipeline.py` (`Config.lid_model`).

### 2.3 API keys (`.env`)

```bash
cp .env.example .env
nano .env          # fill in both values
```

```
HF_TOKEN=hf_...
OPENAI_API_KEY=sk-...
```

**Never commit or share `.env`.**

**Hugging Face token permissions.** Create the token at huggingface.co → Settings → Access Tokens →
**Fine-grained**:

| Permission | Why |
|---|---|
| *Read access to contents of all public gated repos you can access* | Download the pyannote diarization model (**required**) |
| Org `HelaAI` → *Read* and *Write access to contents/settings of all repos* | Only if you will run `upload` (your account needs the write role in HelaAI) |

Leave everything else unticked.

**Accept the model terms once.** While logged in to Hugging Face, open
<https://huggingface.co/pyannote/speaker-diarization-community-1> and accept the conditions.
Without this, `transcribe.py` cannot load the model.

### 2.4 Activate the environment in every new terminal

```bash
cd ~/projects/GPT_Transcriber
source ~/venvs/gpt_transcriber/bin/activate
```

---

## 3. Choose your sources: `dataset/sources.yaml`

Whisper **cannot tell Sri Lankan Tamil from Indian Tamil**, so keeping the dataset Sri Lankan depends on
your source lists. By default (`--strict`), only **trusted** sources are processed.

| Section | What to put there | Trusted? |
|---|---|---|
| `youtube_videos` | Single videos or playlists you picked by hand | Yes |
| `youtube_channels` | Whole channels (use the `/videos` URL) you have listened to | Yes |
| `podcast_feeds` | Podcast RSS feed URLs | Yes |
| `local_folders` | Folders or files on this PC (mp3, m4a, wav, mp4, mkv, …). Only read, never changed | Yes |
| `approved_channels` / `blocked_channels` | Channel ids (`UC…`), exact names or feed URLs | Approve or block |
| `youtube_queries`, `podcast_searches` | Search terms. **Currently off** (`{}` / `[]`). When on, results are only **candidates** until you approve them | No |
| `exclude_titles` | Regex patterns that skip videos (songs, trailers, Sinhala, Tamil Nadu, …) | – |

Every source goes under a **category**. `category_shares` sets how much of the dataset each category
should be:

| Category | Examples | Share |
|---|---|---|
| `conversation` | podcasts, interviews, talk shows | 40 % |
| `everyday` | vlogs, street interviews, cooking, travel, village life | 25 % |
| `drama` | short films, web series, comedy | 15 % |
| `news` | news discussions, political talk shows | 10 % |
| `meetings` | panels, seminars, lectures | 5 % |

Example:

```yaml
youtube_videos:
  conversation:
    - https://www.youtube.com/watch?v=E7u4Z6LJNcQ
    - https://www.youtube.com/playlist?list=PLxxxxxxxxxxxxxxxx
youtube_channels:
  everyday:
    - https://www.youtube.com/@SomeJaffnaChannel/videos
local_folders:
  meetings:
    - /home/venujan/recordings/meetings
```

---

## 4. Build the dataset

All commands run from the project root with the environment active.

### Step 1: find more channels (optional, only if searches are turned on)

Automatic searches are **turned off** in `sources.yaml`. Only the links and folders you add by hand are
processed, so skip this step. To use it, fill `youtube_queries` / `podcast_searches` again (the old
terms are kept there as comments).

```bash
python dataset/podcast_pipeline.py discover    # runs the searches in sources.yaml
python dataset/podcast_pipeline.py channels    # writes work/channel_review.csv
```

Open `work/channel_review.csv`. Put `y` or `n` in the **approve** column for each channel. If you are
unsure, listen to one of its videos first. Then save the answers:

```bash
python dataset/podcast_pipeline.py channels --apply
```

### Step 2: test run

Use a separate work folder and a time limit:

```bash
python dataset/podcast_pipeline.py run --work work/test --quick --time-limit 600
```

Listen to a few clips in `work/test/processed/clips/` before going further.

### Step 3: full run

```bash
python dataset/podcast_pipeline.py run --target-hours 100
```

What happens to each recording:

1. It is downloaded (YouTube or podcast) or read from disk.
2. Speech is detected (Silero VAD).
3. It is cut into **10–15 second clips, only at pauses**. Speech without a usable pause is dropped, never cut.
4. These clips are dropped: low quality (SNR < 15 dB, clipped, mostly silence), duplicates, music,
   English-only and other languages.
5. Each clip is labelled `tamil` or `tamil_english` and saved as 16 kHz FLAC.
6. No single channel can supply more than 5 % of the target, or any single recording more than 1 %,
   so the dataset stays varied.

**You can stop it at any time with Ctrl+C.** Running the same command again resumes where it stopped.
Progress is kept in `work/state.sqlite`.

Check progress:

```bash
python dataset/podcast_pipeline.py status
```

### `run` options

| Option | Default | Meaning |
|---|---|---|
| `--work DIR` | `work` | Folder for data and progress. Use a separate one for tests |
| `--target-hours N` | 100 | Stop when this many hours of clips are kept |
| `--time-limit SEC` | none | Stop after this many seconds |
| `--quick` | off | Search only a few sources (testing) |
| `--no-strict` | strict | Also process unreviewed search results (**not recommended**: may add Indian Tamil) |
| `--cc-only` | off | Only YouTube videos with a Creative Commons licence |
| `--no-keep-source-audio` | keep | Do not save whole recordings (saves disk, but `transcribe.py` needs them) |
| `--upload` | off | Upload when the run ends |
| `--downloads / --decoders / --writers` | 6 / 6 / 12 | Parallel work. Lower these on a slow laptop or network |

---

## 5. Transcribe (OpenAI, costs money)

Try a few recordings first, to check quality and cost:

```bash
python dataset/transcribe.py all --limit 3
```

Then run everything:

```bash
python dataset/transcribe.py all
```

`all` runs two steps, which can also be run on their own:

| Command | Runs on | What it does |
|---|---|---|
| `diarize` | Your GPU (pyannote) | Finds "who spoke when" over each **whole** recording, so `SPK_03` is the same person in every clip of that recording |
| `transcribe` | OpenAI API | Splits each clip at speaker changes and transcribes each turn. Tamil is written in Tamil script, English words in Latin script |
| `export` | – | Collects everything into `work/processed/transcripts.jsonl` |

Useful options: `--limit N`, `--source ID` (one recording), `--max-speakers 20`, `--workers 8`
(parallel API calls), `--languages ta,en`, and `--backend diarize` (uses `gpt-4o-transcribe-diarize`;
OpenAI shuts it down on 26 Feb 2027).

Both steps can be resumed: run the same command again after a stop.

---

## 6. Upload (optional)

```bash
python dataset/podcast_pipeline.py upload                          # → HelaAI/srilankan-tamil-speech
python dataset/podcast_pipeline.py upload --repo yourname/dataset  # another repo
```

The dataset is always created **private**, and the upload refuses to run if the repo is public.
Transcripts are included if they exist.

---

## 7. Output files

```
work/
├── state.sqlite                  progress (sources, clips, approvals)
├── pipeline.log                  log of every run
├── channel_review.csv            channels waiting for your y/n
├── raw/                          temporary downloads
└── processed/
    ├── clips/<source_id>/*.flac  the dataset clips (16 kHz mono)
    ├── sources/<source_id>.flac  whole recordings (for diarization)
    ├── metadata.jsonl            one line per clip
    ├── diarization/<source_id>.json
    ├── transcripts/<source_id>/<clip_id>.json
    └── transcripts.jsonl
```

Main columns in `metadata.jsonl`: `file_name`, `start`, `end`, `duration`, `snr_db`, `language`
(`tamil` / `tamil_english`), `tamil_prob`, `english_prob`, `music_prob`, `source_url`, `channel`.

---

## 8. Tuning

> **The language check is currently disabled.** Sources are hand-picked Tamil + English videos, so
> clips are not checked by Whisper. Every kept clip is labelled `tamil_english`, and `tamil_prob` and
> `english_prob` are empty. The Whisper model is not loaded. To turn the check back on, uncomment the
> blocks marked `LANGUAGE CHECK DISABLED` in `dataset/podcast_pipeline.py`. The `min_tamil*` settings
> below only apply when the check is on.

The thresholds are in `Config` at the top of `dataset/podcast_pipeline.py`:

| Setting | Default | Effect |
|---|---|---|
| `min_clip`, `max_clip` | 10, 15 s | Clip length |
| `min_snr_db` | 15 | Higher means cleaner audio but fewer clips |
| `max_music` | 0.60 | Lower drops more clips with background music |
| `min_tamil` | 0.50 | p(Tamil) needed to label a clip Tamil |
| `min_tamil_english` | 0.80 | p(Tamil) + p(English) needed for weaker code-switched clips |
| `mixed_english` | 0.20 | p(English) above this marks a Tamil clip as code-switched |
| `batch` | 64 | GPU batch. It halves automatically if the GPU runs out of memory |

The language thresholds were set for Whisper large-v3. **large-v3-turbo is a little less sure on some
Tamil clips**. In tests, a couple of real Tamil clips scored p(ta) ≈ 0.4–0.5 with p(ta)+p(en) ≈ 0.7,
and were dropped. If too many good clips are dropped, lower `min_tamil_english` to about 0.65.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `No CUDA GPU available` | Run in WSL with the venv active. Check `nvidia-smi` and `torch.cuda.is_available()` |
| `HF_TOKEN is not set in .env` | Create `.env` in the project root (section 2.3) |
| `Could not load pyannote/...` | Accept the model terms on its Hugging Face page, and check the token has gated-repo read access |
| `No module named 'yt_dlp'` | The environment is not active: `source ~/venvs/gpt_transcriber/bin/activate` |
| YouTube downloads fail or ask you to sign in | `pip install -U yt-dlp deno`. YouTube changes often. Lower `--downloads` |
| `no pending sources from trusted Sri Lankan channels` | Add sources to `sources.yaml`, or approve channels (section 4, step 1) |
| GPU out of memory | It recovers by itself (smaller batch). To force it, set `batch` lower in `Config` |
| Laptop too slow or hot | `--downloads 3 --decoders 3 --writers 6` |
| `Another pipeline is already running in …` | Only one run per `--work` folder. Wait for it, or use a different `--work` |

---

## Project files

| File | Purpose |
|---|---|
| `dataset/podcast_pipeline.py` | Download, cut, filter and save clips. Also `status` and `upload` |
| `dataset/transcribe.py` | Diarization and transcription |
| `dataset/sources.yaml` | What to download and what to skip |
| `convert_whisper_pt.py` | Converts OpenAI `large-v3-turbo.pt` into `models/whisper-large-v3-turbo/` |
| `requirements.txt` | Python packages (install CUDA PyTorch first) |
| `.env.example` | Template for `.env` |
