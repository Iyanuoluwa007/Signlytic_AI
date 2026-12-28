# Signlytic AI

**Bidirectional British Sign Language Translation System**

Signlytic AI translates between British Sign Language (BSL) and English using deep learning, large language models, and multi-modal output. The system supports two directions of translation: BSL video to English text and speech, and English speech or text to BSL glosses with animated signing output.

**Website:** [signlytic-ai-website.vercel.app](https://signlytic-ai-website.vercel.app)
&nbsp;|&nbsp;
**Interactive Demo:** [signlytic-ai-website.vercel.app/demo](https://signlytic-ai-website.vercel.app/demo)

[![Sponsor](https://img.shields.io/github/sponsors/Iyanuoluwa007?label=Sponsor&logo=GitHub&color=ea4aaa)](https://github.com/sponsors/Iyanuoluwa007)

## See it sign

![The 3D avatar and the 2D skeleton signing "Do you take the bus to work?", then "No" and "Yes", with the English above and each BSL sign named below](docs/media/signlytic_2d_3d_demo.gif)

The 3D avatar (left) and the 2D skeleton (right) signing "Do you take the bus to
work?", then "No." and "Yes.". The English is shown above, and each BSL sign is
named below as it is signed. [Watch the MP4](docs/media/signlytic_2d_3d_demo.mp4)
for full quality, or try your own sentence in the
[interactive demo](https://signlytic-ai-website.vercel.app/demo).

## Contributing

Contributions are welcome, and you do not need an NVIDIA GPU or any paid API
key: a mock inference mode runs the whole interface on any laptop.

- **Start here:** [CONTRIBUTING.md](CONTRIBUTING.md) covers setup, tests and how
  pull requests are reviewed.
- **Pick an issue:** [good first issues](https://github.com/Iyanuoluwa007/Signlytic_AI/issues?q=is%3Aopen+label%3A%22good+first+issue%22),
  or see the [roadmap](ROADMAP.md).
- **BSL users and accessibility specialists:** your feedback on the signing is
  the most valuable contribution of all. Use the
  [BSL signing feedback form](https://github.com/Iyanuoluwa007/Signlytic_AI/issues/new?template=bsl_signing_feedback.yml)
  or the [Google Form](https://forms.gle/oTy7Bi414fuThFc1A).
- **Questions and ideas:** [Discussions](https://github.com/Iyanuoluwa007/Signlytic_AI/discussions).

All the source code is here. The desktop app and Chrome extension are released
from [Signlytic-Overlay](https://github.com/Iyanuoluwa007/Signlytic-Overlay/releases).
Everyone taking part agrees to the [Code of Conduct](CODE_OF_CONDUCT.md).

---

## System Overview

| Direction | Input | Output |
|-----------|-------|--------|
| BSL to English | BSL video / BSL glosses | English text + speech (Coqui XTTS v2) |
| English to BSL | English speech / text | BSL glosses + signing animation (2D skeleton and 3D avatar) |

---

## Key Results

| Model | Language | Classes | Scored on | Top-1 | Top-5 |
|-------|----------|---------|-----------|-------|-------|
| **BSL-500** | **British** | **500** | **Validation split, best epoch** | **59.26%** | **89.04%** |
| Pose Recognition | ASL | 124 | Test split, 234 clips | 44.44% | 81.62% |
| Multi-Lingual | ASL+LSF | 478 | Validation split | 20.95% | 49.17% |
| SWIN Recognition (top 500) | British | 500 | Test split of held-out episodes, 126,629 clips | 2.64% | 9.53% |
| Dictionary self-retrieval (sanity check) | British | 5,203 | The dictionary videos themselves | 100% | 100% |

**How these were tested.**

- **BSL-500** (`scripts/train_bsl_fast.py`, checkpoint `models/bsl_recognition/best_model.pt`) is a transformer classifier over Video-Swin features released with BOBSL. It uses the 500 most frequent signs, with automatic mouthing-based labels at confidence 0.7 or higher. Sign clips were shuffled and split 80/10/10, so validation clips come from the same episodes and signers as training clips. The reported figure is the best of 30 validation epochs (10,000 clips sampled per epoch), and the held-out 10% test split has not been scored. Treat it as an upper bound, not a measure of performance on unseen signers.
- **SWIN Recognition (top 500)** (`scripts/evaluate_top500.py`) is the only recognition result here scored on episodes the model never saw in training, because its split is by video. It is much lower than BSL-500, which is the gap you would expect between clips from seen and unseen episodes.
- **Dictionary self-retrieval** queries each of the 5,203 dictionary videos against a feature bank built from those same videos, so each query finds itself. It shows the retrieval pipeline works end to end. It is not an accuracy result.
- A 100-sign run of the same script was previously reported at 72.34% Top-1 and 95.03% Top-5. Its checkpoint was overwritten by the 500-sign run, so that figure can no longer be checked and has been removed from the table.
- The live recogniser is dictionary retrieval with stock Kinetics-400 Video-Swin weights (`src/inference/bsl_dict_recognizer.py`), not the BSL-500 model. Its accuracy on new recordings has not been measured. The browser extension and desktop app do not use video recognition.

### Gloss to English

Measured on 2026-11-30 with `scripts/benchmark_gloss_to_text.py` on the 120 sentences in `benchmarks/gloss_to_text_set.jsonl` (greetings, questions, time, negation, health, travel, work, family, everyday and complex sentences). The hosted model is the gloss-to-English step in `src/inference/gloss_to_text.py`; Cerebras gpt-oss-120b answered all 240 hosted calls, with no fallback to Groq. Every output is saved in `benchmarks/gloss_to_text_results.json`.

| Run | What goes in | ROUGE-L F1 | 95% interval | Exact match |
|-----|--------------|------------|--------------|-------------|
| Rule-based baseline | Hand-written glosses, offline converter | 0.636 | 0.600 to 0.673 | 5.0% |
| **Hosted model** | **Hand-written glosses** | **0.873** | **0.839 to 0.905** | **57.5%** |
| Round trip | English, through the extension's `gloss/converter.js`, then the hosted model | 0.897 | 0.867 to 0.924 | 59.2% |

ROUGE-L F1 comes from the `rouge-score` package with stemming, averaged over sentences; the interval is a bootstrap over sentences. Read these with three limits in mind:

- The glosses were written by the developer following the project's conventions (time first, question word last, NOT after the verb). They have not been checked by a fluent BSL user, so the hosted-model score is a measure on these glosses, not on real BSL.
- ROUGE-L counts shared words in order, so a correct paraphrase scores below 1 ("Please say it again" for "Again, please" scores 0.33), and a fluent sentence with the wrong meaning can still score well. The weakest outputs are in the results file and include real errors, for example ROAD CLOSE ACCIDENT came back as "There was a close road accident".
- The round trip scores higher partly because the extension's converter keeps English word order, which is easier to turn back into the original sentence.

The website's own `/api/glosses-to-english` route calls Groq with a shorter prompt and was not part of this run.

---

## Architecture

```
Direction 1: BSL to English
BSL Video --> Video-SWIN-T --> 768-dim features --> Cosine Retrieval (5,203 signs)
         --> BSL Glosses --> Cerebras gpt-oss-120b (Groq fallback) --> English Text
         --> Coqui XTTS v2 --> Speech Output

Direction 2: English to BSL
English Speech --> OpenAI Whisper (base) --> English Text
             --> Text-to-Gloss Engine --> BSL Glosses
             --> 2D Pose Animator --> Signing Animation (MP4)
```

---

## Technology Stack

| Component | Technology | Details |
|-----------|------------|---------|
| Sign Recognition | Video-SWIN-T | Retrieval on 5,203 pre-extracted 768-dim features |
| Speech Recognition | OpenAI Whisper | Base model, 16 kHz mono |
| Text-to-Speech | Coqui XTTS v2 | Voice cloning with speaker reference |
| Language Model | Cerebras gpt-oss-120b | Gloss-to-English, primary provider |
| Language Model Fallback | Groq gpt-oss-120b | Used when Cerebras errors or times out (openai/gpt-oss-120b) |
| Local LLM Fallback | FLAN-T5 Base | Offline text-to-gloss conversion |
| Signing Animation | 2D Pose Animator | Skeleton signing with MP4 export |
| Vocabulary | 11,573+ glosses | BSL-1K + BSLDict datasets |
| Frontend | Gradio | 1,425 lines, 27 functions, 4 tabs |
| Website | Next.js / Vercel | Interactive demo with native React |

---

## Recognition Pipeline

The system uses retrieval-based recognition rather than direct classification. Each of the 5,203 BSL dictionary videos is processed through Video-SWIN-T to produce a 768-dimensional feature vector. At inference time, a query video is compared against all stored features using cosine similarity, returning the top-k most similar signs with confidence scores.

The Video-SWIN-T weights are the stock Kinetics-400 weights, not fine-tuned on BSL. When the query is one of the dictionary videos, it finds itself, so it scores 100% Top-1; that is a pipeline check, not an accuracy result. Accuracy on new, user-recorded videos has not been measured yet.

---

## Apps

The research code below runs the full system locally, and needs a GPU. If you
just want BSL signing on your own screen, the apps do that without any of that
setup.

### Desktop app (Windows and macOS)

A floating signing avatar that signs whatever your computer is saying, in any
application, not only in a browser.

**[Download for Windows](https://github.com/Iyanuoluwa007/Signlytic-Overlay/releases/download/desktop-v0.3.12/Signlytic.AI.Setup.0.3.12.exe)**
&nbsp;|&nbsp;
**[Download for Mac](https://github.com/Iyanuoluwa007/Signlytic-Overlay/releases/download/desktop-v0.3.11/Signlytic.AI-0.3.11-universal.dmg)**
&nbsp;|&nbsp;
[release notes](https://github.com/Iyanuoluwa007/Signlytic-Overlay/releases/tag/desktop-v0.3.12)

The two platforms reach the same place by different routes. On Windows the app
reads the Live Captions window, so it needs Windows 11 22H2 or newer. On macOS
there is no equivalent window to read, so the app recognises speech itself, from
the microphone or from system audio, and feeds the same sentence assembler.
The Mac build needs macOS 13 or newer and is universal, so one file covers both
Apple silicon and Intel.

Neither build is code-signed, so both need talking past the operating system
once. Windows: **More info**, then **Run anyway**. macOS is stricter: the first
time, macOS will refuse to open it. Choose **Done**, then open **System
Settings**, **Privacy and Security**, scroll down to **Security**, choose **Open
Anyway** next to the message about Signlytic AI, and authenticate. On macOS 13
or 14 you can instead right-click the app and choose Open; on macOS 15 and later
that no longer works. macOS also asks for microphone and speech recognition
permission the first time captions start, and for screen recording if you pick
system audio, which is how it gates capturing what other apps play.

The two platforms are not on the same version. Windows is on 0.3.12, which
updates the Electron runtime with its security fixes, signs speech from Live
Captions that was missed before, and has the 3D avatar show the letters of words
that have no sign. The Mac is on 0.3.11, which carries every earlier 3D avatar
fix but not the 0.3.12 changes, because a Mac build has to be produced on a Mac.

See [signlytic-desktop/](signlytic-desktop/) for how the app is put together and
how to build it, and [docs/MACOS_NEXT_SESSION.md](docs/MACOS_NEXT_SESSION.md) for
what the Mac rebuild involves.

### Chrome extension

The same signing overlay, scoped to browser tabs, driven by captions on the page.
See [signlytic-extension/](signlytic-extension/).

**[Download](https://github.com/Iyanuoluwa007/Signlytic-Overlay/releases/download/v0.4.8/signlytic-extension.zip)**

Both apps are free, in beta, and released from the
[overlay repository](https://github.com/Iyanuoluwa007/Signlytic-Overlay) so their
version streams can move independently of the research code here.

---

## Getting Started

There are two ways to run Signlytic AI from source. Start with the first: it
works on any computer and takes a few minutes.

### Quick start on any computer

Needs git and Python 3.11 or newer. No NVIDIA GPU, no model files and no API
key.

```bash
git clone https://github.com/Iyanuoluwa007/Signlytic_AI.git
cd Signlytic_AI

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

SIGNLYTIC_MOCK_INFERENCE=1 python app_server.py
# Windows PowerShell: $env:SIGNLYTIC_MOCK_INFERENCE="1"; python app_server.py
```

Then open <http://localhost:8000>. A banner across the top says you are in mock
inference mode. English to BSL signing and typed glosses to English are real.
Everything that needs a GPU answers with a fixed, made-up result that is marked
as mock. The full list is in
[Set up a development copy](CONTRIBUTING.md#set-up-a-development-copy).

If Windows PowerShell refuses to run the activate script, use Command Prompt
and `.venv\Scripts\activate.bat` instead.

### Full system

Needs Python 3.12 (the version this is tested with; 3.11 should also work),
about 2 GB of disk for the packages, or about 6 GB with the CUDA build, and
[FFmpeg](https://ffmpeg.org/download.html) on your PATH for video and audio.

Start from the same clone and a new virtual environment. **On Windows with an
NVIDIA GPU, install the CUDA build of PyTorch first.** Plain `pip` gives
Windows a CPU-only PyTorch, and everything then runs on the CPU without saying
so. Pick the command for your system at
[pytorch.org](https://pytorch.org/get-started/locally/), for example:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Then, with or without a GPU:

```bash
pip install -r requirements.txt
python app_server.py
```

Open <http://localhost:8000>. `python app_server.py` is the main application:
a dashboard in the browser, and the same server the hosted demo runs.
`python app.py` starts the older Gradio interface on <http://127.0.0.1:7860>
instead.

What works depends on what the machine has:

| Feature | Needs |
|---------|-------|
| English text to BSL glosses and signing | Nothing more. Signs not held locally are fetched from the website. |
| BSL glosses to fluent English | `CEREBRAS_API_KEY` or `GROQ_API_KEY` (below). Without either, the glosses are joined as they are. |
| BSL video and webcam recognition | An NVIDIA GPU, and the sign dictionary features (see below) |
| Speech to BSL (Whisper) | An NVIDIA GPU is recommended |
| Spoken English voice (Coqui XTTS) | An NVIDIA GPU is recommended, and a reference voice recording at `data/processed/voice_training.wav` |

**The sign dictionary data and trained models are not in this repository.**
They are derived from datasets licensed for research only (see
[Datasets](#datasets)), so a fresh clone cannot recognise BSL from video. The
server still starts without them and reports what is missing at
<http://localhost:8000/api/health>. The files it looks for are listed under
[Data and Models](#data-and-models).

### Environment variables

```
CEREBRAS_API_KEY=<your-cerebras-api-key>
GROQ_API_KEY=<your-groq-api-key>
```

Cerebras is the primary gloss-to-English provider and Groq is the fallback,
used when Cerebras errors or times out. Either key on its own is enough: with
only `GROQ_API_KEY` set, Groq serves every request; with only
`CEREBRAS_API_KEY` set, a Cerebras failure falls through to the rule-based
converter, whose output is noticeably plainer. With neither set, the server
still runs and returns the glosses joined as plain words.

### Run the tests

The tests need no GPU, no network and no API keys.

```bash
pip install -r requirements-dev.txt
pytest tests/ -q                    # the server in mock mode, and gloss to English
npm test --prefix signlytic-desktop # caption sentence assembly (Node.js 20 or newer)
```

The same checks run on every pull request. More in
[CONTRIBUTING.md](CONTRIBUTING.md#running-the-checks).

---

## Application Interface

The Gradio application provides four tabs:

**BSL to English**: Upload a BSL video, record via webcam, or type BSL glosses. The system produces English text with optional speech output. Video recognition and live camera translation require local GPU.

**English to BSL**: Record audio or type English text. The system produces BSL glosses with word coverage metrics and animated signing preview. Speech input requires Whisper (GPU). Pose animation requires local GPU with 2D Pose Animator.

**Help & Accessibility**: Usage guides for BSL users and hearing users. All outputs include visible text. Nothing relies solely on audio. The interface supports keyboard navigation.

**About & System**: Architecture details, model comparison, and performance metrics.

---

## Data and Models

| Resource | Location |
|----------|----------|
| BSL Dict Videos | `data/videos/bsl_signs/` (5,203 MP4 files) |
| Pre-extracted Features | `data/bsl_dict_features/` (5,203 .npy files) |
| Feature Index | `data/bsl_dict_features/index.json` |
| Retrieval Model | `models/bsl_dict_recognition/retrieval_model.pt` (16 MB) |
| BOBSL SWIN Features | `data/processed/features/bobsl/v1.4/` |
| BSLDict Vocabulary | `data/bsldict/bsldict/bsldict_v1.pkl` |

---

## Project Structure

```
bsl_translation_project/
  app.py                          # Gradio application (1,425 lines)
  src/
    inference/
      bsl_dict_recognizer.py      # SWIN-based video recognizer
      speech_to_bsl.py            # Whisper ASR, TextToGloss, GlossToText, CoquiTTS
      pose_sign_renderer.py       # 2D skeleton signing animation
  scripts/
    extract_bsl_dict_features.py  # SWIN feature extraction
    evaluate_with_subtitles.py    # Evaluation with video output
    train_bsl_fast.py             # BSL training (subsampling + cache)
    train_multilingual.py         # ASL + French LSF training
  data/
    bsl_dict_features/            # Pre-extracted 768-dim features
    videos/bsl_signs/             # 5,203 BSL dictionary videos
  models/
    bsl_dict_recognition/         # Retrieval model
    bsl_recognition/              # Classification models
    pose_recognition/             # Pose-based models
  signlytic-ai-website/           # Next.js website source
    app/
      page.tsx                    # Landing page
      demo/page.tsx               # Interactive demo page
      layout.tsx                  # Root layout with analytics
      globals.css                 # Global styles
  signlytic-desktop/              # Electron desktop app, Windows and macOS
    main/captions/
      caption-stream.js           # Picks a caption source per platform
      live-captions.ps1           # PowerShell sidecar reading Live Captions
      mac/caption-source.swift    # Speech recognition, mic or system audio
    renderer/                     # Signing avatar and app UI
  signlytic-extension/            # Chrome extension, same overlay in a tab
    overlay/avatar3d.js           # 3D avatar, the shared source of truth
```

---

## Accessibility

What we aim for, the known gaps and how to report a problem are in
[ACCESSIBILITY.md](ACCESSIBILITY.md). Today the interface has:

- All outputs presented as visible text
- Keyboard navigation with ARIA landmarks
- High-contrast colours (navy #1E3A5F, teal #0E7C6B on white #F4F5F7)
- Plain-English labels and BSL word order notes
- Focus states with 2px teal outlines
- Skip navigation link
- Accessibility statement and help documentation in-app

---

## Datasets

- **BSLDict**: 5,203 isolated BSL sign videos with gloss labels
- **BSL-1K**: ~1,000 BSL sign classes with automatic annotations from broadcast subtitles (BOBSL)
- **WLASL**: ASL dataset used for cross-language experiments
- **INCLUDE**: French LSF dataset used for multi-lingual experiments

---

## Limitations

- Performs isolated sign recognition; continuous signing from natural sequences is not yet supported
- 2D Pose Animator produces simplified skeleton animations without facial expressions and non-manual markers
- Requires GPU hardware for video recognition, speech processing, and animation
- Rule-based text-to-gloss covers ~80 words; complex sentences need a hosted LLM key
- The 100% dictionary figure is self-retrieval; accuracy on new user videos has not been measured

---

## Planned Improvements

The full picture, tied to the open issues, is in [ROADMAP.md](ROADMAP.md).

Three earlier entries here have since shipped and have been removed rather than
left standing: 3D character animation alongside the 2D skeleton, live camera
translation, and the Chrome extension. What is still open:

- Continuous sign language recognition from natural signing sequences
- User testing with BSL communities
- Expanded rule-based vocabulary
- Code-signing and notarising the desktop builds, so neither platform asks the
  user to override its own warning
- Reading the macOS Live Captions window, so the Mac app can work from system
  captions the way the Windows one does

---

## Support this project

Signlytic AI is built and maintained by one person, in the open, and given away
free. There is no company behind it and no funding.

If it is useful to you, or you would like the parts that are still missing to
arrive sooner, you can sponsor the work:

**[github.com/sponsors/Iyanuoluwa007](https://github.com/sponsors/Iyanuoluwa007)**

Sponsorship goes toward the things that cost money rather than time: hosting the
demo so it is available on any device, the language model usage behind live
translation, and the sign data storage. Beyond that it buys time to work on
continuous recognition, wider vocabulary coverage, and testing with BSL users,
which is the part this most needs.

Not in a position to sponsor? These help just as much:

- Use it, and tell me where it fails. Real usage from BSL users is worth more
  than money to a project like this.
- Star the repository, so it reaches people who might benefit.
- Share it with anyone teaching, learning or using BSL.
- Contribute vocabulary corrections, or report signs that render badly.

---

## Feedback

If you explore the project and have suggestions or comments, feedback is welcome:

**Google Form:** [https://forms.gle/oTy7Bi414fuThFc1A](https://forms.gle/oTy7Bi414fuThFc1A)

Feedback from researchers, engineers, and BSL community members is especially appreciated.

---

## Author

**Oke Iyanuoluwa Enoch**
Independent Robotics & AI Systems Engineer

**LinkedIn:** [linkedin.com/in/iyanuoluwa-enoch-oke](https://www.linkedin.com/in/iyanuoluwa-enoch-oke/)
**Website:** [signlytic-ai-website.vercel.app](https://signlytic-ai-website.vercel.app)

---

## Third-party assets and licensing

The MIT licence below covers the code in this repository. It does **not**
cover third-party assets used while running or developing the project, which
remain under their own terms.

### 3D avatar models

The 3D avatar models are Mixamo characters and are **not licensed for
redistribution by this project**. They are used here for rendering and
research only, and are not offered for download, resale, or redistribution as
standalone assets. Anyone running this project should obtain their own models
from Mixamo under an Adobe account and accept Adobe's terms directly:
https://www.mixamo.com

If a model file appears anywhere in this repository or its history, that is
unintentional and not an offer to distribute it. Please open an issue and it
will be removed.

### Other third-party material

The same applies to any other third-party asset that may be present without
having been excluded: sign language video or pose data derived from
third-party corpora, pretrained model weights, fonts, icons, and audio. Each
remains the property of its owner and is subject to that owner's licence.
Their presence here is incidental to development and is not a grant of any
right to redistribute them.

Nothing in this repository is intended to distribute third-party assets. If
you believe something has been included that should not have been, please
open an issue and it will be taken down.

---

## Licence and attribution

Signlytic AI is released under the MIT Licence. See [LICENSE](LICENSE) for the
full text.

Copyright (c) 2025 Oke Iyanuoluwa Enoch.

You are free to use, modify and build on this work, commercially or otherwise.
The licence asks one thing in return, and it is not optional: **keep the
copyright notice and the licence text with any copy or substantial portion of
the software.** That notice is how the work stays credited to its author.

If you fork this project, publish something derived from it, or use it in a
product, paper or demo, please also credit it visibly and link back here:

> Built on [Signlytic AI](https://github.com/Iyanuoluwa007/Signlytic_AI) by
> Oke Iyanuoluwa Enoch.

Academic or written work can cite it as:

> Oke, I. E. (2025). *Signlytic AI: real-time English to British Sign Language
> translation*. https://github.com/Iyanuoluwa007/Signlytic_AI

MIT covers the source code in this repository only. It does not extend to the
third-party assets described above, which stay under their owners' terms.
