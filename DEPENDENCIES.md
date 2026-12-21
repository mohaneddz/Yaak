# Yaak v1.0.0 — Complete Dependency Manifest & Remote Self-Installer

**Yaak** *(formerly codenamed Veil)* is distributed as a lightweight native Windows desktop installer (`Yaak_1.0.0_x64-setup.exe`) and standalone executable (`yaak.exe`). **End users do not need Python, FFmpeg, CUDA toolkits, or AI weights preinstalled.**

On first launch, Yaak detects missing components and opens the **First-Run Local Setup** screen (also accessible anytime under **Settings → Dependencies & Remote Installer**). Every dependency below can be downloaded **one by one** or in a single batch directly onto the user's PC under `%LOCALAPPDATA%\Yaak\runtime\`, without modifying system Python or system `PATH`.

---

## Itemized Dependency List (10 Components)

| # | ID | Dependency | Category | Tier | Approx. Size | License | Remote Source |
|---|---|---|---|---|---:|---|---|
| 01 | `uv` | **uv Package & Python Manager** | Core Runtime | Required | `~18 MB` | MIT / Apache-2.0 | `github.com/astral-sh/uv` (`uv-x86_64-pc-windows-msvc.zip`) |
| 02 | `python_runtime` | **Isolated Python 3.11 Runtime** | Core Runtime | Required | `~25 MB` | PSF-2.0 | Managed via `uv python install 3.11` (`python-build-standalone`) |
| 03 | `ffmpeg` | **FFmpeg & FFprobe Media Engine** | Core Media | Required | `~95 MB` | GPL / LGPL | `github.com/BtbN/FFmpeg-Builds` (`ffmpeg-master-latest-win64-gpl.zip`, fallback: `gyan.dev`) |
| 04 | `backend_core` | **Yaak Core Server & Video Packages** (`fastapi`, `uvicorn[standard]`, `pydantic`, `python-multipart`, `opencv-python-headless`, `numpy`, `pillow`, `scipy`, `pysubs2`, `scenedetect`, `psutil`) | Core Backend | Required | `~85 MB` | MIT / BSD / Apache-2.0 | PyPI (via `uv pip`) |
| 05 | `nudenet` | **NudeNet 320n Visual Detector & ONNX Runtime** (`nudenet>=3.4.2`, `onnxruntime>=1.19.0`, bundled `320n.onnx`) | AI Visual | Required | `~35 MB` | MIT | PyPI (`nudenet` + `onnxruntime`) |
| 06 | `pytorch` | **PyTorch 2.5.1 & TorchVision 0.20.1** (auto-detects NVIDIA GPU via `nvidia-smi` for CUDA 12.1, else CPU wheel) | AI Compute | Recommended | `~2.4 GB` (GPU) / `~210 MB` (CPU) | BSD-3-Clause | `download.pytorch.org/whl/cu121` or `/whl/cpu` |
| 07 | `person_pose_models` | **Person Tracker & Pose Fallback Weights** (`SSDLite320 MobileNetV3` + `KeypointRCNN ResNet50-FPN`) | AI Tracking | Recommended | `~240 MB` | BSD-3-Clause | `download.pytorch.org/models/` |
| 08 | `semantic_clip` | **Semantic Scene Classifier** (`open-clip-torch`, `timm`, Apple `MobileCLIP2-S0 dfndr2b` weights) | AI Scene | Recommended | `~180 MB` | MIT / Apple Sample Code | PyPI + `huggingface.co/apple/MobileCLIP2-S0` |
| 09 | `whisper_profanity` | **Multilingual Speech Profanity** (`faster-whisper` + `Systran/faster-whisper-base` INT8 weights for EN / FR / MSA / Algerian Darija) | AI Audio | Recommended | `~160 MB` | MIT | PyPI + `huggingface.co/Systran/faster-whisper-base` |
| 10 | `nonverbal_audio` | **Non-Verbal Audio Classifier** (`transformers`, `safetensors` + `MIT/ast-finetuned-audioset-10-10-0.4593` weights) | AI Audio | Optional | `~350 MB` | Apache-2.0 / BSD | PyPI + `huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593` |

---

## Install Tiers & Offline Privacy Guarantees
- **Core Required (`01`–`05`, ~258 MB total):** Enough to launch Yaak, import MKV/MP4/HEVC media, run NudeNet 320n anatomical detection + subtitle profanity filtering, preview, and export filtered video.
- **Recommended Full AI (`01`–`09`):** Adds persistent whole-person BoT-SORT tracking, pose-conditioned lateral/rear/cropped propagation, MobileCLIP2-S0 semantic context, and multilingual Faster-Whisper spoken profanity detection.
- **Complete Suite (`01`–`10`):** Adds AudioSet-527 non-verbal vocalization detection and audio-visual scene corroboration.
- **100% Local-First After Download:** Once cached, Faster-Whisper, AudioSet AST, MobileCLIP2-S0, NudeNet, SSDLite, and KeypointRCNN load with `local_files_only=True` / `HF_HUB_OFFLINE=1`—zero video frames or audio ever leave your computer.
