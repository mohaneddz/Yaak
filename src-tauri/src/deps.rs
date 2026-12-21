use serde::Serialize;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Serialize)]
pub struct DependencyItem {
    pub id: String,
    pub name: String,
    pub category: String,
    pub description: String,
    pub required: bool,
    pub recommended: bool,
    pub size_label: String,
    pub source_url: String,
    pub depends_on: Vec<String>,
    pub status: String, // "installed" | "missing" | "error"
    pub detail: String,
    pub installed_path: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DependenciesOverview {
    pub runtime_dir: String,
    pub backend_dir: String,
    pub data_dir: String,
    pub has_nvidia_gpu: bool,
    pub gpu_name: Option<String>,
    pub core_ready: bool,
    pub all_recommended_ready: bool,
    pub items: Vec<DependencyItem>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DepProgressEvent {
    pub id: String,
    pub phase: String, // "downloading" | "extracting" | "installing" | "verifying" | "done" | "error"
    pub percent: Option<f64>,
    pub message: String,
}

#[derive(Debug, Clone)]
pub struct RuntimePaths {
    pub runtime_dir: PathBuf,
    pub bin_dir: PathBuf,
    pub venv_dir: PathBuf,
    pub backend_dir: PathBuf,
    pub data_dir: PathBuf,
    pub export_dir: PathBuf,
}

fn new_hidden_cmd(program: &Path) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

fn new_hidden_cmd_str(program: &str) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

pub fn find_dev_repo_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var("VEIL_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("backend").join("veil").is_dir() {
            return Some(p);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("backend").join("veil").is_dir() && anc.join("src-tauri").is_dir() {
                return Some(anc.to_path_buf());
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("backend").join("veil").is_dir() && anc.join("src-tauri").is_dir() {
                return Some(anc.to_path_buf());
            }
        }
    }
    None
}

pub fn resolve_runtime_paths(app: Option<&AppHandle>) -> RuntimePaths {
    // Allow isolated clean-room testing via VEIL_RUNTIME_DIR
    if let Ok(custom_rt) = std::env::var("VEIL_RUNTIME_DIR") {
        let rt = PathBuf::from(custom_rt);
        let backend_dir = find_dev_repo_root()
            .map(|r| r.join("backend"))
            .or_else(|| {
                app.and_then(|a| a.path().resource_dir().ok())
                    .map(|r| r.join("backend"))
            })
            .unwrap_or_else(|| rt.join("backend"));
        return RuntimePaths {
            bin_dir: rt.join("bin"),
            venv_dir: rt.join("venv"),
            data_dir: rt.join("data"),
            export_dir: rt.join("exports"),
            runtime_dir: rt,
            backend_dir,
        };
    }

    // Check if running inside development repository with existing backend/.venv
    if let Some(root) = find_dev_repo_root() {
        let dev_venv = root.join("backend").join(".venv");
        if dev_venv.exists() {
            let local_app = std::env::var("LOCALAPPDATA")
                .map(PathBuf::from)
                .unwrap_or_else(|_| root.join("data"));
            let rt = local_app.join("Yaak").join("runtime");
            return RuntimePaths {
                bin_dir: rt.join("bin"),
                venv_dir: dev_venv,
                backend_dir: root.join("backend"),
                data_dir: std::env::var("VEIL_DATA_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| root.join("data")),
                export_dir: std::env::var("VEIL_EXPORT_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| root.join("exports")),
                runtime_dir: rt,
            };
        }
    }

    // Standalone installed Windows desktop mode (%LOCALAPPDATA%\Yaak)
    let base = std::env::var("LOCALAPPDATA")
        .map(|p| PathBuf::from(p).join("Yaak"))
        .unwrap_or_else(|_| PathBuf::from(".").join("YaakData"));

    let resource_backend = app
        .and_then(|a| a.path().resource_dir().ok())
        .map(|r| r.join("backend"))
        .filter(|p| p.join("veil").is_dir())
        .or_else(|| {
            std::env::current_exe()
                .ok()
                .and_then(|e| e.parent().map(|d| d.join("backend")))
                .filter(|p| p.join("veil").is_dir())
        })
        .or_else(|| find_dev_repo_root().map(|r| r.join("backend")))
        .unwrap_or_else(|| base.join("backend"));

    RuntimePaths {
        runtime_dir: base.join("runtime"),
        bin_dir: base.join("runtime").join("bin"),
        venv_dir: base.join("runtime").join("venv"),
        backend_dir: resource_backend,
        data_dir: std::env::var("VEIL_DATA_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| base.join("data")),
        export_dir: std::env::var("VEIL_EXPORT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| base.join("exports")),
    }
}

pub fn venv_python_path(paths: &RuntimePaths) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        paths.venv_dir.join("Scripts").join("python.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        paths.venv_dir.join("bin").join("python")
    }
}

pub fn build_augmented_path(paths: &RuntimePaths) -> String {
    let existing = std::env::var("PATH").unwrap_or_default();
    let bin = paths.bin_dir.to_string_lossy();
    if existing.is_empty() {
        bin.to_string()
    } else {
        format!("{bin};{existing}")
    }
}

fn find_exe_in_bin_or_path(paths: &RuntimePaths, exe_name: &str) -> Option<PathBuf> {
    let local = paths.bin_dir.join(exe_name);
    if local.exists() {
        return Some(local);
    }
    // Check standard uv location on Windows (%USERPROFILE%\.local\bin\uv.exe)
    if exe_name.eq_ignore_ascii_case("uv.exe") {
        if let Ok(home) = std::env::var("USERPROFILE") {
            let p = PathBuf::from(home).join(".local").join("bin").join("uv.exe");
            if p.exists() {
                return Some(p);
            }
        }
    }
    if let Ok(out) = new_hidden_cmd_str("where.exe").arg(exe_name).output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = s.lines().next() {
                let p = PathBuf::from(first.trim());
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }
    None
}

pub fn detect_nvidia_gpu() -> (bool, Option<String>) {
    let out = new_hidden_cmd_str("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader"])
        .output();
    if let Ok(o) = out {
        if o.status.success() {
            let txt = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if !txt.is_empty() {
                let first = txt.lines().next().unwrap_or(&txt).trim().to_string();
                return (true, Some(first));
            }
        }
    }
    (false, None)
}

fn run_python_probe(py: &Path, code: &str) -> Option<String> {
    if !py.exists() {
        return None;
    }
    let out = new_hidden_cmd(py)
        .args(["-c", code])
        .env("HF_HUB_OFFLINE", "1")
        .output()
        .ok()?;
    if out.status.success() {
        Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        None
    }
}

pub fn check_all_dependencies(app: Option<&AppHandle>) -> DependenciesOverview {
    let paths = resolve_runtime_paths(app);
    let (has_gpu, gpu_name) = detect_nvidia_gpu();
    let py = venv_python_path(&paths);
    let py_exists = py.exists();

    let mut items: Vec<DependencyItem> = Vec::new();

    // 1. uv
    let uv_path = find_exe_in_bin_or_path(&paths, "uv.exe");
    let uv_ver = uv_path.as_ref().and_then(|p| {
        new_hidden_cmd(p)
            .arg("--version")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    });
    items.push(DependencyItem {
        id: "uv".into(),
        name: "uv Package & Python Manager".into(),
        category: "Core Runtime".into(),
        description: "Fast standalone installer that manages Yaak's isolated Python 3.11 environment without modifying your system Python.".into(),
        required: true,
        recommended: true,
        size_label: "~18 MB".into(),
        source_url: "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip".into(),
        depends_on: vec![],
        status: if uv_ver.is_some() { "installed".into() } else { "missing".into() },
        detail: uv_ver.unwrap_or_else(|| "Not installed yet".into()),
        installed_path: uv_path.map(|p| p.to_string_lossy().to_string()),
    });

    // 2. Python 3.11 isolated venv
    let py_ver = if py_exists {
        new_hidden_cmd(&py)
            .arg("--version")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    } else {
        None
    };
    items.push(DependencyItem {
        id: "python_runtime".into(),
        name: "Isolated Python 3.11 Runtime".into(),
        category: "Core Runtime".into(),
        description: "Self-contained Python 3.11 virtual environment dedicated exclusively to Yaak's local inference backend.".into(),
        required: true,
        recommended: true,
        size_label: "~25 MB".into(),
        source_url: "Managed via uv (python-build-standalone 3.11)".into(),
        depends_on: vec!["uv".into()],
        status: if py_ver.is_some() { "installed".into() } else { "missing".into() },
        detail: py_ver.unwrap_or_else(|| "Isolated 3.11 environment not created".into()),
        installed_path: if py_exists { Some(py.to_string_lossy().to_string()) } else { None },
    });

    // 3. FFmpeg & FFprobe
    let ffmpeg_path = find_exe_in_bin_or_path(&paths, "ffmpeg.exe");
    let ffprobe_path = find_exe_in_bin_or_path(&paths, "ffprobe.exe");
    let ffmpeg_ok = ffmpeg_path.is_some() && ffprobe_path.is_some();
    let ffmpeg_ver = ffmpeg_path.as_ref().and_then(|p| {
        new_hidden_cmd(p)
            .arg("-version")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .next()
                    .map(|l| l.trim().to_string())
            })
    });
    items.push(DependencyItem {
        id: "ffmpeg".into(),
        name: "FFmpeg & FFprobe Media Engine".into(),
        category: "Core Media".into(),
        description: "Decodes MKV/MP4/HEVC video, extracts audio/subtitles, and renders non-destructive filtered exports (supports NVDEC GPU decode).".into(),
        required: true,
        recommended: true,
        size_label: "~95 MB".into(),
        source_url: "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip".into(),
        depends_on: vec![],
        status: if ffmpeg_ok { "installed".into() } else { "missing".into() },
        detail: ffmpeg_ver.unwrap_or_else(|| "ffmpeg.exe & ffprobe.exe not installed".into()),
        installed_path: ffmpeg_path.map(|p| p.to_string_lossy().to_string()),
    });

    // Single ultra-fast (<0.3s) Python metadata probe (never loads heavy CUDA DLLs!)
    let probe_script = r#"
import json, importlib.util, importlib.metadata, os
from pathlib import Path
res = {}
def has_mods(mods):
    for m in mods:
        if importlib.util.find_spec(m) is None:
            return False
    return True

res["backend_core"] = has_mods(["fastapi", "uvicorn", "pydantic", "cv2", "numpy", "PIL", "scipy", "pysubs2", "scenedetect", "psutil"])
res["nudenet"] = has_mods(["nudenet", "onnxruntime"])
torch_ok = has_mods(["torch", "torchvision"])
res["pytorch"] = torch_ok
res["pytorch_detail"] = "Not installed"
if torch_ok:
    try:
        tver = importlib.metadata.version("torch")
        res["pytorch_detail"] = f"PyTorch {tver} ({'CUDA GPU' if '+cu' in tver else 'CPU'})"
    except Exception:
        res["pytorch_detail"] = "PyTorch installed"

# Check PyTorch Hub cache for SSDLite & KeypointRCNN weights
hub_dir = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch")) / "hub" / "checkpoints"
has_ssd = hub_dir.exists() and any("ssdlite320" in p.name for p in hub_dir.glob("*.pth"))
has_kp = hub_dir.exists() and any("keypointrcnn" in p.name for p in hub_dir.glob("*.pth"))
res["person_pose_models"] = bool(torch_ok and has_ssd and has_kp)
res["person_pose_detail"] = "SSDLite320 + KeypointRCNN cached" if res["person_pose_models"] else (
    f"Cached: SSDLite={'yes' if has_ssd else 'no'}, Pose={'yes' if has_kp else 'no'}"
)

# Check HuggingFace cache for MobileCLIP2, Faster-Whisper, and AudioSet AST
hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
has_clip_pkg = has_mods(["open_clip", "timm"])
has_clip_w = hf_hub.exists() and any("mobileclip" in p.name.lower() for p in hf_hub.glob("models--*"))
res["semantic_clip"] = bool(has_clip_pkg and has_clip_w)
res["semantic_clip_detail"] = "open_clip + MobileCLIP2-S0 cached" if res["semantic_clip"] else (
    "Weights not cached yet" if has_clip_pkg else "open_clip package not installed"
)

has_wh_pkg = has_mods(["faster_whisper"])
has_wh_w = hf_hub.exists() and any("faster-whisper-base" in p.name.lower() for p in hf_hub.glob("models--*"))
res["whisper_profanity"] = bool(has_wh_pkg and has_wh_w)
res["whisper_detail"] = "Faster-Whisper base (EN/FR/AR/Darija) cached" if res["whisper_profanity"] else (
    "Model weights not cached yet" if has_wh_pkg else "faster-whisper package not installed"
)

has_tr_pkg = has_mods(["transformers", "safetensors"])
has_ast_w = hf_hub.exists() and any("ast-finetuned-audioset" in p.name.lower() for p in hf_hub.glob("models--*"))
res["nonverbal_audio"] = bool(has_tr_pkg and has_ast_w)
res["nonverbal_detail"] = "AudioSet-527 AST cached" if res["nonverbal_audio"] else (
    "AST weights not cached yet" if has_tr_pkg else "transformers package not installed"
)
print(json.dumps(res))
"#;

    let probed: serde_json::Value = run_python_probe(&py, probe_script)
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| serde_json::json!({}));

    let flag = |k: &str| probed.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
    let txt = |k: &str, def: &str| {
        probed
            .get(k)
            .and_then(|v| v.as_str())
            .unwrap_or(def)
            .to_string()
    };

    // 4. Backend Core
    items.push(DependencyItem {
        id: "backend_core".into(),
        name: "Yaak Core Server & Video Packages".into(),
        category: "Core Backend".into(),
        description: "FastAPI, Uvicorn, OpenCV, NumPy, SciPy, Pillow, PySubs2, PySceneDetect, and psutil for local API, tracking, subtitles, and rendering.".into(),
        required: true,
        recommended: true,
        size_label: "~85 MB".into(),
        source_url: "https://pypi.org (via uv pip)".into(),
        depends_on: vec!["uv".into(), "python_runtime".into()],
        status: if flag("backend_core") { "installed".into() } else { "missing".into() },
        detail: if flag("backend_core") {
            "FastAPI, OpenCV, SciPy, PySubs2, PySceneDetect ready".into()
        } else {
            "Core Python server packages not installed".into()
        },
        installed_path: if flag("backend_core") { Some(paths.venv_dir.to_string_lossy().to_string()) } else { None },
    });

    // 5. NudeNet 320n + ONNX Runtime
    items.push(DependencyItem {
        id: "nudenet".into(),
        name: "NudeNet 320n Visual Detector & ONNX Runtime".into(),
        category: "AI Visual".into(),
        description: "Primary local anatomical & revealing-clothing visual detector with bundled 320n.onnx weights (MIT license).".into(),
        required: true,
        recommended: true,
        size_label: "~35 MB".into(),
        source_url: "https://pypi.org/project/nudenet/".into(),
        depends_on: vec!["uv".into(), "python_runtime".into()],
        status: if flag("nudenet") { "installed".into() } else { "missing".into() },
        detail: if flag("nudenet") {
            "NudeNet 320n + ONNX Runtime ready".into()
        } else {
            "Visual anatomical detector not installed".into()
        },
        installed_path: None,
    });

    // 6. PyTorch & TorchVision (Auto CUDA / CPU)
    items.push(DependencyItem {
        id: "pytorch".into(),
        name: if has_gpu {
            "PyTorch & TorchVision (NVIDIA CUDA 12.1)".into()
        } else {
            "PyTorch & TorchVision (CPU Engine)".into()
        },
        category: "AI Compute".into(),
        description: "Deep-learning runtime powering whole-person tracking, pose fallback, semantic scene classification, and non-verbal audio analysis.".into(),
        required: false,
        recommended: true,
        size_label: if has_gpu { "~2.4 GB (GPU)".into() } else { "~210 MB (CPU)".into() },
        source_url: if has_gpu {
            "https://download.pytorch.org/whl/cu121".into()
        } else {
            "https://download.pytorch.org/whl/cpu".into()
        },
        depends_on: vec!["uv".into(), "python_runtime".into()],
        status: if flag("pytorch") { "installed".into() } else { "missing".into() },
        detail: txt("pytorch_detail", "Not installed"),
        installed_path: None,
    });

    // 7. Person Tracker & Pose Fallback Weights
    items.push(DependencyItem {
        id: "person_pose_models".into(),
        name: "Person Tracker & Pose Fallback Weights".into(),
        category: "AI Tracking".into(),
        description: "SSDLite320 MobileNetV3 (whole-person BoT-SORT tracking) + KeypointRCNN ResNet50-FPN (side/rear/cropped viewpoint propagation).".into(),
        required: false,
        recommended: true,
        size_label: "~240 MB".into(),
        source_url: "https://download.pytorch.org/models/".into(),
        depends_on: vec!["pytorch".into()],
        status: if flag("person_pose_models") { "installed".into() } else { "missing".into() },
        detail: txt("person_pose_detail", "Weights not downloaded yet"),
        installed_path: None,
    });

    // 8. Semantic Scene Classifier (MobileCLIP2-S0)
    items.push(DependencyItem {
        id: "semantic_clip".into(),
        name: "Semantic Scene Classifier (Apple MobileCLIP2-S0)".into(),
        category: "AI Scene".into(),
        description: "Detects kissing, suggestive scenes, and scene context while suppressing sports, medical, and ordinary conversation false positives.".into(),
        required: false,
        recommended: true,
        size_label: "~180 MB".into(),
        source_url: "https://huggingface.co/apple/MobileCLIP2-S0".into(),
        depends_on: vec!["pytorch".into()],
        status: if flag("semantic_clip") { "installed".into() } else { "missing".into() },
        detail: txt("semantic_clip_detail", "Not installed"),
        installed_path: None,
    });

    // 9. Faster-Whisper Multilingual Profanity
    items.push(DependencyItem {
        id: "whisper_profanity".into(),
        name: "Multilingual Speech Profanity (Faster-Whisper Base)".into(),
        category: "AI Audio".into(),
        description: "Detects spoken profanity with word-level timestamps across English, French, Modern Standard Arabic, and Algerian Darija without subtitles.".into(),
        required: false,
        recommended: true,
        size_label: "~160 MB".into(),
        source_url: "https://huggingface.co/Systran/faster-whisper-base".into(),
        depends_on: vec!["uv".into(), "python_runtime".into()],
        status: if flag("whisper_profanity") { "installed".into() } else { "missing".into() },
        detail: txt("whisper_detail", "Not installed"),
        installed_path: None,
    });

    // 10. Non-Verbal Audio Classifier (AudioSet AST)
    items.push(DependencyItem {
        id: "nonverbal_audio".into(),
        name: "Non-Verbal Audio Classifier (AudioSet-527 AST)".into(),
        category: "AI Audio".into(),
        description: "Detects inappropriate non-verbal vocalizations while distinguishing them from exercise, crying, singing, and sighs.".into(),
        required: false,
        recommended: false,
        size_label: "~350 MB".into(),
        source_url: "https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593".into(),
        depends_on: vec!["pytorch".into()],
        status: if flag("nonverbal_audio") { "installed".into() } else { "missing".into() },
        detail: txt("nonverbal_detail", "Not installed"),
        installed_path: None,
    });

    let core_ready = items.iter().filter(|i| i.required).all(|i| i.status == "installed");
    let all_recommended_ready = items.iter().filter(|i| i.recommended).all(|i| i.status == "installed");

    DependenciesOverview {
        runtime_dir: paths.runtime_dir.to_string_lossy().to_string(),
        backend_dir: paths.backend_dir.to_string_lossy().to_string(),
        data_dir: paths.data_dir.to_string_lossy().to_string(),
        has_nvidia_gpu: has_gpu,
        gpu_name,
        core_ready,
        all_recommended_ready,
        items,
    }
}

fn emit_progress(app: Option<&AppHandle>, id: &str, phase: &str, percent: Option<f64>, message: impl Into<String>) {
    if let Some(a) = app {
        let _ = a.emit(
            "veil://dep-progress",
            DepProgressEvent {
                id: id.to_string(),
                phase: phase.to_string(),
                percent,
                message: message.into(),
            },
        );
    }
}

fn download_file_with_progress(
    app: Option<&AppHandle>,
    dep_id: &str,
    urls: &[&str],
    dest_path: &Path,
) -> Result<(), String> {
    if let Some(parent) = dest_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating dir: {e}"))?;
    }
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(600))
        .user_agent("Yaak-Desktop/1.0.0")
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut last_err = String::from("No download URLs supplied");
    for &url in urls {
        emit_progress(app, dep_id, "downloading", Some(0.0), format!("Connecting to {url}…"));
        let resp = match client.get(url).send() {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                last_err = format!("HTTP {} from {url}", r.status());
                continue;
            }
            Err(e) => {
                last_err = format!("Network error from {url}: {e}");
                continue;
            }
        };

        let total = resp.content_length();
        let mut reader = resp;
        let tmp_path = dest_path.with_extension("part");
        let mut out = File::create(&tmp_path).map_err(|e| format!("File create failed: {e}"))?;
        let mut buf = [0u8; 65536];
        let mut downloaded: u64 = 0;
        let mut last_emit = Instant::now();

        loop {
            let n = reader.read(&mut buf).map_err(|e| format!("Download read error: {e}"))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n]).map_err(|e| format!("Disk write error: {e}"))?;
            downloaded += n as u64;
            if last_emit.elapsed() >= Duration::from_millis(180) {
                let pct = total.map(|t| (downloaded as f64 / t.max(1) as f64) * 100.0);
                let mb_done = downloaded as f64 / (1024.0 * 1024.0);
                let msg = match total {
                    Some(t) => format!("Downloaded {:.1} / {:.1} MB", mb_done, t as f64 / (1024.0 * 1024.0)),
                    None => format!("Downloaded {:.1} MB…", mb_done),
                };
                emit_progress(app, dep_id, "downloading", pct, msg);
                last_emit = Instant::now();
            }
        }
        out.flush().map_err(|e| format!("Flush error: {e}"))?;
        drop(out);
        let _ = fs::remove_file(dest_path);
        fs::rename(&tmp_path, dest_path).map_err(|e| format!("Rename failed: {e}"))?;
        emit_progress(app, dep_id, "downloading", Some(100.0), "Download complete");
        return Ok(());
    }
    Err(last_err)
}

fn extract_named_exes_from_zip(zip_path: &Path, targets: &[&str], out_dir: &Path) -> Result<Vec<PathBuf>, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("Failed creating bin dir: {e}"))?;
    let file = File::open(zip_path).map_err(|e| format!("Open zip failed: {e}"))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("Invalid zip archive: {e}"))?;
    let mut extracted = Vec::new();

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| format!("Zip entry error: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let name_only = Path::new(entry.name())
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        if targets.iter().any(|t| t.eq_ignore_ascii_case(&name_only)) {
            let dest = out_dir.join(&name_only);
            let mut out = File::create(&dest).map_err(|e| format!("Create {name_only} failed: {e}"))?;
            std::io::copy(&mut entry, &mut out).map_err(|e| format!("Extract {name_only} failed: {e}"))?;
            extracted.push(dest);
        }
    }
    if extracted.len() < targets.len() {
        return Err(format!(
            "Archive did not contain all expected binaries ({:?})",
            targets
        ));
    }
    Ok(extracted)
}

fn run_command_streaming(
    app: Option<&AppHandle>,
    dep_id: &str,
    phase: &str,
    program: &Path,
    args: &[&str],
    extra_envs: &[(&str, String)],
) -> Result<(), String> {
    let mut cmd = new_hidden_cmd(program);
    cmd.args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in extra_envs {
        cmd.env(k, v);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed launching {}: {e}", program.display()))?;

    let stderr = child.stderr.take();
    let stdout = child.stdout.take();
    let mut tail_lines: Vec<String> = Vec::new();

    if let Some(se) = stderr {
        let reader = BufReader::new(se);
        for line in reader.lines().map_while(Result::ok) {
            let trimmed = line.trim().to_string();
            if !trimmed.is_empty() {
                emit_progress(app, dep_id, phase, None, trimmed.clone());
                tail_lines.push(trimmed);
                if tail_lines.len() > 12 {
                    tail_lines.remove(0);
                }
            }
        }
    }
    if let Some(so) = stdout {
        let reader = BufReader::new(so);
        for line in reader.lines().map_while(Result::ok) {
            let trimmed = line.trim().to_string();
            if !trimmed.is_empty() {
                emit_progress(app, dep_id, phase, None, trimmed.clone());
                tail_lines.push(trimmed);
                if tail_lines.len() > 12 {
                    tail_lines.remove(0);
                }
            }
        }
    }

    let status = child.wait().map_err(|e| format!("Process wait error: {e}"))?;
    if !status.success() {
        return Err(format!(
            "Command failed (exit {:?}): {}",
            status.code(),
            tail_lines.join(" | ")
        ));
    }
    Ok(())
}

pub fn install_single_dependency(app: Option<&AppHandle>, dep_id: &str) -> Result<DependenciesOverview, String> {
    let paths = resolve_runtime_paths(app);
    fs::create_dir_all(&paths.runtime_dir).map_err(|e| format!("Runtime dir error: {e}"))?;
    fs::create_dir_all(&paths.bin_dir).map_err(|e| format!("Bin dir error: {e}"))?;
    let tmp_dir = paths.runtime_dir.join("downloads");
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("Downloads dir error: {e}"))?;

    let path_env = ("PATH", build_augmented_path(&paths));
    let tls_env = ("UV_NATIVE_TLS", "true".to_string());

    match dep_id {
        "uv" => {
            let zip_dst = tmp_dir.join("uv-win64.zip");
            download_file_with_progress(
                app,
                dep_id,
                &["https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"],
                &zip_dst,
            )?;
            emit_progress(app, dep_id, "extracting", Some(90.0), "Extracting uv.exe…");
            extract_named_exes_from_zip(&zip_dst, &["uv.exe"], &paths.bin_dir)?;
            let _ = fs::remove_file(&zip_dst);
            emit_progress(app, dep_id, "done", Some(100.0), "uv installed successfully");
        }
        "python_runtime" => {
            let uv = find_exe_in_bin_or_path(&paths, "uv.exe")
                .ok_or_else(|| "Install 'uv' first before creating Python 3.11 runtime".to_string())?;
            emit_progress(app, dep_id, "installing", Some(20.0), "Installing standalone Python 3.11…");
            run_command_streaming(app, dep_id, "installing", &uv, &["python", "install", "3.11"], &[path_env.clone(), tls_env.clone()])?;
            emit_progress(app, dep_id, "installing", Some(65.0), "Creating isolated virtual environment…");
            let venv_str = paths.venv_dir.to_string_lossy().to_string();
            run_command_streaming(
                app,
                dep_id,
                "installing",
                &uv,
                &["venv", "--python", "3.11", "--clear", &venv_str],
                &[path_env, tls_env],
            )?;
            emit_progress(app, dep_id, "done", Some(100.0), "Isolated Python 3.11 ready");
        }
        "ffmpeg" => {
            let zip_dst = tmp_dir.join("ffmpeg-win64.zip");
            download_file_with_progress(
                app,
                dep_id,
                &[
                    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
                    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
                ],
                &zip_dst,
            )?;
            emit_progress(app, dep_id, "extracting", Some(90.0), "Extracting ffmpeg.exe & ffprobe.exe…");
            extract_named_exes_from_zip(&zip_dst, &["ffmpeg.exe", "ffprobe.exe"], &paths.bin_dir)?;
            let _ = fs::remove_file(&zip_dst);
            emit_progress(app, dep_id, "done", Some(100.0), "FFmpeg & FFprobe installed");
        }
        "backend_core" => {
            let uv = find_exe_in_bin_or_path(&paths, "uv.exe").ok_or("Install 'uv' first")?;
            let py = venv_python_path(&paths);
            if !py.exists() {
                return Err("Install 'Isolated Python 3.11 Runtime' first".into());
            }
            let py_s = py.to_string_lossy().to_string();
            emit_progress(app, dep_id, "installing", None, "Installing FastAPI, OpenCV, SciPy, PySubs2, PySceneDetect…");
            run_command_streaming(
                app,
                dep_id,
                "installing",
                &uv,
                &[
                    "pip",
                    "install",
                    "--python",
                    &py_s,
                    "fastapi>=0.115.0",
                    "uvicorn[standard]>=0.30.0",
                    "pydantic>=2.9.0",
                    "python-multipart>=0.0.12",
                    "opencv-python-headless>=4.10.0",
                    "numpy>=1.26.0,<3.0",
                    "pillow>=10.4.0",
                    "scipy>=1.13.0",
                    "pysubs2>=1.7.3",
                    "scenedetect>=0.6.4",
                    "psutil>=6.0.0",
                ],
                &[path_env, tls_env],
            )?;
            emit_progress(app, dep_id, "done", Some(100.0), "Core backend packages ready");
        }
        "nudenet" => {
            let uv = find_exe_in_bin_or_path(&paths, "uv.exe").ok_or("Install 'uv' first")?;
            let py = venv_python_path(&paths);
            if !py.exists() {
                return Err("Install 'Isolated Python 3.11 Runtime' first".into());
            }
            let py_s = py.to_string_lossy().to_string();
            emit_progress(app, dep_id, "installing", None, "Installing NudeNet 320n + ONNX Runtime…");
            run_command_streaming(
                app,
                dep_id,
                "installing",
                &uv,
                &["pip", "install", "--python", &py_s, "nudenet>=3.4.2", "onnxruntime>=1.19.0"],
                &[path_env, tls_env],
            )?;
            emit_progress(app, dep_id, "done", Some(100.0), "NudeNet 320n installed");
        }
        "pytorch" => {
            let uv = find_exe_in_bin_or_path(&paths, "uv.exe").ok_or("Install 'uv' first")?;
            let py = venv_python_path(&paths);
            if !py.exists() {
                return Err("Install 'Isolated Python 3.11 Runtime' first".into());
            }
            let py_s = py.to_string_lossy().to_string();
            let (has_gpu, _) = detect_nvidia_gpu();
            let idx = if has_gpu {
                "https://download.pytorch.org/whl/cu121"
            } else {
                "https://download.pytorch.org/whl/cpu"
            };
            emit_progress(
                app,
                dep_id,
                "installing",
                None,
                if has_gpu {
                    "Installing PyTorch 2.5.1 + TorchVision (NVIDIA CUDA 12.1)…"
                } else {
                    "Installing PyTorch 2.5.1 + TorchVision (CPU)…"
                },
            );
            run_command_streaming(
                app,
                dep_id,
                "installing",
                &uv,
                &[
                    "pip",
                    "install",
                    "--python",
                    &py_s,
                    "torch==2.5.1",
                    "torchvision==0.20.1",
                    "--index-url",
                    idx,
                ],
                &[path_env, tls_env],
            )?;
            emit_progress(app, dep_id, "done", Some(100.0), "PyTorch & TorchVision installed");
        }
        "person_pose_models" => {
            let py = venv_python_path(&paths);
            if !py.exists() {
                return Err("Install Python & PyTorch first".into());
            }
            emit_progress(app, dep_id, "downloading", None, "Downloading SSDLite320 & KeypointRCNN pose weights…");
            let script = r#"
import torchvision.models.detection as d
print("Downloading SSDLite320 MobileNetV3 person tracker...", flush=True)
d.ssdlite320_mobilenet_v3_large(weights=d.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT)
print("Downloading KeypointRCNN ResNet50-FPN pose fallback...", flush=True)
d.keypointrcnn_resnet50_fpn(weights=d.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT)
print("Person & pose weights cached successfully.", flush=True)
"#;
            run_command_streaming(app, dep_id, "downloading", &py, &["-c", script], &[path_env])?;
            emit_progress(app, dep_id, "done", Some(100.0), "Person tracker & pose weights cached");
        }
        "semantic_clip" => {
            let uv = find_exe_in_bin_or_path(&paths, "uv.exe").ok_or("Install 'uv' first")?;
            let py = venv_python_path(&paths);
            if !py.exists() {
                return Err("Install Python & PyTorch first".into());
            }
            let py_s = py.to_string_lossy().to_string();
            emit_progress(app, dep_id, "installing", None, "Installing open-clip-torch & timm…");
            run_command_streaming(
                app,
                dep_id,
                "installing",
                &uv,
                &["pip", "install", "--python", &py_s, "open-clip-torch>=2.29.0", "timm>=1.0.0", "huggingface_hub>=0.25.0"],
                &[path_env.clone(), tls_env.clone()],
            )?;
            emit_progress(app, dep_id, "downloading", None, "Caching Apple MobileCLIP2-S0 (dfndr2b) weights…");
            let script = r#"
import open_clip
print("Downloading MobileCLIP2-S0 dfndr2b weights...", flush=True)
open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained="dfndr2b")
print("MobileCLIP2-S0 cached successfully.", flush=True)
"#;
            run_command_streaming(app, dep_id, "downloading", &py, &["-c", script], &[path_env])?;
            emit_progress(app, dep_id, "done", Some(100.0), "MobileCLIP2-S0 scene classifier ready");
        }
        "whisper_profanity" => {
            let uv = find_exe_in_bin_or_path(&paths, "uv.exe").ok_or("Install 'uv' first")?;
            let py = venv_python_path(&paths);
            if !py.exists() {
                return Err("Install Python 3.11 first".into());
            }
            let py_s = py.to_string_lossy().to_string();
            emit_progress(app, dep_id, "installing", None, "Installing faster-whisper…");
            run_command_streaming(
                app,
                dep_id,
                "installing",
                &uv,
                &["pip", "install", "--python", &py_s, "faster-whisper>=1.0.3"],
                &[path_env.clone(), tls_env.clone()],
            )?;
            emit_progress(app, dep_id, "downloading", None, "Caching Faster-Whisper Base multilingual weights…");
            let script = r#"
from faster_whisper import WhisperModel
print("Downloading Systran/faster-whisper-base...", flush=True)
WhisperModel("base", device="cpu", compute_type="int8")
print("Faster-Whisper Base cached successfully.", flush=True)
"#;
            run_command_streaming(app, dep_id, "downloading", &py, &["-c", script], &[path_env])?;
            emit_progress(app, dep_id, "done", Some(100.0), "Faster-Whisper profanity engine ready");
        }
        "nonverbal_audio" => {
            let uv = find_exe_in_bin_or_path(&paths, "uv.exe").ok_or("Install 'uv' first")?;
            let py = venv_python_path(&paths);
            if !py.exists() {
                return Err("Install Python & PyTorch first".into());
            }
            let py_s = py.to_string_lossy().to_string();
            emit_progress(app, dep_id, "installing", None, "Installing transformers & safetensors…");
            run_command_streaming(
                app,
                dep_id,
                "installing",
                &uv,
                &["pip", "install", "--python", &py_s, "transformers>=4.45.0", "safetensors>=0.4.5"],
                &[path_env.clone(), tls_env.clone()],
            )?;
            emit_progress(app, dep_id, "downloading", None, "Caching AudioSet-527 AST weights…");
            let script = r#"
from transformers import ASTFeatureExtractor, ASTForAudioClassification
repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
print(f"Downloading {repo}...", flush=True)
ASTFeatureExtractor.from_pretrained(repo)
ASTForAudioClassification.from_pretrained(repo)
print("AudioSet AST cached successfully.", flush=True)
"#;
            run_command_streaming(app, dep_id, "downloading", &py, &["-c", script], &[path_env])?;
            emit_progress(app, dep_id, "done", Some(100.0), "Non-verbal audio classifier ready");
        }
        other => return Err(format!("Unknown dependency id: {other}")),
    }

    Ok(check_all_dependencies(app))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dependency_catalog_has_all_10_items_and_valid_graph() {
        let ov = check_all_dependencies(None);
        assert_eq!(ov.items.len(), 10, "Expected exactly 10 itemized dependencies");
        let ids: std::collections::HashSet<&str> = ov.items.iter().map(|i| i.id.as_str()).collect();
        for item in &ov.items {
            assert!(!item.name.is_empty());
            assert!(!item.description.is_empty());
            assert!(!item.size_label.is_empty());
            assert!(!item.source_url.is_empty());
            for dep in &item.depends_on {
                assert!(ids.contains(dep.as_str()), "Missing prerequisite id {dep}");
            }
        }
        assert!(ids.contains("uv"));
        assert!(ids.contains("python_runtime"));
        assert!(ids.contains("ffmpeg"));
        assert!(ids.contains("backend_core"));
        assert!(ids.contains("nudenet"));
        assert!(ids.contains("pytorch"));
        assert!(ids.contains("person_pose_models"));
        assert!(ids.contains("semantic_clip"));
        assert!(ids.contains("whisper_profanity"));
        assert!(ids.contains("nonverbal_audio"));
    }

    #[test]
    #[ignore]
    fn test_clean_room_remote_core_bootstrap() {
        let tmp = std::env::temp_dir().join("veil_cleanroom_test_v100");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("create cleanroom dir");
        std::env::set_var("VEIL_RUNTIME_DIR", &tmp);

        // Verify cleanroom starts with core_ready = false
        let initial = check_all_dependencies(None);
        assert!(!initial.core_ready, "Cleanroom must not have core ready initially");

        // Download & install all 5 Core Required items 100% remotely one by one!
        for dep_id in ["uv", "python_runtime", "ffmpeg", "backend_core", "nudenet"] {
            println!("=== Clean-room installing: {dep_id} ===");
            let res = install_single_dependency(None, dep_id)
                .unwrap_or_else(|e| panic!("Clean-room install failed for {dep_id}: {e}"));
            let item = res.items.iter().find(|i| i.id == dep_id).unwrap();
            println!("  -> {dep_id}: status={} detail={}", item.status, item.detail);
            assert_eq!(item.status, "installed", "{dep_id} should be installed after remote install");
        }

        let after = check_all_dependencies(None);
        assert!(after.core_ready, "Cleanroom core_ready must be true after all 5 core installs");

        // Verify the isolated Python venv can import veil.main & create the FastAPI app!
        let paths = resolve_runtime_paths(None);
        let py = venv_python_path(&paths);
        let out = new_hidden_cmd(&py)
            .args(["-c", "import sys; sys.path.insert(0, r'D:\\Programming\\Desktop\\Tauri\\Personal\\Veil\\backend'); from veil.main import create_app; app = create_app(); print('CLEANROOM_FASTAPI_OK', app.version)"])
            .env("PATH", build_augmented_path(&paths))
            .env("VEIL_DATA_DIR", tmp.join("data").to_string_lossy().to_string())
            .output()
            .expect("run cleanroom import test");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        println!("CLEANROOM IMPORT STDOUT: {stdout}");
        assert!(out.status.success(), "Cleanroom backend import failed: {stderr}");
        assert!(stdout.contains("CLEANROOM_FASTAPI_OK 1.0.0"));

        std::env::remove_var("VEIL_RUNTIME_DIR");
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore]
    fn test_clean_room_venv_and_backend_boot() {
        // Verifies uv-managed isolated Python 3.11 + backend_core + nudenet + zip extractor
        let tmp = std::env::temp_dir().join("veil_cleanroom_venv_v100");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("create cleanroom dir");
        std::env::set_var("VEIL_RUNTIME_DIR", &tmp);

        // Verify zip extraction helper works end-to-end
        let zip_file = tmp.join("sample.zip");
        {
            let f = File::create(&zip_file).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("nested/bin/fake_ffmpeg.exe", opts).unwrap();
            zw.write_all(b"MZ_TEST_BINARY").unwrap();
            zw.finish().unwrap();
        }
        let ex = extract_named_exes_from_zip(&zip_file, &["fake_ffmpeg.exe"], &tmp.join("bin")).unwrap();
        assert_eq!(ex.len(), 1);
        assert!(tmp.join("bin").join("fake_ffmpeg.exe").exists());

        // Install python_runtime + backend_core + nudenet into brand-new cleanroom venv!
        for dep_id in ["python_runtime", "backend_core", "nudenet"] {
            println!("=== Clean-room installing: {dep_id} ===");
            let res = install_single_dependency(None, dep_id)
                .unwrap_or_else(|e| panic!("Clean-room install failed for {dep_id}: {e}"));
            let item = res.items.iter().find(|i| i.id == dep_id).unwrap();
            println!("  -> {dep_id}: status={} detail={}", item.status, item.detail);
            assert_eq!(item.status, "installed");
        }

        let paths = resolve_runtime_paths(None);
        let py = venv_python_path(&paths);
        let out = new_hidden_cmd(&py)
            .args(["-c", "import sys; sys.path.insert(0, r'D:\\Programming\\Desktop\\Tauri\\Personal\\Veil\\backend'); from veil.main import create_app; app = create_app(); print('CLEANROOM_FASTAPI_OK', app.version)"])
            .env("PATH", build_augmented_path(&paths))
            .env("VEIL_DATA_DIR", tmp.join("data").to_string_lossy().to_string())
            .output()
            .expect("run cleanroom import test");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        println!("CLEANROOM IMPORT STDOUT: {stdout}");
        assert!(out.status.success(), "Cleanroom backend import failed: {stderr}");
        assert!(stdout.contains("CLEANROOM_FASTAPI_OK 1.0.0"));

        std::env::remove_var("VEIL_RUNTIME_DIR");
        let _ = fs::remove_dir_all(&tmp);
    }
}
