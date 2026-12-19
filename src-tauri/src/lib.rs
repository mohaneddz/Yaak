use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

const BACKEND_ADDR: &str = "127.0.0.1:8765";

struct BackendProcess(Mutex<Option<Child>>);

fn is_backend_listening() -> bool {
    TcpStream::connect_timeout(
        &BACKEND_ADDR.parse().expect("valid loopback addr"),
        Duration::from_millis(200),
    )
    .is_ok()
}

fn find_project_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var("VEIL_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("backend").is_dir() {
            return Some(p);
        }
    }

    // Check current working directory and ancestors
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("backend").join("veil").is_dir() {
                return Some(anc.to_path_buf());
            }
        }
    }

    // Check executable directory and ancestors (installed or target/release)
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("backend").join("veil").is_dir() {
                return Some(anc.to_path_buf());
            }
        }
    }

    None
}

fn resolve_python_executable(root: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    let venv_py = root.join("backend").join(".venv").join("Scripts").join("python.exe");
    #[cfg(not(target_os = "windows"))]
    let venv_py = root.join("backend").join(".venv").join("bin").join("python");

    if venv_py.exists() {
        venv_py
    } else {
        PathBuf::from("python")
    }
}

fn spawn_local_backend() -> Option<Child> {
    if is_backend_listening() {
        return None;
    }

    let root = find_project_root()?;
    let python = resolve_python_executable(&root);
    let backend_dir = root.join("backend");

    let mut cmd = Command::new(python);
    cmd.args([
        "-m",
        "uvicorn",
        "veil.main:app",
        "--app-dir",
        backend_dir.to_str()?,
        "--host",
        "127.0.0.1",
        "--port",
        "8765",
    ])
    .current_dir(&root);

    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let child = cmd.spawn().ok()?;

    // Wait up to 8 seconds for loopback backend to become ready
    let deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < deadline {
        if is_backend_listening() {
            break;
        }
        thread::sleep(Duration::from_millis(150));
    }

    Some(child)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .setup(|app| {
            let child = spawn_local_backend();
            app.manage(BackendProcess(Mutex::new(child)));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Veil Tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = app_handle.try_state::<BackendProcess>() {
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(mut child) = guard.take() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
            }
        }
    });
}
