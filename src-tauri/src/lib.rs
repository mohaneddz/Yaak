use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

const DEFAULT_PORT: u16 = 8765;

struct BackendProcess(Mutex<Option<Child>>);

fn check_veil_health(port: u16) -> bool {
    let addr = format!("127.0.0.1:{port}");
    let Ok(parsed) = addr.parse() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&parsed, Duration::from_millis(250)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(350)));
    let req = format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 512];
    let n = stream.read(&mut buf).unwrap_or(0);
    let text = String::from_utf8_lossy(&buf[..n]);
    text.contains("200 OK") && text.contains("\"local_only\":true")
}

fn is_port_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

fn find_project_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var("VEIL_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("backend").is_dir() {
            return Some(p);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("backend").join("veil").is_dir() {
                return Some(anc.to_path_buf());
            }
        }
    }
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

fn spawn_local_backend() -> (u16, Option<Child>) {
    // 1. Reuse existing healthy Veil backend (prevents duplicate backend instances)
    if check_veil_health(DEFAULT_PORT) {
        return (DEFAULT_PORT, None);
    }

    // 2. Pick DEFAULT_PORT if free, else pick next available port (handles port conflicts)
    let port = if is_port_free(DEFAULT_PORT) {
        DEFAULT_PORT
    } else {
        (8766..8799).find(|&p| is_port_free(p)).unwrap_or(DEFAULT_PORT)
    };

    let Some(root) = find_project_root() else {
        return (port, None);
    };
    let python = resolve_python_executable(&root);
    let backend_dir = root.join("backend");
    let Some(backend_str) = backend_dir.to_str() else {
        return (port, None);
    };

    let mut cmd = Command::new(python);
    cmd.args([
        "-m",
        "uvicorn",
        "veil.main:app",
        "--app-dir",
        backend_str,
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
    ])
    .env("VEIL_PORT", port.to_string())
    .current_dir(&root);

    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let Ok(child) = cmd.spawn() else {
        return (port, None);
    };

    // Wait up to 10 seconds for /api/health to report 200 OK
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if check_veil_health(port) {
            break;
        }
        thread::sleep(Duration::from_millis(150));
    }

    (port, Some(child))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            // Spawn local backend asynchronously so the desktop window appears immediately (<300ms)
            let handle = app.handle().clone();
            app.manage(BackendProcess(Mutex::new(None)));
            thread::spawn(move || {
                let (port, child) = spawn_local_backend();
                if let Some(state) = handle.try_state::<BackendProcess>() {
                    if let Ok(mut guard) = state.0.lock() {
                        *guard = child;
                    }
                }
                if port != DEFAULT_PORT {
                    if let Some(win) = handle.get_webview_window("main") {
                        let _ = win.eval(&format!(
                            "window.__VEIL_API_ORIGIN__ = 'http://127.0.0.1:{port}';"
                        ));
                    }
                }
            });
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
