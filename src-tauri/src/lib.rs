mod deps;

use deps::{
    build_augmented_path, check_all_dependencies, install_single_dependency, resolve_runtime_paths,
    venv_python_path, DependenciesOverview,
};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager, RunEvent};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

const DEFAULT_PORT: u16 = 8765;

struct BackendProcess(Mutex<Option<Child>>);
struct ActivePort(Mutex<u16>);

fn check_veil_health(port: u16) -> bool {
    let addr = format!("127.0.0.1:{port}");
    let Ok(parsed) = addr.parse() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&parsed, Duration::from_millis(250)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(350)));
    let req = format!(
        "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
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

fn spawn_local_backend(app: Option<&AppHandle>) -> (u16, Option<Child>) {
    // 1. Reuse existing healthy Veil backend (prevents duplicate backend instances)
    if check_veil_health(DEFAULT_PORT) {
        return (DEFAULT_PORT, None);
    }

    // 2. Pick DEFAULT_PORT if free, else pick next available port (handles port conflicts)
    let port = if is_port_free(DEFAULT_PORT) {
        DEFAULT_PORT
    } else {
        (8766..8799)
            .find(|&p| is_port_free(p))
            .unwrap_or(DEFAULT_PORT)
    };

    let paths = resolve_runtime_paths(app);
    let python = venv_python_path(&paths);
    if !python.exists() || !paths.backend_dir.join("veil").is_dir() {
        // Dependencies not installed yet — UI will show the Setup & Dependencies wizard!
        return (port, None);
    }

    let _ = std::fs::create_dir_all(&paths.data_dir);
    let _ = std::fs::create_dir_all(&paths.export_dir);

    let Some(backend_str) = paths.backend_dir.to_str() else {
        return (port, None);
    };

    let mut cmd = Command::new(&python);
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
    .env("VEIL_DATA_DIR", paths.data_dir.to_string_lossy().to_string())
    .env("VEIL_EXPORT_DIR", paths.export_dir.to_string_lossy().to_string())
    .env("PATH", build_augmented_path(&paths))
    .current_dir(&paths.backend_dir);

    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let Ok(child) = cmd.spawn() else {
        return (port, None);
    };

    // Wait up to 12 seconds for /api/health to report 200 OK
    let deadline = Instant::now() + Duration::from_secs(12);
    while Instant::now() < deadline {
        if check_veil_health(port) {
            break;
        }
        thread::sleep(Duration::from_millis(150));
    }

    (port, Some(child))
}

#[tauri::command]
async fn get_dependencies_status(app: AppHandle) -> Result<DependenciesOverview, String> {
    tauri::async_runtime::spawn_blocking(move || check_all_dependencies(Some(&app)))
        .await
        .map_err(|e| format!("Dependency probe failed: {e}"))
}

#[tauri::command]
async fn install_dependency(app: AppHandle, id: String) -> Result<DependenciesOverview, String> {
    tauri::async_runtime::spawn_blocking(move || install_single_dependency(Some(&app), &id))
        .await
        .map_err(|e| format!("Install task panicked: {e}"))?
}

#[tauri::command]
async fn install_dependencies_batch(
    app: AppHandle,
    ids: Vec<String>,
) -> Result<DependenciesOverview, String> {
    tauri::async_runtime::spawn_blocking(move || {
        for id in ids {
            let overview = check_all_dependencies(Some(&app));
            if overview
                .items
                .iter()
                .any(|i| i.id == id && i.status == "installed")
            {
                continue;
            }
            install_single_dependency(Some(&app), &id)?;
        }
        Ok(check_all_dependencies(Some(&app)))
    })
    .await
    .map_err(|e| format!("Batch install panicked: {e}"))?
}

#[tauri::command]
async fn start_or_restart_backend(app: AppHandle) -> Result<u16, String> {
    tauri::async_runtime::spawn_blocking(move || {
        // Kill any previous spawned child first
        if let Some(state) = app.try_state::<BackendProcess>() {
            if let Ok(mut guard) = state.0.lock() {
                if let Some(mut child) = guard.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
        let (port, child) = spawn_local_backend(Some(&app));
        if let Some(state) = app.try_state::<BackendProcess>() {
            if let Ok(mut guard) = state.0.lock() {
                *guard = child;
            }
        }
        if let Some(pstate) = app.try_state::<ActivePort>() {
            if let Ok(mut pg) = pstate.0.lock() {
                *pg = port;
            }
        }
        if let Some(win) = app.get_webview_window("main") {
            let _ = win.eval(&format!(
                "window.__VEIL_API_ORIGIN__ = 'http://127.0.0.1:{port}';"
            ));
        }
        if check_veil_health(port) {
            Ok(port)
        } else {
            Err("Backend did not respond on /api/health — ensure Core dependencies are installed".into())
        }
    })
    .await
    .map_err(|e| format!("Backend restart panicked: {e}"))?
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            get_dependencies_status,
            install_dependency,
            install_dependencies_batch,
            start_or_restart_backend,
        ])
        .setup(|app| {
            // Spawn local backend asynchronously so the desktop window appears immediately (<300ms)
            let handle = app.handle().clone();
            app.manage(BackendProcess(Mutex::new(None)));
            app.manage(ActivePort(Mutex::new(DEFAULT_PORT)));
            thread::spawn(move || {
                let (port, child) = spawn_local_backend(Some(&handle));
                if let Some(state) = handle.try_state::<BackendProcess>() {
                    if let Ok(mut guard) = state.0.lock() {
                        *guard = child;
                    }
                }
                if let Some(pstate) = handle.try_state::<ActivePort>() {
                    if let Ok(mut pg) = pstate.0.lock() {
                        *pg = port;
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
