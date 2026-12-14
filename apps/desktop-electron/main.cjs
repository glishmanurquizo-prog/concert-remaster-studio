"use strict";

const crypto = require("crypto");
const fs = require("fs");
const http = require("http");
const net = require("net");
const os = require("os");
const path = require("path");
const { spawn, spawnSync } = require("child_process");
const { app, BrowserWindow, ipcMain, Menu, shell } = require("electron");

const LOOPBACK_HOST = "127.0.0.1";
const PREFERRED_PORT = 8765;
const HEALTH_TIMEOUT_MS = 30_000;
const READY_MARKER = "CRS_BACKEND_BIND ";
const DEFAULT_FALLBACK_PROJECT_ROOT = "C:\\Proyectos\\concert-remaster-studio";

const TITLEBAR_THEMES = {
  dark: {
    overlay: { color: "#090D16", symbolColor: "#CBD5E1", height: 38 },
    background: "#090D16",
  },
  light: {
    overlay: { color: "#E8EFF8", symbolColor: "#1E293B", height: 38 },
    background: "#E8EFF8",
  },
};

const SECRET_PATTERNS = [
  /ak-[A-Za-z0-9_-]{8,}/g,
  /as-[A-Za-z0-9_-]{8,}/g,
  /hf_[A-Za-z0-9_-]{8,}/g,
  /rpa_[A-Za-z0-9_-]{8,}/g,
  /ya29\.[A-Za-z0-9._-]{8,}/g,
  /([?&]token=)[^&\s]+/gi,
];

let mainWindow = null;
let backendProc = null;
let backendPort = null;
let sessionToken = "";
let activeLogPath = "";
let isQuitting = false;
let startupStarted = false;

function redactSecrets(text) {
  let clean = String(text || "");
  for (const rx of SECRET_PATTERNS) {
    clean = clean.replace(rx, (match, prefix) => (prefix ? `${prefix}[REDACTED]` : "[REDACTED]"));
  }
  return clean;
}

function getAppDataDir() {
  const localAppData = process.env.LOCALAPPDATA;
  if (localAppData) {
    return path.join(localAppData, "ConcertRemasterStudio");
  }
  return path.join(os.homedir(), ".local", "share", "ConcertRemasterStudio");
}

function appendDesktopLog(line) {
  if (!activeLogPath) return;
  try {
    fs.mkdirSync(path.dirname(activeLogPath), { recursive: true });
    const ts = new Date().toISOString();
    fs.appendFileSync(activeLogPath, `[${ts}] [DESKTOP] ${redactSecrets(line)}\n`, "utf8");
  } catch {
    // Ignore disk logging failures
  }
}

function isValidProjectRoot(candidate) {
  if (!candidate || typeof candidate !== "string") return false;
  const resolved = path.resolve(candidate);
  const pyPath = path.join(resolved, ".venv", "Scripts", "python.exe");
  const backendMod = path.join(resolved, "apps", "api", "desktop_backend.py");
  return fs.existsSync(pyPath) && fs.existsSync(backendMod);
}

function readRuntimeConfigFile(filePath) {
  try {
    if (!fs.existsSync(filePath)) return null;
    const parsed = JSON.parse(fs.readFileSync(filePath, "utf8"));
    if (parsed && typeof parsed.projectRoot === "string" && parsed.projectRoot.trim()) {
      return parsed.projectRoot.trim();
    }
  } catch {
    // Ignore invalid JSON
  }
  return null;
}

function resolveProjectRoot() {
  const candidates = [];

  if (process.env.CRS_PROJECT_ROOT) {
    candidates.push(process.env.CRS_PROJECT_ROOT.trim());
  }

  if (process.resourcesPath) {
    const fromResources = readRuntimeConfigFile(
      path.join(process.resourcesPath, "studio_runtime_path.json")
    );
    if (fromResources) candidates.push(fromResources);
  }

  const fromLocalBuild = readRuntimeConfigFile(
    path.join(__dirname, "build", "studio_runtime_path.json")
  );
  if (fromLocalBuild) candidates.push(fromLocalBuild);

  // Relative walk upwards from __dirname (dev mode inside apps/desktop-electron)
  let walk = __dirname;
  for (let i = 0; i < 6; i += 1) {
    candidates.push(walk);
    const parent = path.dirname(walk);
    if (parent === walk) break;
    walk = parent;
  }

  candidates.push(DEFAULT_FALLBACK_PROJECT_ROOT);

  const seen = new Set();
  for (const cand of candidates) {
    const norm = path.resolve(cand);
    if (seen.has(norm)) continue;
    seen.add(norm);
    if (isValidProjectRoot(norm)) {
      return norm;
    }
  }
  return null;
}

function findBinaryInPath(names) {
  const pathEnv = process.env.PATH || "";
  const dirs = pathEnv.split(path.delimiter).filter(Boolean);
  for (const dir of dirs) {
    for (const name of names) {
      const full = path.join(dir, name);
      try {
        if (fs.existsSync(full) && fs.statSync(full).isFile()) {
          return full;
        }
      } catch {
        // continue
      }
    }
  }
  return null;
}

function pickAvailablePort(preferred = PREFERRED_PORT) {
  return new Promise((resolve, reject) => {
    const tryBind = (portToTry, fallback) => {
      const srv = net.createServer();
      srv.unref();
      srv.once("error", () => {
        if (fallback) {
          tryBind(0, false);
        } else {
          reject(new Error(`No se pudo reservar puerto local en ${LOOPBACK_HOST}.`));
        }
      });
      srv.listen(portToTry, LOOPBACK_HOST, () => {
        const addr = srv.address();
        const chosen = typeof addr === "object" && addr ? addr.port : preferred;
        srv.close(() => resolve(chosen));
      });
    };
    tryBind(preferred, true);
  });
}

function probeHttpHealth(port, token) {
  return new Promise((resolve) => {
    const req = http.request(
      {
        hostname: LOOPBACK_HOST,
        port,
        path: "/api/health",
        method: "GET",
        headers: { "X-Studio-Session": token },
        timeout: 1200,
      },
      (res) => {
        let body = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => {
          body += chunk;
        });
        res.on("end", () => {
          if (res.statusCode !== 200) {
            resolve({ ok: false, status: res.statusCode, data: null });
            return;
          }
          try {
            const data = JSON.parse(body);
            resolve({ ok: data && data.status === "ok", status: 200, data });
          } catch {
            resolve({ ok: false, status: 200, data: null });
          }
        });
      }
    );
    req.on("timeout", () => {
      req.destroy();
      resolve({ ok: false, status: 0, data: null });
    });
    req.on("error", () => resolve({ ok: false, status: 0, data: null }));
    req.end();
  });
}

function probeWebSocketHandshake(port, token) {
  return new Promise((resolve) => {
    const key = crypto.randomBytes(16).toString("base64");
    const req = http.request({
      hostname: LOOPBACK_HOST,
      port,
      path: `/ws/studio?last_seq=0&token=${encodeURIComponent(token)}`,
      method: "GET",
      headers: {
        Connection: "Upgrade",
        Upgrade: "websocket",
        "Sec-WebSocket-Key": key,
        "Sec-WebSocket-Version": "13",
      },
      timeout: 2500,
    });
    req.on("upgrade", (_res, socket) => {
      socket.destroy();
      resolve(true);
    });
    req.on("response", (res) => {
      res.resume();
      resolve(false);
    });
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
    req.on("error", () => resolve(false));
    req.end();
  });
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function sendSplashUpdate(payload) {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send("studio:splash-update", payload);
  }
}

function sendSplashError(payload) {
  appendDesktopLog(`ERROR arranque [paso ${payload.stepIndex ?? "?"}]: ${payload.message}`);
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send("studio:splash-error", payload);
  }
}

function resolveIconPath() {
  const candidates = [
    process.resourcesPath ? path.join(process.resourcesPath, "icon.ico") : "",
    path.join(__dirname, "build", "icon.ico"),
  ].filter(Boolean);
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return undefined;
}

function isLocalStudioUrl(urlStr) {
  if (!backendPort) return false;
  try {
    const parsed = new URL(urlStr);
    return (
      (parsed.protocol === "http:" || parsed.protocol === "ws:") &&
      parsed.hostname === LOOPBACK_HOST &&
      Number(parsed.port) === Number(backendPort)
    );
  } catch {
    return false;
  }
}

function isAllowedNavigation(urlStr) {
  if (urlStr.startsWith("file://")) return true;
  return isLocalStudioUrl(urlStr);
}

function terminateBackendSync() {
  if (!backendProc) return;
  const proc = backendProc;
  backendProc = null;
  const pid = proc.pid;
  if (!pid) return;

  try {
    if (proc.exitCode === null && !proc.killed) {
      proc.kill("SIGTERM");
    }
  } catch {
    // ignore
  }

  if (process.platform === "win32") {
    try {
      spawnSync("taskkill", ["/PID", String(pid), "/T", "/F"], {
        windowsHide: true,
        stdio: "ignore",
        timeout: 4000,
      });
    } catch {
      // ignore
    }
  }
}

async function shutdownBackendGracefully() {
  if (!backendProc) return;
  const proc = backendProc;
  const pid = proc.pid;
  if (proc.exitCode !== null) {
    backendProc = null;
    return;
  }

  appendDesktopLog(`Deteniendo backend FastAPI ordenadamente (pid=${pid})...`);
  try {
    proc.kill("SIGTERM");
  } catch {
    // ignore
  }

  const exited = await new Promise((resolve) => {
    let settled = false;
    const done = (val) => {
      if (!settled) {
        settled = true;
        resolve(val);
      }
    };
    proc.once("exit", () => done(true));
    setTimeout(() => done(proc.exitCode !== null), 1500);
  });

  if (!exited && process.platform === "win32" && pid) {
    appendDesktopLog(`Aplicando respaldo taskkill /T /F sobre arbol Python (pid=${pid}).`);
    try {
      spawnSync("taskkill", ["/PID", String(pid), "/T", "/F"], {
        windowsHide: true,
        stdio: "ignore",
        timeout: 4000,
      });
    } catch {
      // ignore
    }
  }
  backendProc = null;
}

async function runStartupSequence() {
  if (startupStarted) return;
  startupStarted = true;

  const appDataDir = getAppDataDir();
  activeLogPath = path.join(appDataDir, "studio_launcher.log");

  // [1/5] Entorno del estudio y SQLite WAL
  sendSplashUpdate({
    stepIndex: 0,
    status: "running",
    percent: 12,
    headline: "[1/5] Verificando entorno del estudio y SQLite WAL...",
    detail: "Localizando proyecto y entorno virtual .venv",
  });

  const projectRoot = resolveProjectRoot();
  if (!projectRoot) {
    sendSplashError({
      stepIndex: 0,
      title: "Entorno del estudio no encontrado",
      shortDetail: "Falta .venv o apps/api/desktop_backend.py",
      message:
        "No se encontro la carpeta del proyecto Concert Remaster Studio con .venv\\Scripts\\python.exe.\n" +
        "Define la variable de entorno CRS_PROJECT_ROOT o reinstala el instalador desde el proyecto.",
    });
    return;
  }

  activeLogPath = path.join(projectRoot, "data", "studio_launcher.log");
  appendDesktopLog(`Arranque Electron v2.0.0 (projectRoot=${projectRoot})`);

  const pythonExe = path.join(projectRoot, ".venv", "Scripts", "python.exe");
  const webDistIndex = path.join(projectRoot, "apps", "web", "dist", "index.html");
  if (!fs.existsSync(webDistIndex)) {
    sendSplashError({
      stepIndex: 0,
      title: "Interfaz web no compilada",
      shortDetail: "Falta apps/web/dist/index.html",
      message:
        `No existe la compilacion de la cabina en:\n${webDistIndex}\n\n` +
        "Ejecuta 'npm run build' en apps/web o 'npm run build:desktop' en apps/desktop-electron.",
    });
    return;
  }

  try {
    fs.mkdirSync(appDataDir, { recursive: true });
  } catch (err) {
    sendSplashError({
      stepIndex: 0,
      title: "Sin acceso a datos locales SQLite",
      shortDetail: appDataDir,
      message: `No se pudo crear el directorio de datos locales (${appDataDir}): ${err.message}`,
    });
    return;
  }

  const dbPath = path.join(appDataDir, "studio.db");
  const dbReadyLabel = fs.existsSync(dbPath) ? "studio.db detectado (WAL)" : "studio.db listo para inicializar";
  sendSplashUpdate({
    stepIndex: 0,
    status: "done",
    percent: 24,
    headline: "[1/5] Entorno y SQLite WAL verificados",
    detail: `${path.basename(projectRoot)} · ${dbReadyLabel}`,
  });

  // [2/5] FFmpeg, mpv y Boveda DPAPI
  sendSplashUpdate({
    stepIndex: 1,
    status: "running",
    percent: 36,
    headline: "[2/5] Comprobando FFmpeg, mpv y Boveda DPAPI...",
    detail: "Inspeccionando binarios locales y vault.enc",
  });

  const ffmpegBin = findBinaryInPath(["ffmpeg.exe", "ffmpeg"]);
  const mpvBin = findBinaryInPath(["mpv.exe", "mpv"]);
  const vaultPath = path.join(appDataDir, "vault.enc");
  const hasVault = fs.existsSync(vaultPath);

  const toolSummary = [
    ffmpegBin ? "FFmpeg OK" : "FFmpeg ausente",
    mpvBin ? "mpv OK" : "mpv opcional",
    hasVault ? "Boveda DPAPI OK" : "Boveda sin inicializar",
  ].join(" · ");

  appendDesktopLog(`Verificacion binarios: ${toolSummary}`);
  sendSplashUpdate({
    stepIndex: 1,
    status: "done",
    percent: 46,
    headline: "[2/5] Herramientas y Boveda verificadas",
    detail: toolSummary,
  });

  // [3/5] Iniciar motor local FastAPI headless (silencioso)
  sendSplashUpdate({
    stepIndex: 2,
    status: "running",
    percent: 58,
    headline: "[3/5] Iniciando motor local FastAPI...",
    detail: "Arrancando Uvicorn en 127.0.0.1 (windowsHide)",
  });

  try {
    backendPort = await pickAvailablePort(PREFERRED_PORT);
  } catch (err) {
    sendSplashError({
      stepIndex: 2,
      title: "Puerto local no disponible",
      shortDetail: "Fallo al reservar loopback",
      message: err.message,
    });
    return;
  }

  sessionToken = crypto.randomBytes(32).toString("base64url");
  const stderrChunks = [];
  let backendExitedEarly = null;

  try {
    backendProc = spawn(
      pythonExe,
      [
        "-m",
        "apps.api.desktop_backend",
        "--port",
        String(backendPort),
        "--log-file",
        activeLogPath,
      ],
      {
        cwd: projectRoot,
        windowsHide: true,
        stdio: ["ignore", "pipe", "pipe"],
        env: {
          ...process.env,
          STUDIO_SESSION_TOKEN: sessionToken,
          PYTHONUTF8: "1",
          PYTHONUNBUFFERED: "1",
        },
      }
    );
  } catch (err) {
    sendSplashError({
      stepIndex: 2,
      title: "No se pudo iniciar Python backend",
      shortDetail: "Error en spawn",
      message: `Fallo al lanzar ${pythonExe}: ${err.message}`,
    });
    return;
  }

  backendProc.stdout.on("data", (buf) => {
    const lines = buf.toString("utf8").split(/\r?\n/);
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) continue;
      if (line.startsWith(READY_MARKER)) {
        try {
          const info = JSON.parse(line.slice(READY_MARKER.length));
          if (info && typeof info.port === "number" && info.port > 0) {
            backendPort = info.port;
          }
        } catch {
          // ignore malformed bind marker
        }
      }
    }
  });

  backendProc.stderr.on("data", (buf) => {
    const text = redactSecrets(buf.toString("utf8"));
    stderrChunks.push(text);
    if (stderrChunks.length > 30) stderrChunks.shift();
  });

  backendProc.once("exit", (code, signal) => {
    backendExitedEarly = { code, signal };
    appendDesktopLog(`Proceso backend finalizo (code=${code}, signal=${signal})`);
  });

  sendSplashUpdate({
    stepIndex: 2,
    status: "done",
    percent: 68,
    headline: "[3/5] Motor local FastAPI iniciado",
    detail: `127.0.0.1:${backendPort} · PID ${backendProc.pid}`,
  });

  // [4/5] Esperando /api/health y WebSocket en vivo
  sendSplashUpdate({
    stepIndex: 3,
    status: "running",
    percent: 78,
    headline: "[4/5] Esperando /api/health y WebSocket en vivo...",
    detail: `Consultando http://${LOOPBACK_HOST}:${backendPort}/api/health`,
  });

  const deadline = Date.now() + HEALTH_TIMEOUT_MS;
  let healthData = null;

  while (Date.now() < deadline) {
    if (backendExitedEarly) {
      const stderrTail = stderrChunks.join("").trim().split(/\r?\n/).slice(-10).join("\n");
      sendSplashError({
        stepIndex: 3,
        title: "El motor FastAPI se detuvo prematuramente",
        shortDetail: `Codigo de salida ${backendExitedEarly.code}`,
        message:
          `El backend Python termino antes de responder en /api/health (codigo=${backendExitedEarly.code}).\n` +
          (stderrTail ? `\nDetalle:\n${stderrTail}\n` : "") +
          `\nLog: ${activeLogPath}`,
      });
      return;
    }

    const res = await probeHttpHealth(backendPort, sessionToken);
    if (res.ok) {
      healthData = res.data;
      break;
    }
    await delay(140);
  }

  if (!healthData) {
    sendSplashError({
      stepIndex: 3,
      title: "Tiempo de espera agotado en /api/health",
      shortDetail: "Sin respuesta HTTP 200",
      message:
        `El motor local FastAPI no respondio en http://${LOOPBACK_HOST}:${backendPort}/api/health tras 30 s.\n` +
        `Log: ${activeLogPath}`,
    });
    return;
  }

  const wsOk = await probeWebSocketHandshake(backendPort, sessionToken);
  if (!wsOk) {
    sendSplashError({
      stepIndex: 3,
      title: "Fallo verificando WebSocket en vivo",
      shortDetail: "Upgrade /ws/studio rechazado",
      message:
        `HTTP /api/health respondio OK pero el canal WebSocket /ws/studio no completo el handshake.\n` +
        `Log: ${activeLogPath}`,
    });
    return;
  }

  sendSplashUpdate({
    stepIndex: 3,
    status: "done",
    percent: 90,
    headline: "[4/5] Salud HTTP y WebSocket verificados",
    detail: `SQLite ${(healthData.db_mode || "WAL").toUpperCase()} · WS /ws/studio activo`,
  });

  // [5/5] Abriendo Cabina de Estudio (misma ventana)
  sendSplashUpdate({
    stepIndex: 4,
    status: "running",
    percent: 96,
    headline: "[5/5] Abriendo Cabina de Estudio...",
    detail: "Transicionando al espacio de trabajo 10-bit",
  });

  await delay(160);
  sendSplashUpdate({
    stepIndex: 4,
    status: "done",
    percent: 100,
    headline: "[5/5] Cabina de Estudio lista",
    detail: "Cargando interfaz local",
    fadeOut: true,
  });

  await delay(200);
  if (mainWindow && !mainWindow.isDestroyed()) {
    const studioUrl = `http://${LOOPBACK_HOST}:${backendPort}/?token=${encodeURIComponent(sessionToken)}`;
    appendDesktopLog(`Abriendo cabina local en http://${LOOPBACK_HOST}:${backendPort}/`);
    await mainWindow.loadURL(studioUrl);
  }
}

function attachWindowHardening(win) {
  const wc = win.webContents;

  wc.on("did-finish-load", () => {
    try {
      wc.setZoomFactor(1);
      wc.setVisualZoomLevelLimits(1, 1);
    } catch {
      // ignore
    }
  });

  // Block browser-like shortcuts (reload, print, save, accidental zoom, DevTools in prod)
  wc.on("before-input-event", (event, input) => {
    if (input.type !== "keyDown") return;
    const key = String(input.key || "").toLowerCase();
    const ctrlOrMeta = Boolean(input.control || input.meta);

    if (key === "f5") {
      event.preventDefault();
      return;
    }

    if (app.isPackaged && (key === "f12" || (ctrlOrMeta && input.shift && key === "i"))) {
      event.preventDefault();
      return;
    }

    if (ctrlOrMeta && !input.alt) {
      if (["r", "p", "s", "u", "+", "=", "-", "_", "0"].includes(key)) {
        event.preventDefault();
      }
    }
  });

  // Native context menu strictly for editable inputs or selectable text (logs/paths)
  wc.on("context-menu", (_event, params) => {
    const template = [];
    if (params.isEditable) {
      template.push(
        { label: "Cortar", role: "cut", enabled: params.editFlags.canCut },
        { label: "Copiar", role: "copy", enabled: params.editFlags.canCopy },
        { label: "Pegar", role: "paste", enabled: params.editFlags.canPaste },
        { type: "separator" },
        { label: "Seleccionar todo", role: "selectAll" }
      );
    } else if (params.selectionText && params.selectionText.trim().length > 0) {
      template.push({ label: "Copiar", role: "copy" });
    }
    if (template.length > 0) {
      Menu.buildFromTemplate(template).popup({ window: win });
    }
  });

  // External HTTP/HTTPS links open in OS browser, never inside the Studio window
  wc.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url) && !isLocalStudioUrl(url)) {
      void shell.openExternal(url);
    }
    return { action: "deny" };
  });

  wc.on("will-navigate", (event, url) => {
    if (!isAllowedNavigation(url)) {
      event.preventDefault();
      if (/^https?:\/\//i.test(url)) {
        void shell.openExternal(url);
      }
    }
  });
}

function createMainWindow() {
  Menu.setApplicationMenu(null);

  const win = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1120,
    minHeight: 720,
    center: true,
    show: false,
    title: "Concert Remaster Studio v2.0",
    backgroundColor: TITLEBAR_THEMES.dark.background,
    icon: resolveIconPath(),
    autoHideMenuBar: true,
    titleBarStyle: "hidden",
    titleBarOverlay: TITLEBAR_THEMES.dark.overlay,
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      spellcheck: false,
      devTools: !app.isPackaged,
    },
  });

  mainWindow = win;
  attachWindowHardening(win);

  win.once("ready-to-show", () => {
    if (!win.isDestroyed()) {
      win.show();
    }
  });

  win.on("closed", () => {
    mainWindow = null;
  });

  void win.loadFile(path.join(__dirname, "splash.html"));
}

// Single-instance lock: restore & focus existing window without duplicating backend
const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.show();
      mainWindow.focus();
    }
  });

  ipcMain.on("studio:splash-ready", () => {
    void runStartupSequence();
  });

  ipcMain.on("studio:set-theme", (_event, theme) => {
    if (!mainWindow || mainWindow.isDestroyed()) return;
    const spec = theme === "light" ? TITLEBAR_THEMES.light : TITLEBAR_THEMES.dark;
    try {
      mainWindow.setTitleBarOverlay(spec.overlay);
      mainWindow.setBackgroundColor(spec.background);
    } catch {
      // ignore if unsupported platform
    }
  });

  ipcMain.handle("studio:open-log", async () => {
    if (!activeLogPath) {
      activeLogPath = path.join(getAppDataDir(), "studio_launcher.log");
    }
    try {
      if (!fs.existsSync(activeLogPath)) {
        fs.mkdirSync(path.dirname(activeLogPath), { recursive: true });
        fs.writeFileSync(activeLogPath, "Log de inicio de Concert Remaster Studio v2.0\n", "utf8");
      }
      const errMsg = await shell.openPath(activeLogPath);
      return errMsg === "";
    } catch {
      return false;
    }
  });

  ipcMain.on("studio:quit", () => {
    app.quit();
  });

  app.whenReady().then(() => {
    app.setAppUserModelId("com.concertremaster.studio");
    createMainWindow();
  });

  app.on("before-quit", (event) => {
    if (isQuitting) return;
    isQuitting = true;
    if (backendProc && backendProc.exitCode === null) {
      event.preventDefault();
      void shutdownBackendGracefully().finally(() => {
        app.exit(0);
      });
    }
  });

  app.on("window-all-closed", () => {
    app.quit();
  });

  process.on("exit", () => {
    terminateBackendSync();
  });
}
