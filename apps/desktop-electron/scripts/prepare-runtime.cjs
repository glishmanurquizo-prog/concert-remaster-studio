"use strict";

const fs = require("fs");
const path = require("path");
const { spawnSync } = require("child_process");

const desktopDir = path.resolve(__dirname, "..");
const projectRoot = path.resolve(desktopDir, "..", "..");
const buildDir = path.join(desktopDir, "build");
const runtimeConfigPath = path.join(buildDir, "studio_runtime_path.json");
const iconPath = path.join(buildDir, "icon.ico");
const iconScriptPath = path.join(__dirname, "generate_icon.py");

fs.mkdirSync(buildDir, { recursive: true });

const pkg = JSON.parse(fs.readFileSync(path.join(desktopDir, "package.json"), "utf8"));
const payload = {
  projectRoot,
  version: pkg.version || "2.0.0",
  generatedAt: new Date().toISOString(),
};

const tmpPath = `${runtimeConfigPath}.tmp`;
fs.writeFileSync(tmpPath, JSON.stringify(payload, null, 2) + "\n", "utf8");
fs.renameSync(tmpPath, runtimeConfigPath);
console.log(`[PREPARE] studio_runtime_path.json -> ${projectRoot}`);

if (!fs.existsSync(iconPath) || fs.statSync(iconPath).size < 4096) {
  const pythonExe = path.join(projectRoot, ".venv", "Scripts", "python.exe");
  if (!fs.existsSync(pythonExe)) {
    throw new Error(`No se encontro Python en ${pythonExe} para generar icon.ico`);
  }
  const res = spawnSync(pythonExe, [iconScriptPath, "--output", iconPath], {
    cwd: projectRoot,
    stdio: "inherit",
    windowsHide: true,
  });
  if (res.status !== 0) {
    throw new Error(`Error generando icon.ico (rc=${res.status})`);
  }
}
console.log(`[PREPARE] Icono HD listo: ${iconPath}`);
