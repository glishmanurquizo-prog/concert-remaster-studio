"use strict";

const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("crsDesktop", {
  isElectron: true,
  platform: process.platform,
  version: "2.0.0",
  setTheme(theme) {
    if (theme === "dark" || theme === "light") {
      ipcRenderer.send("studio:set-theme", theme);
    }
  },
  openLog() {
    return ipcRenderer.invoke("studio:open-log");
  },
  quitApp() {
    ipcRenderer.send("studio:quit");
  },
  notifySplashReady() {
    ipcRenderer.send("studio:splash-ready");
  },
  onSplashUpdate(callback) {
    if (typeof callback !== "function") return () => {};
    const listener = (_event, payload) => callback(payload);
    ipcRenderer.on("studio:splash-update", listener);
    return () => ipcRenderer.removeListener("studio:splash-update", listener);
  },
  onSplashError(callback) {
    if (typeof callback !== "function") return () => {};
    const listener = (_event, payload) => callback(payload);
    ipcRenderer.on("studio:splash-error", listener);
    return () => ipcRenderer.removeListener("studio:splash-error", listener);
  },
});
