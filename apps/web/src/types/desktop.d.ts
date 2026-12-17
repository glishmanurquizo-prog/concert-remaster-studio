export interface CrsDesktopBridge {
  isElectron: boolean;
  platform: string;
  version: string;
  setTheme: (theme: "dark" | "light") => void;
  openLog: () => Promise<boolean>;
  quitApp: () => void;
}

declare global {
  interface Window {
    crsDesktop?: CrsDesktopBridge;
  }
}

export {};
