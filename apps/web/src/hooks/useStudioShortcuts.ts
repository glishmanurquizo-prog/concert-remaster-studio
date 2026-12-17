import { useEffect } from "react";
import type { StudioSection } from "../components/shell/Sidebar";

interface UseStudioShortcutsOptions {
  activeSection: StudioSection;
  killBusy: boolean;
  onToggleCommandPalette: () => void;
  onTriggerKillSwitch: () => void;
  onSelectSection: (section: StudioSection) => void;
  /** Hook prepared for Sprint 2 QA Zen mode (F key while in QA view). */
  onToggleZenQA?: () => void;
}

const SECTION_BY_DIGIT: Record<string, StudioSection> = {
  "1": "library",
  "2": "mastering",
  "3": "monitor",
  "4": "qa",
};

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  return target.isContentEditable;
}

export function useStudioShortcuts({
  activeSection,
  killBusy,
  onToggleCommandPalette,
  onTriggerKillSwitch,
  onSelectSection,
  onToggleZenQA,
}: UseStudioShortcutsOptions) {
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const keyLower = e.key.toLowerCase();

      // Ctrl+Shift+K -> Kill-Switch (always active, even inside inputs)
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && keyLower === "k") {
        e.preventDefault();
        if (!killBusy) {
          onTriggerKillSwitch();
        }
        return;
      }

      // Ctrl+K -> Command Palette (instant toggle)
      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && keyLower === "k") {
        e.preventDefault();
        onToggleCommandPalette();
        return;
      }

      // Alt+1..4 -> 4 main Studio views
      if (e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
        const targetSection = SECTION_BY_DIGIT[e.key];
        if (targetSection) {
          e.preventDefault();
          onSelectSection(targetSection);
          return;
        }
      }

      // F -> QA Zen mode hook (prepared for Sprint 2)
      if (
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        !e.shiftKey &&
        keyLower === "f" &&
        activeSection === "qa" &&
        onToggleZenQA &&
        !isEditableTarget(e.target)
      ) {
        e.preventDefault();
        onToggleZenQA();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    activeSection,
    killBusy,
    onToggleCommandPalette,
    onTriggerKillSwitch,
    onSelectSection,
    onToggleZenQA,
  ]);
}
