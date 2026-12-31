import { useEffect, useRef } from "react";
import { useStudioStore } from "../stores/studioStore";

export interface StudioShortcutDefinition {
  readonly keys: string;
  readonly label: string;
}

export const STUDIO_SHORTCUT_DEFINITIONS: readonly StudioShortcutDefinition[] = [
  { keys: "Space", label: "Play / Pause active take" },
  { keys: "Left / Right", label: "Step backward / forward 1 frame" },
  { keys: "Cmd/Ctrl + Enter", label: "Queue render for active shot" },
  { keys: "Shift + R", label: "Re-roll random seed and queue render" },
  { keys: "C", label: "Toggle A/B take comparison mode" },
  { keys: "H", label: "Mark active take as Hero Take" },
  { keys: "[ / ]", label: "Toggle Left Pane / Right Inspector" },
  { keys: "1-9", label: "Jump to Take 1-9 in active Take Bin" },
];

export interface StudioShortcutHandlers {
  enabled?: boolean;
  onTogglePlay?: () => void;
  onStepFrame?: (delta: -1 | 1) => void;
  onQueueRender?: () => void;
  onRerollRender?: () => void;
  onToggleCompare?: () => void;
  onMarkHeroTake?: () => void;
  onToggleLeftPane?: () => void;
  onToggleRightPane?: () => void;
  /** Zero-based take index (0 for key "1" through 8 for key "9"). */
  onSelectTakeIndex?: (index: number) => void;
}

const EDITABLE_TAG_NAMES = new Set(["INPUT", "TEXTAREA", "SELECT"]);
const SINGLE_DIGIT_TAKE_RE = /^[1-9]$/;

function resolveElement(target: EventTarget | null): HTMLElement | null {
  if (target === null || typeof target !== "object") {
    return null;
  }
  if (target instanceof HTMLElement) {
    return target;
  }
  if (target instanceof Node) {
    return target.parentElement;
  }
  return null;
}

export function isEditableEventTarget(target: EventTarget | null): boolean {
  const element = resolveElement(target);
  if (element === null) {
    return false;
  }

  if (EDITABLE_TAG_NAMES.has(element.tagName.toUpperCase())) {
    return true;
  }

  let current: HTMLElement | null = element;
  while (current !== null) {
    if (current.isContentEditable) {
      return true;
    }
    const attr = current.getAttribute("contenteditable");
    if (attr !== null) {
      return attr.trim().toLowerCase() !== "false";
    }
    const prop = current.contentEditable?.trim().toLowerCase();
    if (prop === "true" || prop === "plaintext-only") {
      return true;
    }
    current = current.parentElement;
  }

  return false;
}

export function useStudioShortcuts(options: StudioShortcutHandlers = {}): void {
  const { enabled = true } = options;
  const handlersRef = useRef<StudioShortcutHandlers>(options);

  useEffect(() => {
    handlersRef.current = options;
  });

  useEffect(() => {
    if (!enabled) {
      return;
    }

    const handleKeyDown = (event: KeyboardEvent): void => {
      if (event.defaultPrevented || event.isComposing) {
        return;
      }

      const handlers = handlersRef.current;

      // Cmd/Ctrl + Enter triggers render even when typing inside the prompt textarea.
      if ((event.metaKey || event.ctrlKey) && !event.altKey && event.key === "Enter") {
        if (!event.repeat && handlers.onQueueRender) {
          event.preventDefault();
          handlers.onQueueRender();
        }
        return;
      }

      if (isEditableEventTarget(event.target)) {
        return;
      }

      if (event.metaKey || event.ctrlKey || event.altKey) {
        return;
      }

      if (
        !event.shiftKey &&
        (event.code === "Space" || event.key === " " || event.key === "Spacebar")
      ) {
        if (!event.repeat && handlers.onTogglePlay) {
          event.preventDefault();
          handlers.onTogglePlay();
        }
        return;
      }

      if (!event.shiftKey && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
        if (handlers.onStepFrame) {
          event.preventDefault();
          handlers.onStepFrame(event.key === "ArrowLeft" ? -1 : 1);
        }
        return;
      }

      if (event.shiftKey && event.key.toLowerCase() === "r") {
        if (!event.repeat && handlers.onRerollRender) {
          event.preventDefault();
          handlers.onRerollRender();
        }
        return;
      }

      if (event.key.toLowerCase() === "c") {
        if (!event.repeat) {
          event.preventDefault();
          if (handlers.onToggleCompare) {
            handlers.onToggleCompare();
          } else {
            useStudioStore.getState().toggleCompareMode();
          }
        }
        return;
      }

      if (event.key.toLowerCase() === "h") {
        if (!event.repeat && handlers.onMarkHeroTake) {
          event.preventDefault();
          handlers.onMarkHeroTake();
        }
        return;
      }

      if (event.key === "[") {
        if (!event.repeat) {
          event.preventDefault();
          if (handlers.onToggleLeftPane) {
            handlers.onToggleLeftPane();
          } else {
            useStudioStore.getState().toggleLeftPane();
          }
        }
        return;
      }

      if (event.key === "]") {
        if (!event.repeat) {
          event.preventDefault();
          if (handlers.onToggleRightPane) {
            handlers.onToggleRightPane();
          } else {
            useStudioStore.getState().toggleRightPane();
          }
        }
        return;
      }

      if (SINGLE_DIGIT_TAKE_RE.test(event.key)) {
        if (!event.repeat && handlers.onSelectTakeIndex) {
          event.preventDefault();
          handlers.onSelectTakeIndex(Number.parseInt(event.key, 10) - 1);
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [enabled]);
}
