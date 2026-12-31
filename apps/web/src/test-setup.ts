import "@testing-library/jest-dom/vitest";

if (typeof HTMLMediaElement !== "undefined") {
  Object.defineProperty(HTMLMediaElement.prototype, "play", {
    configurable: true,
    writable: true,
    value(): Promise<void> {
      return Promise.resolve();
    },
  });

  Object.defineProperty(HTMLMediaElement.prototype, "pause", {
    configurable: true,
    writable: true,
    value(): void {
      // No-op stub for jsdom environments without media playback.
    },
  });

  Object.defineProperty(HTMLMediaElement.prototype, "load", {
    configurable: true,
    writable: true,
    value(): void {
      // No-op stub for jsdom environments without media playback.
    },
  });
}
