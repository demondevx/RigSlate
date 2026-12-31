import { Check, Crop, Move, RotateCcw, X } from "lucide-react";
import {
  type KeyboardEvent,
  type PointerEvent,
  type SyntheticEvent,
  useCallback,
  useMemo,
  useRef,
  useState,
} from "react";
import type { AspectRatio } from "../../types/api";
import { Button } from "../ui/Button";

export type NormalizedCropBox = {
  x: number;
  y: number;
  width: number;
  height: number;
};

export interface StartFrameCropperProps {
  imageUrl: string;
  imageAlt?: string;
  imageWidth?: number | null;
  imageHeight?: number | null;
  aspectRatio: AspectRatio;
  initialCropBox?: Record<string, number> | null;
  onAspectRatioChange?: (aspectRatio: AspectRatio) => void;
  onApplyCrop: (cropBox: NormalizedCropBox) => void;
  onResetCrop: () => void;
  onClose: () => void;
  saving?: boolean;
  className?: string;
}

const ASPECT_RATIO_OPTIONS: readonly AspectRatio[] = ["16:9", "9:16", "1:1", "2.39:1"];

const ASPECT_RATIO_VALUES: Record<AspectRatio, number> = {
  "16:9": 16 / 9,
  "9:16": 9 / 16,
  "1:1": 1,
  "2.39:1": 2.39,
};

const MIN_ZOOM = 1;
const MAX_ZOOM = 3;

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.min(max, Math.max(min, value));
}

function round4(value: number): number {
  return Math.round(value * 10_000) / 10_000;
}

function computeBaseBoxSize(
  imageAspect: number,
  targetAspect: number,
): { baseWidth: number; baseHeight: number } {
  const safeImageAspect = imageAspect > 0 && Number.isFinite(imageAspect) ? imageAspect : 16 / 9;
  const ratio = targetAspect / safeImageAspect;
  if (ratio >= 1) {
    return { baseWidth: 1, baseHeight: clamp(1 / ratio, 0.05, 1) };
  }
  return { baseWidth: clamp(ratio, 0.05, 1), baseHeight: 1 };
}

function parseInitialState(
  initialCropBox: Record<string, number> | null | undefined,
  imageAspect: number,
  aspectRatio: AspectRatio,
): { panX: number; panY: number; zoom: number } {
  if (!initialCropBox) {
    return { panX: 0.5, panY: 0.5, zoom: 1 };
  }

  const rawX = initialCropBox["x"];
  const rawY = initialCropBox["y"];
  const rawW = initialCropBox["width"];
  const rawH = initialCropBox["height"];

  if (
    typeof rawX !== "number" ||
    typeof rawY !== "number" ||
    typeof rawW !== "number" ||
    typeof rawH !== "number" ||
    !Number.isFinite(rawX) ||
    !Number.isFinite(rawY) ||
    !Number.isFinite(rawW) ||
    !Number.isFinite(rawH) ||
    rawW <= 0 ||
    rawH <= 0
  ) {
    return { panX: 0.5, panY: 0.5, zoom: 1 };
  }

  const { baseWidth, baseHeight } = computeBaseBoxSize(
    imageAspect,
    ASPECT_RATIO_VALUES[aspectRatio],
  );
  const inferredZoom = clamp(Math.max(baseWidth / rawW, baseHeight / rawH), MIN_ZOOM, MAX_ZOOM);
  const clampedW = clamp(baseWidth / inferredZoom, 0.05, 1);
  const clampedH = clamp(baseHeight / inferredZoom, 0.05, 1);
  const maxX = Math.max(0, 1 - clampedW);
  const maxY = Math.max(0, 1 - clampedH);

  return {
    zoom: inferredZoom,
    panX: maxX > 1e-5 ? clamp(rawX / maxX, 0, 1) : 0.5,
    panY: maxY > 1e-5 ? clamp(rawY / maxY, 0, 1) : 0.5,
  };
}

interface DragSession {
  pointerId: number;
  startClientX: number;
  startClientY: number;
  startX: number;
  startY: number;
  containerWidth: number;
  containerHeight: number;
}

export function StartFrameCropper({
  imageUrl,
  imageAlt = "Start frame crop preview",
  imageWidth,
  imageHeight,
  aspectRatio,
  initialCropBox,
  onAspectRatioChange,
  onApplyCrop,
  onResetCrop,
  onClose,
  saving = false,
  className = "",
}: StartFrameCropperProps) {
  const initialDims = {
    width: imageWidth && imageWidth > 0 ? imageWidth : 1280,
    height: imageHeight && imageHeight > 0 ? imageHeight : 720,
  };

  const [naturalDims, setNaturalDims] = useState(initialDims);
  const [selectedRatio, setSelectedRatio] = useState<AspectRatio>(aspectRatio);
  const [prevPropRatio, setPrevPropRatio] = useState<AspectRatio>(aspectRatio);

  if (aspectRatio !== prevPropRatio) {
    setPrevPropRatio(aspectRatio);
    setSelectedRatio(aspectRatio);
  }

  const imageAspect = naturalDims.width / Math.max(1, naturalDims.height);

  const [cropControls, setCropControls] = useState(() =>
    parseInitialState(initialCropBox, initialDims.width / initialDims.height, aspectRatio),
  );
  const [isDragging, setIsDragging] = useState(false);

  const imageFrameRef = useRef<HTMLDivElement | null>(null);
  const dragSessionRef = useRef<DragSession | null>(null);

  const cropGeometry = useMemo(() => {
    const targetAspect = ASPECT_RATIO_VALUES[selectedRatio];
    const { baseWidth, baseHeight } = computeBaseBoxSize(imageAspect, targetAspect);
    const zoom = clamp(cropControls.zoom, MIN_ZOOM, MAX_ZOOM);
    const width = clamp(baseWidth / zoom, 0.05, 1);
    const height = clamp(baseHeight / zoom, 0.05, 1);
    const maxX = Math.max(0, 1 - width);
    const maxY = Math.max(0, 1 - height);
    const x = clamp(cropControls.panX * maxX, 0, maxX);
    const y = clamp(cropControls.panY * maxY, 0, maxY);

    return { x, y, width, height, maxX, maxY, zoom };
  }, [cropControls.panX, cropControls.panY, cropControls.zoom, imageAspect, selectedRatio]);

  const handleImageLoad = useCallback((event: SyntheticEvent<HTMLImageElement>) => {
    const img = event.currentTarget;
    if (img.naturalWidth > 0 && img.naturalHeight > 0) {
      setNaturalDims({ width: img.naturalWidth, height: img.naturalHeight });
    }
  }, []);

  const handleRatioSelect = useCallback(
    (nextRatio: AspectRatio) => {
      setSelectedRatio(nextRatio);
      onAspectRatioChange?.(nextRatio);
    },
    [onAspectRatioChange],
  );

  const handlePointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      const container = imageFrameRef.current;
      if (!container) {
        return;
      }
      const rect = container.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) {
        return;
      }

      event.preventDefault();
      if (typeof event.currentTarget.setPointerCapture === "function") {
        event.currentTarget.setPointerCapture(event.pointerId);
      }

      dragSessionRef.current = {
        pointerId: event.pointerId,
        startClientX: event.clientX,
        startClientY: event.clientY,
        startX: cropGeometry.x,
        startY: cropGeometry.y,
        containerWidth: rect.width,
        containerHeight: rect.height,
      };
      setIsDragging(true);
    },
    [cropGeometry.x, cropGeometry.y],
  );

  const handlePointerMove = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      const session = dragSessionRef.current;
      if (!session || session.pointerId !== event.pointerId) {
        return;
      }

      const dx = (event.clientX - session.startClientX) / session.containerWidth;
      const dy = (event.clientY - session.startClientY) / session.containerHeight;

      const nextX = clamp(session.startX + dx, 0, cropGeometry.maxX);
      const nextY = clamp(session.startY + dy, 0, cropGeometry.maxY);

      setCropControls((prev) => ({
        ...prev,
        panX: cropGeometry.maxX > 1e-5 ? clamp(nextX / cropGeometry.maxX, 0, 1) : prev.panX,
        panY: cropGeometry.maxY > 1e-5 ? clamp(nextY / cropGeometry.maxY, 0, 1) : prev.panY,
      }));
    },
    [cropGeometry.maxX, cropGeometry.maxY],
  );

  const endPointerDrag = useCallback((event: PointerEvent<HTMLDivElement>) => {
    const session = dragSessionRef.current;
    if (!session || session.pointerId !== event.pointerId) {
      return;
    }
    if (
      typeof event.currentTarget.hasPointerCapture === "function" &&
      event.currentTarget.hasPointerCapture(event.pointerId)
    ) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    dragSessionRef.current = null;
    setIsDragging(false);
  }, []);

  const handleFrameKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      const step = event.shiftKey ? 0.08 : 0.02;
      if (event.key === "ArrowLeft") {
        event.preventDefault();
        setCropControls((prev) => ({ ...prev, panX: clamp(prev.panX - step, 0, 1) }));
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        setCropControls((prev) => ({ ...prev, panX: clamp(prev.panX + step, 0, 1) }));
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        setCropControls((prev) => ({ ...prev, panY: clamp(prev.panY - step, 0, 1) }));
      } else if (event.key === "ArrowDown") {
        event.preventDefault();
        setCropControls((prev) => ({ ...prev, panY: clamp(prev.panY + step, 0, 1) }));
      } else if (event.key === "+" || event.key === "=") {
        event.preventDefault();
        setCropControls((prev) => ({
          ...prev,
          zoom: clamp(Number((prev.zoom + 0.1).toFixed(2)), MIN_ZOOM, MAX_ZOOM),
        }));
      } else if (event.key === "-") {
        event.preventDefault();
        setCropControls((prev) => ({
          ...prev,
          zoom: clamp(Number((prev.zoom - 0.1).toFixed(2)), MIN_ZOOM, MAX_ZOOM),
        }));
      } else if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    },
    [onClose],
  );

  const handleApply = useCallback(() => {
    const width = clamp(round4(cropGeometry.width), 0.01, 1);
    const height = clamp(round4(cropGeometry.height), 0.01, 1);
    const x = clamp(round4(cropGeometry.x), 0, round4(1 - width));
    const y = clamp(round4(cropGeometry.y), 0, round4(1 - height));
    onApplyCrop({ x, y, width, height });
  }, [cropGeometry.height, cropGeometry.width, cropGeometry.x, cropGeometry.y, onApplyCrop]);

  const handleReset = useCallback(() => {
    setCropControls({ panX: 0.5, panY: 0.5, zoom: 1 });
    onResetCrop();
  }, [onResetCrop]);

  const pixelWidth = Math.round(cropGeometry.width * naturalDims.width);
  const pixelHeight = Math.round(cropGeometry.height * naturalDims.height);

  const leftPct = cropGeometry.x * 100;
  const topPct = cropGeometry.y * 100;
  const widthPct = cropGeometry.width * 100;
  const heightPct = cropGeometry.height * 100;
  const bottomPct = Math.max(0, 100 - (topPct + heightPct));
  const rightPct = Math.max(0, 100 - (leftPct + widthPct));

  return (
    <div
      role="region"
      aria-label="Start frame aspect ratio cropper"
      className={[
        "flex h-full min-h-0 w-full flex-col justify-between gap-3 bg-[#08090C]",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      {/* Top Toolbar: Aspect Ratio Segmented Control & Pixel Telemetry */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.07] bg-[#111318]/90 px-3 py-2 backdrop-blur-md">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1.5 text-xs font-medium text-[#ECEEF2]">
            <Crop className="h-3.5 w-3.5 text-[#E05A2B]" aria-hidden="true" />
            <span>Frame Crop</span>
          </div>

          <div
            role="group"
            aria-label="Crop aspect ratio lock"
            className="inline-flex flex-wrap items-center rounded-lg bg-[#0A0B0F] p-0.5 ring-1 ring-white/[0.07]"
          >
            {ASPECT_RATIO_OPTIONS.map((ratio) => {
              const active = selectedRatio === ratio;
              return (
                <button
                  key={ratio}
                  type="button"
                  aria-pressed={active}
                  onClick={() => handleRatioSelect(ratio)}
                  className={[
                    "font-mono-tabular min-h-[44px] sm:min-h-[28px] rounded-md px-2.5 py-0.5 text-[11px] font-medium transition-colors",
                    active
                      ? "bg-[#1E222B] text-[#ECEEF2] ring-1 ring-[#E05A2B]/60 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                      : "text-[#8A909E] hover:text-[#ECEEF2]",
                  ].join(" ")}
                >
                  {ratio}
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <span className="font-mono-tabular text-[11px] text-[#9AA0AE]">
            {pixelWidth} x {pixelHeight}
          </span>
          <Button
            variant="ghost"
            size="sm"
            onClick={onClose}
            aria-label="Close cropper"
            className="rounded-lg px-2 text-[#9AA0AE] hover:bg-white/[0.07] hover:text-[#ECEEF2]"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </Button>
        </div>
      </div>

      {/* Obsidian Cinema Monitor Canvas with Exact-Fit Crop Overlay */}
      <div className="relative flex min-h-[200px] flex-1 items-center justify-center overflow-hidden">
        <div
          ref={imageFrameRef}
          className="relative inline-flex max-h-full max-w-full overflow-hidden rounded-xl bg-black shadow-[0_24px_64px_rgba(0,0,0,0.65)] ring-1 ring-white/[0.08]"
        >
          <img
            src={imageUrl}
            alt={imageAlt}
            draggable={false}
            onLoad={handleImageLoad}
            className="block max-h-[46vh] max-w-full select-none object-contain"
          />

          {/* Matte Backdrop Panels outside active crop window */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-0 bg-[#050608]/76"
            style={{ height: `${topPct}%` }}
          />
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 bottom-0 bg-[#050608]/76"
            style={{ height: `${bottomPct}%` }}
          />
          <div
            aria-hidden="true"
            className="pointer-events-none absolute left-0 bg-[#050608]/76"
            style={{
              top: `${topPct}%`,
              height: `${heightPct}%`,
              width: `${leftPct}%`,
            }}
          />
          <div
            aria-hidden="true"
            className="pointer-events-none absolute right-0 bg-[#050608]/76"
            style={{
              top: `${topPct}%`,
              height: `${heightPct}%`,
              width: `${rightPct}%`,
            }}
          />

          {/* Interactive Draggable Crop Frame */}
          <div
            role="application"
            tabIndex={0}
            aria-label={`Crop frame locked to ${selectedRatio}. Drag or use arrow keys to reposition.`}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={endPointerDrag}
            onPointerCancel={endPointerDrag}
            onKeyDown={handleFrameKeyDown}
            className={[
              "absolute border-[1.5px] border-[#E05A2B] touch-none select-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#ECEEF2]",
              isDragging ? "cursor-grabbing" : "cursor-grab",
            ].join(" ")}
            style={{
              left: `${leftPct}%`,
              top: `${topPct}%`,
              width: `${widthPct}%`,
              height: `${heightPct}%`,
            }}
          >
            {/* Rule-of-thirds composition hairlines */}
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-y-0 left-1/3 w-px bg-white/22"
            />
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-y-0 left-2/3 w-px bg-white/22"
            />
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-0 top-1/3 h-px bg-white/22"
            />
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-0 top-2/3 h-px bg-white/22"
            />

            {/* Corner reticles */}
            <span
              aria-hidden="true"
              className="pointer-events-none absolute -left-0.5 -top-0.5 h-3.5 w-3.5 border-l-2 border-t-2 border-[#ECEEF2]"
            />
            <span
              aria-hidden="true"
              className="pointer-events-none absolute -right-0.5 -top-0.5 h-3.5 w-3.5 border-r-2 border-t-2 border-[#ECEEF2]"
            />
            <span
              aria-hidden="true"
              className="pointer-events-none absolute -bottom-0.5 -left-0.5 h-3.5 w-3.5 border-b-2 border-l-2 border-[#ECEEF2]"
            />
            <span
              aria-hidden="true"
              className="pointer-events-none absolute -bottom-0.5 -right-0.5 h-3.5 w-3.5 border-b-2 border-r-2 border-[#ECEEF2]"
            />

            {/* Floating Framing Telemetry Pill */}
            <div className="pointer-events-none absolute left-2 top-2 inline-flex items-center gap-1 rounded-md bg-black/75 px-1.5 py-0.5 text-[10px] font-medium text-[#ECEEF2] ring-1 ring-white/[0.1] backdrop-blur-md">
              <Move className="h-3 w-3 text-[#E05A2B]" aria-hidden="true" />
              <span className="font-mono-tabular">
                {selectedRatio} / {cropGeometry.zoom.toFixed(2)}x
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Floating Translucent Dark-Room Control Dock */}
      <div className="space-y-3 rounded-xl border border-white/[0.07] bg-[#111318]/95 px-3.5 py-3 shadow-[0_12px_32px_rgba(0,0,0,0.45)] backdrop-blur-md">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <label className="flex flex-col gap-1.5 text-[11px] text-[#8A909E]">
            <div className="flex items-center justify-between gap-2">
              <span>Crop X</span>
              <span className="font-mono-tabular text-[#ECEEF2]">
                {Math.round(cropGeometry.x * 100)}%
              </span>
            </div>
            <input
              type="range"
              aria-label="Crop horizontal offset X"
              min={0}
              max={100}
              step={1}
              value={Math.round(cropControls.panX * 100)}
              onChange={(event) => {
                const nextPanX = clamp(Number(event.target.value) / 100, 0, 1);
                setCropControls((prev) => ({ ...prev, panX: nextPanX }));
              }}
              className="h-1.5 w-full cursor-pointer rounded-full bg-white/[0.1] accent-[#E05A2B]"
            />
          </label>

          <label className="flex flex-col gap-1.5 text-[11px] text-[#8A909E]">
            <div className="flex items-center justify-between gap-2">
              <span>Crop Y</span>
              <span className="font-mono-tabular text-[#ECEEF2]">
                {Math.round(cropGeometry.y * 100)}%
              </span>
            </div>
            <input
              type="range"
              aria-label="Crop vertical offset Y"
              min={0}
              max={100}
              step={1}
              value={Math.round(cropControls.panY * 100)}
              onChange={(event) => {
                const nextPanY = clamp(Number(event.target.value) / 100, 0, 1);
                setCropControls((prev) => ({ ...prev, panY: nextPanY }));
              }}
              className="h-1.5 w-full cursor-pointer rounded-full bg-white/[0.1] accent-[#E05A2B]"
            />
          </label>

          <label className="flex flex-col gap-1.5 text-[11px] text-[#8A909E]">
            <div className="flex items-center justify-between gap-2">
              <span>Zoom</span>
              <span className="font-mono-tabular text-[#ECEEF2]">
                {cropGeometry.zoom.toFixed(2)}x
              </span>
            </div>
            <input
              type="range"
              aria-label="Crop zoom level"
              min={MIN_ZOOM}
              max={MAX_ZOOM}
              step={0.05}
              value={Number(cropGeometry.zoom.toFixed(2))}
              onChange={(event) => {
                const nextZoom = clamp(Number(event.target.value), MIN_ZOOM, MAX_ZOOM);
                setCropControls((prev) => ({ ...prev, zoom: nextZoom }));
              }}
              className="h-1.5 w-full cursor-pointer rounded-full bg-white/[0.1] accent-[#E05A2B]"
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-2.5">
          <span className="font-mono-tabular text-[11px] text-[#7A8191]">
            x:{cropGeometry.x.toFixed(2)} y:{cropGeometry.y.toFixed(2)} w:
            {cropGeometry.width.toFixed(2)} h:{cropGeometry.height.toFixed(2)}
          </span>

          <div className="flex flex-wrap items-center gap-1.5">
            <Button
              variant="ghost"
              size="sm"
              onClick={handleReset}
              className="rounded-lg text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2]"
              leftIcon={<RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Reset Crop
            </Button>
            <Button
              variant="secondary"
              size="sm"
              onClick={onClose}
              className="rounded-lg border-white/[0.08] bg-[#1A1E27] hover:bg-[#232836]"
            >
              Cancel
            </Button>
            <Button
              variant="primary"
              size="sm"
              loading={saving}
              onClick={handleApply}
              className="rounded-lg"
              leftIcon={<Check className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Apply Crop
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
