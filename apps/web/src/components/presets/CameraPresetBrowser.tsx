import { Camera, Loader2, Search, Trash2, Upload, X } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { CameraPreset, PresetCategory, PresetReadiness } from "../../types/api";
import { EmptyState } from "../ui/EmptyState";

export interface CameraPresetBrowserProps {
  presets: CameraPreset[];
  selectedPresetId: string;
  selectedCategory: PresetCategory | "all";
  onSelectCategory: (category: PresetCategory | "all") => void;
  onSelectPreset: (preset: CameraPreset) => void;
  loading?: boolean;
  onOpenImportPreset?: () => void;
  onDeleteCustomPreset?: (preset: CameraPreset) => void;
  deletingPresetId?: string | null;
}

interface CategoryFilterOption {
  id: PresetCategory | "all";
  label: string;
}

const CATEGORY_FILTER_OPTIONS: ReadonlyArray<CategoryFilterOption> = [
  { id: "all", label: "All" },
  { id: "push_pull", label: "Push / Pull" },
  { id: "dolly_track", label: "Dolly / Track" },
  { id: "orbit_arc", label: "Orbit / Arc" },
  { id: "crane_aerial", label: "Crane / Aerial" },
  { id: "handheld_rig", label: "Handheld / Rig" },
  { id: "stylized_lens", label: "Stylized / Lens" },
];

const CATEGORY_LABELS: Record<PresetCategory, string> = {
  push_pull: "Push / Pull",
  dolly_track: "Dolly / Track",
  orbit_arc: "Orbit / Arc",
  crane_aerial: "Crane / Aerial",
  handheld_rig: "Handheld / Rig",
  stylized_lens: "Stylized / Lens",
};

const CATEGORY_STAGE_ACCENTS: Record<
  PresetCategory,
  { glow: string; secondary: string }
> = {
  push_pull: { glow: "#1D2434", secondary: "#6E8BB8" },
  dolly_track: { glow: "#1B252E", secondary: "#6CA6A6" },
  orbit_arc: { glow: "#231E2D", secondary: "#9E82C2" },
  crane_aerial: { glow: "#1A232B", secondary: "#6D9BC3" },
  handheld_rig: { glow: "#25211D", secondary: "#B89A72" },
  stylized_lens: { glow: "#281D24", secondary: "#C47D99" },
};

const SKELETON_CARD_KEYS = [
  "preset-skeleton-1",
  "preset-skeleton-2",
  "preset-skeleton-3",
  "preset-skeleton-4",
  "preset-skeleton-5",
  "preset-skeleton-6",
] as const;

function resolvePreviewUrl(previewMedia: string): string {
  const trimmed = previewMedia.trim();
  if (!trimmed) {
    return "";
  }
  if (
    trimmed.startsWith("/") ||
    trimmed.startsWith("http://") ||
    trimmed.startsWith("https://") ||
    trimmed.startsWith("data:") ||
    trimmed.startsWith("blob:")
  ) {
    return trimmed;
  }
  return `/${trimmed}`;
}

function getReadinessMeta(readiness: PresetReadiness): {
  isReady: boolean;
  title: string;
  dotClass: string;
} {
  if (readiness === "ready") {
    return {
      isReady: true,
      title: "Camera LoRA cached locally",
      dotClass: "bg-[#3FB97C]",
    };
  }
  return {
    isReady: false,
    title: "Requires Camera LoRA download",
    dotClass: "bg-[#E2A93B]",
  };
}

function matchesSearchQuery(preset: CameraPreset, normalizedQuery: string): boolean {
  if (!normalizedQuery) {
    return true;
  }
  const searchable = [
    preset.name,
    preset.description,
    preset.id,
    preset.author ?? "",
    CATEGORY_LABELS[preset.category],
    `${preset.defaults.lens_mm}mm`,
    preset.prompt_directives.prefix,
    preset.prompt_directives.suffix,
  ]
    .join(" ")
    .toLowerCase();

  return searchable.includes(normalizedQuery);
}

interface PresetRigBackdropProps {
  category: PresetCategory;
  presetId: string;
  isActive: boolean;
}

function PresetRigBackdrop({
  category,
  presetId,
  isActive,
}: PresetRigBackdropProps) {
  const accent = CATEGORY_STAGE_ACCENTS[category];
  const normalizedId = presetId.toLowerCase();
  const gradientId = useId();
  const strokeOpacity = isActive ? 0.98 : 0.82;
  const glowOpacity = isActive ? 0.34 : 0.22;

  const isReverse =
    normalizedId.includes("pull") ||
    normalizedId.includes("out") ||
    normalizedId.includes("left") ||
    normalizedId.includes("ccw") ||
    normalizedId.includes("down") ||
    normalizedId.includes("dive");

  return (
    <svg
      viewBox="0 0 320 180"
      preserveAspectRatio="xMidYMid slice"
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 h-full w-full select-none"
    >
      <defs>
        <radialGradient id={gradientId} cx="50%" cy="42%" r="68%">
          <stop offset="0%" stopColor={accent.glow} stopOpacity="1" />
          <stop offset="58%" stopColor="#10131A" stopOpacity="1" />
          <stop offset="100%" stopColor="#07080B" stopOpacity="1" />
        </radialGradient>
      </defs>

      <rect width="320" height="180" fill={`url(#${gradientId})`} />

      {/* Subtle perspective horizon and optical viewfinder reference lines */}
      <g stroke="#FFFFFF" strokeOpacity="0.065" strokeWidth="1" fill="none">
        <line x1="0" y1="92" x2="320" y2="92" />
        <line x1="160" y1="22" x2="160" y2="152" strokeDasharray="2 5" />
        <line x1="160" y1="92" x2="12" y2="178" />
        <line x1="160" y1="92" x2="96" y2="178" />
        <line x1="160" y1="92" x2="224" y2="178" />
        <line x1="160" y1="92" x2="308" y2="178" />
        <line x1="56" y1="114" x2="264" y2="114" strokeOpacity="0.045" />
        <line x1="22" y1="138" x2="298" y2="138" strokeOpacity="0.045" />
      </g>

      {/* Subtle cinema viewfinder corner brackets */}
      <g
        stroke={isActive ? "#E05A2B" : "#FFFFFF"}
        strokeOpacity={isActive ? "0.5" : "0.14"}
        strokeWidth="1.25"
        fill="none"
      >
        <path d="M14 26 V14 H26" />
        <path d="M294 14 H306 V26" />
        <path d="M14 154 V166 H26" />
        <path d="M294 166 H306 V154" />
      </g>

      {/* Per-category optical camera-rig motion path */}
      {category === "push_pull" && (
        <g fill="none" strokeLinecap="round" strokeLinejoin="round">
          <circle
            cx="160"
            cy="78"
            r="34"
            stroke={accent.secondary}
            strokeOpacity="0.22"
            strokeWidth="1"
            strokeDasharray="3 4"
          />
          <circle
            cx="160"
            cy="78"
            r="16"
            stroke={accent.secondary}
            strokeOpacity="0.34"
            strokeWidth="1"
          />
          <path
            d="M110 144 L145 92 M210 144 L175 92"
            stroke="#FFFFFF"
            strokeOpacity="0.16"
            strokeWidth="1.25"
          />
          <path
            d={isReverse ? "M160 80 L160 132" : "M160 136 L160 76"}
            stroke="#E05A2B"
            strokeOpacity={glowOpacity}
            strokeWidth="8"
          />
          <path
            d={isReverse ? "M160 80 L160 132" : "M160 136 L160 76"}
            stroke="#E05A2B"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.2"
          />
          <path
            d={
              isReverse
                ? "M151 122 L160 134 L169 122"
                : "M151 86 L160 74 L169 86"
            }
            stroke="#F48A62"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.2"
          />
          <circle cx="160" cy="78" r="3" fill="#F48A62" fillOpacity="0.9" />
        </g>
      )}

      {category === "dolly_track" && (
        <g fill="none" strokeLinecap="round" strokeLinejoin="round">
          <line
            x1="46"
            y1="96"
            x2="274"
            y2="96"
            stroke={accent.secondary}
            strokeOpacity="0.28"
            strokeWidth="1"
            strokeDasharray="4 4"
          />
          <line
            x1="64"
            y1="89"
            x2="64"
            y2="103"
            stroke="#FFFFFF"
            strokeOpacity="0.18"
            strokeWidth="1"
          />
          <line
            x1="160"
            y1="87"
            x2="160"
            y2="105"
            stroke="#FFFFFF"
            strokeOpacity="0.24"
            strokeWidth="1"
          />
          <line
            x1="256"
            y1="89"
            x2="256"
            y2="103"
            stroke="#FFFFFF"
            strokeOpacity="0.18"
            strokeWidth="1"
          />
          <path
            d={isReverse ? "M240 84 C196 76 124 76 80 84" : "M80 84 C124 76 196 76 240 84"}
            stroke="#E05A2B"
            strokeOpacity={glowOpacity}
            strokeWidth="8"
          />
          <path
            d={isReverse ? "M240 84 C196 76 124 76 80 84" : "M80 84 C124 76 196 76 240 84"}
            stroke="#E05A2B"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.2"
          />
          <path
            d={
              isReverse
                ? "M92 75 L78 84 L93 91"
                : "M228 75 L242 84 L227 91"
            }
            stroke="#F48A62"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.2"
          />
          <rect
            x={isReverse ? "232" : "74"}
            y="78"
            width="14"
            height="10"
            rx="2"
            fill="#141821"
            stroke="#F48A62"
            strokeWidth="1.4"
          />
        </g>
      )}

      {category === "orbit_arc" && (
        <g fill="none" strokeLinecap="round" strokeLinejoin="round">
          <ellipse
            cx="160"
            cy="88"
            rx="82"
            ry="32"
            stroke={accent.secondary}
            strokeOpacity="0.26"
            strokeWidth="1.1"
            strokeDasharray="4 4"
          />
          <circle
            cx="160"
            cy="82"
            r="11"
            stroke="#FFFFFF"
            strokeOpacity="0.25"
            strokeWidth="1.1"
          />
          <circle cx="160" cy="82" r="3.2" fill="#ECEEF2" fillOpacity="0.7" />
          <path
            d={
              isReverse
                ? "M236 96 A82 32 0 0 1 88 98"
                : "M84 96 A82 32 0 0 0 232 98"
            }
            stroke="#E05A2B"
            strokeOpacity={glowOpacity}
            strokeWidth="8"
          />
          <path
            d={
              isReverse
                ? "M236 96 A82 32 0 0 1 88 98"
                : "M84 96 A82 32 0 0 0 232 98"
            }
            stroke="#E05A2B"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.2"
          />
          <path
            d={
              isReverse
                ? "M99 91 L85 98 L98 107"
                : "M221 91 L235 98 L222 107"
            }
            stroke="#F48A62"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.2"
          />
        </g>
      )}

      {category === "crane_aerial" && (
        <g fill="none" strokeLinecap="round" strokeLinejoin="round">
          <line
            x1="78"
            y1="44"
            x2="78"
            y2="132"
            stroke={accent.secondary}
            strokeOpacity="0.22"
            strokeWidth="1"
            strokeDasharray="2 4"
          />
          <path
            d="M72 58 H84 M74 82 H82 M72 106 H84"
            stroke="#FFFFFF"
            strokeOpacity="0.18"
            strokeWidth="1"
          />
          <path
            d={
              isReverse
                ? "M226 48 C184 52 136 74 96 122"
                : "M96 124 C132 104 176 74 224 46"
            }
            stroke="#E05A2B"
            strokeOpacity={glowOpacity}
            strokeWidth="8"
          />
          <path
            d={
              isReverse
                ? "M226 48 C184 52 136 74 96 122"
                : "M96 124 C132 104 176 74 224 46"
            }
            stroke="#E05A2B"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.2"
          />
          <path
            d={
              isReverse
                ? "M94 109 L95 123 L109 120"
                : "M210 44 L225 45 L219 59"
            }
            stroke="#F48A62"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.2"
          />
          <circle
            cx={isReverse ? "226" : "96"}
            cy={isReverse ? "48" : "124"}
            r="3.5"
            fill="#F48A62"
            fillOpacity="0.85"
          />
        </g>
      )}

      {category === "handheld_rig" && (
        <g fill="none" strokeLinecap="round" strokeLinejoin="round">
          <circle
            cx="160"
            cy="84"
            r="26"
            stroke={accent.secondary}
            strokeOpacity="0.25"
            strokeWidth="1"
          />
          <path
            d="M124 84 H140 M180 84 H196 M160 52 V64 M160 104 V116"
            stroke="#FFFFFF"
            strokeOpacity="0.22"
            strokeWidth="1.1"
          />
          <path
            d="M72 90 C96 72 114 98 138 82 C162 66 184 96 208 78 C222 68 236 76 248 82"
            stroke="#E05A2B"
            strokeOpacity={glowOpacity}
            strokeWidth="8"
          />
          <path
            d="M72 90 C96 72 114 98 138 82 C162 66 184 96 208 78 C222 68 236 76 248 82"
            stroke="#E05A2B"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.1"
          />
          <path
            d="M238 74 L249 82 L237 89"
            stroke="#F48A62"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.1"
          />
          <circle cx="160" cy="84" r="3" fill="#ECEEF2" fillOpacity="0.75" />
        </g>
      )}

      {category === "stylized_lens" && (
        <g fill="none" strokeLinecap="round" strokeLinejoin="round">
          <g transform="rotate(-11 160 84)">
            <rect
              x="92"
              y="48"
              width="136"
              height="72"
              rx="4"
              stroke={accent.secondary}
              strokeOpacity="0.28"
              strokeWidth="1.1"
              strokeDasharray="5 4"
            />
          </g>
          <circle
            cx="160"
            cy="84"
            r="32"
            stroke="#FFFFFF"
            strokeOpacity="0.16"
            strokeWidth="1"
          />
          <circle
            cx="160"
            cy="84"
            r="17"
            stroke={accent.secondary}
            strokeOpacity="0.34"
            strokeWidth="1"
          />
          <path
            d="M114 54 A54 54 0 0 1 208 60"
            stroke="#E05A2B"
            strokeOpacity={glowOpacity}
            strokeWidth="8"
          />
          <path
            d="M114 54 A54 54 0 0 1 208 60"
            stroke="#E05A2B"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.2"
          />
          <path
            d="M198 51 L210 61 L195 65"
            stroke="#F48A62"
            strokeOpacity={strokeOpacity}
            strokeWidth="2.2"
          />
          <line
            x1="82"
            y1="84"
            x2="238"
            y2="84"
            stroke="#E05A2B"
            strokeOpacity="0.26"
            strokeWidth="1"
          />
        </g>
      )}
    </svg>
  );
}

interface PresetCardProps {
  preset: CameraPreset;
  isSelected: boolean;
  onSelect: (preset: CameraPreset) => void;
  onDeleteCustomPreset?: (preset: CameraPreset) => void;
  isDeleting?: boolean;
}

function CameraPresetCard({
  preset,
  isSelected,
  onSelect,
  onDeleteCustomPreset,
  isDeleting = false,
}: PresetCardProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [isPreviewPlaying, setIsPreviewPlaying] = useState(false);
  const [failedPreviewUrl, setFailedPreviewUrl] = useState<string | null>(null);

  const previewUrl = resolvePreviewUrl(preset.preview_media);
  const hasMediaError = Boolean(previewUrl) && failedPreviewUrl === previewUrl;
  const readiness = getReadinessMeta(preset.readiness);

  useEffect(() => {
    const video = videoRef.current;
    return () => {
      if (!video) {
        return;
      }
      try {
        video.pause();
      } catch {
        // Ignore teardown errors in environments without HTMLMediaElement playback.
      }
    };
  }, []);

  const startPreview = () => {
    setIsPreviewPlaying(true);
    const video = videoRef.current;
    if (!video || !previewUrl || hasMediaError) {
      return;
    }
    try {
      video.muted = true;
      // Swallow autoplay/jsdom rejections so hover and focus stay silent without media support.
      const playResult = video.play();
      if (playResult !== undefined && typeof playResult.catch === "function") {
        playResult.catch(() => {});
      }
    } catch {
      // Ignore synchronous playback errors in non-media runtimes.
    }
  };

  const stopPreview = () => {
    setIsPreviewPlaying(false);
    const video = videoRef.current;
    if (!video) {
      return;
    }
    try {
      video.pause();
      video.currentTime = 0;
    } catch {
      // Ignore pause/seek errors in non-media runtimes.
    }
  };

  return (
    <div
      className={[
        "group/card relative flex min-w-0 flex-col overflow-hidden rounded-xl bg-[#0B0C10] transition-all duration-150",
        isSelected
          ? "ring-1 ring-[#E05A2B] shadow-[0_0_0_1px_rgba(224,90,43,0.35),0_10px_24px_-12px_rgba(224,90,43,0.45)]"
          : "ring-1 ring-white/[0.08] hover:ring-white/[0.18]",
      ].join(" ")}
    >
      <button
        type="button"
        aria-pressed={isSelected}
        onClick={() => onSelect(preset)}
        onMouseEnter={startPreview}
        onMouseLeave={stopPreview}
        onFocus={startPreview}
        onBlur={stopPreview}
        className={[
          "group relative flex w-full flex-1 flex-col text-left",
          "focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
        ].join(" ")}
      >
        <div className="relative aspect-video min-h-[96px] w-full overflow-hidden bg-[#08090C]">
          <PresetRigBackdrop
            category={preset.category}
            presetId={preset.id}
            isActive={isSelected || isPreviewPlaying}
          />

          {previewUrl && (
            <video
              ref={videoRef}
              muted
              loop
              playsInline
              preload="metadata"
              src={previewUrl}
              aria-hidden="true"
              onError={() => setFailedPreviewUrl(previewUrl)}
              className={[
                "absolute inset-0 h-full w-full bg-transparent object-cover transition-all duration-300 ease-out",
                isPreviewPlaying ? "scale-[1.03] opacity-100" : "opacity-90",
                hasMediaError ? "opacity-0" : "",
              ]
                .filter(Boolean)
                .join(" ")}
            />
          )}

          {/* Subtle top vignette for chip legibility over bright frames */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-0 h-10 bg-gradient-to-b from-[#08090C]/70 via-[#08090C]/25 to-transparent"
          />

          {/* Rich bottom cinema gradient fade holding title and motion cue */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 bottom-0 h-[66%] bg-gradient-to-t from-[#08090C]/95 via-[#08090C]/55 to-transparent"
          />

          {/* Top overlay: floating preview scrim chip + quiet focal tag & readiness dot */}
          <div className="pointer-events-none absolute inset-x-1.5 top-1.5 flex items-center justify-between gap-1">
            {isPreviewPlaying ? (
              <span className="inline-flex shrink-0 items-center gap-1 rounded-md bg-[#08090C]/85 px-1.5 py-0.5 text-[9.5px] font-medium leading-none whitespace-nowrap text-[#F8B49B] backdrop-blur-sm ring-1 ring-[#E05A2B]/40">
                <span
                  aria-hidden="true"
                  className="h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-[#E05A2B]"
                />
                <span>Playing</span>
              </span>
            ) : (
              <span className="inline-flex shrink-0 items-center rounded-md bg-[#08090C]/75 px-1 py-0.5 text-[9px] font-medium leading-none tracking-[-0.01em] whitespace-nowrap text-[#D4D9E3] backdrop-blur-sm">
                <span>Hover preview</span>
              </span>
            )}

            <div className="flex shrink-0 items-center gap-1">
              <span className="font-mono-tabular text-[9.5px] font-medium leading-none text-[#D4D9E3]/90 drop-shadow-[0_1px_2px_rgba(0,0,0,0.9)]">
                {preset.defaults.lens_mm}mm
              </span>
              <span
                title={readiness.title}
                aria-label={readiness.title}
                className={[
                  "pointer-events-auto inline-block h-2 w-2 shrink-0 rounded-full ring-2 ring-[#08090C]/85",
                  readiness.dotClass,
                ].join(" ")}
              />
            </div>
          </div>

          {/* Bottom overlay: crisp preset title + concise 1-line motion cue */}
          <div className="pointer-events-none absolute inset-x-0 bottom-0 flex flex-col gap-0.5 px-2 pb-1.5 pt-5">
            <div className="flex min-w-0 items-center gap-1">
              <p
                title={preset.name}
                className="min-w-0 flex-1 truncate text-[11px] font-semibold leading-tight tracking-[-0.01em] text-[#F2F4F8]"
              >
                {preset.name}
              </p>
              {preset.is_custom && (
                <span className="shrink-0 rounded bg-[#E05A2B]/25 px-1 py-0.5 text-[9px] font-semibold leading-none text-[#F8B49B] ring-1 ring-[#E05A2B]/40">
                  Custom
                </span>
              )}
            </div>
            {preset.description && (
              <p
                title={preset.description}
                className="truncate text-[10px] leading-tight text-[#A5ADBE]"
              >
                {preset.description}
              </p>
            )}
          </div>
        </div>
      </button>

      {preset.is_custom && (onDeleteCustomPreset || preset.author) && (
        <div className="flex min-w-0 items-center justify-between gap-1.5 border-t border-white/[0.06] bg-[#111318] px-2 py-1">
          <span
            title={preset.author ? `Author: ${preset.author}` : "Custom preset"}
            className="min-w-0 truncate text-[10px] leading-tight text-[#8F97A8]"
          >
            {preset.author ? `by ${preset.author}` : "Custom preset"}
          </span>
          {onDeleteCustomPreset && (
            <button
              type="button"
              disabled={isDeleting}
              aria-busy={isDeleting || undefined}
              aria-label={`Delete custom preset ${preset.name}`}
              title={`Delete custom preset ${preset.name}`}
              onClick={() => onDeleteCustomPreset(preset)}
              className={[
                "inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-md transition-colors sm:min-h-[24px] sm:min-w-[24px]",
                "bg-white/[0.04] text-[#8F97A8]",
                "enabled:hover:bg-[#E04F5F]/15 enabled:hover:text-[#F799A4]",
                "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                "disabled:cursor-not-allowed disabled:opacity-45",
              ].join(" ")}
            >
              {isDeleting ? (
                <Loader2 className="h-3 w-3 animate-spin text-[#F799A4]" aria-hidden="true" />
              ) : (
                <Trash2 className="h-3 w-3" aria-hidden="true" />
              )}
            </button>
          )}
        </div>
      )}
    </div>
  );
}

export function CameraPresetBrowser({
  presets,
  selectedPresetId,
  selectedCategory,
  onSelectCategory,
  onSelectPreset,
  loading = false,
  onOpenImportPreset,
  onDeleteCustomPreset,
  deletingPresetId = null,
}: CameraPresetBrowserProps) {
  const [searchQuery, setSearchQuery] = useState("");
  const searchInputId = useId();
  const normalizedQuery = searchQuery.trim().toLowerCase();

  const searchMatchedPresets = useMemo(() => {
    if (!normalizedQuery) {
      return presets;
    }
    return presets.filter((preset) => matchesSearchQuery(preset, normalizedQuery));
  }, [presets, normalizedQuery]);

  const categoryCounts = useMemo(() => {
    const counts: Record<PresetCategory | "all", number> = {
      all: searchMatchedPresets.length,
      push_pull: 0,
      dolly_track: 0,
      orbit_arc: 0,
      crane_aerial: 0,
      handheld_rig: 0,
      stylized_lens: 0,
    };
    for (const preset of searchMatchedPresets) {
      counts[preset.category] += 1;
    }
    return counts;
  }, [searchMatchedPresets]);

  const visiblePresets = useMemo(() => {
    if (selectedCategory === "all") {
      return searchMatchedPresets;
    }
    return searchMatchedPresets.filter((preset) => preset.category === selectedCategory);
  }, [searchMatchedPresets, selectedCategory]);

  const readyCount = useMemo(
    () => presets.filter((preset) => preset.readiness === "ready").length,
    [presets],
  );

  const hasActiveSearch = normalizedQuery.length > 0;
  const activeCategoryLabel =
    selectedCategory === "all" ? null : CATEGORY_LABELS[selectedCategory];

  const handleResetFilters = () => {
    setSearchQuery("");
    onSelectCategory("all");
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-[#111318]">
      {/* Flattened obsidian control header with a single bottom hairline */}
      <div className="shrink-0 space-y-2 border-b border-white/[0.06] bg-[#111318] px-2.5 pt-2.5 pb-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-baseline gap-2">
            <h2 className="truncate text-[11px] font-semibold uppercase tracking-[0.08em] text-[#ECEEF2]">
              Camera Presets
            </h2>
            <span className="font-mono-tabular shrink-0 text-[11px] text-[#7D8596]">
              {loading && presets.length === 0
                ? "Loading..."
                : `${readyCount}/${presets.length} ready`}
            </span>
          </div>

          {onOpenImportPreset && (
            <button
              type="button"
              onClick={onOpenImportPreset}
              aria-label="Import custom preset"
              className={[
                "inline-flex min-h-[44px] shrink-0 items-center gap-1 rounded-full border border-white/[0.09] bg-white/[0.04] px-2.5 py-1 text-[11px] font-medium leading-none text-[#D4D9E3] transition-colors sm:min-h-[26px]",
                "hover:border-white/[0.18] hover:bg-white/[0.08] hover:text-[#ECEEF2]",
                "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
              ].join(" ")}
            >
              <Upload className="h-3 w-3 shrink-0 text-[#9AA0AE]" aria-hidden="true" />
              <span>Import</span>
            </button>
          )}
        </div>

        <div>
          <label htmlFor={searchInputId} className="sr-only">
            Filter camera presets
          </label>
          <div className="relative flex items-center">
            <Search
              className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-[#6F7788]"
              aria-hidden="true"
            />
            <input
              id={searchInputId}
              type="text"
              role="searchbox"
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
              placeholder="Search presets, moves, lenses..."
              className="min-h-[44px] w-full rounded-xl border border-white/[0.07] bg-[#0B0C10] py-1.5 pr-9 pl-8 text-xs text-[#ECEEF2] placeholder:text-[#6F7788] shadow-[inset_0_1px_2px_rgba(0,0,0,0.45)] transition-colors hover:border-white/[0.13] focus:border-[#E05A2B]/80 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] xl:min-h-[32px]"
            />
            {searchQuery.length > 0 && (
              <button
                type="button"
                onClick={() => setSearchQuery("")}
                aria-label="Clear preset search"
                className="absolute right-1 inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-lg text-[#7D8596] transition-colors hover:bg-white/[0.08] hover:text-[#ECEEF2] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] xl:min-h-[26px] xl:min-w-[26px]"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            )}
          </div>
        </div>

        <div
          role="group"
          aria-label="Camera preset categories"
          className="flex flex-wrap gap-1"
        >
          {CATEGORY_FILTER_OPTIONS.map((category) => {
            const isActive = selectedCategory === category.id;
            const count = categoryCounts[category.id];
            return (
              <button
                key={category.id}
                type="button"
                aria-pressed={isActive}
                title={`${category.label} (${count})`}
                onClick={() => onSelectCategory(category.id)}
                className={[
                  "inline-flex min-h-[44px] items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-medium leading-none transition-all duration-150 xl:min-h-[26px]",
                  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                  isActive
                    ? "border border-[#E05A2B]/70 bg-[#222631] text-[#ECEEF2] shadow-[inset_0_1px_0_rgba(255,255,255,0.06),0_0_12px_-4px_rgba(224,90,43,0.45)]"
                    : "border border-transparent bg-white/[0.04] text-[#9AA0AE] hover:bg-white/[0.08] hover:text-[#ECEEF2]",
                ].join(" ")}
              >
                <span>{category.label}</span>
                <span
                  aria-hidden="true"
                  className={[
                    "font-mono-tabular text-[10px]",
                    isActive ? "text-[#F59B7A]" : "text-[#6F7788]",
                  ].join(" ")}
                >
                  {count}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto p-2.5">
        {loading && presets.length === 0 ? (
          <div
            role="status"
            aria-busy="true"
            aria-label="Loading camera presets"
            className="space-y-2"
          >
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-2">
              {SKELETON_CARD_KEYS.map((skeletonKey) => (
                <div
                  key={skeletonKey}
                  aria-hidden="true"
                  className="overflow-hidden rounded-xl bg-[#0B0C10] ring-1 ring-white/[0.07]"
                >
                  <div className="aspect-video min-h-[96px] w-full animate-pulse bg-white/[0.05]" />
                </div>
              ))}
            </div>
            <span className="sr-only">Loading camera presets...</span>
          </div>
        ) : presets.length === 0 ? (
          <EmptyState
            compact
            icon={<Camera className="h-4 w-4" />}
            title="No camera presets available"
            description="Check that the local preset registry is loaded to browse camera motion presets."
          />
        ) : visiblePresets.length === 0 ? (
          <EmptyState
            compact
            icon={<Camera className="h-4 w-4" />}
            title="No matching camera presets"
            description={
              hasActiveSearch && activeCategoryLabel !== null
                ? `No presets match "${searchQuery.trim()}" in ${activeCategoryLabel}.`
                : hasActiveSearch
                  ? `No camera presets match "${searchQuery.trim()}".`
                  : activeCategoryLabel !== null
                    ? `No presets found in ${activeCategoryLabel}.`
                    : "No camera presets match the active filter."
            }
            actionLabel={
              hasActiveSearch && activeCategoryLabel !== null
                ? "Reset Filters"
                : hasActiveSearch
                  ? "Clear Search"
                  : "Show All Presets"
            }
            onAction={
              hasActiveSearch && activeCategoryLabel !== null
                ? handleResetFilters
                : hasActiveSearch
                  ? () => setSearchQuery("")
                  : () => onSelectCategory("all")
            }
          />
        ) : (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-2">
            {visiblePresets.map((preset) => (
              <CameraPresetCard
                key={preset.id}
                preset={preset}
                isSelected={preset.id === selectedPresetId}
                onSelect={onSelectPreset}
                onDeleteCustomPreset={onDeleteCustomPreset}
                isDeleting={deletingPresetId === preset.id}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
