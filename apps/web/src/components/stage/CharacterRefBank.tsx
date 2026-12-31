import { Check, Info, Loader2, Trash2, Upload, UserRound } from "lucide-react";
import type React from "react";
import { type ChangeEvent, useId, useRef } from "react";
import type { Asset } from "../../types/api";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";

export interface CharacterRefBankProps {
  characterRefs: Asset[];
  selectedRefIds: string[];
  onToggleSelectRef: (assetId: string) => void;
  onUploadRef: (file: File) => void | Promise<unknown>;
  onDeleteRef: (assetId: string) => void | Promise<unknown>;
  identityWeight: number;
  onIdentityWeightChange: (weight: number) => void;
  uploading?: boolean;
  deletingAssetId?: string | null;
  disabled?: boolean;
  maxSelection?: number;
}

const DEFAULT_MAX_SELECTION = 3;
const MIN_IDENTITY_WEIGHT = 0.1;
const MAX_IDENTITY_WEIGHT = 1.0;
const IDENTITY_WEIGHT_STEP = 0.05;
const DEFAULT_IDENTITY_WEIGHT = 0.75;

function extractFilenameStem(relPath: string, fallbackId: string): string {
  const normalized = relPath.replace(/\\/g, "/");
  const segments = normalized.split("/");
  const basename = segments[segments.length - 1] ?? "";
  const stem = basename.replace(/\.[^/.]+$/, "").trim();
  if (stem.length > 0) {
    return stem;
  }
  const shortId = fallbackId.trim().slice(0, 8);
  return shortId.length > 0 ? `portrait_${shortId}` : "portrait";
}

function formatDimensions(width: number | null, height: number | null): string {
  if (
    typeof width === "number" &&
    typeof height === "number" &&
    Number.isFinite(width) &&
    Number.isFinite(height) &&
    width > 0 &&
    height > 0
  ) {
    return `${Math.round(width)} x ${Math.round(height)}`;
  }
  return "--";
}

function clampIdentityWeight(value: number): number {
  if (!Number.isFinite(value)) {
    return DEFAULT_IDENTITY_WEIGHT;
  }
  const clamped = Math.min(MAX_IDENTITY_WEIGHT, Math.max(MIN_IDENTITY_WEIGHT, value));
  return Math.round(clamped * 100) / 100;
}

export function CharacterRefBank({
  characterRefs,
  selectedRefIds,
  onToggleSelectRef,
  onUploadRef,
  onDeleteRef,
  identityWeight = DEFAULT_IDENTITY_WEIGHT,
  onIdentityWeightChange,
  uploading = false,
  deletingAssetId = null,
  disabled = false,
  maxSelection = DEFAULT_MAX_SELECTION,
}: CharacterRefBankProps): React.JSX.Element {
  const baseId = useId();
  const headingId = `${baseId}-heading`;
  const weightSliderId = `${baseId}-identity-weight`;
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const effectiveMaxSelection = Math.max(1, Math.floor(maxSelection));
  const selectedCount = selectedRefIds.length;
  const atSelectionLimit = selectedCount >= effectiveMaxSelection;
  const safeIdentityWeight = clampIdentityWeight(identityWeight);
  const sliderDisabled = disabled || selectedCount === 0;

  const handleUploadTrigger = () => {
    fileInputRef.current?.click();
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      void onUploadRef(file);
    }
    event.target.value = "";
  };

  const handleIdentityWeightChange = (event: ChangeEvent<HTMLInputElement>) => {
    const parsed = Number.parseFloat(event.target.value);
    if (Number.isFinite(parsed)) {
      onIdentityWeightChange(clampIdentityWeight(parsed));
    }
  };

  return (
    <section
      aria-labelledby={headingId}
      className="min-w-0 space-y-3.5 rounded-xl border border-white/[0.07] bg-[#0B0C10] p-4"
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        aria-label="Upload character reference portrait"
        tabIndex={-1}
        disabled={disabled || uploading}
        onChange={handleFileChange}
        className="sr-only"
      />

      <div className="flex flex-wrap items-start justify-between gap-2.5">
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3
              id={headingId}
              className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#ECEEF2]"
            >
              Character Reference Bank
            </h3>
            <Badge
              tone={selectedCount > 0 ? "accent" : "neutral"}
              dot={selectedCount > 0}
              mono
              className={
                selectedCount > 0
                  ? "rounded-full border-[#E05A2B]/35 bg-[#E05A2B]/12"
                  : "rounded-full border-white/[0.08] bg-white/[0.04] text-[#9AA0AE]"
              }
            >
              {selectedCount} / {effectiveMaxSelection} active
            </Badge>
          </div>
          <p className="text-[11px] leading-relaxed text-[#8C93A3]">
            Upload 1 to {effectiveMaxSelection} portrait references to maintain subject identity
            across generated start frames via PuLID / IP-Adapter.
          </p>
        </div>

        <Button
          variant="secondary"
          size="sm"
          loading={uploading}
          disabled={disabled || uploading}
          onClick={handleUploadTrigger}
          leftIcon={<Upload className="h-3.5 w-3.5" aria-hidden="true" />}
          className="shrink-0 rounded-lg border-white/[0.1] bg-[#14171F] hover:border-white/[0.18] hover:bg-[#1C202B]"
        >
          Upload Portrait
        </Button>
      </div>

      {characterRefs.length === 0 ? (
        <div
          onClick={!disabled && !uploading ? handleUploadTrigger : undefined}
          className={[
            "flex flex-col items-center justify-center rounded-xl border border-dashed border-white/[0.12] bg-[#08090C]/85 px-4 py-6 text-center transition-colors",
            !disabled && !uploading
              ? "cursor-pointer hover:border-[#E05A2B]/50 hover:bg-[#08090C]"
              : "opacity-60",
          ].join(" ")}
        >
          <div
            className="mb-2.5 flex h-10 w-10 items-center justify-center rounded-full border border-white/[0.08] bg-white/[0.04] text-[#9AA0AE]"
            aria-hidden="true"
          >
            <UserRound className="h-4 w-4" />
          </div>
          <p className="text-xs font-medium text-[#ECEEF2]">
            No character references yet
          </p>
          <p className="mt-1 max-w-xs text-[11px] leading-relaxed text-[#8C93A3]">
            Upload a clear face or character portrait (PNG, JPG, or WebP) to lock subject identity
            across generated start frames.
          </p>
        </div>
      ) : (
        <div className="space-y-2.5">
          <ul
            role="list"
            aria-label="Character reference portraits"
            className="grid grid-cols-2 gap-2.5 sm:grid-cols-3"
          >
            {characterRefs.map((asset) => {
              const selectionIndex = selectedRefIds.indexOf(asset.id);
              const isSelected = selectionIndex !== -1;
              const isDeleting = deletingAssetId === asset.id;
              const label = extractFilenameStem(asset.rel_path, asset.id);
              const dimensionsText = formatDimensions(asset.width, asset.height);
              const isSelectDisabled =
                disabled || isDeleting || (!isSelected && atSelectionLimit);
              const isDeleteDisabled = disabled || isDeleting;

              return (
                <li
                  key={asset.id}
                  className={[
                    "flex min-w-0 flex-col overflow-hidden rounded-xl border transition-all",
                    isSelected
                      ? "border-[#E05A2B]/85 bg-[#14171F] ring-1 ring-[#E05A2B]/45"
                      : "border-white/[0.08] bg-[#111318]",
                    !isSelected && !isSelectDisabled ? "hover:border-white/[0.18]" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                >
                  <button
                    type="button"
                    aria-pressed={isSelected}
                    disabled={isSelectDisabled}
                    onClick={() => onToggleSelectRef(asset.id)}
                    title={
                      isSelected
                        ? `Unbind ${label}`
                        : atSelectionLimit
                          ? `Maximum of ${effectiveMaxSelection} references active`
                          : `Bind ${label}`
                    }
                    className={[
                      "group flex min-h-[44px] w-full min-w-0 flex-1 flex-col text-left transition-colors",
                      "focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                      "disabled:cursor-not-allowed disabled:opacity-50",
                    ].join(" ")}
                  >
                    <div className="relative aspect-[4/3] w-full overflow-hidden bg-[#08090C]">
                      <img
                        src={asset.media_url}
                        alt={`Character reference ${label}`}
                        draggable={false}
                        className="h-full w-full object-cover object-top transition-transform duration-200 group-hover:scale-[1.02]"
                      />

                      {isSelected && (
                        <span className="absolute left-2 top-2 inline-flex items-center gap-1 rounded-full border border-[#E05A2B]/45 bg-[#08090C]/80 px-2 py-0.5 text-[10px] font-medium leading-4 text-[#F59B7A] backdrop-blur-md">
                          <span
                            className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#E05A2B]"
                            aria-hidden="true"
                          />
                          Bound
                        </span>
                      )}

                      {isSelected && (
                        <span
                          aria-hidden="true"
                          className="font-mono-tabular absolute right-2 top-2 rounded-full border border-[#E05A2B]/60 bg-[#08090C]/85 px-1.5 py-0.5 text-[10px] font-medium leading-none text-[#ECEEF2] backdrop-blur-md"
                        >
                          #{selectionIndex + 1}
                        </span>
                      )}
                    </div>

                    <div className="flex min-w-0 flex-col gap-0.5 px-2.5 pb-2 pt-2">
                      <span
                        className="truncate text-xs font-medium text-[#ECEEF2]"
                        title={label}
                      >
                        {label}
                      </span>
                      <span className="font-mono-tabular truncate text-[11px] text-[#8C93A3]">
                        {dimensionsText}
                      </span>
                    </div>
                  </button>

                  <div className="flex min-w-0 items-center justify-between gap-1.5 border-t border-white/[0.06] bg-[#0D0F14] px-2.5 py-1.5">
                    <span className="truncate text-[11px] text-[#8C93A3]">
                      {isSelected ? (
                        <span className="inline-flex items-center gap-1 font-medium text-[#F59B7A]">
                          <Check className="h-3 w-3 shrink-0" aria-hidden="true" />
                          <span>Active</span>
                        </span>
                      ) : atSelectionLimit ? (
                        "Limit reached"
                      ) : (
                        "Click to bind"
                      )}
                    </span>

                    <button
                      type="button"
                      disabled={isDeleteDisabled}
                      aria-busy={isDeleting || undefined}
                      aria-label={`Delete character reference ${label}`}
                      title={`Delete ${label}`}
                      onClick={() => {
                        void onDeleteRef(asset.id);
                      }}
                      className={[
                        "inline-flex min-h-[44px] min-w-[44px] sm:min-h-[30px] sm:min-w-[30px] shrink-0 items-center justify-center rounded-lg border transition-colors",
                        "border-white/[0.07] bg-white/[0.03] text-[#8C93A3]",
                        "enabled:hover:border-[#E04F5F]/55 enabled:hover:bg-[#E04F5F]/14 enabled:hover:text-[#F799A4]",
                        "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                        "disabled:cursor-not-allowed disabled:opacity-45",
                      ].join(" ")}
                    >
                      {isDeleting ? (
                        <Loader2
                          className="h-3.5 w-3.5 animate-spin text-[#E04F5F]"
                          aria-hidden="true"
                        />
                      ) : (
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      )}
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>

          {atSelectionLimit && (
            <p
              role="status"
              className="flex items-center gap-2 rounded-lg border border-[#E2A93B]/30 bg-[#E2A93B]/10 px-3 py-2 text-[11px] leading-snug text-[#F0C05E]"
            >
              <Info className="h-3.5 w-3.5 shrink-0 text-[#E2A93B]" aria-hidden="true" />
              <span>
                Maximum of {effectiveMaxSelection} character references bound. Deselect an active
                portrait to bind another.
              </span>
            </p>
          )}
        </div>
      )}

      <div className="space-y-1.5 border-t border-white/[0.06] pt-3">
        <div className="flex items-center justify-between gap-2">
          <label
            htmlFor={weightSliderId}
            className="text-xs font-medium text-[#C8CEDB]"
          >
            Identity Weight
          </label>
          <output
            htmlFor={weightSliderId}
            className="font-mono-tabular text-xs font-medium text-[#ECEEF2]"
          >
            {safeIdentityWeight.toFixed(2)}
          </output>
        </div>

        <input
          id={weightSliderId}
          type="range"
          min={MIN_IDENTITY_WEIGHT}
          max={MAX_IDENTITY_WEIGHT}
          step={IDENTITY_WEIGHT_STEP}
          value={safeIdentityWeight}
          disabled={sliderDisabled}
          aria-valuetext={`${safeIdentityWeight.toFixed(2)} identity weight`}
          onChange={handleIdentityWeightChange}
          className={[
            "min-h-[44px] sm:min-h-[30px] w-full cursor-pointer accent-[#E05A2B]",
            "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
            "disabled:cursor-not-allowed disabled:opacity-45",
          ].join(" ")}
        />

        <div className="font-mono-tabular flex items-center justify-between text-[10px] text-[#7D8596]">
          <span>0.10 Subtle</span>
          <span>1.00 Strict</span>
        </div>

        {selectedCount === 0 && (
          <p className="pt-0.5 text-[11px] text-[#8C93A3]">
            Bind at least one character portrait above to adjust PuLID / IP-Adapter identity
            weight.
          </p>
        )}
      </div>
    </section>
  );
}
