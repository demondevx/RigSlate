import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Clapperboard,
  Clock,
  Cpu,
  RotateCcw,
  Sparkles,
  Upload,
  Wand2,
} from "lucide-react";
import type React from "react";
import {
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
  useEffect,
  useId,
  useRef,
  useState,
} from "react";
import { RigSlateApiError } from "../../api/client";
import { polishPrompt } from "../../api/filmsClient";
import type {
  FilmLengthPreset,
  PromptPolishResponse,
  VisualStyle,
} from "../../types/api";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";

export interface WelcomeHeroLaunchPayload {
  prompt: string;
  visualStyle: VisualStyle;
  title: string;
  targetDurationSec?: FilmLengthPreset;
}

export interface WelcomeHeroProps {
  onPlanAndDirect: (payload: WelcomeHeroLaunchPayload) => void | Promise<void>;
  launchingFilm?: boolean;
  onUploadStartFrame: (file: File) => void;
  uploadingStartFrame?: boolean;
  onOpenGpuSetup: () => void;
  onGenerateStartFrame?: () => void;
  activeTierLabel?: string | null;
  engineModeLabel?: string | null;
  className?: string;
}

interface StarterTemplateSpec {
  id: string;
  title: string;
  visualStyle: VisualStyle;
  styleLabel: string;
  durationSec: FilmLengthPreset;
  cameraMove: string;
  presetId: string;
  summary: string;
  prompt: string;
}

const MAX_PROMPT_LENGTH = 4000;
const MAX_POLISH_INPUT_LENGTH = 2000;
const MIN_POLISH_LENGTH = 3;

const VISUAL_STYLE_PILLS: ReadonlyArray<{
  value: VisualStyle;
  label: string;
}> = [
  { value: "live_action_realism", label: "Live-Action Realism" },
  { value: "anime_2d", label: "Anime / 2D" },
  { value: "cgi_3d", label: "3D CGI" },
  { value: "cartoon_stylized", label: "Cartoon / Stylized" },
  { value: "custom_raw", label: "Custom / Raw" },
];

export const WELCOME_STARTER_TEMPLATES: readonly StarterTemplateSpec[] = [
  {
    id: "dark_fantasy_dragon",
    title: "Dark Fantasy Dragon",
    visualStyle: "live_action_realism",
    styleLabel: "Live-Action Realism",
    durationSec: 10,
    cameraMove: "Dolly Push-In",
    presetId: "dolly_push_in",
    summary: "Snowy northern forest, ancient red-leaved tree, and black dragon in mist.",
    prompt:
      "Wide 35mm cinema shot of a snowy pine forest at overcast northern twilight, an ancient pale-barked weirwood tree with deep red leaves rising beside a frost-dusted direwolf banner snapping in the cold wind, as a colossal black dragon with jagged obsidian scales emerges slowly through rolling valley mist.",
  },
  {
    id: "mediterranean_coastline",
    title: "Mediterranean Coastline",
    visualStyle: "live_action_realism",
    styleLabel: "Live-Action Realism",
    durationSec: 30,
    cameraMove: "Crane Reveal",
    presetId: "crane_up_reveal",
    summary: "Golden-hour limestone cliffs, terraced harbor, and sailboats on turquoise water.",
    prompt:
      "Expansive golden-hour 35mm cinema shot overlooking sunlit Mediterranean limestone cliffs and a terraced stone harbor lined with warm terracotta villas, white sailing boats gliding across deep turquoise water as the camera rises above the harbor.",
  },
  {
    id: "anime_seaside_train",
    title: "Anime Seaside Train",
    visualStyle: "anime_2d",
    styleLabel: "Anime / 2D",
    durationSec: 10,
    cameraMove: "Truck Right",
    presetId: "truck_right",
    summary: "Cel-shaded silver commuter train gliding across a turquoise ocean viaduct at twilight.",
    prompt:
      "Theatrical 2D cel-shaded anime film scene of a sleek silver commuter train crossing a turquoise ocean viaduct at twilight, warm glowing cabin windows reflecting across crisp hand-painted water ripples under coral and lavender evening clouds.",
  },
];

function formatPolishError(error: unknown): string {
  if (error instanceof RigSlateApiError) {
    return error.message || "Unable to polish prompt right now.";
  }
  if (error instanceof Error && error.message.trim().length > 0) {
    return error.message;
  }
  return "Unable to polish prompt right now.";
}

export function WelcomeHero({
  onPlanAndDirect,
  launchingFilm = false,
  onUploadStartFrame,
  uploadingStartFrame = false,
  onOpenGpuSetup,
  onGenerateStartFrame,
  activeTierLabel = null,
  engineModeLabel = null,
  className = "",
}: WelcomeHeroProps): React.JSX.Element {
  const baseId = useId();
  const promptInputId = `${baseId}-prompt`;

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const polishAbortRef = useRef<AbortController | null>(null);

  const [prompt, setPrompt] = useState<string>("");
  const [visualStyle, setVisualStyle] =
    useState<VisualStyle>("live_action_realism");
  const [selectedTemplateId, setSelectedTemplateId] = useState<string | null>(
    null,
  );
  const [isPolishing, setIsPolishing] = useState<boolean>(false);
  const [polishResult, setPolishResult] = useState<PromptPolishResponse | null>(
    null,
  );
  const [polishError, setPolishError] = useState<string | null>(null);
  const [isDragActive, setIsDragActive] = useState<boolean>(false);

  useEffect(() => {
    return () => {
      polishAbortRef.current?.abort();
      polishAbortRef.current = null;
    };
  }, []);

  const selectedTemplate =
    WELCOME_STARTER_TEMPLATES.find((item) => item.id === selectedTemplateId) ??
    null;

  const canPolish =
    prompt.trim().length >= MIN_POLISH_LENGTH &&
    !isPolishing &&
    !launchingFilm;

  const handleSelectTemplate = (template: StarterTemplateSpec) => {
    polishAbortRef.current?.abort();
    polishAbortRef.current = null;
    setIsPolishing(false);
    setPolishResult(null);
    setPolishError(null);
    setSelectedTemplateId(template.id);
    setPrompt(template.prompt);
    setVisualStyle(template.visualStyle);
  };

  const handlePolishPrompt = async () => {
    const trimmed = prompt.trim();
    if (trimmed.length < MIN_POLISH_LENGTH || isPolishing || launchingFilm) {
      return;
    }

    polishAbortRef.current?.abort();
    const controller = new AbortController();
    polishAbortRef.current = controller;

    setPolishError(null);
    setIsPolishing(true);
    try {
      const result = await polishPrompt(
        {
          prompt: trimmed.slice(0, MAX_POLISH_INPUT_LENGTH),
          visual_style: visualStyle,
          ...(selectedTemplate ? { camera_preset_id: selectedTemplate.presetId } : {}),
        },
        controller.signal,
      );
      if (controller.signal.aborted) {
        return;
      }
      setPrompt(result.polished_prompt.slice(0, MAX_PROMPT_LENGTH));
      setPolishResult(result);
    } catch (error: unknown) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return;
      }
      setPolishError(formatPolishError(error));
    } finally {
      if (polishAbortRef.current === controller) {
        polishAbortRef.current = null;
      }
      setIsPolishing(false);
    }
  };

  const handleRevertPolish = () => {
    if (!polishResult) {
      return;
    }
    setPrompt(polishResult.original_prompt);
    setPolishResult(null);
    setPolishError(null);
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (launchingFilm || isPolishing) {
      return;
    }
    void onPlanAndDirect({
      prompt: prompt.trim(),
      visualStyle,
      title: selectedTemplate?.title ?? "",
      targetDurationSec: selectedTemplate?.durationSec,
    });
  };

  const handleFileInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) {
      return;
    }
    onUploadStartFrame(file);
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!isDragActive) {
      setIsDragActive(true);
    }
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
      return;
    }
    setIsDragActive(false);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragActive(false);
    const file = event.dataTransfer.files?.[0];
    if (file && file.type.startsWith("image/")) {
      onUploadStartFrame(file);
    }
  };

  return (
    <div
      data-testid="welcome-hero"
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={[
        "flex min-h-0 w-full max-w-full flex-1 flex-col overflow-x-hidden overflow-y-auto px-3 py-4 sm:px-5 sm:py-6",
        isDragActive ? "bg-[#E05A2B]/[0.05]" : "",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        aria-label="Upload start frame image"
        tabIndex={-1}
        disabled={uploadingStartFrame}
        onChange={handleFileInputChange}
        className="sr-only"
      />

      <div className="my-auto mx-auto w-full max-w-3xl min-w-0 space-y-5">
        {/* Editorial Dark-Room Header */}
        <header className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-2.5">
              <span
                aria-hidden="true"
                className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[#E05A2B]/35 bg-[#E05A2B]/14 text-[#E05A2B]"
              >
                <Clapperboard className="h-4 w-4" />
              </span>
              <h1 className="text-lg font-semibold tracking-[-0.02em] text-[#F2F4F8] sm:text-2xl">
                Direct your first local cinema film
              </h1>
            </div>

            {(activeTierLabel || engineModeLabel) && (
              <div className="flex flex-wrap items-center gap-1.5">
                {engineModeLabel && (
                  <Badge tone="neutral" mono>
                    {engineModeLabel}
                  </Badge>
                )}
                {activeTierLabel && (
                  <Badge tone="neutral" mono>
                    {activeTierLabel}
                  </Badge>
                )}
              </div>
            )}
          </div>

          <p className="max-w-2xl text-xs leading-relaxed text-[#A0A7B8] sm:text-[13px]">
            Write a scene or story premise, select a visual style, and plan an
            editable multi-shot film with camera blocking and synchronized audio.
          </p>
        </header>

        {/* Director Slate Prompt Composer */}
        <form
          onSubmit={handleSubmit}
          className={[
            "min-w-0 space-y-4 rounded-2xl border bg-[#111318] p-4 shadow-[0_18px_48px_rgba(0,0,0,0.45),inset_0_1px_0_rgba(255,255,255,0.03)] transition-colors sm:p-5",
            isDragActive ? "border-[#E05A2B]" : "border-white/[0.08]",
          ].join(" ")}
          noValidate
        >
          {/* Prompt Label + Polish Action */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label
                htmlFor={promptInputId}
                className="text-xs font-medium text-[#E5E8F0]"
              >
                Scene or film idea
              </label>

              <div className="flex items-center gap-2">
                <span className="font-mono-tabular text-[11px] text-[#8E96A8]">
                  {prompt.length} / {MAX_PROMPT_LENGTH}
                </span>

                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  data-testid="welcome-hero-polish-btn"
                  loading={isPolishing}
                  disabled={!canPolish}
                  onClick={() => {
                    void handlePolishPrompt();
                  }}
                  leftIcon={<Wand2 className="h-3.5 w-3.5" aria-hidden="true" />}
                  className="min-h-[44px] sm:min-h-[32px] rounded-lg border-white/[0.10] bg-[#171A21] text-[#F2F4F8] enabled:hover:border-[#E05A2B]/45 enabled:hover:bg-[#1E222C]"
                >
                  Polish Prompt
                </Button>
              </div>
            </div>

            <textarea
              id={promptInputId}
              data-testid="welcome-hero-prompt-input"
              rows={4}
              maxLength={MAX_PROMPT_LENGTH}
              value={prompt}
              disabled={launchingFilm || isPolishing}
              onChange={(event) => {
                setPrompt(event.target.value);
                if (selectedTemplateId !== null) {
                  setSelectedTemplateId(null);
                }
                if (polishError) {
                  setPolishError(null);
                }
              }}
              placeholder="Describe your scene, subject, lighting, and atmosphere. For example: A lone lantern-bearer steps onto a rain-soaked stone bridge at twilight as fog curls off the river."
              className="min-h-[104px] w-full min-w-0 resize-y rounded-xl border border-white/[0.08] bg-[#0B0C10] px-3.5 py-2.5 text-[13px] leading-relaxed text-[#F2F4F8] placeholder:text-[#7E8698] transition-colors enabled:hover:border-white/[0.16] focus:border-[#E05A2B]/70 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:opacity-50"
            />

            {/* Polish Error Feedback */}
            {polishError && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-lg border border-[#E04F5F]/35 bg-[#1C1215] px-3 py-2 text-xs text-[#F8A5AE]"
              >
                <AlertTriangle
                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#E04F5F]"
                  aria-hidden="true"
                />
                <span className="min-w-0 break-words">{polishError}</span>
              </div>
            )}

            {/* Polished Cinematography Cues + 1-Click Revert */}
            {polishResult && (
              <div
                data-testid="welcome-hero-polish-result"
                role="status"
                aria-live="polite"
                className="flex flex-col gap-2.5 rounded-xl border border-[#3FB97C]/25 bg-[#0E1713] px-3 py-2.5 sm:flex-row sm:items-center sm:justify-between"
              >
                <div className="min-w-0 space-y-1.5">
                  <div className="flex items-center gap-1.5 text-xs font-medium text-[#8DE4B6]">
                    <CheckCircle2
                      className="h-3.5 w-3.5 shrink-0 text-[#3FB97C]"
                      aria-hidden="true"
                    />
                    <span>Cinematography cues added</span>
                  </div>
                  {polishResult.added_cues.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {polishResult.added_cues.map((cue, index) => (
                        <span
                          key={`${cue}-${index}`}
                          className="inline-flex max-w-full items-center rounded-md border border-[#3FB97C]/22 bg-[#3FB97C]/10 px-2 py-0.5 text-[11px] font-medium text-[#C8F3DC]"
                        >
                          {cue}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  data-testid="welcome-hero-polish-revert-btn"
                  onClick={handleRevertPolish}
                  leftIcon={
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  }
                  className="min-h-[44px] sm:min-h-[32px] w-full shrink-0 rounded-lg border border-white/[0.10] bg-[#14171E] text-[#F2F4F8] enabled:hover:bg-[#1E222D] sm:w-auto"
                >
                  Revert
                </Button>
              </div>
            )}
          </div>

          {/* Visual Style Selector Pills */}
          <div className="space-y-2">
            <span className="block text-xs font-medium text-[#C8CEDB]">
              Visual style
            </span>
            <div
              role="group"
              aria-label="Visual style"
              className="flex flex-wrap gap-1.5"
            >
              {VISUAL_STYLE_PILLS.map((option) => {
                const active = visualStyle === option.value;
                return (
                  <button
                    key={option.value}
                    type="button"
                    data-testid={`welcome-hero-style-${option.value}`}
                    aria-pressed={active}
                    disabled={launchingFilm || isPolishing}
                    onClick={() => setVisualStyle(option.value)}
                    className={[
                      "inline-flex min-h-[44px] sm:min-h-[34px] items-center justify-center rounded-lg border px-3 text-xs font-medium transition-colors",
                      "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                      "disabled:cursor-not-allowed disabled:opacity-45",
                      active
                        ? "border-[#E05A2B] bg-[#E05A2B]/16 text-[#FFFFFF]"
                        : "border-white/[0.08] bg-[#171A21] text-[#B8BFCE] enabled:hover:border-white/[0.16] enabled:hover:text-[#F2F4F8]",
                    ].join(" ")}
                  >
                    {option.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Primary & Secondary Action Bar */}
          <div className="flex flex-col gap-2 border-t border-white/[0.06] pt-4 sm:flex-row sm:flex-wrap sm:items-center">
            <Button
              type="submit"
              variant="primary"
              size="md"
              data-testid="welcome-hero-direct-btn"
              loading={launchingFilm}
              disabled={isPolishing}
              leftIcon={
                <Clapperboard className="h-4 w-4" aria-hidden="true" />
              }
              className="min-h-[44px] w-full rounded-lg px-4 font-semibold sm:w-auto"
            >
              Plan & Direct Film
            </Button>

            <Button
              type="button"
              variant="secondary"
              size="md"
              data-testid="welcome-hero-upload-btn"
              loading={uploadingStartFrame}
              disabled={launchingFilm}
              onClick={() => fileInputRef.current?.click()}
              leftIcon={<Upload className="h-4 w-4" aria-hidden="true" />}
              className="min-h-[44px] w-full rounded-lg border-white/[0.10] bg-[#171A21] text-[#F2F4F8] enabled:hover:bg-[#20242E] sm:w-auto"
            >
              Upload Start Frame
            </Button>

            <Button
              type="button"
              variant="secondary"
              size="md"
              data-testid="welcome-hero-setup-btn"
              disabled={launchingFilm}
              onClick={onOpenGpuSetup}
              leftIcon={<Cpu className="h-4 w-4" aria-hidden="true" />}
              className="min-h-[44px] w-full rounded-lg border-white/[0.10] bg-[#171A21] text-[#F2F4F8] enabled:hover:bg-[#20242E] sm:w-auto"
            >
              Local GPU Setup
            </Button>

            {onGenerateStartFrame && (
              <Button
                type="button"
                variant="ghost"
                size="md"
                data-testid="welcome-hero-generate-frame-btn"
                disabled={launchingFilm}
                onClick={onGenerateStartFrame}
                leftIcon={<Sparkles className="h-4 w-4" aria-hidden="true" />}
                className="min-h-[44px] w-full rounded-lg text-[#B8BFCE] enabled:hover:bg-white/[0.06] enabled:hover:text-[#F2F4F8] sm:w-auto"
              >
                Generate Start Frame
              </Button>
            )}
          </div>
        </form>

        {/* 3 One-Click Starter Templates */}
        <section
          aria-label="Starter film templates"
          className="min-w-0 space-y-2.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-xs font-semibold text-[#D6DCE8]">
              One-click starter templates
            </h2>
            <span className="text-[11px] text-[#8E96A8]">
              Select a template to populate the brief above
            </span>
          </div>

          <div
            role="group"
            aria-label="One-click starter templates"
            className="grid min-w-0 grid-cols-1 gap-2.5 md:grid-cols-3"
          >
            {WELCOME_STARTER_TEMPLATES.map((template) => {
              const selected = selectedTemplateId === template.id;
              return (
                <button
                  key={template.id}
                  type="button"
                  data-testid={`welcome-hero-template-${template.id}`}
                  aria-pressed={selected}
                  disabled={launchingFilm || isPolishing}
                  onClick={() => handleSelectTemplate(template)}
                  className={[
                    "group flex min-h-[112px] min-w-0 flex-col justify-between gap-3 rounded-xl border p-3.5 text-left transition-colors",
                    "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                    "disabled:cursor-not-allowed disabled:opacity-45",
                    selected
                      ? "border-[#E05A2B] bg-[#181B24] shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                      : "border-white/[0.08] bg-[#111318] enabled:hover:border-white/[0.16] enabled:hover:bg-[#161922]",
                  ].join(" ")}
                >
                  <div className="min-w-0 space-y-1.5">
                    <div className="flex items-start justify-between gap-2">
                      <span className="text-[13px] font-semibold leading-snug text-[#F2F4F8]">
                        {template.title}
                      </span>
                      {selected && (
                        <span className="shrink-0 rounded-full border border-[#E05A2B]/40 bg-[#E05A2B]/15 px-2 py-0.5 text-[10px] font-medium text-[#F8B49B]">
                          Selected
                        </span>
                      )}
                    </div>
                    <p className="text-xs leading-relaxed text-[#9CA3B2]">
                      {template.summary}
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 border-t border-white/[0.06] pt-2 text-[11px] text-[#A0A7B8]">
                    <span className="truncate font-medium text-[#D0D5E2]">
                      {template.styleLabel}
                    </span>
                    <span className="font-mono-tabular inline-flex items-center gap-1">
                      <Clock className="h-3 w-3 shrink-0" aria-hidden="true" />
                      {template.durationSec}s
                    </span>
                    <span className="font-mono-tabular inline-flex items-center gap-1">
                      <Camera className="h-3 w-3 shrink-0" aria-hidden="true" />
                      {template.cameraMove}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      </div>
    </div>
  );
}
