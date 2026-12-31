import {
  AlertCircle,
  CheckCircle2,
  FileJson,
  HardDrive,
  Link2,
  RotateCcw,
  ShieldCheck,
  Upload,
  X,
} from "lucide-react";
import type React from "react";
import {
  type ChangeEvent,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  importCustomPreset,
  validateCustomPresetDraft,
} from "../../api/advancedControlsClient";
import { RigSlateApiError } from "../../api/client";
import type {
  CameraPreset,
  CustomPresetImportRequest,
  DurationSec,
  EngineBackend,
  LensMm,
  PresetCategory,
  PresetControlMode,
  SpeedCurve,
} from "../../types/api";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { ErrorBanner } from "../ui/ErrorBanner";

export interface ImportPresetModalProps {
  open: boolean;
  onClose: () => void;
  onPresetImported: (preset: CameraPreset) => void;
}

type LoraSourceMode = "remote" | "local";

interface ModalErrorState {
  errorCode: string;
  message: string;
  primaryAction?: string;
  diagnosticDetails?: string | Record<string, unknown>;
}

const PRESET_ID_REGEX = /^[a-z0-9_]{3,48}$/;
const SHA256_HEX_REGEX = /^[0-9a-f]{64}$/i;
const HUGGING_FACE_PREFIX = "https://huggingface.co/";

const CATEGORY_OPTIONS: ReadonlyArray<{ value: PresetCategory; label: string }> = [
  { value: "push_pull", label: "Push / Pull" },
  { value: "dolly_track", label: "Dolly / Track" },
  { value: "orbit_arc", label: "Orbit / Arc" },
  { value: "crane_aerial", label: "Crane / Aerial" },
  { value: "handheld_rig", label: "Handheld / Rig" },
  { value: "stylized_lens", label: "Stylized / Lens" },
];

const SPEED_CURVE_OPTIONS: ReadonlyArray<{ value: SpeedCurve; label: string }> = [
  { value: "linear", label: "Linear" },
  { value: "ease_in", label: "Ease In" },
  { value: "ease_out", label: "Ease Out" },
  { value: "ease_in_out", label: "Ease In-Out" },
];

const LENS_OPTIONS: ReadonlyArray<{ value: LensMm; label: string }> = [
  { value: 24, label: "24mm (Wide)" },
  { value: 35, label: "35mm (Standard)" },
  { value: 50, label: "50mm (Natural)" },
  { value: 85, label: "85mm (Telephoto)" },
];

const DURATION_OPTIONS: ReadonlyArray<{ value: DurationSec; label: string }> = [
  { value: 3, label: "3 seconds" },
  { value: 5, label: "5 seconds" },
];

const ENGINE_OPTIONS: ReadonlyArray<{ value: EngineBackend; label: string }> = [
  { value: "wan22_i2v", label: "Wan 2.2 I2V" },
  { value: "wan21_i2v", label: "Wan 2.1 I2V" },
  { value: "ltx_i2v", label: "LTX I2V" },
  { value: "uni3c_3dcam", label: "Uni3C 3D Cam" },
  { value: "recammaster_v2v", label: "ReCamMaster V2V" },
];

const CONTROL_MODES: ReadonlyArray<PresetControlMode> = [
  "camera_lora",
  "uni3c",
  "recammaster",
];

const INPUT_BASE_CLASSES = [
  "min-h-[44px] sm:min-h-[36px] w-full min-w-0 rounded-lg border border-white/[0.08] bg-[#0B0C10] px-3 py-1.5",
  "text-xs text-[#ECEEF2] placeholder:text-[#6F7788] shadow-[inset_0_1px_2px_rgba(0,0,0,0.45)] transition-colors",
  "enabled:hover:border-white/[0.15] focus:border-[#E05A2B]/80",
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
  "disabled:cursor-not-allowed disabled:opacity-45",
].join(" ");

const NATIVE_SELECT_CLASSES = [
  "min-h-[44px] sm:min-h-[36px] w-full min-w-0 rounded-lg border border-white/[0.08] bg-[#0B0C10]",
  "px-2.5 py-1.5 text-xs font-medium text-[#ECEEF2] shadow-[inset_0_1px_2px_rgba(0,0,0,0.45)] transition-colors",
  "enabled:hover:border-white/[0.15] focus:border-[#E05A2B]/80",
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
  "disabled:cursor-not-allowed disabled:opacity-45",
].join(" ");

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isPresetCategory(value: unknown): value is PresetCategory {
  return CATEGORY_OPTIONS.some((option) => option.value === value);
}

function isSpeedCurve(value: unknown): value is SpeedCurve {
  return SPEED_CURVE_OPTIONS.some((option) => option.value === value);
}

function isLensMm(value: unknown): value is LensMm {
  return LENS_OPTIONS.some((option) => option.value === value);
}

function isDurationSec(value: unknown): value is DurationSec {
  return DURATION_OPTIONS.some((option) => option.value === value);
}

function isEngineBackend(value: unknown): value is EngineBackend {
  return ENGINE_OPTIONS.some((option) => option.value === value);
}

function isControlMode(value: unknown): value is PresetControlMode {
  return CONTROL_MODES.some((mode) => mode === value);
}

function parseNumericDraft(raw: string): number {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return Number.NaN;
  }
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : Number.NaN;
}

function readFileAsText(file: File): Promise<string> {
  if (typeof file.text === "function") {
    return file.text();
  }
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      resolve(typeof reader.result === "string" ? reader.result : "");
    };
    reader.onerror = () => {
      reject(new Error("Unable to read the selected preset JSON file."));
    };
    reader.readAsText(file);
  });
}

function isSafeLoraFilename(filename: string): boolean {
  const hasUnsafePathSegment =
    filename.includes("/") ||
    filename.includes("\\") ||
    filename.includes("..") ||
    filename.includes(":") ||
    filename.includes("\0");
  return (
    filename.length > 0 &&
    filename.trim() === filename &&
    !hasUnsafePathSegment &&
    filename.endsWith(".safetensors") &&
    filename !== ".safetensors"
  );
}

function normalizeImportError(error: unknown): ModalErrorState {
  if (error instanceof RigSlateApiError) {
    return {
      errorCode: error.errorCode,
      message: error.message || "Unable to import custom camera preset.",
      primaryAction: error.primaryAction || undefined,
      diagnosticDetails: error.diagnosticDetail ?? {
        error_code: error.errorCode,
        status: error.status,
        message: error.message,
      },
    };
  }
  if (error instanceof Error) {
    return {
      errorCode: "PRESET_IMPORT_FAILED",
      message: error.message.trim() || "Unable to import custom camera preset.",
      diagnosticDetails: error.stack ?? error.message,
    };
  }
  return {
    errorCode: "PRESET_IMPORT_FAILED",
    message: "Unable to import custom camera preset.",
    diagnosticDetails: String(error),
  };
}

export function ImportPresetModal({
  open,
  onClose,
  onPresetImported,
}: ImportPresetModalProps): React.JSX.Element | null {
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const descriptionId = `${baseId}-description`;
  const formId = `${baseId}-form`;
  const presetIdInputId = `${baseId}-preset-id`;
  const displayNameInputId = `${baseId}-display-name`;
  const authorInputId = `${baseId}-author`;
  const categorySelectId = `${baseId}-category`;
  const licenseInputId = `${baseId}-license`;
  const descriptionTextareaId = `${baseId}-preset-description`;
  const loraFilenameInputId = `${baseId}-lora-filename`;
  const downloadUrlInputId = `${baseId}-download-url`;
  const sha256InputId = `${baseId}-sha256`;
  const minStrengthInputId = `${baseId}-min-strength`;
  const defaultStrengthInputId = `${baseId}-default-strength`;
  const maxStrengthInputId = `${baseId}-max-strength`;
  const promptPrefixInputId = `${baseId}-prompt-prefix`;
  const promptSuffixInputId = `${baseId}-prompt-suffix`;
  const speedCurveSelectId = `${baseId}-speed-curve`;
  const lensSelectId = `${baseId}-lens`;
  const durationSelectId = `${baseId}-duration`;
  const validationHeadingId = `${baseId}-validation-heading`;

  const dialogRef = useRef<HTMLDivElement | null>(null);
  const scrollBodyRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const wasOpenRef = useRef<boolean>(false);

  const [schemaVersion, setSchemaVersion] = useState<string>("1.0");
  const [presetId, setPresetId] = useState<string>("");
  const [displayName, setDisplayName] = useState<string>("");
  const [author, setAuthor] = useState<string>("");
  const [category, setCategory] = useState<PresetCategory>("dolly_track");
  const [license, setLicense] = useState<string>("MIT");
  const [description, setDescription] = useState<string>("");
  const [engineCompat, setEngineCompat] = useState<EngineBackend[]>(["wan22_i2v"]);
  const [controlMode, setControlMode] = useState<PresetControlMode>("camera_lora");
  const [trajectoryTemplate, setTrajectoryTemplate] = useState<
    Record<string, unknown>
  >({});

  const [loraSource, setLoraSource] = useState<LoraSourceMode>("remote");
  const [loraFilename, setLoraFilename] = useState<string>("");
  const [downloadUrl, setDownloadUrl] = useState<string>("");
  const [sha256, setSha256] = useState<string>("");

  const [minStrengthInput, setMinStrengthInput] = useState<string>("0.3");
  const [defaultStrengthInput, setDefaultStrengthInput] = useState<string>("0.85");
  const [maxStrengthInput, setMaxStrengthInput] = useState<string>("1.3");

  const [promptPrefix, setPromptPrefix] = useState<string>("");
  const [promptSuffix, setPromptSuffix] = useState<string>("");
  const [speedCurve, setSpeedCurve] = useState<SpeedCurve>("ease_in_out");
  const [lensMm, setLensMm] = useState<LensMm>(35);
  const [durationSec, setDurationSec] = useState<DurationSec>(5);

  const [loadedFileName, setLoadedFileName] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [errorState, setErrorState] = useState<ModalErrorState | null>(null);

  const resetForm = useCallback(() => {
    setSchemaVersion("1.0");
    setPresetId("");
    setDisplayName("");
    setAuthor("");
    setCategory("dolly_track");
    setLicense("MIT");
    setDescription("");
    setEngineCompat(["wan22_i2v"]);
    setControlMode("camera_lora");
    setTrajectoryTemplate({});
    setLoraSource("remote");
    setLoraFilename("");
    setDownloadUrl("");
    setSha256("");
    setMinStrengthInput("0.3");
    setDefaultStrengthInput("0.85");
    setMaxStrengthInput("1.3");
    setPromptPrefix("");
    setPromptSuffix("");
    setSpeedCurve("ease_in_out");
    setLensMm(35);
    setDurationSec(5);
    setLoadedFileName(null);
    setErrorState(null);
  }, []);

  useEffect(() => {
    if (!open) {
      wasOpenRef.current = false;
      return;
    }
    if (wasOpenRef.current) {
      return;
    }
    wasOpenRef.current = true;
    resetForm();
  }, [open, resetForm]);

  useEffect(() => {
    if (!open) {
      return;
    }
    dialogRef.current?.focus();
  }, [open]);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
    };
  }, []);

  const handleRequestClose = useCallback(() => {
    if (isSubmitting) {
      return;
    }
    onClose();
  }, [isSubmitting, onClose]);

  useEffect(() => {
    if (!open) {
      return;
    }

    const handleWindowKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      if (!isSubmitting) {
        onClose();
      }
    };

    window.addEventListener("keydown", handleWindowKeyDown, true);
    return () => {
      window.removeEventListener("keydown", handleWindowKeyDown, true);
    };
  }, [open, isSubmitting, onClose]);

  const handleDialogKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      handleRequestClose();
      return;
    }

    if (event.key === "Tab" && dialogRef.current) {
      const focusables = dialogRef.current.querySelectorAll<HTMLElement>(
        'button:not([disabled]), [href], input:not([disabled]):not([tabindex="-1"]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
      );
      if (focusables.length === 0) {
        return;
      }
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (!first || !last) {
        return;
      }
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
  };

  const draftPayload = useMemo<CustomPresetImportRequest>(() => {
    const trimmedUrl = downloadUrl.trim();
    const trimmedSha = sha256.trim().toLowerCase();

    return {
      schema_version: schemaVersion.trim() || "1.0",
      id: presetId.trim(),
      name: displayName.trim(),
      author: author.trim().length > 0 ? author.trim() : null,
      license: license.trim(),
      category,
      description: description.trim(),
      engine_compat: engineCompat,
      control_mode: controlMode,
      lora: {
        filename: loraFilename.trim(),
        download_url:
          loraSource === "remote" && trimmedUrl.length > 0 ? trimmedUrl : null,
        sha256:
          loraSource === "remote" && trimmedSha.length > 0 ? trimmedSha : null,
        default_strength: parseNumericDraft(defaultStrengthInput),
        min_strength: parseNumericDraft(minStrengthInput),
        max_strength: parseNumericDraft(maxStrengthInput),
      },
      prompt_directives: {
        prefix: promptPrefix.trim(),
        suffix: promptSuffix.trim(),
      },
      defaults: {
        speed_curve: speedCurve,
        lens_mm: lensMm,
        duration_sec: durationSec,
      },
      trajectory_template: trajectoryTemplate,
    };
  }, [
    author,
    category,
    controlMode,
    defaultStrengthInput,
    description,
    displayName,
    downloadUrl,
    durationSec,
    engineCompat,
    lensMm,
    license,
    loraFilename,
    loraSource,
    maxStrengthInput,
    minStrengthInput,
    presetId,
    promptPrefix,
    promptSuffix,
    schemaVersion,
    sha256,
    speedCurve,
    trajectoryTemplate,
  ]);

  const validationIssues = useMemo<string[]>(() => {
    const issues = [...validateCustomPresetDraft(draftPayload)];

    if ((draftPayload.license ?? "").trim().length === 0) {
      issues.push("License must not be empty.");
    }

    if (loraSource === "remote") {
      const hasUrl =
        typeof draftPayload.lora.download_url === "string" &&
        draftPayload.lora.download_url.trim().length > 0;
      const hasSha =
        typeof draftPayload.lora.sha256 === "string" &&
        draftPayload.lora.sha256.trim().length > 0;

      if (!hasUrl) {
        issues.push(
          "Remote LoRA download_url must start with https://huggingface.co/.",
        );
      }
      if (!hasSha && !issues.some((entry) => entry.toLowerCase().includes("sha256"))) {
        issues.push(
          "Remote LoRA presets must include a valid 64-character hexadecimal sha256 digest.",
        );
      }
    }

    return issues;
  }, [draftPayload, loraSource]);

  const checklistChecks = useMemo(() => {
    const idValid = PRESET_ID_REGEX.test(draftPayload.id);
    const nameValid = draftPayload.name.length > 0;
    const filenameValid = isSafeLoraFilename(draftPayload.lora.filename);
    const licenseValid = (draftPayload.license ?? "").length > 0;
    const enginesValid = draftPayload.engine_compat.length > 0;

    const { min_strength, default_strength, max_strength } = draftPayload.lora;
    const strengthsValid =
      Number.isFinite(min_strength) &&
      Number.isFinite(default_strength) &&
      Number.isFinite(max_strength) &&
      min_strength >= 0 &&
      max_strength <= 2 &&
      default_strength >= 0 &&
      default_strength <= 2 &&
      min_strength <= default_strength &&
      default_strength <= max_strength;

    const urlValue = draftPayload.lora.download_url ?? "";
    const shaValue = draftPayload.lora.sha256 ?? "";
    const sourceIntegrityValid =
      loraSource === "local"
        ? true
        : urlValue.startsWith(HUGGING_FACE_PREFIX) &&
          urlValue.length > HUGGING_FACE_PREFIX.length &&
          SHA256_HEX_REGEX.test(shaValue);

    return [
      {
        id: "identity",
        label: "Preset ID (^[a-z0-9_]{3,48}$) and display name",
        passed: idValid && nameValid,
      },
      {
        id: "filename",
        label: "Plain .safetensors LoRA filename without path separators",
        passed: filenameValid,
      },
      {
        id: "source",
        label:
          loraSource === "remote"
            ? "Verified https://huggingface.co/ URL and 64-hex SHA-256 checksum"
            : "Local LoRA file in models/loras/ (SHA-256 pinned on import)",
        passed: sourceIntegrityValid,
      },
      {
        id: "strengths",
        label: "LoRA strength bounds within [0.0, 2.0] and min <= default <= max",
        passed: strengthsValid,
      },
      {
        id: "metadata",
        label: "License and compatible engine backend declared",
        passed: licenseValid && enginesValid,
      },
    ];
  }, [draftPayload, loraSource]);

  const isFormValid = validationIssues.length === 0;
  const canSubmit = isFormValid && !isSubmitting;

  const handleLoadJsonClick = () => {
    fileInputRef.current?.click();
  };

  const handleJsonFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) {
      return;
    }

    setErrorState(null);

    let rawText = "";
    try {
      rawText = await readFileAsText(file);
    } catch (error: unknown) {
      setErrorState({
        errorCode: "FILE_READ_ERROR",
        message: `Unable to read "${file.name}". Check file permissions and try again.`,
        diagnosticDetails: error instanceof Error ? error.message : String(error),
      });
      return;
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(rawText) as unknown;
    } catch (error: unknown) {
      setErrorState({
        errorCode: "INVALID_PRESET_JSON",
        message: `Malformed JSON in "${file.name}". Fix syntax errors before importing.`,
        diagnosticDetails: error instanceof Error ? error.message : String(error),
      });
      scrollBodyRef.current?.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    if (!isRecord(parsed)) {
      setErrorState({
        errorCode: "INVALID_PRESET_JSON",
        message: `"${file.name}" must contain a top-level JSON object matching the .rigpreset.json schema.`,
        diagnosticDetails: `Parsed root type: ${Array.isArray(parsed) ? "array" : typeof parsed}`,
      });
      scrollBodyRef.current?.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    if (typeof parsed["schema_version"] === "string" && parsed["schema_version"].trim().length > 0) {
      setSchemaVersion(parsed["schema_version"].trim());
    } else {
      setSchemaVersion("1.0");
    }

    setPresetId(typeof parsed["id"] === "string" ? parsed["id"] : "");
    setDisplayName(typeof parsed["name"] === "string" ? parsed["name"] : "");
    setAuthor(typeof parsed["author"] === "string" ? parsed["author"] : "");
    setDescription(
      typeof parsed["description"] === "string" ? parsed["description"] : "",
    );
    setLicense(
      typeof parsed["license"] === "string" && parsed["license"].trim().length > 0
        ? parsed["license"]
        : "MIT",
    );

    if (isPresetCategory(parsed["category"])) {
      setCategory(parsed["category"]);
    }

    if (isControlMode(parsed["control_mode"])) {
      setControlMode(parsed["control_mode"]);
    } else {
      setControlMode("camera_lora");
    }

    if (Array.isArray(parsed["engine_compat"])) {
      const validEngines = parsed["engine_compat"].filter(isEngineBackend);
      setEngineCompat(validEngines.length > 0 ? validEngines : ["wan22_i2v"]);
    } else {
      setEngineCompat(["wan22_i2v"]);
    }

    if (isRecord(parsed["trajectory_template"])) {
      setTrajectoryTemplate(parsed["trajectory_template"]);
    } else {
      setTrajectoryTemplate({});
    }

    if (isRecord(parsed["lora"])) {
      const loraObj = parsed["lora"];
      setLoraFilename(
        typeof loraObj["filename"] === "string" ? loraObj["filename"] : "",
      );

      const rawUrl =
        typeof loraObj["download_url"] === "string"
          ? loraObj["download_url"].trim()
          : "";
      const rawSha =
        typeof loraObj["sha256"] === "string" ? loraObj["sha256"].trim() : "";

      if (rawUrl.length > 0) {
        setLoraSource("remote");
        setDownloadUrl(rawUrl);
        setSha256(rawSha);
      } else {
        setLoraSource("local");
        setDownloadUrl("");
        setSha256("");
      }

      if (
        typeof loraObj["min_strength"] === "number" &&
        Number.isFinite(loraObj["min_strength"])
      ) {
        setMinStrengthInput(String(loraObj["min_strength"]));
      } else {
        setMinStrengthInput("0.3");
      }

      if (
        typeof loraObj["default_strength"] === "number" &&
        Number.isFinite(loraObj["default_strength"])
      ) {
        setDefaultStrengthInput(String(loraObj["default_strength"]));
      } else {
        setDefaultStrengthInput("0.85");
      }

      if (
        typeof loraObj["max_strength"] === "number" &&
        Number.isFinite(loraObj["max_strength"])
      ) {
        setMaxStrengthInput(String(loraObj["max_strength"]));
      } else {
        setMaxStrengthInput("1.3");
      }
    } else {
      setLoraFilename("");
      setDownloadUrl("");
      setSha256("");
    }

    if (isRecord(parsed["prompt_directives"])) {
      const directives = parsed["prompt_directives"];
      setPromptPrefix(
        typeof directives["prefix"] === "string" ? directives["prefix"] : "",
      );
      setPromptSuffix(
        typeof directives["suffix"] === "string" ? directives["suffix"] : "",
      );
    } else {
      setPromptPrefix("");
      setPromptSuffix("");
    }

    if (isRecord(parsed["defaults"])) {
      const defaultsObj = parsed["defaults"];
      if (isSpeedCurve(defaultsObj["speed_curve"])) {
        setSpeedCurve(defaultsObj["speed_curve"]);
      }
      if (isLensMm(defaultsObj["lens_mm"])) {
        setLensMm(defaultsObj["lens_mm"]);
      }
      if (isDurationSec(defaultsObj["duration_sec"])) {
        setDurationSec(defaultsObj["duration_sec"]);
      }
    }

    setLoadedFileName(file.name);
  };

  const handleToggleEngine = (engine: EngineBackend) => {
    setEngineCompat((current) => {
      if (current.includes(engine)) {
        return current.filter((item) => item !== engine);
      }
      return [...current, engine];
    });
  };

  const handleCategoryChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const nextValue = event.target.value;
    if (isPresetCategory(nextValue)) {
      setCategory(nextValue);
    }
  };

  const handleSpeedCurveChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const nextValue = event.target.value;
    if (isSpeedCurve(nextValue)) {
      setSpeedCurve(nextValue);
    }
  };

  const handleLensChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const parsed = Number.parseInt(event.target.value, 10);
    if (isLensMm(parsed)) {
      setLensMm(parsed);
    }
  };

  const handleDurationChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const parsed = Number.parseInt(event.target.value, 10);
    if (isDurationSec(parsed)) {
      setDurationSec(parsed);
    }
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canSubmit) {
      return;
    }

    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setErrorState(null);
    setIsSubmitting(true);

    try {
      const imported = await importCustomPreset(draftPayload, controller.signal);
      if (controller.signal.aborted) {
        return;
      }
      onPresetImported(imported);
      onClose();
    } catch (error: unknown) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return;
      }
      setErrorState(normalizeImportError(error));
      scrollBodyRef.current?.scrollTo({ top: 0, behavior: "smooth" });
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      setIsSubmitting(false);
    }
  };

  if (!open) {
    return null;
  }

  const trimmedShaLength = sha256.trim().length;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#050608]/80 p-2.5 backdrop-blur-md sm:p-6"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !isSubmitting) {
          onClose();
        }
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={descriptionId}
        tabIndex={-1}
        onKeyDown={handleDialogKeyDown}
        className="flex max-h-[92vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#111318] text-[#ECEEF2] shadow-2xl outline-none"
      >
        <header className="flex shrink-0 items-start justify-between gap-3 border-b border-white/[0.06] bg-[#111318] px-5 py-4">
          <div className="flex min-w-0 flex-1 items-start gap-3">
            <div
              aria-hidden="true"
              className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-[#E05A2B]/12 text-[#E05A2B] ring-1 ring-[#E05A2B]/25"
            >
              <FileJson className="h-4 w-4" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-2">
                <h2
                  id={titleId}
                  className="text-sm font-semibold tracking-[0.02em] text-[#ECEEF2]"
                >
                  Import Custom Camera Preset
                </h2>
                <Badge
                  tone="neutral"
                  mono
                  className="rounded-md border-white/[0.08] bg-white/[0.04] text-[#9AA0AE]"
                >
                  .rigpreset.json
                </Badge>
              </div>
              <p id={descriptionId} className="mt-1 text-xs text-[#8F97A8]">
                Load a community .rigpreset.json manifest or author a custom camera LoRA
                preset with SHA-256 integrity verification.
              </p>
            </div>
          </div>

          <Button
            variant="ghost"
            size="sm"
            onClick={handleRequestClose}
            disabled={isSubmitting}
            aria-label="Close import preset dialog"
            className="min-h-[44px] min-w-[44px] shrink-0 rounded-lg px-2 text-[#8F97A8] hover:bg-white/[0.06] hover:text-[#ECEEF2] sm:min-h-[32px] sm:min-w-[32px]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </Button>
        </header>

        <div
          ref={scrollBodyRef}
          className="min-h-0 flex-1 space-y-5 overflow-x-hidden overflow-y-auto px-5 py-4"
        >
          {errorState && (
            <ErrorBanner
              errorCode={errorState.errorCode}
              message={errorState.message}
              onDismiss={() => setErrorState(null)}
              diagnosticDetails={errorState.diagnosticDetails}
            />
          )}

          <section className="flex flex-col gap-3 rounded-xl border border-dashed border-white/[0.11] bg-[#0B0C10]/85 px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,.rigpreset.json,application/json"
              aria-label="Load rigpreset JSON file"
              tabIndex={-1}
              disabled={isSubmitting}
              onChange={(event) => {
                void handleJsonFileChange(event);
              }}
              className="sr-only"
            />

            <div className="min-w-0 flex-1 space-y-0.5">
              <p className="text-xs font-medium text-[#ECEEF2]">
                Prefill from Preset File
              </p>
              <p className="truncate text-[11px] text-[#7D8596]">
                {loadedFileName
                  ? `Loaded ${loadedFileName}`
                  : "Select a .rigpreset.json file to populate all fields automatically."}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {loadedFileName && (
                <Button
                  variant="ghost"
                  size="sm"
                  disabled={isSubmitting}
                  onClick={resetForm}
                  leftIcon={<RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />}
                  className="rounded-lg text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2]"
                >
                  Reset
                </Button>
              )}
              <Button
                variant="secondary"
                size="sm"
                disabled={isSubmitting}
                onClick={handleLoadJsonClick}
                leftIcon={<Upload className="h-3.5 w-3.5" aria-hidden="true" />}
                className="rounded-lg border-white/[0.1] bg-white/[0.05] text-[#ECEEF2] hover:border-white/[0.18] hover:bg-white/[0.09]"
              >
                Load .rigpreset.json File
              </Button>
            </div>
          </section>

          <form
            id={formId}
            onSubmit={(event) => {
              void handleSubmit(event);
            }}
            className="min-w-0 divide-y divide-white/[0.06]"
            noValidate
          >
            <section className="min-w-0 space-y-3.5 pb-5">
              <h3 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#9AA0AE]">
                Preset Metadata
              </h3>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={presetIdInputId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Preset ID
                    <span className="ml-1 text-[#E05A2B]" aria-hidden="true">
                      *
                    </span>
                  </label>
                  <input
                    id={presetIdInputId}
                    type="text"
                    required
                    maxLength={48}
                    value={presetId}
                    disabled={isSubmitting}
                    onChange={(event) => setPresetId(event.target.value)}
                    placeholder="steadicam_corridor_follow"
                    autoComplete="off"
                    spellCheck={false}
                    className={`font-mono-tabular ${INPUT_BASE_CLASSES}`}
                  />
                  <p className="font-mono-tabular text-[11px] text-[#7D8596]">
                    Pattern: ^[a-z0-9_]&#123;3,48&#125;$
                  </p>
                </div>

                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={displayNameInputId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Display Name
                    <span className="ml-1 text-[#E05A2B]" aria-hidden="true">
                      *
                    </span>
                  </label>
                  <input
                    id={displayNameInputId}
                    type="text"
                    required
                    maxLength={100}
                    value={displayName}
                    disabled={isSubmitting}
                    onChange={(event) => setDisplayName(event.target.value)}
                    placeholder="Steadicam Corridor Follow"
                    className={INPUT_BASE_CLASSES}
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={authorInputId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Author
                  </label>
                  <input
                    id={authorInputId}
                    type="text"
                    maxLength={80}
                    value={author}
                    disabled={isSubmitting}
                    onChange={(event) => setAuthor(event.target.value)}
                    placeholder="Community creator"
                    className={INPUT_BASE_CLASSES}
                  />
                </div>

                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={categorySelectId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Category
                  </label>
                  <select
                    id={categorySelectId}
                    value={category}
                    disabled={isSubmitting}
                    onChange={handleCategoryChange}
                    style={{ colorScheme: "dark" }}
                    className={NATIVE_SELECT_CLASSES}
                  >
                    {CATEGORY_OPTIONS.map((option) => (
                      <option
                        key={option.value}
                        value={option.value}
                        className="bg-[#111318] text-[#ECEEF2]"
                      >
                        {option.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={licenseInputId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    License
                  </label>
                  <input
                    id={licenseInputId}
                    type="text"
                    maxLength={64}
                    value={license}
                    disabled={isSubmitting}
                    onChange={(event) => setLicense(event.target.value)}
                    placeholder="MIT"
                    className={INPUT_BASE_CLASSES}
                  />
                </div>
              </div>

              <div className="space-y-1">
                <label
                  htmlFor={descriptionTextareaId}
                  className="block text-xs font-medium text-[#D4D9E3]"
                >
                  Description
                </label>
                <textarea
                  id={descriptionTextareaId}
                  rows={2}
                  maxLength={400}
                  value={description}
                  disabled={isSubmitting}
                  onChange={(event) => setDescription(event.target.value)}
                  placeholder="Describe the camera rig movement, pacing, and ideal scene framing..."
                  className="min-h-[64px] w-full min-w-0 resize-y rounded-lg border border-white/[0.08] bg-[#0B0C10] px-3 py-2 text-xs leading-relaxed text-[#ECEEF2] placeholder:text-[#6F7788] shadow-[inset_0_1px_2px_rgba(0,0,0,0.45)] transition-colors enabled:hover:border-white/[0.15] focus:border-[#E05A2B]/80 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2] disabled:cursor-not-allowed disabled:opacity-45"
                />
              </div>

              <div className="space-y-1.5">
                <span className="block text-xs font-medium text-[#D4D9E3]">
                  Compatible Engines
                </span>
                <div
                  role="group"
                  aria-label="Compatible engine backends"
                  className="flex flex-wrap gap-1.5"
                >
                  {ENGINE_OPTIONS.map((option) => {
                    const active = engineCompat.includes(option.value);
                    return (
                      <button
                        key={option.value}
                        type="button"
                        aria-pressed={active}
                        disabled={isSubmitting}
                        onClick={() => handleToggleEngine(option.value)}
                        className={[
                          "inline-flex min-h-[44px] items-center rounded-full px-2.5 py-1 text-[11px] font-medium leading-none transition-all sm:min-h-[28px]",
                          "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                          "disabled:cursor-not-allowed disabled:opacity-45",
                          active
                            ? "border border-[#E05A2B]/70 bg-[#222631] text-[#ECEEF2] shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                            : "border border-transparent bg-white/[0.04] text-[#9AA0AE] hover:bg-white/[0.08] hover:text-[#ECEEF2]",
                        ].join(" ")}
                      >
                        {option.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            </section>

            <section className="min-w-0 space-y-3.5 py-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#9AA0AE]">
                  Camera LoRA Source &amp; Integrity
                </h3>
                <Badge
                  tone="neutral"
                  mono
                  className="rounded-md border-white/[0.08] bg-white/[0.04] text-[#9AA0AE]"
                >
                  .safetensors only
                </Badge>
              </div>

              <div
                role="group"
                aria-label="LoRA source mode"
                className="grid grid-cols-1 gap-1 rounded-xl border border-white/[0.07] bg-[#0B0C10] p-1 sm:grid-cols-2"
              >
                <button
                  type="button"
                  aria-pressed={loraSource === "remote"}
                  disabled={isSubmitting}
                  onClick={() => setLoraSource("remote")}
                  className={[
                    "inline-flex min-h-[44px] items-center justify-center gap-2 rounded-lg px-3 py-1.5 text-xs font-medium transition-all sm:min-h-[34px]",
                    "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                    "disabled:cursor-not-allowed disabled:opacity-45",
                    loraSource === "remote"
                      ? "bg-[#1D212B] text-[#ECEEF2] ring-1 ring-[#E05A2B]/60 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),0_2px_8px_rgba(0,0,0,0.35)]"
                      : "bg-transparent text-[#8F97A8] hover:bg-white/[0.04] hover:text-[#D4D9E3]",
                  ].join(" ")}
                >
                  <Link2
                    className={[
                      "h-3.5 w-3.5 shrink-0",
                      loraSource === "remote" ? "text-[#E05A2B]" : "text-[#7D8596]",
                    ].join(" ")}
                    aria-hidden="true"
                  />
                  <span>Remote Hugging Face URL</span>
                </button>

                <button
                  type="button"
                  aria-pressed={loraSource === "local"}
                  disabled={isSubmitting}
                  onClick={() => setLoraSource("local")}
                  className={[
                    "inline-flex min-h-[44px] items-center justify-center gap-2 rounded-lg px-3 py-1.5 text-xs font-medium transition-all sm:min-h-[34px]",
                    "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                    "disabled:cursor-not-allowed disabled:opacity-45",
                    loraSource === "local"
                      ? "bg-[#1D212B] text-[#ECEEF2] ring-1 ring-[#E05A2B]/60 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),0_2px_8px_rgba(0,0,0,0.35)]"
                      : "bg-transparent text-[#8F97A8] hover:bg-white/[0.04] hover:text-[#D4D9E3]",
                  ].join(" ")}
                >
                  <HardDrive
                    className={[
                      "h-3.5 w-3.5 shrink-0",
                      loraSource === "local" ? "text-[#E05A2B]" : "text-[#7D8596]",
                    ].join(" ")}
                    aria-hidden="true"
                  />
                  <span>Local LoRA in models/loras/</span>
                </button>
              </div>

              <div className="space-y-1">
                <label
                  htmlFor={loraFilenameInputId}
                  className="block text-xs font-medium text-[#D4D9E3]"
                >
                  LoRA Filename (.safetensors)
                  <span className="ml-1 text-[#E05A2B]" aria-hidden="true">
                    *
                  </span>
                </label>
                <input
                  id={loraFilenameInputId}
                  type="text"
                  required
                  maxLength={200}
                  value={loraFilename}
                  disabled={isSubmitting}
                  onChange={(event) => setLoraFilename(event.target.value)}
                  placeholder="wan_cam_steadicam_corridor.safetensors"
                  autoComplete="off"
                  spellCheck={false}
                  className={`font-mono-tabular ${INPUT_BASE_CLASSES}`}
                />
                <p className="text-[11px] text-[#7D8596]">
                  Plain filename ending in .safetensors with no folder path separators.
                </p>
              </div>

              {loraSource === "remote" ? (
                <div className="space-y-3">
                  <div className="space-y-1">
                    <label
                      htmlFor={downloadUrlInputId}
                      className="block text-xs font-medium text-[#D4D9E3]"
                    >
                      Download URL
                      <span className="ml-1 text-[#E05A2B]" aria-hidden="true">
                        *
                      </span>
                    </label>
                    <input
                      id={downloadUrlInputId}
                      type="url"
                      required
                      value={downloadUrl}
                      disabled={isSubmitting}
                      onChange={(event) => setDownloadUrl(event.target.value)}
                      placeholder="https://huggingface.co/org/repo/resolve/main/wan_cam_steadicam.safetensors"
                      autoComplete="off"
                      spellCheck={false}
                      className={`font-mono-tabular ${INPUT_BASE_CLASSES}`}
                    />
                    <p className="text-[11px] text-[#7D8596]">
                      Only pinned https://huggingface.co/ downloads are permitted.
                    </p>
                  </div>

                  <div className="space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <label
                        htmlFor={sha256InputId}
                        className="block text-xs font-medium text-[#D4D9E3]"
                      >
                        SHA-256 Checksum
                        <span className="ml-1 text-[#E05A2B]" aria-hidden="true">
                          *
                        </span>
                      </label>
                      <span
                        className={[
                          "font-mono-tabular text-[11px]",
                          SHA256_HEX_REGEX.test(sha256.trim())
                            ? "text-[#6FD9A1]"
                            : "text-[#7D8596]",
                        ].join(" ")}
                      >
                        {trimmedShaLength} / 64 hex
                      </span>
                    </div>
                    <input
                      id={sha256InputId}
                      type="text"
                      required
                      maxLength={64}
                      value={sha256}
                      disabled={isSubmitting}
                      onChange={(event) => setSha256(event.target.value)}
                      placeholder="64-character hexadecimal SHA-256 digest"
                      autoComplete="off"
                      spellCheck={false}
                      className={`font-mono-tabular ${INPUT_BASE_CLASSES}`}
                    />
                  </div>
                </div>
              ) : (
                <div
                  role="note"
                  className="flex items-start gap-2.5 rounded-xl border border-[#3FB97C]/25 bg-[#0C1612] px-3.5 py-2.5 text-xs text-[#C8CEDB]"
                >
                  <ShieldCheck
                    className="mt-0.5 h-4 w-4 shrink-0 text-[#3FB97C]"
                    aria-hidden="true"
                  />
                  <p className="leading-relaxed">
                    Place the weight file inside{" "}
                    <code className="font-mono-tabular rounded bg-white/[0.08] px-1.5 py-0.5 text-[11px] text-[#ECEEF2]">
                      models/loras/
                    </code>{" "}
                    before importing. RigSlate verifies the local .safetensors file and
                    pins its computed SHA-256 digest automatically on import.
                  </p>
                </div>
              )}

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={minStrengthInputId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Min LoRA Strength
                  </label>
                  <input
                    id={minStrengthInputId}
                    type="number"
                    inputMode="decimal"
                    min={0}
                    max={2}
                    step={0.05}
                    value={minStrengthInput}
                    disabled={isSubmitting}
                    onChange={(event) => setMinStrengthInput(event.target.value)}
                    className={`font-mono-tabular ${INPUT_BASE_CLASSES}`}
                  />
                </div>

                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={defaultStrengthInputId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Default LoRA Strength
                  </label>
                  <input
                    id={defaultStrengthInputId}
                    type="number"
                    inputMode="decimal"
                    min={0}
                    max={2}
                    step={0.05}
                    value={defaultStrengthInput}
                    disabled={isSubmitting}
                    onChange={(event) => setDefaultStrengthInput(event.target.value)}
                    className={`font-mono-tabular ${INPUT_BASE_CLASSES}`}
                  />
                </div>

                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={maxStrengthInputId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Max LoRA Strength
                  </label>
                  <input
                    id={maxStrengthInputId}
                    type="number"
                    inputMode="decimal"
                    min={0}
                    max={2}
                    step={0.05}
                    value={maxStrengthInput}
                    disabled={isSubmitting}
                    onChange={(event) => setMaxStrengthInput(event.target.value)}
                    className={`font-mono-tabular ${INPUT_BASE_CLASSES}`}
                  />
                </div>
              </div>
            </section>

            <section className="min-w-0 space-y-3.5 py-5">
              <h3 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#9AA0AE]">
                Prompt Directives &amp; Camera Defaults
              </h3>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={promptPrefixInputId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Prompt Prefix
                  </label>
                  <input
                    id={promptPrefixInputId}
                    type="text"
                    maxLength={500}
                    value={promptPrefix}
                    disabled={isSubmitting}
                    onChange={(event) => setPromptPrefix(event.target.value)}
                    placeholder="smooth steadicam corridor follow shot"
                    className={INPUT_BASE_CLASSES}
                  />
                </div>

                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={promptSuffixInputId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Prompt Suffix
                  </label>
                  <input
                    id={promptSuffixInputId}
                    type="text"
                    maxLength={500}
                    value={promptSuffix}
                    disabled={isSubmitting}
                    onChange={(event) => setPromptSuffix(event.target.value)}
                    placeholder="steady gimbal horizon, subtle parallax"
                    className={INPUT_BASE_CLASSES}
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={speedCurveSelectId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Speed Curve
                  </label>
                  <select
                    id={speedCurveSelectId}
                    value={speedCurve}
                    disabled={isSubmitting}
                    onChange={handleSpeedCurveChange}
                    style={{ colorScheme: "dark" }}
                    className={NATIVE_SELECT_CLASSES}
                  >
                    {SPEED_CURVE_OPTIONS.map((option) => (
                      <option
                        key={option.value}
                        value={option.value}
                        className="bg-[#111318] text-[#ECEEF2]"
                      >
                        {option.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={lensSelectId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Lens Default
                  </label>
                  <select
                    id={lensSelectId}
                    value={lensMm}
                    disabled={isSubmitting}
                    onChange={handleLensChange}
                    style={{ colorScheme: "dark" }}
                    className={`font-mono-tabular ${NATIVE_SELECT_CLASSES}`}
                  >
                    {LENS_OPTIONS.map((option) => (
                      <option
                        key={option.value}
                        value={option.value}
                        className="bg-[#111318] text-[#ECEEF2]"
                      >
                        {option.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="min-w-0 space-y-1">
                  <label
                    htmlFor={durationSelectId}
                    className="block text-xs font-medium text-[#D4D9E3]"
                  >
                    Duration Default
                  </label>
                  <select
                    id={durationSelectId}
                    value={durationSec}
                    disabled={isSubmitting}
                    onChange={handleDurationChange}
                    style={{ colorScheme: "dark" }}
                    className={`font-mono-tabular ${NATIVE_SELECT_CLASSES}`}
                  >
                    {DURATION_OPTIONS.map((option) => (
                      <option
                        key={option.value}
                        value={option.value}
                        className="bg-[#111318] text-[#ECEEF2]"
                      >
                        {option.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            </section>

            <section
              aria-labelledby={validationHeadingId}
              className="min-w-0 space-y-3 pt-5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3
                  id={validationHeadingId}
                  className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#9AA0AE]"
                >
                  Live Schema Validation Checklist
                </h3>
                {isFormValid ? (
                  <Badge tone="ready" dot>
                    Schema Valid
                  </Badge>
                ) : (
                  <Badge tone="warn" dot mono>
                    {validationIssues.length}{" "}
                    {validationIssues.length === 1 ? "issue" : "issues"}
                  </Badge>
                )}
              </div>

              <div className="space-y-2.5 rounded-xl border border-white/[0.06] bg-[#0B0C10]/70 p-3.5">
                <ul role="list" className="space-y-1.5">
                  {checklistChecks.map((item) => (
                    <li
                      key={item.id}
                      className="flex items-start gap-2 text-xs leading-snug"
                    >
                      {item.passed ? (
                        <CheckCircle2
                          className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#3FB97C]"
                          aria-hidden="true"
                        />
                      ) : (
                        <AlertCircle
                          className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#E2A93B]"
                          aria-hidden="true"
                        />
                      )}
                      <span
                        className={
                          item.passed ? "text-[#C8CEDB]" : "text-[#F0C05E]"
                        }
                      >
                        {item.label}
                      </span>
                    </li>
                  ))}
                </ul>

                {validationIssues.length > 0 && (
                  <div className="rounded-lg border border-[#E2A93B]/30 bg-[#1D170D] px-3 py-2">
                    <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#F0C05E]">
                      Unmet Requirements
                    </p>
                    <ul
                      role="list"
                      aria-label="Validation errors"
                      className="mt-1 space-y-1 text-xs text-[#ECEEF2]"
                    >
                      {validationIssues.map((issue) => (
                        <li key={issue} className="leading-snug break-words">
                          {issue}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </section>
          </form>
        </div>

        <footer className="flex shrink-0 flex-col-reverse gap-2 border-t border-white/[0.06] bg-[#0D0F14] px-5 py-3.5 sm:flex-row sm:items-center sm:justify-between">
          <p className="font-mono-tabular truncate text-[11px] text-[#7D8596]">
            {loraSource === "remote" ? "Remote HF LoRA" : "Local models/loras/"} /{" "}
            {lensMm}mm / {durationSec}s
          </p>

          <div className="flex flex-col-reverse gap-2 sm:flex-row sm:items-center">
            <Button
              variant="secondary"
              size="md"
              disabled={isSubmitting}
              onClick={handleRequestClose}
              className="rounded-lg border-white/[0.09] bg-white/[0.04] hover:border-white/[0.16] hover:bg-white/[0.08]"
            >
              Cancel
            </Button>

            <Button
              type="submit"
              form={formId}
              variant="primary"
              size="md"
              loading={isSubmitting}
              disabled={!canSubmit}
              leftIcon={<Upload className="h-4 w-4" aria-hidden="true" />}
              className="rounded-lg"
            >
              Import Custom Preset
            </Button>
          </div>
        </footer>
      </div>
    </div>
  );
}
