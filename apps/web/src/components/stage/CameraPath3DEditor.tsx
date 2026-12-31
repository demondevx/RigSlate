import {
  Camera,
  Check,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
  X,
} from "lucide-react";
import type React from "react";
import {
  type ChangeEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import * as THREE from "three";
import { buildCameraTrajectoryExtrinsics } from "../../api/advancedControlsClient";
import type { CameraExtrinsicFrame, CameraKeyframe } from "../../types/api";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";

export interface CameraPath3DEditorProps {
  open: boolean;
  onClose: () => void;
  startFrameUrl: string | null;
  frameCount: number;
  initialTrajectory?: Record<string, unknown>[] | null;
  targetBackend: "uni3c_3dcam" | "recammaster_v2v";
  onApplyTrajectory: (
    extrinsics: CameraExtrinsicFrame[],
    targetBackend: "uni3c_3dcam" | "recammaster_v2v",
  ) => void;
}

type PathTemplateId =
  | "dolly_push"
  | "arc_orbit_90"
  | "crane_rise"
  | "dutch_track";

interface PathTemplateSpec {
  id: PathTemplateId;
  label: string;
  summary: string;
  keyframes: ReadonlyArray<Omit<CameraKeyframe, "id">>;
}

interface OrbitState {
  azimuth: number;
  polar: number;
  radius: number;
  targetX: number;
  targetY: number;
  targetZ: number;
}

interface DragOrbitSession {
  pointerId: number;
  startClientX: number;
  startClientY: number;
  startAzimuth: number;
  startPolar: number;
}

interface ThreeSceneHandles {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  trajectoryGroup: THREE.Group;
  scrubGroup: THREE.Group;
  startFrameMaterial: THREE.MeshBasicMaterial;
  activeTexture: THREE.Texture | null;
  rafId: number;
}

interface SvgPoint2D {
  x: number;
  y: number;
  depth: number;
}

const MIN_KEYFRAMES = 2;
const MAX_KEYFRAMES = 6;
const DEFAULT_FRAME_COUNT = 49;
const DEG_TO_RAD = Math.PI / 180;

const RANGE_LIMITS = {
  posX: { min: -4.0, max: 4.0, step: 0.1 },
  posY: { min: -2.5, max: 2.5, step: 0.1 },
  posZ: { min: 0.6, max: 6.0, step: 0.1 },
  pitch: { min: -45, max: 45, step: 1 },
  yaw: { min: -90, max: 90, step: 1 },
  roll: { min: -35, max: 35, step: 1 },
  fov: { min: 24, max: 90, step: 1 },
} as const;

const DEFAULT_ORBIT: OrbitState = {
  azimuth: 0.56,
  polar: 1.18,
  radius: 7.4,
  targetX: 0,
  targetY: 0,
  targetZ: 1.5,
};

const FLOOR_Y = -1.2;
const START_FRAME_WIDTH = 3.2;
const START_FRAME_HEIGHT = 1.8;

const PATH_TEMPLATES: readonly PathTemplateSpec[] = [
  {
    id: "dolly_push",
    label: "Dolly Push",
    summary: "Forward push-in toward frame center",
    keyframes: [
      { t: 0.0, position: [0.0, 0.0, 4.2], rotation_deg: [0, 0, 0], fov_deg: 50 },
      { t: 0.5, position: [0.0, 0.0, 2.8], rotation_deg: [0, 0, 0], fov_deg: 46 },
      { t: 1.0, position: [0.0, 0.0, 1.5], rotation_deg: [0, 0, 0], fov_deg: 42 },
    ],
  },
  {
    id: "arc_orbit_90",
    label: "Arc Orbit 90",
    summary: "90 deg orbital sweep centered on subject",
    keyframes: [
      { t: 0.0, position: [-2.4, 0.1, 2.4], rotation_deg: [-2, -45, 0], fov_deg: 48 },
      { t: 0.5, position: [0.0, 0.2, 3.4], rotation_deg: [-3, 0, 0], fov_deg: 48 },
      { t: 1.0, position: [2.4, 0.1, 2.4], rotation_deg: [-2, 45, 0], fov_deg: 48 },
    ],
  },
  {
    id: "crane_rise",
    label: "Crane Rise",
    summary: "Low-angle boom climb with downward pitch",
    keyframes: [
      { t: 0.0, position: [0.0, -0.9, 3.8], rotation_deg: [12, 0, 0], fov_deg: 50 },
      { t: 0.5, position: [0.0, 0.3, 3.3], rotation_deg: [-5, 0, 0], fov_deg: 48 },
      { t: 1.0, position: [0.0, 1.7, 2.8], rotation_deg: [-28, 0, 0], fov_deg: 46 },
    ],
  },
  {
    id: "dutch_track",
    label: "Dutch Track",
    summary: "Lateral track across frame with roll tilt",
    keyframes: [
      { t: 0.0, position: [-2.0, -0.1, 3.2], rotation_deg: [2, -20, -14], fov_deg: 45 },
      { t: 0.5, position: [0.0, 0.0, 2.9], rotation_deg: [0, 0, 0], fov_deg: 45 },
      { t: 1.0, position: [2.0, 0.1, 3.2], rotation_deg: [-2, 20, 14], fov_deg: 45 },
    ],
  },
];

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.min(max, Math.max(min, value));
}

function roundTo(value: number, decimals: number): number {
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

function formatSigned(value: number, decimals: number): string {
  const normalized = Math.abs(value) < 1e-6 ? 0 : value;
  const formatted = normalized.toFixed(decimals);
  return normalized > 0 ? `+${formatted}` : formatted;
}

function createKeyframesFromTemplate(
  templateId: PathTemplateId,
  idPrefix: string,
): CameraKeyframe[] {
  const template =
    PATH_TEMPLATES.find((item) => item.id === templateId) ?? PATH_TEMPLATES[0];
  if (!template) {
    return [
      {
        id: `${idPrefix}-0`,
        t: 0,
        position: [0, 0, 4.2],
        rotation_deg: [0, 0, 0],
        fov_deg: 50,
      },
      {
        id: `${idPrefix}-1`,
        t: 1,
        position: [0, 0, 1.5],
        rotation_deg: [0, 0, 0],
        fov_deg: 42,
      },
    ];
  }
  return template.keyframes.map((kf, index) => ({
    id: `${idPrefix}-${index}`,
    t: kf.t,
    position: [kf.position[0], kf.position[1], kf.position[2]],
    rotation_deg: [
      kf.rotation_deg[0],
      kf.rotation_deg[1],
      kf.rotation_deg[2],
    ],
    fov_deg: kf.fov_deg,
  }));
}

function readNumericTuple3(
  raw: unknown,
  fallback: readonly [number, number, number],
): [number, number, number] {
  if (!Array.isArray(raw) || raw.length < 3) {
    return [fallback[0], fallback[1], fallback[2]];
  }
  const a = raw[0];
  const b = raw[1];
  const c = raw[2];
  return [
    typeof a === "number" && Number.isFinite(a) ? a : fallback[0],
    typeof b === "number" && Number.isFinite(b) ? b : fallback[1],
    typeof c === "number" && Number.isFinite(c) ? c : fallback[2],
  ];
}

function sanitizeKeyframeValues(kf: CameraKeyframe): CameraKeyframe {
  return {
    id: kf.id,
    t: roundTo(clamp(kf.t, 0, 1), 3),
    position: [
      roundTo(clamp(kf.position[0], RANGE_LIMITS.posX.min, RANGE_LIMITS.posX.max), 2),
      roundTo(clamp(kf.position[1], RANGE_LIMITS.posY.min, RANGE_LIMITS.posY.max), 2),
      roundTo(clamp(kf.position[2], RANGE_LIMITS.posZ.min, RANGE_LIMITS.posZ.max), 2),
    ],
    rotation_deg: [
      roundTo(
        clamp(kf.rotation_deg[0], RANGE_LIMITS.pitch.min, RANGE_LIMITS.pitch.max),
        1,
      ),
      roundTo(
        clamp(kf.rotation_deg[1], RANGE_LIMITS.yaw.min, RANGE_LIMITS.yaw.max),
        1,
      ),
      roundTo(
        clamp(kf.rotation_deg[2], RANGE_LIMITS.roll.min, RANGE_LIMITS.roll.max),
        1,
      ),
    ],
    fov_deg: roundTo(clamp(kf.fov_deg, RANGE_LIMITS.fov.min, RANGE_LIMITS.fov.max), 1),
  };
}

function extractInitialKeyframes(
  initialTrajectory: Record<string, unknown>[] | null | undefined,
  idPrefix: string,
): { keyframes: CameraKeyframe[]; templateId: PathTemplateId | null } {
  if (!Array.isArray(initialTrajectory) || initialTrajectory.length === 0) {
    return {
      keyframes: createKeyframesFromTemplate("dolly_push", idPrefix),
      templateId: "dolly_push",
    };
  }

  const parsed: CameraKeyframe[] = [];
  const total = initialTrajectory.length;

  for (let i = 0; i < total; i += 1) {
    const entry = initialTrajectory[i];
    if (!entry || typeof entry !== "object") {
      continue;
    }
    const rawPos = entry["position"];
    if (!Array.isArray(rawPos) || rawPos.length < 3) {
      continue;
    }
    const position = readNumericTuple3(rawPos, [0, 0, 3.0]);
    const rotation = readNumericTuple3(entry["rotation_deg"], [0, 0, 0]);
    const rawFov = entry["fov_deg"];
    const fov = typeof rawFov === "number" && Number.isFinite(rawFov) ? rawFov : 48;
    const rawT = entry["t"];
    const fallbackT = total <= 1 ? 0 : i / (total - 1);
    const t = typeof rawT === "number" && Number.isFinite(rawT) ? rawT : fallbackT;

    parsed.push(
      sanitizeKeyframeValues({
        id: `${idPrefix}-${i}`,
        t,
        position,
        rotation_deg: rotation,
        fov_deg: fov,
      }),
    );
  }

  if (parsed.length === 0) {
    return {
      keyframes: createKeyframesFromTemplate("dolly_push", idPrefix),
      templateId: "dolly_push",
    };
  }

  parsed.sort((a, b) => a.t - b.t);

  if (parsed.length === 1) {
    const only = parsed[0];
    if (!only) {
      return {
        keyframes: createKeyframesFromTemplate("dolly_push", idPrefix),
        templateId: "dolly_push",
      };
    }
    return {
      keyframes: [
        { ...only, id: `${idPrefix}-0`, t: 0 },
        sanitizeKeyframeValues({
          ...only,
          id: `${idPrefix}-1`,
          t: 1,
          position: [
            only.position[0],
            only.position[1],
            clamp(only.position[2] - 1.2, RANGE_LIMITS.posZ.min, RANGE_LIMITS.posZ.max),
          ],
        }),
      ],
      templateId: null,
    };
  }

  if (parsed.length > MAX_KEYFRAMES) {
    const first = parsed[0];
    const mid = parsed[Math.floor((parsed.length - 1) / 2)];
    const last = parsed[parsed.length - 1];
    if (first && mid && last) {
      return {
        keyframes: [
          { ...first, id: `${idPrefix}-0`, t: 0 },
          { ...mid, id: `${idPrefix}-1`, t: 0.5 },
          { ...last, id: `${idPrefix}-2`, t: 1 },
        ],
        templateId: null,
      };
    }
  }

  const normalized = parsed.map((kf, index) => ({
    ...kf,
    id: `${idPrefix}-${index}`,
  }));
  const firstItem = normalized[0];
  const lastItem = normalized[normalized.length - 1];
  if (firstItem) {
    firstItem.t = 0;
  }
  if (lastItem) {
    lastItem.t = 1;
  }
  return { keyframes: normalized, templateId: null };
}

function formatKeyframeLabel(
  index: number,
  total: number,
  t: number,
): string {
  const tStr = t.toFixed(2);
  if (index === 0) {
    return `Start t=${tStr}`;
  }
  if (index === total - 1) {
    return `End t=${tStr}`;
  }
  if (total === 3 && index === 1) {
    return `Mid t=${tStr}`;
  }
  return `KF ${index + 1} t=${tStr}`;
}

function probeWebGL2Support(): boolean {
  if (typeof window === "undefined" || typeof document === "undefined") {
    return false;
  }
  if (
    typeof navigator !== "undefined" &&
    /jsdom/i.test(navigator.userAgent)
  ) {
    return false;
  }
  if (typeof WebGL2RenderingContext === "undefined") {
    return false;
  }
  try {
    const probeCanvas = document.createElement("canvas");
    const gl = probeCanvas.getContext("webgl2", {
      antialias: true,
      alpha: false,
    });
    if (!gl) {
      return false;
    }
    const loseExt = gl.getExtension("WEBGL_lose_context");
    if (loseExt) {
      loseExt.loseContext();
    }
    return true;
  } catch {
    return false;
  }
}

function disposeMaterial(material: THREE.Material): void {
  material.dispose();
}

function disposeObject3DTree(root: THREE.Object3D): void {
  const children = [...root.children];
  for (const child of children) {
    disposeObject3DTree(child);
    root.remove(child);
  }

  if (
    root instanceof THREE.Mesh ||
    root instanceof THREE.Line ||
    root instanceof THREE.LineSegments ||
    root instanceof THREE.Points
  ) {
    root.geometry.dispose();
    const mat = root.material;
    if (Array.isArray(mat)) {
      for (const item of mat) {
        disposeMaterial(item);
      }
    } else if (mat) {
      disposeMaterial(mat);
    }
  }
}

function applyOrbitToCamera(
  camera: THREE.PerspectiveCamera,
  orbit: OrbitState,
): void {
  const sinPolar = Math.sin(orbit.polar);
  const x = orbit.targetX + orbit.radius * sinPolar * Math.sin(orbit.azimuth);
  const y = orbit.targetY + orbit.radius * Math.cos(orbit.polar);
  const z = orbit.targetZ + orbit.radius * sinPolar * Math.cos(orbit.azimuth);
  camera.position.set(x, y, z);
  camera.lookAt(orbit.targetX, orbit.targetY, orbit.targetZ);
}

function buildCameraFrustumMesh(
  fovDeg: number,
  depth: number,
  colorHex: number,
  markerRadius: number,
  includeSightline: boolean,
): THREE.Group {
  const group = new THREE.Group();
  const clampedFov = clamp(fovDeg, RANGE_LIMITS.fov.min, RANGE_LIMITS.fov.max);
  const halfH = Math.tan((clampedFov * DEG_TO_RAD) / 2) * depth;
  const halfW = halfH * (16 / 9);
  const zNear = -depth;

  const upIndicatorBaseY = halfH + 0.03;
  const upIndicatorTipY = halfH + Math.max(0.09, halfH * 0.35);
  const upIndicatorHalfW = halfW * 0.28;

  const vertices = new Float32Array([
    // 4 pyramid rays from camera apex (0,0,0) to near frame corners
    0, 0, 0, -halfW, halfH, zNear,
    0, 0, 0, halfW, halfH, zNear,
    0, 0, 0, halfW, -halfH, zNear,
    0, 0, 0, -halfW, -halfH, zNear,
    // Near frame rectangle
    -halfW, halfH, zNear, halfW, halfH, zNear,
    halfW, halfH, zNear, halfW, -halfH, zNear,
    halfW, -halfH, zNear, -halfW, -halfH, zNear,
    -halfW, -halfH, zNear, -halfW, halfH, zNear,
    // Top "UP" orientation triangle so pitch and Dutch roll read unmistakably
    -upIndicatorHalfW, upIndicatorBaseY, zNear, 0, upIndicatorTipY, zNear,
    0, upIndicatorTipY, zNear, upIndicatorHalfW, upIndicatorBaseY, zNear,
    upIndicatorHalfW, upIndicatorBaseY, zNear, -upIndicatorHalfW, upIndicatorBaseY, zNear,
  ]);

  const frustumGeo = new THREE.BufferGeometry();
  frustumGeo.setAttribute("position", new THREE.BufferAttribute(vertices, 3));
  const frustumMat = new THREE.LineBasicMaterial({ color: colorHex });
  const frustumLines = new THREE.LineSegments(frustumGeo, frustumMat);
  group.add(frustumLines);

  const apexGeo = new THREE.SphereGeometry(markerRadius, 12, 12);
  const apexMat = new THREE.MeshBasicMaterial({ color: colorHex });
  const apexSphere = new THREE.Mesh(apexGeo, apexMat);
  group.add(apexSphere);

  if (includeSightline) {
    const rayGeo = new THREE.BufferGeometry();
    rayGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array([0, 0, -depth, 0, 0, -depth * 2.6]), 3),
    );
    const rayMat = new THREE.LineBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.55,
    });
    const rayLine = new THREE.Line(rayGeo, rayMat);
    group.add(rayLine);
  }

  return group;
}

function rotatePointXYZ(
  point: readonly [number, number, number],
  rotationDeg: readonly [number, number, number],
): [number, number, number] {
  const rx = rotationDeg[0] * DEG_TO_RAD;
  const ry = rotationDeg[1] * DEG_TO_RAD;
  const rz = rotationDeg[2] * DEG_TO_RAD;

  const cx = Math.cos(rx);
  const sx = Math.sin(rx);
  const cy = Math.cos(ry);
  const sy = Math.sin(ry);
  const cz = Math.cos(rz);
  const sz = Math.sin(rz);

  const [px, py, pz] = point;

  // R = Rx * Ry * Rz
  const x1 = cz * px - sz * py;
  const y1 = sz * px + cz * py;
  const z1 = pz;

  const x2 = cy * x1 + sy * z1;
  const y2 = y1;
  const z2 = -sy * x1 + cy * z1;

  const x3 = x2;
  const y3 = cx * y2 - sx * z2;
  const z3 = sx * y2 + cx * z2;

  return [x3, y3, z3];
}

function projectWorldToSvg(
  worldPos: readonly [number, number, number],
  orbit: OrbitState,
  viewWidth: number,
  viewHeight: number,
): SvgPoint2D {
  const sinPolar = Math.sin(orbit.polar);
  const camX = orbit.targetX + orbit.radius * sinPolar * Math.sin(orbit.azimuth);
  const camY = orbit.targetY + orbit.radius * Math.cos(orbit.polar);
  const camZ = orbit.targetZ + orbit.radius * sinPolar * Math.cos(orbit.azimuth);

  // Camera forward vector (pointing toward orbit target)
  const fx = orbit.targetX - camX;
  const fy = orbit.targetY - camY;
  const fz = orbit.targetZ - camZ;
  const fLen = Math.hypot(fx, fy, fz) || 1;
  const fwdX = fx / fLen;
  const fwdY = fy / fLen;
  const fwdZ = fz / fLen;

  // Right vector = normalize(cross(fwd, worldUp(0, 1, 0)))
  const rx = -fwdZ;
  const ry = 0;
  const rz = fwdX;
  const rLen = Math.hypot(rx, ry, rz) || 1;
  const rightX = rx / rLen;
  const rightY = ry / rLen;
  const rightZ = rz / rLen;

  // Camera up vector = cross(right, fwd)
  const upX = rightY * fwdZ - rightZ * fwdY;
  const upY = rightZ * fwdX - rightX * fwdZ;
  const upZ = rightX * fwdY - rightY * fwdX;

  const dx = worldPos[0] - camX;
  const dy = worldPos[1] - camY;
  const dz = worldPos[2] - camZ;

  const viewX = dx * rightX + dy * rightY + dz * rightZ;
  const viewY = dx * upX + dy * upY + dz * upZ;
  const viewZ = dx * fwdX + dy * fwdY + dz * fwdZ;

  const safeDepth = Math.max(0.4, viewZ);
  const focal = viewHeight * 1.15;
  return {
    x: viewWidth / 2 + (viewX / safeDepth) * focal,
    y: viewHeight / 2 - (viewY / safeDepth) * focal,
    depth: viewZ,
  };
}

interface SvgSchematicProps {
  keyframes: readonly CameraKeyframe[];
  selectedKeyframeId: string;
  onSelectKeyframe: (id: string) => void;
  sampledFrames: readonly CameraExtrinsicFrame[];
  scrubFrame: CameraExtrinsicFrame | null;
  startFrameUrl: string | null;
  orbit: OrbitState;
}

function SvgTrajectorySchematic({
  keyframes,
  selectedKeyframeId,
  onSelectKeyframe,
  sampledFrames,
  scrubFrame,
  startFrameUrl,
  orbit,
}: SvgSchematicProps): React.JSX.Element {
  const width = 640;
  const height = 360;

  const project = (pt: readonly [number, number, number]): SvgPoint2D =>
    projectWorldToSvg(pt, orbit, width, height);

  // Build studio floor grid lines at y = FLOOR_Y
  const gridLines: Array<{ x1: number; y1: number; x2: number; y2: number; major: boolean }> = [];
  for (let i = -4; i <= 4; i += 1) {
    const a = project([i, FLOOR_Y, -1.0]);
    const b = project([i, FLOOR_Y, 6.0]);
    gridLines.push({ x1: a.x, y1: a.y, x2: b.x, y2: b.y, major: i === 0 });
  }
  for (let z = -1; z <= 6; z += 1) {
    const a = project([-4, FLOOR_Y, z]);
    const b = project([4, FLOOR_Y, z]);
    gridLines.push({ x1: a.x, y1: a.y, x2: b.x, y2: b.y, major: z === 0 });
  }

  // Start-frame plane corners at z = 0
  const halfW = START_FRAME_WIDTH / 2;
  const halfH = START_FRAME_HEIGHT / 2;
  const sfTL = project([-halfW, halfH, 0]);
  const sfTR = project([halfW, halfH, 0]);
  const sfBR = project([halfW, -halfH, 0]);
  const sfBL = project([-halfW, -halfH, 0]);
  const sfPolygon = `${sfTL.x.toFixed(1)},${sfTL.y.toFixed(1)} ${sfTR.x.toFixed(1)},${sfTR.y.toFixed(1)} ${sfBR.x.toFixed(1)},${sfBR.y.toFixed(1)} ${sfBL.x.toFixed(1)},${sfBL.y.toFixed(1)}`;
  const sfLabelPos = project([0, halfH + 0.25, 0]);

  const sfMinX = Math.min(sfTL.x, sfTR.x, sfBR.x, sfBL.x);
  const sfMaxX = Math.max(sfTL.x, sfTR.x, sfBR.x, sfBL.x);
  const sfMinY = Math.min(sfTL.y, sfTR.y, sfBR.y, sfBL.y);
  const sfMaxY = Math.max(sfTL.y, sfTR.y, sfBR.y, sfBL.y);

  // Spline curve path & floor shadow projection
  const pathPoints = sampledFrames.map((frame) => project(frame.position));
  const floorShadowPoints = sampledFrames.map((frame) =>
    project([frame.position[0], FLOOR_Y, frame.position[2]]),
  );

  const buildPathD = (pts: readonly SvgPoint2D[]): string => {
    if (pts.length === 0) {
      return "";
    }
    return pts
      .map((pt, idx) => `${idx === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
      .join(" ");
  };

  const renderFrustumSvg = (
    key: string,
    pos: readonly [number, number, number],
    rotDeg: readonly [number, number, number],
    fovDeg: number,
    depth: number,
    strokeColor: string,
    label: string,
    isInteractive: boolean,
    isSelected: boolean,
    onSelect?: () => void,
  ) => {
    const fHalfH = Math.tan((clamp(fovDeg, 24, 90) * DEG_TO_RAD) / 2) * depth;
    const fHalfW = fHalfH * (16 / 9);
    const localCorners: ReadonlyArray<readonly [number, number, number]> = [
      [-fHalfW, fHalfH, -depth],
      [fHalfW, fHalfH, -depth],
      [fHalfW, -fHalfH, -depth],
      [-fHalfW, -fHalfH, -depth],
    ];

    const worldCorners = localCorners.map((corner) => {
      const rotated = rotatePointXYZ(corner, rotDeg);
      return [
        pos[0] + rotated[0],
        pos[1] + rotated[1],
        pos[2] + rotated[2],
      ] as [number, number, number];
    });

    const apex = project(pos);
    const floorBase = project([pos[0], FLOOR_Y, pos[2]]);
    const projectedCorners = worldCorners.map((corner) => project(corner));
    const c0 = projectedCorners[0];
    const c1 = projectedCorners[1];
    const c2 = projectedCorners[2];
    const c3 = projectedCorners[3];
    if (!c0 || !c1 || !c2 || !c3) {
      return null;
    }

    const nearPoly = `${c0.x.toFixed(1)},${c0.y.toFixed(1)} ${c1.x.toFixed(1)},${c1.y.toFixed(1)} ${c2.x.toFixed(1)},${c2.y.toFixed(1)} ${c3.x.toFixed(1)},${c3.y.toFixed(1)}`;

    return (
      <g
        key={key}
        onPointerDown={
          isInteractive
            ? (event) => {
                event.stopPropagation();
              }
            : undefined
        }
        onClick={
          isInteractive && onSelect
            ? (event) => {
                event.stopPropagation();
                onSelect();
              }
            : undefined
        }
        className={isInteractive ? "cursor-pointer" : undefined}
      >
        <line
          x1={apex.x}
          y1={apex.y}
          x2={floorBase.x}
          y2={floorBase.y}
          stroke={isSelected ? "#E05A2B" : "#2B313F"}
          strokeWidth={1}
          strokeDasharray="3 3"
          opacity={0.75}
        />
        {projectedCorners.map((corner, cornerIdx) => (
          <line
            key={`${key}-ray-${cornerIdx}`}
            x1={apex.x}
            y1={apex.y}
            x2={corner.x}
            y2={corner.y}
            stroke={strokeColor}
            strokeWidth={isSelected ? 1.8 : 1.3}
          />
        ))}
        <polygon
          points={nearPoly}
          fill={strokeColor}
          fillOpacity={isSelected ? 0.16 : 0.08}
          stroke={strokeColor}
          strokeWidth={isSelected ? 1.8 : 1.3}
        />
        <circle
          cx={apex.x}
          cy={apex.y}
          r={isSelected ? 5.5 : 4}
          fill={strokeColor}
          stroke="#08090C"
          strokeWidth={1.5}
        />
        <text
          x={apex.x + 8}
          y={apex.y - 7}
          fill={strokeColor}
          fontSize="10"
          fontFamily="JetBrains Mono, ui-monospace, monospace"
          fontWeight={600}
        >
          {label}
        </text>
      </g>
    );
  };

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label="Interactive 3D camera trajectory schematic preview"
      className="absolute inset-0 block h-full w-full bg-[#08090C]"
    >
      <g>
        {gridLines.map((line, index) => (
          <line
            key={`grid-${index}`}
            x1={line.x1}
            y1={line.y1}
            x2={line.x2}
            y2={line.y2}
            stroke={line.major ? "#2A303D" : "#151820"}
            strokeWidth={line.major ? 1.2 : 1}
          />
        ))}
      </g>

      <g>
        <polygon
          points={sfPolygon}
          fill="#111318"
          fillOpacity={0.94}
          stroke="#4C566A"
          strokeWidth={1.5}
        />
        {startFrameUrl && sfMaxX - sfMinX > 20 && sfMaxY - sfMinY > 12 && (
          <image
            href={startFrameUrl}
            x={sfMinX + 4}
            y={sfMinY + 4}
            width={Math.max(10, sfMaxX - sfMinX - 8)}
            height={Math.max(10, sfMaxY - sfMinY - 8)}
            preserveAspectRatio="xMidYMid slice"
            opacity={0.55}
          />
        )}
        <text
          x={sfLabelPos.x}
          y={sfLabelPos.y}
          textAnchor="middle"
          fill="#7D8596"
          fontSize="10"
          fontFamily="JetBrains Mono, ui-monospace, monospace"
        >
          START FRAME (z=0)
        </text>
      </g>

      {floorShadowPoints.length > 1 && (
        <path
          d={buildPathD(floorShadowPoints)}
          fill="none"
          stroke="#2B313F"
          strokeWidth={1.5}
          strokeDasharray="4 4"
        />
      )}

      {pathPoints.length > 1 && (
        <>
          <path
            d={buildPathD(pathPoints)}
            fill="none"
            stroke="#E05A2B"
            strokeOpacity={0.22}
            strokeWidth={6}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <path
            d={buildPathD(pathPoints)}
            fill="none"
            stroke="#E05A2B"
            strokeWidth={2.5}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </>
      )}

      {/* Keyframe frustums */}
      {keyframes.map((kf, idx) => {
        const selected = kf.id === selectedKeyframeId;
        return renderFrustumSvg(
          `kf-${kf.id}`,
          kf.position,
          kf.rotation_deg,
          kf.fov_deg,
          selected ? 0.62 : 0.48,
          selected ? "#E05A2B" : "#5BB8D4",
          `K${idx + 1}`,
          true,
          selected,
          () => onSelectKeyframe(kf.id),
        );
      })}

      {/* Live scrub preview frustum */}
      {scrubFrame &&
        renderFrustumSvg(
          "scrub-camera",
          scrubFrame.position,
          scrubFrame.rotation_deg,
          scrubFrame.fov_deg,
          0.7,
          "#3FB97C",
          `F${scrubFrame.frame + 1}`,
          false,
          true,
        )}
    </svg>
  );
}

interface AxisSliderProps {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  decimals: number;
  signed?: boolean;
  onChange: (nextValue: number) => void;
}

function AxisSlider({
  id,
  label,
  value,
  min,
  max,
  step,
  unit,
  decimals,
  signed = false,
  onChange,
}: AxisSliderProps): React.JSX.Element {
  const displayValue = signed
    ? `${formatSigned(value, decimals)}${unit}`
    : `${value.toFixed(decimals)}${unit}`;

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    const parsed = Number.parseFloat(event.target.value);
    if (Number.isFinite(parsed)) {
      onChange(clamp(parsed, min, max));
    }
  };

  return (
    <div className="flex min-h-[44px] flex-col justify-center gap-1.5 sm:min-h-[32px]">
      <div className="flex items-center justify-between gap-2 text-[11px]">
        <label htmlFor={id} className="font-medium text-[#9AA0AE]">
          {label}
        </label>
        <output
          htmlFor={id}
          className="font-mono-tabular text-[11px] font-medium text-[#ECEEF2]"
        >
          {displayValue}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={handleChange}
        className="h-2 w-full cursor-pointer rounded-full bg-white/[0.08] accent-[#E05A2B] sm:h-1.5"
      />
    </div>
  );
}

export function CameraPath3DEditor({
  open,
  onClose,
  startFrameUrl,
  frameCount,
  initialTrajectory,
  targetBackend,
  onApplyTrajectory,
}: CameraPath3DEditorProps): React.JSX.Element | null {
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const descriptionId = `${baseId}-description`;
  const scrubSliderId = `${baseId}-scrub`;
  const posXId = `${baseId}-pos-x`;
  const posYId = `${baseId}-pos-y`;
  const posZId = `${baseId}-pos-z`;
  const pitchId = `${baseId}-pitch`;
  const yawId = `${baseId}-yaw`;
  const rollId = `${baseId}-roll`;
  const fovId = `${baseId}-fov`;

  const dialogRef = useRef<HTMLDivElement | null>(null);
  const viewportWrapRef = useRef<HTMLDivElement | null>(null);
  const canvasHostRef = useRef<HTMLDivElement | null>(null);
  const threeRef = useRef<ThreeSceneHandles | null>(null);
  const orbitRef = useRef<OrbitState>({ ...DEFAULT_ORBIT });
  const dragSessionRef = useRef<DragOrbitSession | null>(null);
  const wasOpenRef = useRef<boolean>(false);
  const keyframeSeqRef = useRef<number>(10);

  const safeFrameCount = useMemo(() => {
    if (!Number.isFinite(frameCount) || frameCount < 1) {
      return DEFAULT_FRAME_COUNT;
    }
    return Math.floor(frameCount);
  }, [frameCount]);

  const initialHydrated = useMemo(
    () => extractInitialKeyframes(initialTrajectory, "init"),
    [initialTrajectory],
  );

  const [keyframes, setKeyframes] = useState<CameraKeyframe[]>(
    () => initialHydrated.keyframes,
  );
  const [selectedKeyframeId, setSelectedKeyframeId] = useState<string>(
    () => initialHydrated.keyframes[0]?.id ?? "init-0",
  );
  const [activeTemplateId, setActiveTemplateId] = useState<PathTemplateId | null>(
    () => initialHydrated.templateId,
  );
  const [scrubPercent, setScrubPercent] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [webglAvailable, setWebglAvailable] = useState<boolean>(() =>
    probeWebGL2Support(),
  );
  const [svgOrbit, setSvgOrbit] = useState<OrbitState>(() => ({ ...DEFAULT_ORBIT }));
  const [isDraggingViewport, setIsDraggingViewport] = useState<boolean>(false);

  // Re-hydrate trajectory cleanly whenever the dialog opens
  useEffect(() => {
    if (!open) {
      wasOpenRef.current = false;
      setIsPlaying(false);
      return;
    }
    if (wasOpenRef.current) {
      return;
    }
    wasOpenRef.current = true;
    const hydrated = extractInitialKeyframes(initialTrajectory, "open");
    setKeyframes(hydrated.keyframes);
    setSelectedKeyframeId(hydrated.keyframes[0]?.id ?? "open-0");
    setActiveTemplateId(hydrated.templateId);
    setScrubPercent(0);
    setIsPlaying(false);
    orbitRef.current = { ...DEFAULT_ORBIT };
    setSvgOrbit({ ...DEFAULT_ORBIT });
  }, [open, initialTrajectory]);

  // Focus dialog on open
  useEffect(() => {
    if (!open) {
      return;
    }
    dialogRef.current?.focus();
  }, [open]);

  // Escape key closes dialog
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
      onClose();
    };
    window.addEventListener("keydown", handleWindowKeyDown, true);
    return () => {
      window.removeEventListener("keydown", handleWindowKeyDown, true);
    };
  }, [open, onClose]);

  const sortedKeyframes = useMemo(
    () => [...keyframes].sort((a, b) => a.t - b.t),
    [keyframes],
  );

  const selectedKeyframe = useMemo(() => {
    return (
      sortedKeyframes.find((kf) => kf.id === selectedKeyframeId) ??
      sortedKeyframes[0] ??
      null
    );
  }, [sortedKeyframes, selectedKeyframeId]);

  const extrinsicFrames = useMemo(
    () => buildCameraTrajectoryExtrinsics(sortedKeyframes, safeFrameCount),
    [sortedKeyframes, safeFrameCount],
  );

  const splineSampleFrames = useMemo(
    () => buildCameraTrajectoryExtrinsics(sortedKeyframes, 64),
    [sortedKeyframes],
  );

  const scrubProgress = clamp(scrubPercent / 100, 0, 1);

  const activeFrameIndex = useMemo(() => {
    if (extrinsicFrames.length <= 1) {
      return 0;
    }
    return Math.min(
      extrinsicFrames.length - 1,
      Math.round(scrubProgress * (extrinsicFrames.length - 1)),
    );
  }, [extrinsicFrames.length, scrubProgress]);

  const activeScrubFrame = useMemo(() => {
    return extrinsicFrames[activeFrameIndex] ?? extrinsicFrames[0] ?? null;
  }, [extrinsicFrames, activeFrameIndex]);

  // Playback animation loop for Scrub Preview
  useEffect(() => {
    if (!open || !isPlaying) {
      return;
    }
    let rafId = 0;
    let lastTime = performance.now();
    const durationMs = 3600;

    const tick = (now: number) => {
      const delta = now - lastTime;
      lastTime = now;
      setScrubPercent((prev) => {
        const next = prev + (delta / durationMs) * 100;
        return next >= 100 ? next % 100 : next;
      });
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [open, isPlaying]);

  // Initialize and tear down Three.js WebGLRenderer with strict GPU disposal
  useEffect(() => {
    if (!open) {
      return;
    }
    const host = canvasHostRef.current;
    if (!host) {
      return;
    }

    if (!probeWebGL2Support()) {
      setWebglAvailable(false);
      return;
    }

    let renderer: THREE.WebGLRenderer | null = null;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    } catch {
      renderer = null;
    }

    if (!renderer) {
      setWebglAvailable(false);
      return;
    }

    const activeRenderer = renderer;
    const viewportEl = viewportWrapRef.current;

    const measureViewportSize = (): { width: number; height: number } => {
      const target = viewportEl ?? host;
      const rect = target.getBoundingClientRect();
      const width = Math.round(rect.width || target.clientWidth || host.clientWidth);
      const height = Math.round(
        rect.height || target.clientHeight || host.clientHeight,
      );
      return { width, height };
    };

    const initialDpr = Math.min(window.devicePixelRatio || 1, 2);
    setWebglAvailable(true);
    activeRenderer.setPixelRatio(initialDpr);
    activeRenderer.setClearColor(0x08090c, 1);
    activeRenderer.outputColorSpace = THREE.SRGBColorSpace;
    activeRenderer.domElement.style.display = "block";
    activeRenderer.domElement.style.width = "100%";
    activeRenderer.domElement.style.height = "100%";

    host.replaceChildren(activeRenderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x08090c);

    const measuredInitial = measureViewportSize();
    const initialWidth = measuredInitial.width >= 1 ? measuredInitial.width : 640;
    const initialHeight = measuredInitial.height >= 1 ? measuredInitial.height : 360;
    const camera = new THREE.PerspectiveCamera(
      45,
      initialWidth / initialHeight,
      0.1,
      100,
    );
    activeRenderer.setSize(initialWidth, initialHeight, false);
    applyOrbitToCamera(camera, orbitRef.current);

    const grid = new THREE.GridHelper(12, 16, 0x2a303d, 0x151820);
    grid.position.set(0, FLOOR_Y, 1.5);
    scene.add(grid);

    const axes = new THREE.AxesHelper(1.25);
    axes.position.set(0, FLOOR_Y + 0.01, 0);
    scene.add(axes);

    const planeGeo = new THREE.PlaneGeometry(START_FRAME_WIDTH, START_FRAME_HEIGHT);
    const startFrameMaterial = new THREE.MeshBasicMaterial({
      color: 0x111318,
      side: THREE.DoubleSide,
    });
    const startFramePlane = new THREE.Mesh(planeGeo, startFrameMaterial);
    startFramePlane.position.set(0, 0, 0);
    scene.add(startFramePlane);

    const borderGeo = new THREE.EdgesGeometry(planeGeo);
    const borderMat = new THREE.LineBasicMaterial({ color: 0x4c566a });
    const borderLines = new THREE.LineSegments(borderGeo, borderMat);
    borderLines.position.set(0, 0, 0.002);
    scene.add(borderLines);

    const trajectoryGroup = new THREE.Group();
    scene.add(trajectoryGroup);

    const scrubGroup = new THREE.Group();
    scene.add(scrubGroup);

    const handles: ThreeSceneHandles = {
      renderer: activeRenderer,
      scene,
      camera,
      trajectoryGroup,
      scrubGroup,
      startFrameMaterial,
      activeTexture: null,
      rafId: 0,
    };
    threeRef.current = handles;

    let lastWidth = initialWidth;
    let lastHeight = initialHeight;
    let lastDpr = initialDpr;

    const syncRendererSize = (overrideWidth?: number, overrideHeight?: number) => {
      const measured =
        overrideWidth !== undefined && overrideHeight !== undefined
          ? {
              width: Math.round(overrideWidth),
              height: Math.round(overrideHeight),
            }
          : measureViewportSize();
      if (measured.width < 1 || measured.height < 1) {
        return;
      }
      const nextDpr = Math.min(window.devicePixelRatio || 1, 2);
      if (
        measured.width === lastWidth &&
        measured.height === lastHeight &&
        nextDpr === lastDpr
      ) {
        return;
      }
      lastWidth = measured.width;
      lastHeight = measured.height;
      lastDpr = nextDpr;
      activeRenderer.setPixelRatio(nextDpr);
      camera.aspect = measured.width / measured.height;
      camera.updateProjectionMatrix();
      activeRenderer.setSize(measured.width, measured.height, false);
      activeRenderer.render(scene, camera);
    };

    const handleWindowResize = () => {
      syncRendererSize();
    };

    let resizeObserver: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      resizeObserver = new ResizeObserver((entries) => {
        const entry = entries[entries.length - 1];
        if (
          entry &&
          entry.contentRect.width >= 1 &&
          entry.contentRect.height >= 1
        ) {
          syncRendererSize(entry.contentRect.width, entry.contentRect.height);
        } else {
          syncRendererSize();
        }
      });
      resizeObserver.observe(host);
      if (viewportEl && viewportEl !== host) {
        resizeObserver.observe(viewportEl);
      }
    }
    window.addEventListener("resize", handleWindowResize);

    const initialResizeRafId = window.requestAnimationFrame(() => {
      syncRendererSize();
    });

    const renderLoop = () => {
      applyOrbitToCamera(camera, orbitRef.current);
      activeRenderer.render(scene, camera);
      handles.rafId = window.requestAnimationFrame(renderLoop);
    };
    handles.rafId = window.requestAnimationFrame(renderLoop);

    return () => {
      window.cancelAnimationFrame(initialResizeRafId);
      window.cancelAnimationFrame(handles.rafId);
      window.removeEventListener("resize", handleWindowResize);
      if (resizeObserver) {
        resizeObserver.disconnect();
      }
      if (handles.activeTexture) {
        handles.activeTexture.dispose();
        handles.activeTexture = null;
      }
      handles.startFrameMaterial.map = null;
      disposeObject3DTree(scene);
      activeRenderer.dispose();
      if (activeRenderer.domElement.parentNode === host) {
        host.removeChild(activeRenderer.domElement);
      }
      if (threeRef.current === handles) {
        threeRef.current = null;
      }
    };
  }, [open]);

  // Load and dispose start-frame texture cleanly on URL change or unmount
  useEffect(() => {
    const handles = threeRef.current;
    if (!open || !webglAvailable || !handles) {
      return;
    }

    const clearTexture = () => {
      if (handles.activeTexture) {
        handles.activeTexture.dispose();
        handles.activeTexture = null;
      }
      handles.startFrameMaterial.map = null;
      handles.startFrameMaterial.color.setHex(0x111318);
      handles.startFrameMaterial.needsUpdate = true;
    };

    if (!startFrameUrl) {
      clearTexture();
      return;
    }

    let cancelled = false;
    const loader = new THREE.TextureLoader();
    loader.setCrossOrigin("anonymous");
    loader.load(
      startFrameUrl,
      (loadedTexture) => {
        if (cancelled || threeRef.current !== handles) {
          loadedTexture.dispose();
          return;
        }
        if (handles.activeTexture) {
          handles.activeTexture.dispose();
        }
        loadedTexture.colorSpace = THREE.SRGBColorSpace;
        handles.activeTexture = loadedTexture;
        handles.startFrameMaterial.map = loadedTexture;
        handles.startFrameMaterial.color.setHex(0xffffff);
        handles.startFrameMaterial.needsUpdate = true;
      },
      undefined,
      () => {
        if (!cancelled && threeRef.current === handles) {
          clearTexture();
        }
      },
    );

    return () => {
      cancelled = true;
      if (threeRef.current === handles) {
        clearTexture();
      }
    };
  }, [open, startFrameUrl, webglAvailable]);

  // Sync 3D keyframe frustums and CatmullRomCurve3 trajectory tube
  useEffect(() => {
    const handles = threeRef.current;
    if (!open || !webglAvailable || !handles) {
      return;
    }

    const { trajectoryGroup } = handles;
    disposeObject3DTree(trajectoryGroup);

    if (splineSampleFrames.length >= 2) {
      const curvePoints = splineSampleFrames.map(
        (frame) =>
          new THREE.Vector3(
            frame.position[0],
            frame.position[1],
            frame.position[2],
          ),
      );
      const curve = new THREE.CatmullRomCurve3(curvePoints);

      const tubeGeo = new THREE.TubeGeometry(curve, 64, 0.024, 8, false);
      const tubeMat = new THREE.MeshBasicMaterial({
        color: 0xe05a2b,
        transparent: true,
        opacity: 0.95,
      });
      trajectoryGroup.add(new THREE.Mesh(tubeGeo, tubeMat));

      const shadowPoints = curve
        .getPoints(64)
        .map((pt) => new THREE.Vector3(pt.x, FLOOR_Y + 0.015, pt.z));
      const shadowGeo = new THREE.BufferGeometry().setFromPoints(shadowPoints);
      const shadowMat = new THREE.LineBasicMaterial({
        color: 0x323949,
        transparent: true,
        opacity: 0.7,
      });
      trajectoryGroup.add(new THREE.Line(shadowGeo, shadowMat));
    }

    for (const kf of sortedKeyframes) {
      const isSelected = kf.id === selectedKeyframe?.id;
      const frustumColor = isSelected ? 0xe05a2b : 0x5bb8d4;
      const frustum = buildCameraFrustumMesh(
        kf.fov_deg,
        isSelected ? 0.56 : 0.44,
        frustumColor,
        isSelected ? 0.06 : 0.042,
        false,
      );
      frustum.position.set(kf.position[0], kf.position[1], kf.position[2]);
      frustum.rotation.set(
        kf.rotation_deg[0] * DEG_TO_RAD,
        kf.rotation_deg[1] * DEG_TO_RAD,
        kf.rotation_deg[2] * DEG_TO_RAD,
        "XYZ",
      );
      trajectoryGroup.add(frustum);

      const dropGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(kf.position[0], kf.position[1], kf.position[2]),
        new THREE.Vector3(kf.position[0], FLOOR_Y + 0.01, kf.position[2]),
      ]);
      const dropMat = new THREE.LineBasicMaterial({
        color: isSelected ? 0xe05a2b : 0x282e3b,
        transparent: true,
        opacity: isSelected ? 0.7 : 0.75,
      });
      trajectoryGroup.add(new THREE.Line(dropGeo, dropMat));
    }
  }, [open, webglAvailable, sortedKeyframes, selectedKeyframe?.id, splineSampleFrames]);

  // Sync live scrub preview frustum along the trajectory
  useEffect(() => {
    const handles = threeRef.current;
    if (!open || !webglAvailable || !handles) {
      return;
    }

    const { scrubGroup } = handles;
    disposeObject3DTree(scrubGroup);

    if (!activeScrubFrame) {
      return;
    }

    const scrubFrustum = buildCameraFrustumMesh(
      activeScrubFrame.fov_deg,
      0.66,
      0x3fb97c,
      0.068,
      true,
    );
    scrubFrustum.position.set(
      activeScrubFrame.position[0],
      activeScrubFrame.position[1],
      activeScrubFrame.position[2],
    );
    scrubFrustum.rotation.set(
      activeScrubFrame.rotation_deg[0] * DEG_TO_RAD,
      activeScrubFrame.rotation_deg[1] * DEG_TO_RAD,
      activeScrubFrame.rotation_deg[2] * DEG_TO_RAD,
      "XYZ",
    );
    scrubGroup.add(scrubFrustum);
  }, [open, webglAvailable, activeScrubFrame]);

  // Non-passive wheel listener for smooth viewport zoom without scrolling page
  useEffect(() => {
    if (!open) {
      return;
    }
    const wrap = viewportWrapRef.current;
    if (!wrap) {
      return;
    }

    const handleWheel = (event: WheelEvent) => {
      event.preventDefault();
      const nextRadius = clamp(orbitRef.current.radius + event.deltaY * 0.005, 2.5, 18.0);
      orbitRef.current = { ...orbitRef.current, radius: nextRadius };
      if (!webglAvailable) {
        setSvgOrbit({ ...orbitRef.current });
      }
    };

    wrap.addEventListener("wheel", handleWheel, { passive: false });
    return () => {
      wrap.removeEventListener("wheel", handleWheel);
    };
  }, [open, webglAvailable]);

  const handleViewportPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (event.button !== 0 && event.pointerType === "mouse") {
        return;
      }
      if (typeof event.currentTarget.setPointerCapture === "function") {
        try {
          event.currentTarget.setPointerCapture(event.pointerId);
        } catch {
          // Ignore synthetic pointer events without active capture target
        }
      }
      dragSessionRef.current = {
        pointerId: event.pointerId,
        startClientX: event.clientX,
        startClientY: event.clientY,
        startAzimuth: orbitRef.current.azimuth,
        startPolar: orbitRef.current.polar,
      };
      setIsDraggingViewport(true);
    },
    [],
  );

  const handleViewportPointerMove = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const session = dragSessionRef.current;
      if (!session || session.pointerId !== event.pointerId) {
        return;
      }
      const dx = event.clientX - session.startClientX;
      const dy = event.clientY - session.startClientY;
      const nextAzimuth = session.startAzimuth - dx * 0.008;
      const nextPolar = clamp(
        session.startPolar - dy * 0.008,
        0.18,
        Math.PI - 0.18,
      );
      orbitRef.current = {
        ...orbitRef.current,
        azimuth: nextAzimuth,
        polar: nextPolar,
      };
      if (!webglAvailable) {
        setSvgOrbit({ ...orbitRef.current });
      }
    },
    [webglAvailable],
  );

  const handleViewportPointerUp = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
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
      setIsDraggingViewport(false);
    },
    [],
  );

  const handleResetView = useCallback(() => {
    orbitRef.current = { ...DEFAULT_ORBIT };
    setSvgOrbit({ ...DEFAULT_ORBIT });
  }, []);

  const handleApplyTemplate = useCallback((templateId: PathTemplateId) => {
    keyframeSeqRef.current += 1;
    const next = createKeyframesFromTemplate(
      templateId,
      `tpl-${keyframeSeqRef.current}`,
    );
    setKeyframes(next);
    setSelectedKeyframeId(next[0]?.id ?? "");
    setActiveTemplateId(templateId);
    setScrubPercent(0);
    setIsPlaying(false);
  }, []);

  const handleAddKeyframe = useCallback(() => {
    if (sortedKeyframes.length >= MAX_KEYFRAMES) {
      return;
    }

    let bestIndex = 0;
    let bestGap = -1;

    for (let i = 0; i < sortedKeyframes.length - 1; i += 1) {
      const left = sortedKeyframes[i];
      const right = sortedKeyframes[i + 1];
      if (!left || !right) {
        continue;
      }
      const gap = right.t - left.t;
      if (gap > bestGap) {
        bestGap = gap;
        bestIndex = i;
      }
    }

    const leftKf = sortedKeyframes[bestIndex];
    const rightKf = sortedKeyframes[bestIndex + 1];
    if (!leftKf || !rightKf) {
      return;
    }

    const midT = roundTo((leftKf.t + rightKf.t) / 2, 2);
    const sampled = buildCameraTrajectoryExtrinsics(sortedKeyframes, 101);
    const sampleIdx = clamp(
      Math.round(midT * 100),
      0,
      Math.max(0, sampled.length - 1),
    );
    const sampleFrame = sampled[sampleIdx];

    keyframeSeqRef.current += 1;
    const newId = `kf-${keyframeSeqRef.current}`;

    const inserted = sanitizeKeyframeValues({
      id: newId,
      t: midT,
      position: sampleFrame
        ? [
            sampleFrame.position[0],
            sampleFrame.position[1],
            sampleFrame.position[2],
          ]
        : [
            (leftKf.position[0] + rightKf.position[0]) / 2,
            (leftKf.position[1] + rightKf.position[1]) / 2,
            (leftKf.position[2] + rightKf.position[2]) / 2,
          ],
      rotation_deg: sampleFrame
        ? [
            sampleFrame.rotation_deg[0],
            sampleFrame.rotation_deg[1],
            sampleFrame.rotation_deg[2],
          ]
        : [
            (leftKf.rotation_deg[0] + rightKf.rotation_deg[0]) / 2,
            (leftKf.rotation_deg[1] + rightKf.rotation_deg[1]) / 2,
            (leftKf.rotation_deg[2] + rightKf.rotation_deg[2]) / 2,
          ],
      fov_deg: sampleFrame
        ? sampleFrame.fov_deg
        : (leftKf.fov_deg + rightKf.fov_deg) / 2,
    });

    const nextList = [...sortedKeyframes, inserted].sort((a, b) => a.t - b.t);
    setKeyframes(nextList);
    setSelectedKeyframeId(newId);
    setActiveTemplateId(null);
  }, [sortedKeyframes]);

  const handleRemoveKeyframe = useCallback(() => {
    if (!selectedKeyframe || sortedKeyframes.length <= MIN_KEYFRAMES) {
      return;
    }
    const removeIdx = sortedKeyframes.findIndex(
      (kf) => kf.id === selectedKeyframe.id,
    );
    if (removeIdx === -1) {
      return;
    }
    const remaining = sortedKeyframes
      .filter((kf) => kf.id !== selectedKeyframe.id)
      .map((kf) => ({ ...kf }));
    const first = remaining[0];
    const last = remaining[remaining.length - 1];
    if (first) {
      first.t = 0;
    }
    if (last) {
      last.t = 1;
    }
    const nextSelectedIdx = Math.min(removeIdx, remaining.length - 1);
    const nextSelected = remaining[nextSelectedIdx];

    setKeyframes(remaining);
    if (nextSelected) {
      setSelectedKeyframeId(nextSelected.id);
    }
    setActiveTemplateId(null);
  }, [selectedKeyframe, sortedKeyframes]);

  const updateSelectedKeyframe = useCallback(
    (updater: (current: CameraKeyframe) => CameraKeyframe) => {
      const targetId = selectedKeyframe?.id;
      if (!targetId) {
        return;
      }
      setActiveTemplateId(null);
      setKeyframes((current) =>
        current.map((kf) =>
          kf.id === targetId ? sanitizeKeyframeValues(updater(kf)) : kf,
        ),
      );
    },
    [selectedKeyframe?.id],
  );

  const handleApplyPath = useCallback(() => {
    const extrinsics = buildCameraTrajectoryExtrinsics(
      sortedKeyframes,
      safeFrameCount,
    );
    onApplyTrajectory(extrinsics, targetBackend);
    onClose();
  }, [sortedKeyframes, safeFrameCount, onApplyTrajectory, targetBackend, onClose]);

  const handleDialogKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      onClose();
      return;
    }

    if (event.key === "Tab" && dialogRef.current) {
      const focusables = dialogRef.current.querySelectorAll<HTMLElement>(
        'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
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

  if (!open) {
    return null;
  }

  const targetLayerLabel =
    targetBackend === "uni3c_3dcam"
      ? "Uni3C 3D Path (Layer 2)"
      : "ReCamMaster Re-Camera (Layer 3)";
  const targetLayerTone = targetBackend === "uni3c_3dcam" ? "accent" : "ready";

  const canAddKeyframe = sortedKeyframes.length < MAX_KEYFRAMES;
  const canRemoveKeyframe = sortedKeyframes.length > MIN_KEYFRAMES;

  const scrubPos = activeScrubFrame?.position ?? [0, 0, 0];
  const scrubRot = activeScrubFrame?.rotation_deg ?? [0, 0, 0];
  const scrubFov = activeScrubFrame?.fov_deg ?? 48;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#050608]/85 p-2 backdrop-blur-md sm:p-5"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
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
        className="flex max-h-[92vh] w-full max-w-6xl min-w-0 flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#0B0C10] text-[#ECEEF2] shadow-2xl outline-none lg:h-[min(860px,92vh)]"
      >
        <header className="flex shrink-0 items-center justify-between gap-3 border-b border-white/[0.06] bg-[#0B0C10] px-4 py-3 sm:px-5">
          <div className="flex min-w-0 flex-wrap items-center gap-2.5">
            <span className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[#E05A2B]/25 bg-[#E05A2B]/12 text-[#E05A2B]">
              <Camera className="h-3.5 w-3.5" aria-hidden="true" />
            </span>
            <h2
              id={titleId}
              className="truncate text-sm font-semibold tracking-[-0.01em] text-[#ECEEF2]"
            >
              3D Camera Path Editor
            </h2>
            <Badge
              tone={targetLayerTone}
              dot
              className="rounded-full border-white/[0.08] bg-white/[0.04]"
            >
              {targetLayerLabel}
            </Badge>
            <Badge
              tone="neutral"
              mono
              className="rounded-full border-white/[0.08] bg-white/[0.04] text-[#9AA0AE]"
            >
              {safeFrameCount}f
            </Badge>
            <p id={descriptionId} className="sr-only">
              Author 6-DoF camera keyframes in 3D space and export frame-accurate extrinsics.
            </p>
          </div>

          <Button
            variant="ghost"
            size="sm"
            onClick={onClose}
            aria-label="Close 3D camera path editor"
            className="min-h-[44px] min-w-[44px] shrink-0 rounded-lg px-2 text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2] sm:min-h-[32px] sm:min-w-[32px]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </Button>
        </header>

        <div className="min-h-0 min-w-0 max-w-full flex-1 overflow-x-hidden overflow-y-auto lg:grid lg:grid-cols-[minmax(0,1fr)_360px] lg:grid-rows-[minmax(0,1fr)] lg:overflow-hidden">
          <section
            aria-label="3D camera trajectory viewport"
            className="flex min-w-0 max-w-full flex-col bg-[#08090C] lg:h-full lg:min-h-0 lg:overflow-hidden"
          >
            <div
              ref={viewportWrapRef}
              onPointerDown={handleViewportPointerDown}
              onPointerMove={handleViewportPointerMove}
              onPointerUp={handleViewportPointerUp}
              onPointerCancel={handleViewportPointerUp}
              className={[
                "relative h-[250px] w-full shrink-0 overflow-hidden bg-[#08090C] select-none touch-none sm:h-[340px] lg:h-auto lg:min-h-0 lg:flex-1",
                isDraggingViewport ? "cursor-grabbing" : "cursor-grab",
              ].join(" ")}
            >
              <div
                ref={canvasHostRef}
                className={
                  webglAvailable ? "absolute inset-0 h-full w-full" : "hidden"
                }
              />

              {!webglAvailable && (
                <SvgTrajectorySchematic
                  keyframes={sortedKeyframes}
                  selectedKeyframeId={selectedKeyframe?.id ?? ""}
                  onSelectKeyframe={setSelectedKeyframeId}
                  sampledFrames={splineSampleFrames}
                  scrubFrame={activeScrubFrame}
                  startFrameUrl={startFrameUrl}
                  orbit={svgOrbit}
                />
              )}

              <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap items-center gap-1.5">
                <span className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-[#08090C]/75 px-2.5 py-1 text-[11px] font-medium text-[#C8CEDB] backdrop-blur-md">
                  <span
                    className={[
                      "h-1.5 w-1.5 rounded-full",
                      webglAvailable ? "bg-[#3FB97C]" : "bg-[#9AA0AE]",
                    ].join(" ")}
                    aria-hidden="true"
                  />
                  {webglAvailable ? "WebGL 3D Stage" : "2D Schematic Fallback"}
                </span>
                <span className="hidden items-center gap-2.5 rounded-full border border-white/[0.08] bg-[#08090C]/75 px-2.5 py-1 text-[11px] text-[#9AA0AE] backdrop-blur-md sm:inline-flex">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-1.5 w-1.5 rounded-full bg-[#E05A2B]" />
                    Selected
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-1.5 w-1.5 rounded-full bg-[#5BB8D4]" />
                    Keyframe
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-1.5 w-1.5 rounded-full bg-[#3FB97C]" />
                    Scrub
                  </span>
                </span>
              </div>

              <div
                className="absolute right-3 top-3"
                onPointerDown={(event) => event.stopPropagation()}
              >
                <button
                  type="button"
                  onClick={handleResetView}
                  className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.08] bg-[#08090C]/75 px-3 py-1 text-xs font-medium text-[#C8CEDB] backdrop-blur-md transition-colors hover:border-white/[0.16] hover:bg-[#14171F]/85 hover:text-[#ECEEF2] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[30px]"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Reset View</span>
                </button>
              </div>

              <div className="pointer-events-none absolute bottom-3 left-3 rounded-full border border-white/[0.08] bg-[#08090C]/75 px-2.5 py-1 text-[11px] text-[#9AA0AE] backdrop-blur-md">
                Drag to orbit, scroll to zoom
              </div>
            </div>

            <div className="shrink-0 space-y-2.5 border-t border-white/[0.06] bg-[#0B0C10] px-4 py-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => setIsPlaying((prev) => !prev)}
                    aria-label={
                      isPlaying
                        ? "Pause trajectory preview"
                        : "Play trajectory preview"
                    }
                    leftIcon={
                      isPlaying ? (
                        <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                      ) : (
                        <Play className="h-3.5 w-3.5" aria-hidden="true" />
                      )
                    }
                    className="rounded-lg border-white/[0.1] bg-[#14171F] hover:border-white/[0.18] hover:bg-[#1C202B]"
                  >
                    {isPlaying ? "Pause" : "Preview"}
                  </Button>
                  <label
                    htmlFor={scrubSliderId}
                    className="text-xs font-medium text-[#C8CEDB]"
                  >
                    Scrub Preview
                  </label>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <Badge
                    tone="ready"
                    mono
                    className="rounded-full border-[#3FB97C]/30 bg-[#3FB97C]/10"
                  >
                    Frame {activeFrameIndex + 1} / {safeFrameCount}
                  </Badge>
                  <output
                    htmlFor={scrubSliderId}
                    className="font-mono-tabular text-xs font-medium text-[#ECEEF2]"
                  >
                    {Math.round(scrubPercent)}%
                  </output>
                </div>
              </div>

              <input
                id={scrubSliderId}
                type="range"
                aria-label="Scrub camera path preview"
                min={0}
                max={100}
                step={1}
                value={Math.round(scrubPercent)}
                onChange={(event) => {
                  setIsPlaying(false);
                  const nextVal = Number.parseFloat(event.target.value);
                  if (Number.isFinite(nextVal)) {
                    setScrubPercent(clamp(nextVal, 0, 100));
                  }
                }}
                className="h-2 w-full cursor-pointer rounded-full bg-white/[0.08] accent-[#3FB97C] sm:h-1.5"
              />

              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#8C93A3]">
                <span className="font-mono-tabular text-[#C8CEDB]">
                  XYZ [{formatSigned(scrubPos[0], 2)}, {formatSigned(scrubPos[1], 2)},{" "}
                  {scrubPos[2].toFixed(2)}]
                </span>
                <span className="font-mono-tabular">
                  P {formatSigned(scrubRot[0], 1)} deg / Y {formatSigned(scrubRot[1], 1)} deg /
                  R {formatSigned(scrubRot[2], 1)} deg / FOV {scrubFov.toFixed(0)} deg
                </span>
              </div>
            </div>
          </section>

          <aside
            aria-label="Director camera path controls"
            className="min-w-0 max-w-full border-t border-white/[0.06] bg-[#111318] lg:h-full lg:min-h-0 lg:overflow-x-hidden lg:overflow-y-auto lg:overscroll-contain lg:border-t-0 lg:border-l lg:border-white/[0.06]"
          >
            <div className="flex min-w-0 max-w-full flex-col divide-y divide-white/[0.06]">
              <div className="space-y-2.5 px-4 py-3.5">
                <h3 className="text-[10px] font-semibold uppercase tracking-[0.09em] text-[#7D8596]">
                  Quick 3D Path Templates
                </h3>
                <div className="grid grid-cols-2 gap-1.5">
                  {PATH_TEMPLATES.map((template) => {
                    const isActive = activeTemplateId === template.id;
                    return (
                      <button
                        key={template.id}
                        type="button"
                        aria-pressed={isActive}
                        onClick={() => handleApplyTemplate(template.id)}
                        title={template.summary}
                        className={[
                          "flex min-h-[44px] min-w-0 flex-col items-start justify-center rounded-lg border px-3 py-1.5 text-left transition-colors sm:min-h-[36px]",
                          "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                          isActive
                            ? "border-[#E05A2B]/80 bg-[#E05A2B]/14 text-[#ECEEF2]"
                            : "border-white/[0.07] bg-[#0B0C10]/85 text-[#C8CEDB] hover:border-white/[0.15] hover:bg-white/[0.04] hover:text-[#ECEEF2]",
                        ].join(" ")}
                      >
                        <span className="text-xs font-medium leading-tight">
                          {template.label}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="space-y-2.5 px-4 py-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <h3 className="text-[10px] font-semibold uppercase tracking-[0.09em] text-[#7D8596]">
                      Keyframes
                    </h3>
                    <Badge
                      tone="neutral"
                      mono
                      className="rounded-full border-white/[0.08] bg-white/[0.04] text-[#9AA0AE]"
                    >
                      {sortedKeyframes.length} / {MAX_KEYFRAMES}
                    </Badge>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={handleAddKeyframe}
                      disabled={!canAddKeyframe}
                      className="rounded-lg border-white/[0.1] bg-[#0B0C10] hover:border-white/[0.18] hover:bg-white/[0.06]"
                    >
                      + Add Keyframe
                    </Button>
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={handleRemoveKeyframe}
                      disabled={!canRemoveKeyframe}
                      leftIcon={<Trash2 className="h-3.5 w-3.5" aria-hidden="true" />}
                      className="rounded-lg text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2]"
                    >
                      Remove
                    </Button>
                  </div>
                </div>

                <div
                  role="group"
                  aria-label="Trajectory keyframes"
                  className="flex flex-wrap gap-1.5"
                >
                  {sortedKeyframes.map((kf, index) => {
                    const isSelected = kf.id === selectedKeyframe?.id;
                    return (
                      <button
                        key={kf.id}
                        type="button"
                        aria-pressed={isSelected}
                        onClick={() => setSelectedKeyframeId(kf.id)}
                        className={[
                          "font-mono-tabular min-h-[44px] rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors sm:min-h-[32px]",
                          "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                          isSelected
                            ? "border-[#E05A2B]/80 bg-[#E05A2B]/14 text-[#ECEEF2]"
                            : "border-white/[0.07] bg-[#0B0C10]/85 text-[#9AA0AE] hover:border-white/[0.15] hover:bg-white/[0.04] hover:text-[#ECEEF2]",
                        ].join(" ")}
                      >
                        {formatKeyframeLabel(index, sortedKeyframes.length, kf.t)}
                      </button>
                    );
                  })}
                </div>
              </div>

              {selectedKeyframe && (
                <>
                  <div className="flex items-center justify-between gap-2 px-4 py-3">
                    <div className="flex items-center gap-1.5">
                      <SlidersHorizontal
                        className="h-3.5 w-3.5 text-[#E05A2B]"
                        aria-hidden="true"
                      />
                      <h3 className="text-[10px] font-semibold uppercase tracking-[0.09em] text-[#7D8596]">
                        Selected Keyframe 6-DoF
                      </h3>
                    </div>
                    <Badge
                      tone="accent"
                      mono
                      className="rounded-full border-[#E05A2B]/35 bg-[#E05A2B]/12"
                    >
                      t={selectedKeyframe.t.toFixed(2)}
                    </Badge>
                  </div>

                  <div className="space-y-1.5 px-4 py-3">
                    <p className="text-[10px] font-semibold uppercase tracking-[0.09em] text-[#7D8596]">
                      Position (m)
                    </p>
                    <AxisSlider
                      id={posXId}
                      label="Position X"
                      value={selectedKeyframe.position[0]}
                      min={RANGE_LIMITS.posX.min}
                      max={RANGE_LIMITS.posX.max}
                      step={RANGE_LIMITS.posX.step}
                      unit=" m"
                      decimals={1}
                      signed
                      onChange={(nextX) =>
                        updateSelectedKeyframe((kf) => ({
                          ...kf,
                          position: [nextX, kf.position[1], kf.position[2]],
                        }))
                      }
                    />
                    <AxisSlider
                      id={posYId}
                      label="Position Y"
                      value={selectedKeyframe.position[1]}
                      min={RANGE_LIMITS.posY.min}
                      max={RANGE_LIMITS.posY.max}
                      step={RANGE_LIMITS.posY.step}
                      unit=" m"
                      decimals={1}
                      signed
                      onChange={(nextY) =>
                        updateSelectedKeyframe((kf) => ({
                          ...kf,
                          position: [kf.position[0], nextY, kf.position[2]],
                        }))
                      }
                    />
                    <AxisSlider
                      id={posZId}
                      label="Position Z"
                      value={selectedKeyframe.position[2]}
                      min={RANGE_LIMITS.posZ.min}
                      max={RANGE_LIMITS.posZ.max}
                      step={RANGE_LIMITS.posZ.step}
                      unit=" m"
                      decimals={1}
                      onChange={(nextZ) =>
                        updateSelectedKeyframe((kf) => ({
                          ...kf,
                          position: [kf.position[0], kf.position[1], nextZ],
                        }))
                      }
                    />
                  </div>

                  <div className="space-y-1.5 px-4 py-3">
                    <p className="text-[10px] font-semibold uppercase tracking-[0.09em] text-[#7D8596]">
                      Rotation (deg)
                    </p>
                    <AxisSlider
                      id={pitchId}
                      label="Pitch"
                      value={selectedKeyframe.rotation_deg[0]}
                      min={RANGE_LIMITS.pitch.min}
                      max={RANGE_LIMITS.pitch.max}
                      step={RANGE_LIMITS.pitch.step}
                      unit=" deg"
                      decimals={0}
                      signed
                      onChange={(nextPitch) =>
                        updateSelectedKeyframe((kf) => ({
                          ...kf,
                          rotation_deg: [
                            nextPitch,
                            kf.rotation_deg[1],
                            kf.rotation_deg[2],
                          ],
                        }))
                      }
                    />
                    <AxisSlider
                      id={yawId}
                      label="Yaw"
                      value={selectedKeyframe.rotation_deg[1]}
                      min={RANGE_LIMITS.yaw.min}
                      max={RANGE_LIMITS.yaw.max}
                      step={RANGE_LIMITS.yaw.step}
                      unit=" deg"
                      decimals={0}
                      signed
                      onChange={(nextYaw) =>
                        updateSelectedKeyframe((kf) => ({
                          ...kf,
                          rotation_deg: [
                            kf.rotation_deg[0],
                            nextYaw,
                            kf.rotation_deg[2],
                          ],
                        }))
                      }
                    />
                    <AxisSlider
                      id={rollId}
                      label="Roll"
                      value={selectedKeyframe.rotation_deg[2]}
                      min={RANGE_LIMITS.roll.min}
                      max={RANGE_LIMITS.roll.max}
                      step={RANGE_LIMITS.roll.step}
                      unit=" deg"
                      decimals={0}
                      signed
                      onChange={(nextRoll) =>
                        updateSelectedKeyframe((kf) => ({
                          ...kf,
                          rotation_deg: [
                            kf.rotation_deg[0],
                            kf.rotation_deg[1],
                            nextRoll,
                          ],
                        }))
                      }
                    />
                  </div>

                  <div className="space-y-1.5 px-4 py-3">
                    <p className="text-[10px] font-semibold uppercase tracking-[0.09em] text-[#7D8596]">
                      Lens Optics
                    </p>
                    <AxisSlider
                      id={fovId}
                      label="FOV"
                      value={selectedKeyframe.fov_deg}
                      min={RANGE_LIMITS.fov.min}
                      max={RANGE_LIMITS.fov.max}
                      step={RANGE_LIMITS.fov.step}
                      unit=" deg"
                      decimals={0}
                      onChange={(nextFov) =>
                        updateSelectedKeyframe((kf) => ({
                          ...kf,
                          fov_deg: nextFov,
                        }))
                      }
                    />
                  </div>
                </>
              )}
            </div>
          </aside>
        </div>

        <footer className="flex shrink-0 flex-wrap items-center justify-between gap-2.5 border-t border-white/[0.06] bg-[#0B0C10] px-4 py-3 sm:px-5">
          <div className="flex flex-wrap items-center gap-2 text-xs text-[#8C93A3]">
            <span className="font-mono-tabular text-[#C8CEDB]">
              {sortedKeyframes.length} keyframes
            </span>
            <span aria-hidden="true">/</span>
            <span className="font-mono-tabular text-[#C8CEDB]">
              {safeFrameCount} extrinsic frames
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="secondary"
              size="md"
              onClick={onClose}
              className="rounded-lg border-white/[0.1] bg-[#14171F] hover:border-white/[0.18] hover:bg-[#1C202B]"
            >
              Cancel
            </Button>
            <Button
              variant="primary"
              size="md"
              onClick={handleApplyPath}
              leftIcon={<Check className="h-4 w-4" aria-hidden="true" />}
              className="rounded-lg"
            >
              Apply 3D Path
            </Button>
          </div>
        </footer>
      </div>
    </div>
  );
}

export default CameraPath3DEditor;
