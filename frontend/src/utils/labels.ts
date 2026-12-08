import type { DetectionStatus } from "../api/types";

export const GESTURE_DISPLAY_MAP: Record<string, string> = {
  out_of_air: "Kehabisan udara",
  danger: "Bahaya",
  distress: "Darurat",
  end_comm: "OK (Baik)",
  start_comm: "Mulai komunikasi",
  up: "Naik",
  down: "Turun",
  stop: "Berhenti",
  photo: "Ambil foto",
  here: "Di sini",
  follow_me: "Ikuti saya",
  backwards: "Mundur",
  boat: "Perahu",
  carry: "Bawa",
  mosaic: "Mosaik",
  num_delimiter: "Pemisah angka",
  one: "Satu (1)",
  two: "Dua (2)",
  three: "Tiga (3)",
  four: "Empat (4)",
};

export const ALL_KNOWN_GESTURE_CLASSES: string[] = [
  "out_of_air",
  "danger",
  "distress",
  "end_comm",
  "start_comm",
  "up",
  "down",
  "photo",
  "here",
  "backwards",
  "boat",
  "carry",
  "mosaic",
  "num_delimiter",
  "one",
  "two",
  "three",
  "four",
];

function titleCaseSlug(slug: string): string {
  return slug
    .trim()
    .split(/[_\s-]+/)
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
    .join(" ");
}

export function formatGestureLabel(
  label: string | null | undefined,
  status?: DetectionStatus,
): string {
  if (!label || !label.trim()) {
    if (status === "unknown_gesture") {
      return "Tidak dikenal";
    }
    return "—";
  }
  const key = label.trim().toLowerCase();
  return GESTURE_DISPLAY_MAP[key] ?? titleCaseSlug(label);
}

export interface StatusBadgeDescriptor {
  text: string;
  tone: "normal" | "priority" | "warning" | "muted";
}

export function formatStatusBadge(status: DetectionStatus): StatusBadgeDescriptor {
  switch (status) {
    case "priority_alert":
      return { text: "Prioritas tinggi", tone: "priority" };
    case "normal_gesture":
      return { text: "Isyarat normal", tone: "normal" };
    case "no_hand":
      return { text: "Tangan tidak ditemukan", tone: "warning" };
    case "unknown_gesture":
      return { text: "Tidak dikenal", tone: "muted" };
  }
}

export function formatSpreadLabel(spread: string | undefined): string {
  if (spread === "wide") {
    return "Lebih luas";
  }
  return "Sempit";
}
