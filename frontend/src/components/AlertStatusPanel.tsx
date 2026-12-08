import { AlertTriangle } from "lucide-react";
import type { DetectionRecord } from "../api/types";
import { formatConfidence, formatTimeFromUnix } from "../utils/format";
import { formatGestureLabel } from "../utils/labels";

export interface AlertStatusPanelProps {
  currentDetection: DetectionRecord | null;
  activePriorityAlert: DetectionRecord | null;
  lastPriorityAlert: DetectionRecord | null;
  threshold: number;
  consecutiveFrames: number;
  cameraError: string | null;
}

export function AlertStatusPanel({
  currentDetection,
  activePriorityAlert,
  lastPriorityAlert,
  threshold,
  consecutiveFrames,
  cameraError,
}: AlertStatusPanelProps) {
  const priorityRecord = activePriorityAlert;
  const isSmoothingPriority = !priorityRecord && Boolean(currentDetection?.is_priority);

  const showSafetyNote =
    !priorityRecord &&
    !isSmoothingPriority &&
    (currentDetection?.status === "no_hand" ||
      currentDetection?.status === "unknown_gesture");

  return (
    <div className="ds-stack-gap">
      {priorityRecord ? (
        <section className="ds-card ds-alert-active-card">
          <div className="ds-alert-active-title">
            <AlertTriangle size={17} />
            <strong>Peringatan aktif</strong>
          </div>
          <dl className="ds-kv-grid">
            <dt>Jenis isyarat</dt>
            <dd>{formatGestureLabel(priorityRecord.label, priorityRecord.status)}</dd>
            <dt>Waktu deteksi</dt>
            <dd>{formatTimeFromUnix(priorityRecord.timestamp)}</dd>
            <dt>Keyakinan</dt>
            <dd>
              {formatConfidence(priorityRecord.confidence)} (di atas ambang{" "}
              {Math.round(threshold * 100)}%)
            </dd>
            <dt>Deteksi digabung</dt>
            <dd>{consecutiveFrames} frame berurutan</dd>
          </dl>
          <p className="ds-alert-disclaimer">
            Peringatan berdasarkan pengenalan isyarat tangan secara visual. Sistem tidak
            mengukur tekanan tabung atau sisa udara.
          </p>
        </section>
      ) : isSmoothingPriority && currentDetection ? (
        <section className="ds-card ds-safety-note-card">
          <div className="ds-card-eyebrow amber">VALIDASI ISYARAT PRIORITAS</div>
          <p className="ds-safety-copy">
            Memvalidasi isyarat prioritas (
            <strong>{formatGestureLabel(currentDetection.label, currentDetection.status)}</strong>
            , keyakinan {formatConfidence(currentDetection.confidence)}) selama{" "}
            {consecutiveFrames} frame berurutan atau masa jeda cooldown.
          </p>
        </section>
      ) : showSafetyNote ? (
        <>
          <section className="ds-card ds-safety-note-card">
            <div className="ds-card-eyebrow amber">CATATAN KESELAMATAN</div>
            <p className="ds-safety-copy">
              Tangan tidak terdeteksi atau isyarat tidak dikenali bukan konfirmasi bahwa
              kondisi penyelaman aman. Periksa kualitas video dan tetap lakukan pengawasan
              langsung.
            </p>
          </section>
          <section className="ds-card">
            <div className="ds-card-eyebrow">ISYARAT YANG DIKENALI</div>
            <p className="ds-supported-line">
              OK (Baik) · Naik · Turun · Ambil foto · Di sini · Perahu
            </p>
            <p className="ds-supported-line">
              Mulai komunikasi · Mundur · Bawa · Angka 1–4
            </p>
            <p className="ds-supported-line priority">
              <span>Bahaya · Kehabisan udara</span>
              <span className="ds-pill ds-pill-priority">prioritas</span>
            </p>
          </section>
        </>
      ) : (
        <section className="ds-card">
          <div className="ds-card-eyebrow">PANEL PERINGATAN</div>
          <div className="ds-idle-alert-row">
            <span className="ds-dot online" />
            <div>
              <div className="ds-idle-alert-main">
                Tidak ada isyarat prioritas yang aktif.
              </div>
              <div className="ds-idle-alert-sub">
                {lastPriorityAlert
                  ? `Terakhir: ${formatGestureLabel(lastPriorityAlert.label)} pada ${formatTimeFromUnix(lastPriorityAlert.timestamp)}`
                  : "Belum ada peringatan prioritas pada sesi ini"}
              </div>
            </div>
          </div>
        </section>
      )}

      {cameraError && (
        <div className="ds-camera-toast" role="status">
          <AlertTriangle size={18} />
          <div>
            <strong>{cameraError}</strong>
            <p>
              Periksa sambungan perangkat kamera atau tutup aplikasi lain yang memakai
              kamera.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
