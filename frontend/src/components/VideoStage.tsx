import { useEffect, useState } from "react";
import { Columns2, Play, Square } from "lucide-react";
import type {
  FrameAnalysisResponse,
  SampleFrameItem,
  VideoSourceMode,
} from "../api/types";
import { formatConfidence, formatDurationSeconds } from "../utils/format";
import { formatGestureLabel } from "../utils/labels";

export interface VideoStageProps {
  sourceMode: VideoSourceMode;
  onChangeSourceMode: (mode: VideoSourceMode) => void;
  samples: SampleFrameItem[];
  selectedSampleId: string;
  onSelectSample: (sampleId: string) => void;
  onTriggerSampleOnce: (sampleId: string) => void;
  videoObjectUrl: string | null;
  videoElementRef: React.RefObject<HTMLVideoElement | null>;
  onLoadedVideoMetadata: (el: HTMLVideoElement) => void;
  originalPreviewUrl: string | null;
  latestAnalysis: FrameAnalysisResponse | null;
  isMonitoring: boolean;
  onStartMonitoring: () => void;
  onStopMonitoring: () => void;
  showEnhancedFrame: boolean;
  onToggleEnhancedFrame: (enhanced: boolean) => void;
  onOpenComparison: () => void;
  preprocessingEnabled: boolean;
  measuredFps: number;
  sessionElapsedSec: number;
  kpiStats: {
    totalDetections: number;
    priorityCount: number;
    avgConfidence: number | null;
  };
}

export function VideoStage({
  sourceMode,
  onChangeSourceMode,
  samples,
  selectedSampleId,
  onSelectSample,
  onTriggerSampleOnce,
  videoObjectUrl,
  videoElementRef,
  onLoadedVideoMetadata,
  originalPreviewUrl,
  latestAnalysis,
  isMonitoring,
  onStartMonitoring,
  onStopMonitoring,
  showEnhancedFrame,
  onToggleEnhancedFrame,
  onOpenComparison,
  preprocessingEnabled,
  measuredFps,
  sessionElapsedSec,
  kpiStats,
}: VideoStageProps) {
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number }>({
    w: 640,
    h: 480,
  });
  const [videoProgress, setVideoProgress] = useState<{ current: number; duration: number }>({
    current: 0,
    duration: 0,
  });

  useEffect(() => {
    const el = videoElementRef.current;
    if (!el || sourceMode !== "file") return;

    const handleTime = () => {
      setVideoProgress({
        current: el.currentTime || 0,
        duration: Number.isFinite(el.duration) ? el.duration : 0,
      });
    };
    el.addEventListener("timeupdate", handleTime);
    el.addEventListener("loadedmetadata", handleTime);
    return () => {
      el.removeEventListener("timeupdate", handleTime);
      el.removeEventListener("loadedmetadata", handleTime);
    };
  }, [sourceMode, videoElementRef, videoObjectUrl]);

  const detection = latestAnalysis?.detection ?? null;
  const isNoHand = detection?.status === "no_hand";
  const isPriority = detection?.status === "priority_alert";
  const bboxes = latestAnalysis?.bboxes ?? [];
  const refWidth =
    latestAnalysis?.frame_width && latestAnalysis.frame_width > 0
      ? latestAnalysis.frame_width
      : naturalSize.w;
  const refHeight =
    latestAnalysis?.frame_height && latestAnalysis.frame_height > 0
      ? latestAnalysis.frame_height
      : naturalSize.h;
  const latencyMs = latestAnalysis ? Math.round(latestAnalysis.latency_ms) : 0;
  const displayFps = isMonitoring ? (measuredFps > 0 ? Math.round(measuredFps) : 1) : 0;

  const enhancedDataUrl =
    showEnhancedFrame && latestAnalysis?.preprocessed_jpeg_base64
      ? `data:image/jpeg;base64,${latestAnalysis.preprocessed_jpeg_base64}`
      : null;

  const progressRatio =
    sourceMode === "file" && videoProgress.duration > 0
      ? Math.min(100, (videoProgress.current / videoProgress.duration) * 100)
      : isMonitoring
        ? 45
        : 0;

  return (
    <div className="ds-stage-column">
      <div className="ds-video-viewport">
        <div className="ds-viewport-top-badges">
          <div className="ds-badge-group">
            <span className="ds-stage-badge">
              <span
                className={`ds-dot ${!isMonitoring ? "muted" : isNoHand ? "amber" : "live"}`}
              />
              <span>{isMonitoring ? "LIVE" : "SIAGA"}</span>
            </span>
            <span className="ds-stage-badge">
              Prapemrosesan: {preprocessingEnabled ? "aktif" : "nonaktif"}
            </span>
          </div>
          <div className="ds-badge-group">
            <span className="ds-stage-badge">{displayFps} FPS</span>
            <span className="ds-stage-badge">{latencyMs} ms</span>
          </div>
        </div>

        <div className="ds-media-layer">
          {(sourceMode === "file" || sourceMode === "camera") && (
            <video
              ref={videoElementRef}
              src={sourceMode === "file" ? videoObjectUrl ?? undefined : undefined}
              className={`ds-video-el ${enhancedDataUrl ? "hidden-under-enhanced" : ""}`}
              playsInline
              muted
              loop={sourceMode === "file"}
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                if (v.videoWidth > 0 && v.videoHeight > 0) {
                  setNaturalSize({ w: v.videoWidth, h: v.videoHeight });
                }
                if (sourceMode === "file") {
                  onLoadedVideoMetadata(v);
                }
              }}
            />
          )}

          {enhancedDataUrl ? (
            <img
              src={enhancedDataUrl}
              alt="Frame hasil prapemrosesan bawah air"
              className="ds-frame-img"
              onLoad={(e) => {
                const img = e.currentTarget;
                if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                  setNaturalSize({ w: img.naturalWidth, h: img.naturalHeight });
                }
              }}
            />
          ) : sourceMode === "sample" && originalPreviewUrl ? (
            <img
              src={originalPreviewUrl}
              alt="Sampel citra bawah air"
              className="ds-frame-img"
              onLoad={(e) => {
                const img = e.currentTarget;
                if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                  setNaturalSize({ w: img.naturalWidth, h: img.naturalHeight });
                }
              }}
            />
          ) : null}

          {!isMonitoring &&
            !latestAnalysis &&
            sourceMode !== "sample" &&
            !videoObjectUrl && (
              <div className="ds-center-status-card">
                <strong>Sumber video siap dipilih</strong>
                <span>
                  Pilih rekaman video, kamera langsung, atau sampel uji lalu tekan Mulai
                  Pemantauan
                </span>
              </div>
            )}

          {detection && isNoHand && (
            <div className="ds-center-status-card warning">
              <strong>Tangan tidak terdeteksi</strong>
              <span>Pastikan tangan terlihat jelas dalam frame</span>
            </div>
          )}

          {detection && !isNoHand && bboxes.length > 0 && (
            <div className="ds-bbox-layer" aria-hidden="true">
              {bboxes.map(([bx, by, bw, bh], idx) => {
                const leftPct = Math.max(0, Math.min(92, (bx / Math.max(1, refWidth)) * 100));
                const topPct = Math.max(6, Math.min(88, (by / Math.max(1, refHeight)) * 100));
                const widthPct = Math.max(8, Math.min(100 - leftPct, (bw / Math.max(1, refWidth)) * 100));
                const heightPct = Math.max(10, Math.min(100 - topPct, (bh / Math.max(1, refHeight)) * 100));
                const labelText = formatGestureLabel(detection.label, detection.status);
                const confText = formatConfidence(detection.confidence);

                return (
                  <div
                    key={`${bx}-${by}-${idx}`}
                    className={`ds-bbox-rect ${isPriority ? "priority" : "normal"}`}
                    style={{
                      left: `${leftPct}%`,
                      top: `${topPct}%`,
                      width: `${widthPct}%`,
                      height: `${heightPct}%`,
                    }}
                  >
                    {idx === 0 && (
                      <div className={`ds-bbox-tag ${isPriority ? "priority" : "normal"}`}>
                        {labelText} · {confText}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="ds-timeline-bar">
          <span>
            {sourceMode === "file"
              ? formatDurationSeconds(videoProgress.current)
              : formatDurationSeconds(sessionElapsedSec)}
          </span>
          <div className="ds-timeline-track">
            <div className="ds-timeline-fill" style={{ width: `${progressRatio}%` }} />
          </div>
          <span>
            {sourceMode === "file" && videoProgress.duration > 0
              ? formatDurationSeconds(videoProgress.duration)
              : "LIVE"}
          </span>
        </div>
      </div>

      <div className="ds-controls-bar">
        {isMonitoring ? (
          <button
            type="button"
            className="ds-stop-btn"
            onClick={onStopMonitoring}
          >
            <Square size={15} />
            <span>Hentikan Pemantauan</span>
          </button>
        ) : (
          <button
            type="button"
            className="ds-start-btn"
            onClick={onStartMonitoring}
          >
            <Play size={15} />
            <span>Mulai Pemantauan</span>
          </button>
        )}

        <div className="ds-segmented">
          <button
            type="button"
            className={!showEnhancedFrame ? "active" : ""}
            onClick={() => onToggleEnhancedFrame(false)}
          >
            Video asli
          </button>
          <button
            type="button"
            className={showEnhancedFrame ? "active" : ""}
            onClick={() => onToggleEnhancedFrame(true)}
          >
            Diperjelas
          </button>
        </div>

        <div className="ds-segmented">
          <button
            type="button"
            className={sourceMode === "file" ? "active" : ""}
            onClick={() => onChangeSourceMode("file")}
          >
            Video rekaman
          </button>
          <button
            type="button"
            className={sourceMode === "camera" ? "active" : ""}
            onClick={() => onChangeSourceMode("camera")}
          >
            Kamera langsung
          </button>
          <button
            type="button"
            className={sourceMode === "sample" ? "active" : ""}
            onClick={() => onChangeSourceMode("sample")}
          >
            Sampel uji
          </button>
        </div>

        <button
          type="button"
          className="ds-secondary-btn"
          onClick={onOpenComparison}
        >
          <Columns2 size={15} />
          <span>Perbandingan</span>
        </button>
      </div>

      {sourceMode === "sample" && samples.length > 0 && (
        <div className="ds-sample-quickbar">
          <label htmlFor="quick-sample-select" className="ds-sample-quicklabel">
            Skenario Uji Cepat:
          </label>
          <select
            id="quick-sample-select"
            className="ds-select compact"
            value={selectedSampleId}
            onChange={(e) => {
              onSelectSample(e.target.value);
              onTriggerSampleOnce(e.target.value);
            }}
          >
            {samples.map((s) => (
              <option key={s.id} value={s.id}>
                {s.title}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="ds-secondary-btn compact"
            onClick={() => onTriggerSampleOnce(selectedSampleId || samples[0].id)}
          >
            Uji Frame Ini
          </button>
        </div>
      )}

      <div className="ds-kpi-row">
        <div className="ds-kpi-card">
          <span className="ds-kpi-label">STATUS TANGAN</span>
          <strong className={`ds-kpi-value ${!detection || isNoHand ? "amber" : "green"}`}>
            {!detection ? "Siaga" : isNoHand ? "Tidak ditemukan" : "Terdeteksi"}
          </strong>
        </div>
        <div className="ds-kpi-card">
          <span className="ds-kpi-label">TOTAL DETEKSI</span>
          <strong className="ds-kpi-value">
            {kpiStats.totalDetections} <small>isyarat</small>
          </strong>
        </div>
        <div className="ds-kpi-card">
          <span className="ds-kpi-label">ISYARAT PRIORITAS</span>
          <strong
            className={`ds-kpi-value ${kpiStats.priorityCount > 0 ? (isPriority ? "red" : "amber") : ""}`}
          >
            {kpiStats.priorityCount} <small>kejadian</small>
          </strong>
        </div>
        <div className="ds-kpi-card">
          <span className="ds-kpi-label">RATA-RATA KEYAKINAN</span>
          <strong className="ds-kpi-value">
            {formatConfidence(kpiStats.avgConfidence)}
          </strong>
        </div>
      </div>
    </div>
  );
}
