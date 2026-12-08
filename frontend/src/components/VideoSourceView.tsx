import { useRef } from "react";
import { Camera, CheckCircle2, Play, RefreshCw, Upload } from "lucide-react";
import type {
  RuntimeConfig,
  SampleFrameItem,
  VideoSourceMode,
} from "../api/types";
import type { CameraDeviceOption, VideoFileMetadata } from "../hooks/useDiveSignMonitor";
import {
  formatDurationSeconds,
  formatFileSize,
  formatThresholdComma,
} from "../utils/format";

export interface VideoSourceViewProps {
  sourceMode: VideoSourceMode;
  onSelectSourceMode: (mode: VideoSourceMode) => void;
  videoMeta: VideoFileMetadata | null;
  onSelectVideoFile: (file: File | null) => void;
  cameraDevices: CameraDeviceOption[];
  selectedDeviceId: string;
  onSelectDeviceId: (id: string) => void;
  cameraResolution: string;
  onSelectResolution: (res: string) => void;
  onRefreshCameras: () => void;
  samples: SampleFrameItem[];
  selectedSampleId: string;
  onSelectSampleId: (id: string) => void;
  autoCycleSamples: boolean;
  onToggleAutoCycle: (enabled: boolean) => void;
  config: RuntimeConfig;
  onSaveConfig: (next: RuntimeConfig) => void;
  showOriginalToggle: boolean;
  onToggleShowOriginal: (showOriginal: boolean) => void;
  isMonitoring: boolean;
  onStartAndNavigate: () => void;
}

export function VideoSourceView({
  sourceMode,
  onSelectSourceMode,
  videoMeta,
  onSelectVideoFile,
  cameraDevices,
  selectedDeviceId,
  onSelectDeviceId,
  cameraResolution,
  onSelectResolution,
  onRefreshCameras,
  samples,
  selectedSampleId,
  onSelectSampleId,
  autoCycleSamples,
  onToggleAutoCycle,
  config,
  onSaveConfig,
  showOriginalToggle,
  onToggleShowOriginal,
  isMonitoring,
  onStartAndNavigate,
}: VideoSourceViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const updatePreprocess = (patch: Partial<RuntimeConfig["preprocess"]>) => {
    onSaveConfig({
      ...config,
      preprocess: { ...config.preprocess, ...patch },
    });
  };

  const updateMonitor = (patch: Partial<RuntimeConfig["monitor"]>) => {
    onSaveConfig({
      ...config,
      monitor: { ...config.monitor, ...patch },
    });
  };

  return (
    <div className="ds-page">
      <header className="ds-topbar">
        <div className="ds-topbar-left">
          <h1>Sumber Video</h1>
          <span className="ds-topbar-sub">Pilih masukan dan atur prapemrosesan</span>
        </div>
        <div className="ds-topbar-badges">
          <span className="ds-header-chip">
            <span className={`ds-dot ${isMonitoring ? "online" : "amber"}`} />
            <span>
              {isMonitoring ? "Pemantauan sedang berjalan" : "Pemantauan belum dimulai"}
            </span>
          </span>
        </div>
      </header>

      <div className="ds-source-grid">
        <section
          className={`ds-card ds-source-card ${sourceMode === "file" || sourceMode === "sample" ? "selected" : ""}`}
        >
          <div className="ds-source-card-top">
            <div className="ds-icon-box">
              <Upload size={19} />
            </div>
            {(sourceMode === "file" || sourceMode === "sample") && (
              <CheckCircle2 size={20} className="ds-teal-icon" />
            )}
          </div>

          <h2>Video rekaman &amp; Sampel Uji</h2>
          <p className="ds-muted-copy">
            Analisis berkas video bawah air yang tersimpan atau jalankan sampel CADDY
            bawaan.
          </p>

          <input
            ref={fileInputRef}
            type="file"
            accept="video/mp4,video/webm,video/ogg,video/quicktime,video/x-msvideo,.mp4,.avi,.mov,.mkv,.webm"
            className="ds-sr-only"
            onChange={(e) => {
              const chosen = e.target.files?.[0] ?? null;
              if (chosen) {
                onSelectVideoFile(chosen);
              }
            }}
          />

          <div
            className="ds-file-box"
            onClick={() => onSelectSourceMode("file")}
            role="presentation"
          >
            <div>
              <strong>{videoMeta ? videoMeta.name : "Pilih berkas video..."}</strong>
              <div className="ds-file-meta">
                {videoMeta
                  ? `${formatDurationSeconds(videoMeta.durationSec)} · ${
                      videoMeta.width > 0 ? `${videoMeta.width}×${videoMeta.height} · ` : ""
                    }${formatFileSize(videoMeta.sizeBytes)}`
                  : "Format didukung: MP4, WEBM, AVI, MOV, MKV"}
              </div>
            </div>
            <button
              type="button"
              className="ds-secondary-btn compact"
              onClick={(e) => {
                e.stopPropagation();
                fileInputRef.current?.click();
              }}
            >
              {videoMeta ? "Ganti berkas" : "Pilih berkas"}
            </button>
          </div>

          <div className="ds-divider" />

          <div className="ds-field-group">
            <div className="ds-field-header">
              <label htmlFor="builtin-sample-select">Sampel Bawah Air &amp; Darurat Bawaan</label>
              <button
                type="button"
                className={`ds-mini-pill-btn ${sourceMode === "sample" ? "active" : ""}`}
                onClick={() => onSelectSourceMode("sample")}
              >
                {sourceMode === "sample" ? "Aktif" : "Gunakan sampel"}
              </button>
            </div>
            <select
              id="builtin-sample-select"
              className="ds-select"
              value={selectedSampleId}
              onChange={(e) => {
                onSelectSampleId(e.target.value);
                onSelectSourceMode("sample");
              }}
            >
              {samples.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.title}
                </option>
              ))}
            </select>
            <label className="ds-checkbox-row">
              <input
                type="checkbox"
                checked={autoCycleSamples}
                onChange={(e) => onToggleAutoCycle(e.target.checked)}
              />
              <span>Putar bergantian seluruh sampel secara otomatis saat pemantauan</span>
            </label>
          </div>
        </section>

        <section
          className={`ds-card ds-source-card ${sourceMode === "camera" ? "selected" : ""}`}
          onClick={() => onSelectSourceMode("camera")}
        >
          <div className="ds-source-card-top">
            <div className="ds-icon-box">
              <Camera size={19} />
            </div>
            {sourceMode === "camera" && (
              <CheckCircle2 size={20} className="ds-teal-icon" />
            )}
          </div>

          <h2>Kamera langsung</h2>
          <p className="ds-muted-copy">
            Gunakan aliran kamera yang terhubung ke perangkat.
          </p>

          <div className="ds-field-group">
            <div className="ds-field-header">
              <label htmlFor="camera-device-select">Perangkat kamera</label>
              <button
                type="button"
                className="ds-text-link"
                onClick={(e) => {
                  e.stopPropagation();
                  onRefreshCameras();
                }}
              >
                <RefreshCw size={13} /> Segarkan
              </button>
            </div>
            <select
              id="camera-device-select"
              className="ds-select"
              value={selectedDeviceId}
              onChange={(e) => {
                onSelectDeviceId(e.target.value);
                onSelectSourceMode("camera");
              }}
            >
              {cameraDevices.length === 0 ? (
                <option value="">USB Camera Default (Izin saat mulai)</option>
              ) : (
                cameraDevices.map((cam) => (
                  <option key={cam.deviceId} value={cam.deviceId}>
                    {cam.label}
                  </option>
                ))
              )}
            </select>
          </div>

          <div className="ds-field-group">
            <label htmlFor="camera-res-select">Resolusi</label>
            <select
              id="camera-res-select"
              className="ds-select"
              value={cameraResolution}
              onChange={(e) => {
                onSelectResolution(e.target.value);
                onSelectSourceMode("camera");
              }}
            >
              <option value="1280x720">1280 × 720 · 30 FPS</option>
              <option value="640x480">640 × 480 · 30 FPS</option>
              <option value="1920x1080">1920 × 1080 · 30 FPS</option>
            </select>
          </div>
        </section>

        <section className="ds-card">
          <div className="ds-card-eyebrow">PRAPEMROSESAN CITRA</div>

          <div className="ds-switch-row">
            <div>
              <strong>Koreksi warna</strong>
              <span>Kompensasi atenuasi warna merah (Gray-World)</span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={config.preprocess.apply_white_balance}
              className={`ds-toggle ${config.preprocess.apply_white_balance ? "on" : ""}`}
              onClick={() =>
                updatePreprocess({
                  apply_white_balance: !config.preprocess.apply_white_balance,
                })
              }
            >
              <span />
            </button>
          </div>

          <div className="ds-switch-row">
            <div>
              <strong>Peningkatan kontras</strong>
              <span>CLAHE pada kanal luminans</span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={config.preprocess.apply_clahe}
              className={`ds-toggle ${config.preprocess.apply_clahe ? "on" : ""}`}
              onClick={() =>
                updatePreprocess({ apply_clahe: !config.preprocess.apply_clahe })
              }
            >
              <span />
            </button>
          </div>

          <div className="ds-switch-row">
            <div>
              <strong>Tampilkan frame asli</strong>
              <span>Bandingkan dengan hasil olahan</span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={showOriginalToggle}
              className={`ds-toggle ${showOriginalToggle ? "on" : ""}`}
              onClick={() => onToggleShowOriginal(!showOriginalToggle)}
            >
              <span />
            </button>
          </div>

          <div className="ds-slider-block">
            <label htmlFor="source-threshold-range">Ambang keyakinan peringatan</label>
            <input
              id="source-threshold-range"
              type="range"
              min={0.5}
              max={0.98}
              step={0.01}
              value={config.monitor.confidence_threshold}
              onChange={(e) =>
                updateMonitor({ confidence_threshold: Number(e.target.value) })
              }
            />
            <div className="ds-slider-scale">
              <span>0,50</span>
              <strong>
                {formatThresholdComma(config.monitor.confidence_threshold)}
              </strong>
              <span>1,00</span>
            </div>
          </div>

          <div className="ds-field-group">
            <label htmlFor="cooldown-select">
              Jeda penggabungan peringatan berulang
            </label>
            <select
              id="cooldown-select"
              className="ds-select"
              value={String(config.monitor.alert_cooldown_seconds)}
              onChange={(e) =>
                updateMonitor({ alert_cooldown_seconds: Number(e.target.value) })
              }
            >
              <option value="3">3 detik</option>
              <option value="5">5 detik</option>
              <option value="10">10 detik</option>
              <option value="15">15 detik</option>
              <option value="30">30 detik</option>
            </select>
          </div>
        </section>
      </div>

      <div className="ds-source-cta-row">
        <button
          type="button"
          className="ds-start-btn large"
          onClick={onStartAndNavigate}
        >
          <Play size={16} />
          <span>Mulai Pemantauan</span>
        </button>
        <span className="ds-muted-copy">
          Pemrosesan dilakukan lokal. Video tidak diunggah ke layanan luar.
        </span>
      </div>
    </div>
  );
}
