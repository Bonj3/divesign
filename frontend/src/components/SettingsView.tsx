import { RotateCcw, Trash2 } from "lucide-react";
import { getApiBaseUrl } from "../api/client";
import type { HealthResponse, RuntimeConfig } from "../api/types";
import { formatThresholdComma } from "../utils/format";
import { ALL_KNOWN_GESTURE_CLASSES, formatGestureLabel } from "../utils/labels";

export interface SettingsViewProps {
  config: RuntimeConfig;
  onSaveConfig: (next: RuntimeConfig) => void;
  sessionName: string;
  onChangeSessionName: (name: string) => void;
  instructorName: string;
  onChangeInstructorName: (name: string) => void;
  connected: boolean;
  health: HealthResponse | null;
  onResetMonitor: () => void;
  onClearHistory: () => void;
}

export function SettingsView({
  config,
  onSaveConfig,
  sessionName,
  onChangeSessionName,
  instructorName,
  onChangeInstructorName,
  connected,
  health,
  onResetMonitor,
  onClearHistory,
}: SettingsViewProps) {
  const togglePriorityClass = (cls: string) => {
    const current = new Set(config.monitor.priority_classes);
    if (current.has(cls)) {
      current.delete(cls);
    } else {
      current.add(cls);
    }
    onSaveConfig({
      ...config,
      monitor: {
        ...config.monitor,
        priority_classes: Array.from(current).sort(),
      },
    });
  };

  return (
    <div className="ds-page">
      <header className="ds-topbar">
        <div className="ds-topbar-left">
          <h1>Pengaturan Sistem</h1>
          <span className="ds-topbar-sub">
            Konfigurasi prapemrosesan bawah air, aturan peringatan prioritas, dan sesi
          </span>
        </div>
      </header>

      <div className="ds-settings-grid">
        <section className="ds-card">
          <div className="ds-card-eyebrow">PRAPEMROSESAN CITRA BAWAH AIR</div>

          <div className="ds-switch-row">
            <div>
              <strong>Gray-World White Balance</strong>
              <span>Kurangi dominasi warna biru-hijau bawah air</span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={config.preprocess.apply_white_balance}
              className={`ds-toggle ${config.preprocess.apply_white_balance ? "on" : ""}`}
              onClick={() =>
                onSaveConfig({
                  ...config,
                  preprocess: {
                    ...config.preprocess,
                    apply_white_balance: !config.preprocess.apply_white_balance,
                  },
                })
              }
            >
              <span />
            </button>
          </div>

          <div className="ds-switch-row">
            <div>
              <strong>LAB CLAHE Contrast Enhancement</strong>
              <span>Tingkatkan kontras lokal pada kanal luminans L</span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={config.preprocess.apply_clahe}
              className={`ds-toggle ${config.preprocess.apply_clahe ? "on" : ""}`}
              onClick={() =>
                onSaveConfig({
                  ...config,
                  preprocess: {
                    ...config.preprocess,
                    apply_clahe: !config.preprocess.apply_clahe,
                  },
                })
              }
            >
              <span />
            </button>
          </div>

          <div className="ds-slider-block">
            <label htmlFor="clahe-clip-slider">
              Batas Clip CLAHE ({config.preprocess.clahe_clip_limit.toFixed(1)})
            </label>
            <input
              id="clahe-clip-slider"
              type="range"
              min={0.5}
              max={6.0}
              step={0.5}
              value={config.preprocess.clahe_clip_limit}
              onChange={(e) =>
                onSaveConfig({
                  ...config,
                  preprocess: {
                    ...config.preprocess,
                    clahe_clip_limit: Number(e.target.value),
                  },
                })
              }
            />
            <div className="ds-slider-scale">
              <span>0,5</span>
              <strong>{config.preprocess.clahe_clip_limit.toFixed(1)}</strong>
              <span>6,0</span>
            </div>
          </div>
        </section>

        <section className="ds-card">
          <div className="ds-card-eyebrow">ATURAN PEMANTAUAN &amp; PERINGATAN</div>

          <div className="ds-slider-block">
            <label htmlFor="settings-conf-slider">
              Ambang Keyakinan Minimum (
              {formatThresholdComma(config.monitor.confidence_threshold)})
            </label>
            <input
              id="settings-conf-slider"
              type="range"
              min={0.3}
              max={0.98}
              step={0.01}
              value={config.monitor.confidence_threshold}
              onChange={(e) =>
                onSaveConfig({
                  ...config,
                  monitor: {
                    ...config.monitor,
                    confidence_threshold: Number(e.target.value),
                  },
                })
              }
            />
          </div>

          <div className="ds-field-group">
            <label htmlFor="consec-frames-input">
              Jumlah Frame Berurutan untuk Validasi Prioritas
            </label>
            <select
              id="consec-frames-input"
              className="ds-select"
              value={String(config.monitor.consecutive_frames_required)}
              onChange={(e) =>
                onSaveConfig({
                  ...config,
                  monitor: {
                    ...config.monitor,
                    consecutive_frames_required: Number(e.target.value),
                  },
                })
              }
            >
              <option value="1">1 frame (respons instan)</option>
              <option value="2">2 frame berurutan</option>
              <option value="3">3 frame berurutan (standar)</option>
              <option value="5">5 frame berurutan (ketat)</option>
            </select>
          </div>

          <div className="ds-field-group">
            <label htmlFor="settings-cooldown-input">
              Jeda Cooldown Peringatan Berulang (detik)
            </label>
            <select
              id="settings-cooldown-input"
              className="ds-select"
              value={String(config.monitor.alert_cooldown_seconds)}
              onChange={(e) =>
                onSaveConfig({
                  ...config,
                  monitor: {
                    ...config.monitor,
                    alert_cooldown_seconds: Number(e.target.value),
                  },
                })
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

        <section className="ds-card">
          <div className="ds-card-eyebrow">KELAS ISYARAT PRIORITAS AKTIF</div>
          <p className="ds-muted-copy">
            Tandai kelas gestur yang memicu peringatan darurat pada dasbor. Anda juga dapat
            mengaktifkan kelas CADDY tertentu untuk pengujian video langsung.
          </p>
          <div className="ds-chip-checkbox-grid">
            {ALL_KNOWN_GESTURE_CLASSES.map((cls) => {
              const checked = config.monitor.priority_classes.includes(cls);
              return (
                <button
                  key={cls}
                  type="button"
                  className={`ds-class-toggle-chip ${checked ? "active" : ""}`}
                  onClick={() => togglePriorityClass(cls)}
                >
                  <span>{formatGestureLabel(cls)}</span>
                  <small>{cls}</small>
                </button>
              );
            })}
          </div>
        </section>

        <section className="ds-card">
          <div className="ds-card-eyebrow">IDENTITAS SESI &amp; KONEKSI BACKEND</div>

          <div className="ds-field-group">
            <label htmlFor="session-name-input">Nama Sesi Penyelaman</label>
            <input
              id="session-name-input"
              type="text"
              className="ds-input"
              value={sessionName}
              onChange={(e) => onChangeSessionName(e.target.value)}
            />
          </div>

          <div className="ds-field-group">
            <label htmlFor="instructor-name-input">Instruktur / Operator</label>
            <input
              id="instructor-name-input"
              type="text"
              className="ds-input"
              value={instructorName}
              onChange={(e) => onChangeInstructorName(e.target.value)}
            />
          </div>

          <div className="ds-kv-summary">
            <div>
              <span>Endpoint FastAPI</span>
              <strong>{getApiBaseUrl()}</strong>
            </div>
            <div>
              <span>Status Layanan</span>
              <strong>{connected ? "Terhubung (OK)" : "Tidak terhubung"}</strong>
            </div>
            <div>
              <span>Model Klasifikasi</span>
              <strong>
                {health?.model_loaded
                  ? `${health.model_name ?? "MobileNetV3-Small"} (${health.supported_classes.length} kelas)`
                  : "Mode Simulasi"}
              </strong>
            </div>
          </div>

          <div className="ds-button-row">
            <button
              type="button"
              className="ds-secondary-btn"
              onClick={onResetMonitor}
            >
              <RotateCcw size={15} />
              <span>Reset Buffer Pemantau</span>
            </button>
            <button
              type="button"
              className="ds-secondary-btn danger"
              onClick={onClearHistory}
            >
              <Trash2 size={15} />
              <span>Kosongkan Riwayat</span>
            </button>
          </div>
        </section>
      </div>
    </div>
  );
}
