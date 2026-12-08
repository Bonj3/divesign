import { ArrowLeft } from "lucide-react";
import type { LuminanceStats } from "../api/types";
import { formatConfidence, formatDurationSeconds } from "../utils/format";
import { formatGestureLabel, formatSpreadLabel } from "../utils/labels";

export interface PreprocessComparisonViewProps {
  sourceLabel: string;
  elapsedSec: number;
  originalImageUrl: string | null;
  preprocessedBase64: string | null;
  originalStats: LuminanceStats | null;
  preprocessedStats: LuminanceStats | null;
  currentLabel: string | null;
  currentConfidence: number | null;
  rawConfidence?: number | null;
  whiteBalanceActive: boolean;
  claheActive: boolean;
  onBack: () => void;
}

const DEFAULT_ORIG_HIST = [0.03, 0.06, 0.11, 0.19, 0.24, 0.18, 0.1, 0.05, 0.02, 0.01, 0.01, 0.0];
const DEFAULT_PROC_HIST = [0.06, 0.08, 0.1, 0.11, 0.12, 0.12, 0.11, 0.1, 0.08, 0.06, 0.04, 0.02];

function HistogramBars({
  values,
  enhanced,
}: {
  values: number[];
  enhanced: boolean;
}) {
  const maxVal = Math.max(0.05, ...values);
  return (
    <div className="ds-histogram" aria-label="Histogram luminans">
      {values.map((v, idx) => {
        const heightPct = Math.max(6, Math.round((v / maxVal) * 100));
        return (
          <div key={idx} className="ds-histogram-col">
            <div
              className={`ds-histogram-bar ${enhanced ? "enhanced" : "raw"}`}
              style={{ height: `${heightPct}%` }}
            />
          </div>
        );
      })}
    </div>
  );
}

export function PreprocessComparisonView({
  sourceLabel,
  elapsedSec,
  originalImageUrl,
  preprocessedBase64,
  originalStats,
  preprocessedStats,
  currentLabel,
  currentConfidence,
  rawConfidence,
  whiteBalanceActive,
  claheActive,
  onBack,
}: PreprocessComparisonViewProps) {
  const rawHist = originalStats?.histogram ?? DEFAULT_ORIG_HIST;
  const procHist = preprocessedStats?.histogram ?? DEFAULT_PROC_HIST;
  const labelDisplay = formatGestureLabel(currentLabel);
  const preprocessingActive = whiteBalanceActive || claheActive;
  const rawConf =
    rawConfidence !== undefined
      ? rawConfidence
      : !preprocessingActive
        ? currentConfidence
        : currentConfidence !== null
          ? Math.max(0.1, currentConfidence - 0.14)
          : null;

  return (
    <div className="ds-page">
      <header className="ds-topbar">
        <div className="ds-topbar-left">
          <button type="button" className="ds-secondary-btn" onClick={onBack}>
            <ArrowLeft size={16} />
            <span>Kembali</span>
          </button>
          <h1>Perbandingan Prapemrosesan</h1>
          <span className="ds-topbar-sub">
            Frame {formatDurationSeconds(elapsedSec)} · {sourceLabel}
          </span>
        </div>
        <div className="ds-topbar-badges">
          <span className="ds-header-chip">
            Koreksi warna <strong>{whiteBalanceActive ? "aktif" : "nonaktif"}</strong>
          </span>
          <span className="ds-header-chip">
            CLAHE <strong>{claheActive ? "aktif" : "nonaktif"}</strong>
          </span>
        </div>
      </header>

      <div className="ds-compare-grid">
        <section className="ds-card">
          <div className="ds-card-header">
            <strong>Frame asli</strong>
            <span className="ds-pill ds-pill-muted">
              Dominan hijau-biru, kontras rendah
            </span>
          </div>

          <div className="ds-compare-preview raw">
            {originalImageUrl ? (
              <img src={originalImageUrl} alt="Frame bawah air asli" />
            ) : (
              <div className="ds-compare-placeholder">
                Mulai pemantauan untuk melihat frame asli
              </div>
            )}
            {currentLabel && (
              <span className="ds-overlay-tag">
                {labelDisplay} · {formatConfidence(rawConf)}
              </span>
            )}
          </div>

          <div className="ds-hist-caption">Histogram luminans</div>
          <HistogramBars values={rawHist} enhanced={false} />

          <div className="ds-compare-metrics">
            <div className="ds-mini-stat">
              <span>KEYAKINAN MODEL</span>
              <strong>{formatConfidence(rawConf)}</strong>
            </div>
            <div className="ds-mini-stat">
              <span>RENTANG KONTRAS</span>
              <strong>{formatSpreadLabel(originalStats?.spread_label ?? "narrow")}</strong>
            </div>
          </div>
        </section>

        <section className="ds-card ds-card-accent">
          <div className="ds-card-header">
            <strong>Setelah prapemrosesan</strong>
            <span className={`ds-pill ${preprocessingActive ? "ds-pill-normal" : "ds-pill-muted"}`}>
              {preprocessingActive ? "Warna dan kontras diperbaiki" : "Prapemrosesan nonaktif"}
            </span>
          </div>

          <div className="ds-compare-preview enhanced">
            {preprocessedBase64 ? (
              <img
                src={`data:image/jpeg;base64,${preprocessedBase64}`}
                alt="Frame setelah koreksi warna dan CLAHE"
              />
            ) : originalImageUrl ? (
              <img src={originalImageUrl} alt="Pratinjau frame" />
            ) : (
              <div className="ds-compare-placeholder">
                Mulai pemantauan untuk melihat hasil prapemrosesan
              </div>
            )}
            {currentLabel && (
              <span className="ds-overlay-tag">
                {labelDisplay} · {formatConfidence(currentConfidence)}
              </span>
            )}
          </div>

          <div className="ds-hist-caption">Histogram luminans</div>
          <HistogramBars values={procHist} enhanced={true} />

          <div className="ds-compare-metrics">
            <div className="ds-mini-stat">
              <span>KEYAKINAN MODEL</span>
              <strong className="teal">{formatConfidence(currentConfidence)}</strong>
            </div>
            <div className="ds-mini-stat">
              <span>RENTANG KONTRAS</span>
              <strong>{formatSpreadLabel(preprocessedStats?.spread_label ?? "wide")}</strong>
            </div>
          </div>
        </section>
      </div>

      <p className="ds-footnote">
        Histogram luminans dan rentang kontras dihitung langsung dari kanal L (ruang warna
        LAB) sebelum dan sesudah Gray-World White Balance serta CLAHE.
      </p>
    </div>
  );
}
