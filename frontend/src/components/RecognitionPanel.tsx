import type { DetectionRecord, TopPredictionItem } from "../api/types";
import { formatConfidence, formatConfidencePercentValue } from "../utils/format";
import { formatGestureLabel, formatStatusBadge } from "../utils/labels";

export interface RecognitionPanelProps {
  detection: DetectionRecord | null;
  topPredictions: TopPredictionItem[];
}

export function RecognitionPanel({ detection, topPredictions }: RecognitionPanelProps) {
  const status = detection?.status ?? "no_hand";
  const badge = formatStatusBadge(status);
  const primaryLabel = detection
    ? formatGestureLabel(detection.label, detection.status)
    : "Menunggu aliran...";
  const mainPct = formatConfidencePercentValue(detection?.confidence);
  const isPriority = status === "priority_alert";

  return (
    <section className="ds-card">
      <div className="ds-card-header">
        <span className="ds-card-eyebrow">HASIL PENGENALAN</span>
        <span className={`ds-pill ds-pill-${badge.tone}`}>{badge.text}</span>
      </div>

      <h2 className={`ds-recog-title ${isPriority ? "priority" : ""}`}>
        {primaryLabel}
      </h2>

      {status === "no_hand" ? (
        <p className="ds-muted-copy">
          Tidak ada tangan pada frame saat ini. Status ini berbeda dari isyarat tidak dikenal.
        </p>
      ) : (
        <>
          <div className="ds-main-progress-row">
            <div className="ds-progress-track">
              <div
                className={`ds-progress-fill ${isPriority ? "priority" : ""}`}
                style={{ width: `${mainPct}%` }}
              />
            </div>
            <strong className="ds-progress-pct">
              {formatConfidence(detection?.confidence)}
            </strong>
          </div>

          {topPredictions.length > 0 && (
            <div className="ds-topk-list">
              {topPredictions.map((item) => {
                const pct = formatConfidencePercentValue(item.confidence);
                return (
                  <div key={item.label} className="ds-topk-row">
                    <span className="ds-topk-label">{formatGestureLabel(item.label)}</span>
                    <div className="ds-progress-track small">
                      <div
                        className={`ds-progress-fill ${isPriority && item.label === detection?.label ? "priority" : ""}`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <span className="ds-topk-pct">{formatConfidence(item.confidence)}</span>
                  </div>
                );
              })}
            </div>
          )}
        </>
      )}
    </section>
  );
}
