import { AlertTriangle } from "lucide-react";
import type { DetectionRecord } from "../api/types";
import { formatConfidence, formatTimeFromUnix } from "../utils/format";
import { formatGestureLabel } from "../utils/labels";

export interface PriorityAlertBannerProps {
  alert: DetectionRecord | null;
  onAcknowledge: () => void;
}

export function PriorityAlertBanner({ alert, onAcknowledge }: PriorityAlertBannerProps) {
  if (!alert) {
    return null;
  }

  const gestureText = formatGestureLabel(alert.label, alert.status);
  const timeText = formatTimeFromUnix(alert.timestamp);
  const confText = formatConfidence(alert.confidence);

  return (
    <div className="ds-priority-banner" role="alert">
      <div className="ds-priority-banner-left">
        <AlertTriangle size={18} />
        <strong>ISYARAT PRIORITAS TERDETEKSI: {gestureText}</strong>
        <span className="ds-priority-banner-meta">
          {timeText} · keyakinan {confText}
        </span>
      </div>
      <button
        type="button"
        className="ds-priority-ack-btn"
        onClick={onAcknowledge}
      >
        Tandai sudah ditinjau
      </button>
    </div>
  );
}
