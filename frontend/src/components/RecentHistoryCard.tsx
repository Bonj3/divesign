import type { DetectionRecord } from "../api/types";
import { formatConfidence, formatTimeFromUnix } from "../utils/format";
import { formatGestureLabel } from "../utils/labels";

export interface RecentHistoryCardProps {
  records: DetectionRecord[];
  onViewAll: () => void;
}

export function RecentHistoryCard({ records, onViewAll }: RecentHistoryCardProps) {
  const recent = records.slice(0, 5);

  return (
    <section className="ds-card">
      <div className="ds-card-header">
        <span className="ds-card-eyebrow">RIWAYAT TERBARU</span>
        <button type="button" className="ds-text-link" onClick={onViewAll}>
          Lihat semua
        </button>
      </div>

      {recent.length === 0 ? (
        <p className="ds-muted-copy">Belum ada catatan deteksi yang tersimpan.</p>
      ) : (
        <ul className="ds-recent-list">
          {recent.map((item, idx) => {
            const tone = item.is_priority
              ? "priority"
              : item.status === "unknown_gesture"
                ? "muted"
                : "normal";
            return (
              <li key={item.id ?? `${item.timestamp}-${idx}`} className="ds-recent-row">
                <span className="ds-recent-time">{formatTimeFromUnix(item.timestamp)}</span>
                <span className="ds-recent-label">
                  {formatGestureLabel(item.label, item.status)}
                </span>
                <span className={`ds-pill ds-pill-${tone}`}>
                  {formatConfidence(item.confidence)}
                </span>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
