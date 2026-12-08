import { useMemo, useState } from "react";
import { Download, Trash2 } from "lucide-react";
import { getHistoryExportUrl } from "../api/client";
import type { DetectionRecord } from "../api/types";
import {
  formatConfidence,
  formatConfidencePercentValue,
  formatDurationSeconds,
  formatTimeFromUnix,
} from "../utils/format";
import { formatGestureLabel } from "../utils/labels";

export interface HistoryViewProps {
  records: DetectionRecord[];
  sessionName: string;
  sessionElapsedSec: number;
  onClearHistory: () => void;
}

type HistoryTabFilter = "all" | "priority" | "low";

export function HistoryView({
  records,
  sessionName,
  sessionElapsedSec,
  onClearHistory,
}: HistoryViewProps) {
  const [tabFilter, setTabFilter] = useState<HistoryTabFilter>("all");
  const [labelFilter, setLabelFilter] = useState<string>("");
  const [searchQuery, setSearchQuery] = useState<string>("");

  const availableLabels = useMemo(() => {
    const unique = new Set<string>();
    records.forEach((r) => {
      if (r.label) unique.add(r.label);
    });
    return Array.from(unique).sort();
  }, [records]);

  const filteredRecords = useMemo(() => {
    return records.filter((item) => {
      if (tabFilter === "priority" && !item.is_priority) return false;
      if (tabFilter === "low" && item.status !== "unknown_gesture") return false;
      if (labelFilter && item.label !== labelFilter) return false;
      if (searchQuery.trim()) {
        const q = searchQuery.trim().toLowerCase();
        const display = formatGestureLabel(item.label, item.status).toLowerCase();
        const raw = (item.label ?? "").toLowerCase();
        const src = (item.source ?? "").toLowerCase();
        if (!display.includes(q) && !raw.includes(q) && !src.includes(q)) {
          return false;
        }
      }
      return true;
    });
  }, [labelFilter, records, searchQuery, tabFilter]);

  const priorityTotal = useMemo(
    () => records.filter((r) => r.is_priority).length,
    [records],
  );
  const lowConfTotal = useMemo(
    () => records.filter((r) => r.status === "unknown_gesture").length,
    [records],
  );

  const exportUrl = getHistoryExportUrl({
    priorityOnly: tabFilter === "priority",
    status: tabFilter === "low" ? "unknown_gesture" : undefined,
    label: labelFilter || undefined,
    search: searchQuery.trim() || undefined,
  });

  return (
    <div className="ds-page">
      <header className="ds-topbar">
        <div className="ds-topbar-left">
          <h1>Riwayat Deteksi</h1>
          <span className="ds-topbar-sub">Sesi: {sessionName}</span>
        </div>
        <div className="ds-topbar-badges">
          {records.length > 0 && (
            <button
              type="button"
              className="ds-secondary-btn"
              onClick={onClearHistory}
            >
              <Trash2 size={15} />
              <span>Bersihkan</span>
            </button>
          )}
          <a
            href={exportUrl}
            className="ds-secondary-btn"
            download="divesign_history.csv"
          >
            <Download size={15} />
            <span>Ekspor CSV</span>
          </a>
        </div>
      </header>

      <div className="ds-kpi-row">
        <div className="ds-kpi-card">
          <span className="ds-kpi-label">TOTAL DETEKSI</span>
          <strong className="ds-kpi-value">{records.length}</strong>
        </div>
        <div className="ds-kpi-card">
          <span className="ds-kpi-label">ISYARAT PRIORITAS</span>
          <strong className="ds-kpi-value red">{priorityTotal}</strong>
        </div>
        <div className="ds-kpi-card">
          <span className="ds-kpi-label">KEYAKINAN RENDAH</span>
          <strong className="ds-kpi-value amber">{lowConfTotal}</strong>
        </div>
        <div className="ds-kpi-card">
          <span className="ds-kpi-label">DURASI SESI</span>
          <strong className="ds-kpi-value">
            {formatDurationSeconds(sessionElapsedSec)}
          </strong>
        </div>
      </div>

      <div className="ds-filter-bar">
        <div className="ds-segmented">
          <button
            type="button"
            className={tabFilter === "all" ? "active" : ""}
            onClick={() => setTabFilter("all")}
          >
            Semua
          </button>
          <button
            type="button"
            className={tabFilter === "priority" ? "active" : ""}
            onClick={() => setTabFilter("priority")}
          >
            Prioritas
          </button>
          <button
            type="button"
            className={tabFilter === "low" ? "active" : ""}
            onClick={() => setTabFilter("low")}
          >
            Keyakinan rendah
          </button>
        </div>

        <select
          aria-label="Filter jenis isyarat"
          className="ds-select filter"
          value={labelFilter}
          onChange={(e) => setLabelFilter(e.target.value)}
        >
          <option value="">Semua jenis isyarat</option>
          {availableLabels.map((lbl) => (
            <option key={lbl} value={lbl}>
              {formatGestureLabel(lbl)}
            </option>
          ))}
        </select>

        <input
          type="search"
          className="ds-input filter"
          placeholder="Cari isyarat..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
        />
      </div>

      <section className="ds-card ds-table-card">
        <table className="ds-table">
          <thead>
            <tr>
              <th>WAKTU</th>
              <th>ISYARAT</th>
              <th>KEYAKINAN</th>
              <th>PRIORITAS</th>
              <th>SUMBER</th>
              <th>CATATAN</th>
            </tr>
          </thead>
          <tbody>
            {filteredRecords.length === 0 ? (
              <tr>
                <td colSpan={6} className="ds-empty-cell">
                  Tidak ada catatan riwayat deteksi yang sesuai dengan penyaringan.
                </td>
              </tr>
            ) : (
              filteredRecords.map((row, idx) => {
                const pct = formatConfidencePercentValue(row.confidence);
                const priorityPill = row.is_priority
                  ? { text: "Tinggi", tone: "priority" }
                  : row.status === "unknown_gesture"
                    ? { text: "Keyakinan rendah", tone: "muted" }
                    : { text: "Normal", tone: "normal" };
                const noteText = row.is_priority
                  ? "Peringatan dikirim"
                  : row.status === "unknown_gesture"
                    ? "Tidak diklasifikasikan"
                    : "—";

                return (
                  <tr
                    key={row.id ?? `${row.timestamp}-${idx}`}
                    className={row.is_priority ? "priority-row" : ""}
                  >
                    <td className="mono">{formatTimeFromUnix(row.timestamp)}</td>
                    <td>
                      <strong>{formatGestureLabel(row.label, row.status)}</strong>
                    </td>
                    <td>
                      <div className="ds-table-conf">
                        <div className="ds-progress-track small">
                          <div
                            className={`ds-progress-fill ${row.is_priority ? "priority" : ""}`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <span>{formatConfidence(row.confidence)}</span>
                      </div>
                    </td>
                    <td>
                      <span className={`ds-pill ds-pill-${priorityPill.tone}`}>
                        {priorityPill.text}
                      </span>
                    </td>
                    <td className="muted">{row.source ?? "Aliran lokal"}</td>
                    <td className="muted">{noteText}</td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </section>
    </div>
  );
}
