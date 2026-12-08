import { Activity, Hand, List, Settings, Video } from "lucide-react";
import type { DashboardTab, HealthResponse } from "../api/types";
import { formatThresholdComma } from "../utils/format";

export interface SidebarProps {
  activeTab: DashboardTab;
  onSelectTab: (tab: DashboardTab) => void;
  priorityCount: number;
  connected: boolean;
  health: HealthResponse | null;
  confidenceThreshold: number;
}

export function Sidebar({
  activeTab,
  onSelectTab,
  priorityCount,
  connected,
  health,
  confidenceThreshold,
}: SidebarProps) {
  const navItems: { id: DashboardTab; label: string; icon: typeof Activity; badge?: number }[] = [
    { id: "monitoring", label: "Pemantauan", icon: Activity },
    { id: "source", label: "Sumber Video", icon: Video },
    {
      id: "history",
      label: "Riwayat Deteksi",
      icon: List,
      badge: priorityCount > 0 ? priorityCount : undefined,
    },
    { id: "settings", label: "Pengaturan", icon: Settings },
  ];

  const modelLabel = health?.model_loaded
    ? health.model_name ?? "MobileNetV3-Small"
    : "Simulasi / Belum dimuat";

  return (
    <aside className="ds-sidebar">
      <div>
        <div className="ds-brand">
          <div className="ds-brand-icon" aria-hidden="true">
            <Hand size={20} strokeWidth={2.2} />
          </div>
          <div>
            <div className="ds-brand-title">DiveSign</div>
            <div className="ds-brand-subtitle">Pemantauan isyarat penyelam</div>
          </div>
        </div>

        <nav className="ds-nav" aria-label="Navigasi utama">
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`ds-nav-btn ${isActive ? "active" : ""}`}
                onClick={() => onSelectTab(item.id)}
              >
                <span className="ds-nav-btn-left">
                  <Icon size={17} />
                  <span>{item.label}</span>
                </span>
                {item.badge !== undefined && (
                  <span className="ds-nav-badge">{item.badge}</span>
                )}
              </button>
            );
          })}
        </nav>
      </div>

      <div className="ds-backend-card">
        <div className="ds-backend-status-row">
          <span className={`ds-dot ${connected ? "online" : "offline"}`} />
          <span>
            Backend FastAPI <strong>{connected ? "Terhubung" : "Terputus"}</strong>
          </span>
        </div>
        <div className="ds-backend-meta-row">
          <span>Model</span>
          <strong>{modelLabel}</strong>
        </div>
        <div className="ds-backend-meta-row">
          <span>Ambang keyakinan</span>
          <strong>{formatThresholdComma(confidenceThreshold)}</strong>
        </div>
      </div>
    </aside>
  );
}
