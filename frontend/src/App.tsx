import { useState } from "react";
import type { DashboardTab } from "./api/types";
import { AlertStatusPanel } from "./components/AlertStatusPanel";
import { HistoryView } from "./components/HistoryView";
import { PreprocessComparisonView } from "./components/PreprocessComparisonView";
import { PriorityAlertBanner } from "./components/PriorityAlertBanner";
import { RecentHistoryCard } from "./components/RecentHistoryCard";
import { RecognitionPanel } from "./components/RecognitionPanel";
import { SettingsView } from "./components/SettingsView";
import { Sidebar } from "./components/Sidebar";
import { VideoSourceView } from "./components/VideoSourceView";
import { VideoStage } from "./components/VideoStage";
import { useDiveSignMonitor } from "./hooks/useDiveSignMonitor";

export function App() {
  const [activeTab, setActiveTab] = useState<DashboardTab>("monitoring");
  const monitor = useDiveSignMonitor();

  const preprocessingEnabled =
    monitor.config.preprocess.apply_white_balance ||
    monitor.config.preprocess.apply_clahe;

  return (
    <div className="ds-app-shell">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={(tab) => {
          monitor.setShowComparisonView(false);
          setActiveTab(tab);
        }}
        priorityCount={monitor.kpiStats.priorityCount}
        connected={monitor.connected}
        health={monitor.health}
        confidenceThreshold={monitor.config.monitor.confidence_threshold}
      />

      <div className="ds-main-area">
        <PriorityAlertBanner
          alert={monitor.activePriorityAlert}
          onAcknowledge={monitor.acknowledgeAlert}
        />

        {monitor.apiError && !monitor.connected && (
          <div className="ds-connection-notice" role="status">
            Backend FastAPI belum terhubung ({monitor.apiError}). Pastikan layanan backend
            aktif di port 8000.
          </div>
        )}

        {activeTab === "monitoring" && monitor.showComparisonView ? (
          <PreprocessComparisonView
            sourceLabel={monitor.activeSourceLabel}
            elapsedSec={monitor.sessionElapsedSec}
            originalImageUrl={monitor.originalPreviewUrl}
            preprocessedBase64={monitor.latestAnalysis?.preprocessed_jpeg_base64 ?? null}
            originalStats={monitor.latestAnalysis?.original_stats ?? null}
            preprocessedStats={monitor.latestAnalysis?.preprocessed_stats ?? null}
            currentLabel={monitor.latestAnalysis?.detection.label ?? null}
            currentConfidence={monitor.latestAnalysis?.detection.confidence ?? null}
            rawConfidence={monitor.latestAnalysis?.raw_confidence}
            whiteBalanceActive={monitor.config.preprocess.apply_white_balance}
            claheActive={monitor.config.preprocess.apply_clahe}
            onBack={() => monitor.setShowComparisonView(false)}
          />
        ) : activeTab === "monitoring" ? (
          <div className="ds-page">
            <header className="ds-topbar">
              <div className="ds-topbar-left">
                <h1>Pemantauan Isyarat</h1>
                <span className="ds-topbar-sub">
                  Sumber: {monitor.activeSourceLabel}
                </span>
              </div>
              <div className="ds-topbar-badges">
                <span className="ds-header-chip">
                  <span
                    className={`ds-dot ${
                      monitor.activePriorityAlert
                        ? "live"
                        : monitor.isMonitoring
                          ? "online"
                          : "amber"
                    }`}
                  />
                  <span>
                    <strong>Sesi:</strong> {monitor.sessionName}
                  </span>
                </span>
                <span className="ds-header-chip">
                  <span>Instruktur:</span> <strong>{monitor.instructorName}</strong>
                </span>
              </div>
            </header>

            <div className="ds-monitoring-grid">
              <VideoStage
                sourceMode={monitor.sourceMode}
                onChangeSourceMode={monitor.setSourceMode}
                samples={monitor.samples}
                selectedSampleId={monitor.selectedSampleId}
                onSelectSample={monitor.setSelectedSampleId}
                onTriggerSampleOnce={(id) => void monitor.triggerSampleTestOnce(id)}
                videoObjectUrl={monitor.videoObjectUrl}
                videoElementRef={monitor.videoElementRef}
                onLoadedVideoMetadata={monitor.updateLoadedVideoMetadata}
                originalPreviewUrl={monitor.originalPreviewUrl}
                latestAnalysis={monitor.latestAnalysis}
                isMonitoring={monitor.isMonitoring}
                onStartMonitoring={() => void monitor.startMonitoring()}
                onStopMonitoring={monitor.stopMonitoring}
                showEnhancedFrame={monitor.showEnhancedFrame}
                onToggleEnhancedFrame={monitor.setShowEnhancedFrame}
                onOpenComparison={() => monitor.setShowComparisonView(true)}
                preprocessingEnabled={preprocessingEnabled}
                measuredFps={monitor.measuredFps}
                sessionElapsedSec={monitor.sessionElapsedSec}
                kpiStats={monitor.kpiStats}
              />

              <div className="ds-right-column">
                <RecognitionPanel
                  detection={monitor.latestAnalysis?.detection ?? null}
                  topPredictions={monitor.latestAnalysis?.top_predictions ?? []}
                />

                <AlertStatusPanel
                  currentDetection={monitor.latestAnalysis?.detection ?? null}
                  activePriorityAlert={monitor.activePriorityAlert}
                  lastPriorityAlert={monitor.lastPriorityAlert}
                  threshold={monitor.config.monitor.confidence_threshold}
                  consecutiveFrames={monitor.config.monitor.consecutive_frames_required}
                  cameraError={monitor.cameraError}
                />

                <RecentHistoryCard
                  records={monitor.history}
                  onViewAll={() => setActiveTab("history")}
                />
              </div>
            </div>
          </div>
        ) : activeTab === "source" ? (
          <VideoSourceView
            sourceMode={monitor.sourceMode}
            onSelectSourceMode={monitor.setSourceMode}
            videoMeta={monitor.videoMeta}
            onSelectVideoFile={monitor.selectVideoFile}
            cameraDevices={monitor.cameraDevices}
            selectedDeviceId={monitor.selectedDeviceId}
            onSelectDeviceId={monitor.setSelectedDeviceId}
            cameraResolution={monitor.cameraResolution}
            onSelectResolution={monitor.setCameraResolution}
            onRefreshCameras={() => void monitor.refreshCameraDevices()}
            samples={monitor.samples}
            selectedSampleId={monitor.selectedSampleId}
            onSelectSampleId={monitor.setSelectedSampleId}
            autoCycleSamples={monitor.autoCycleSamples}
            onToggleAutoCycle={monitor.setAutoCycleSamples}
            config={monitor.config}
            onSaveConfig={(next) => void monitor.saveConfig(next)}
            showOriginalToggle={!monitor.showEnhancedFrame}
            onToggleShowOriginal={(showOrig) => monitor.setShowEnhancedFrame(!showOrig)}
            isMonitoring={monitor.isMonitoring}
            onStartAndNavigate={() => {
              setActiveTab("monitoring");
              void monitor.startMonitoring();
            }}
          />
        ) : activeTab === "history" ? (
          <HistoryView
            records={monitor.history}
            sessionName={monitor.sessionName}
            sessionElapsedSec={monitor.sessionElapsedSec}
            onClearHistory={() => void monitor.clearAllHistory()}
          />
        ) : (
          <SettingsView
            config={monitor.config}
            onSaveConfig={(next) => void monitor.saveConfig(next)}
            sessionName={monitor.sessionName}
            onChangeSessionName={monitor.setSessionName}
            instructorName={monitor.instructorName}
            onChangeInstructorName={monitor.setInstructorName}
            connected={monitor.connected}
            health={monitor.health}
            onResetMonitor={() => void monitor.handleResetMonitor()}
            onClearHistory={() => void monitor.clearAllHistory()}
          />
        )}
      </div>
    </div>
  );
}

export default App;
