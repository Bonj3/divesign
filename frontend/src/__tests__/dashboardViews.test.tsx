import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { DetectionRecord, LuminanceStats } from "../api/types";
import { PriorityAlertBanner } from "../components/PriorityAlertBanner";
import { RecognitionPanel } from "../components/RecognitionPanel";
import { AlertStatusPanel } from "../components/AlertStatusPanel";
import { HistoryView } from "../components/HistoryView";
import { PreprocessComparisonView } from "../components/PreprocessComparisonView";
import { VideoStage } from "../components/VideoStage";

describe("DiveSign dashboard presentation views", () => {
  it("renders red priority alert banner with tank-air visual disclaimer and dismiss callback", () => {
    const onAck = vi.fn();
    const alertRecord: DetectionRecord = {
      id: 12,
      timestamp: 1_700_000_000,
      status: "priority_alert",
      label: "out_of_air",
      confidence: 0.91,
      is_priority: true,
      trigger_alert: true,
      message: "Priority gesture detected: out_of_air",
      disclaimer: "Visual gesture alert only",
      source: "dive_sesi_03.mp4",
    };

    render(
      <>
        <PriorityAlertBanner alert={alertRecord} onAcknowledge={onAck} />
        <AlertStatusPanel
          currentDetection={alertRecord}
          activePriorityAlert={alertRecord}
          lastPriorityAlert={alertRecord}
          threshold={0.8}
          consecutiveFrames={3}
          cameraError={null}
        />
      </>,
    );

    expect(
      screen.getByText(/ISYARAT PRIORITAS TERDETEKSI:\s*Kehabisan udara/i),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Sistem tidak mengukur tekanan tabung atau sisa udara/i),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Tandai sudah ditinjau/i }));
    expect(onAck).toHaveBeenCalledTimes(1);
  });

  it("distinguishes no_hand from unknown_gesture and displays safety note and camera toast", () => {
    const noHandRecord: DetectionRecord = {
      id: null,
      timestamp: 1_700_000_100,
      status: "no_hand",
      label: null,
      confidence: null,
      is_priority: false,
      trigger_alert: false,
      message: "No hand detected in frame.",
      disclaimer: null,
      source: "Kamera langsung",
    };

    const { rerender } = render(
      <>
        <RecognitionPanel detection={noHandRecord} topPredictions={[]} />
        <AlertStatusPanel
          currentDetection={noHandRecord}
          activePriorityAlert={null}
          lastPriorityAlert={null}
          threshold={0.8}
          consecutiveFrames={3}
          cameraError="Aliran kamera terputus sebentar"
        />
      </>,
    );

    expect(screen.getByText("Tangan tidak ditemukan")).toBeInTheDocument();
    expect(
      screen.getByText(/Status ini berbeda dari isyarat tidak dikenal/i),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/bukan konfirmasi bahwa kondisi penyelaman aman/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/Aliran kamera terputus sebentar/i)).toBeInTheDocument();

    const unknownRecord: DetectionRecord = {
      ...noHandRecord,
      status: "unknown_gesture",
      confidence: 0.42,
      message: "Below threshold",
    };
    rerender(
      <RecognitionPanel
        detection={unknownRecord}
        topPredictions={[{ label: "up", confidence: 0.42 }]}
      />,
    );
    expect(screen.getAllByText("Tidak dikenal").length).toBeGreaterThanOrEqual(1);
  });

  it("filters detection history tabs, safely formats null confidence, and links CSV export", () => {
    const records: DetectionRecord[] = [
      {
        id: 3,
        timestamp: 1_700_000_300,
        status: "priority_alert",
        label: "out_of_air",
        confidence: 0.91,
        is_priority: true,
        trigger_alert: true,
        message: "Priority",
        disclaimer: "Visual only",
        source: "dive_sesi_03.mp4",
      },
      {
        id: 2,
        timestamp: 1_700_000_200,
        status: "normal_gesture",
        label: "up",
        confidence: 0.93,
        is_priority: false,
        trigger_alert: false,
        message: "Normal",
        disclaimer: null,
        source: "dive_sesi_03.mp4",
      },
      {
        id: 1,
        timestamp: 1_700_000_100,
        status: "unknown_gesture",
        label: null,
        confidence: null,
        is_priority: false,
        trigger_alert: false,
        message: "Unknown",
        disclaimer: null,
        source: "dive_sesi_03.mp4",
      },
    ];

    render(
      <HistoryView
        records={records}
        sessionName="Latihan selam"
        sessionElapsedSec={405}
        onClearHistory={vi.fn()}
      />,
    );

    expect(screen.queryByText(/\bNaN\b/)).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Ekspor CSV/i })).toHaveAttribute(
      "href",
      expect.stringContaining("/history/export"),
    );

    const table = screen.getByRole("table");
    fireEvent.click(screen.getByRole("button", { name: "Prioritas" }));
    expect(within(table).getByText("Kehabisan udara")).toBeInTheDocument();
    expect(within(table).queryByText("Naik")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Keyakinan rendah" }));
    expect(within(table).getByText("Tidak dikenal")).toBeInTheDocument();
  });

  it("renders side-by-side preprocessing comparison with 12-bin luminance histograms", () => {
    const narrowStats: LuminanceStats = {
      histogram: [0.02, 0.04, 0.08, 0.16, 0.24, 0.22, 0.12, 0.06, 0.03, 0.02, 0.01, 0.0],
      contrast_span: 24.5,
      spread_label: "narrow",
      mean_luminance: 108,
    };
    const wideStats: LuminanceStats = {
      histogram: [0.06, 0.08, 0.1, 0.11, 0.12, 0.12, 0.11, 0.1, 0.08, 0.06, 0.04, 0.02],
      contrast_span: 86.2,
      spread_label: "wide",
      mean_luminance: 126,
    };

    render(
      <PreprocessComparisonView
        sourceLabel="dive_sesi_03.mp4"
        elapsedSec={156}
        originalImageUrl={null}
        preprocessedBase64={null}
        originalStats={narrowStats}
        preprocessedStats={wideStats}
        currentLabel="end_comm"
        currentConfidence={0.96}
        whiteBalanceActive={true}
        claheActive={true}
        onBack={vi.fn()}
      />,
    );

    expect(screen.getByText("Frame asli")).toBeInTheDocument();
    expect(screen.getByText("Setelah prapemrosesan")).toBeInTheDocument();
    expect(screen.getByText("Sempit")).toBeInTheDocument();
    expect(screen.getByText("Lebih luas")).toBeInTheDocument();
  });

  it("does not display confirmed Peringatan aktif on unconfirmed 1-frame smoothing blip", () => {
    const smoothingBlip: DetectionRecord = {
      id: null,
      timestamp: 1_700_000_500,
      status: "priority_alert",
      label: "out_of_air",
      confidence: 0.9,
      is_priority: true,
      trigger_alert: false,
      message: "Priority gesture active (cooldown/smoothing): out_of_air",
      disclaimer: "Visual gesture alert only",
      source: "cam",
    };

    render(
      <AlertStatusPanel
        currentDetection={smoothingBlip}
        activePriorityAlert={null}
        lastPriorityAlert={null}
        threshold={0.8}
        consecutiveFrames={3}
        cameraError={null}
      />,
    );

    expect(screen.queryByText("Peringatan aktif")).not.toBeInTheDocument();
    expect(screen.getByText(/Memvalidasi isyarat prioritas/i)).toBeInTheDocument();
  });

  it("normalizes bounding boxes against analyzed frame_width/frame_height and uses honest rawConfidence", () => {
    const { container } = render(
      <VideoStage
        sourceMode="file"
        onChangeSourceMode={vi.fn()}
        samples={[]}
        selectedSampleId=""
        onSelectSample={vi.fn()}
        onTriggerSampleOnce={vi.fn()}
        videoObjectUrl="blob:mock"
        videoElementRef={{ current: null }}
        onLoadedVideoMetadata={vi.fn()}
        originalPreviewUrl={null}
        latestAnalysis={{
          detection: {
            id: 1,
            timestamp: 1_700_000_600,
            status: "normal_gesture",
            label: "up",
            confidence: 0.88,
            is_priority: false,
            trigger_alert: false,
            message: "up",
            disclaimer: null,
            source: "1080p.mp4",
          },
          preprocessing_applied: false,
          model_loaded: true,
          model_name: "MobileNetV3-Small",
          frame_width: 640,
          frame_height: 360,
          raw_confidence: 0.88,
          bboxes: [[320, 180, 160, 90]],
          top_predictions: [{ label: "up", confidence: 0.88 }],
          latency_ms: 12,
          comparison_png_base64: null,
          preprocessed_jpeg_base64: null,
          original_stats: null,
          preprocessed_stats: null,
        }}
        isMonitoring={true}
        onStartMonitoring={vi.fn()}
        onStopMonitoring={vi.fn()}
        showEnhancedFrame={false}
        onToggleEnhancedFrame={vi.fn()}
        onOpenComparison={vi.fn()}
        preprocessingEnabled={false}
        measuredFps={10}
        sessionElapsedSec={12}
        kpiStats={{ totalDetections: 1, priorityCount: 0, avgConfidence: 0.88 }}
      />,
    );

    const bboxEl = container.querySelector(".ds-bbox-rect") as HTMLElement | null;
    expect(bboxEl).not.toBeNull();
    expect(bboxEl?.style.left).toBe("50%");
    expect(bboxEl?.style.top).toBe("50%");
    expect(bboxEl?.style.width).toBe("25%");
    expect(bboxEl?.style.height).toBe("25%");

    render(
      <PreprocessComparisonView
        sourceLabel="1080p.mp4"
        elapsedSec={12}
        originalImageUrl={null}
        preprocessedBase64={null}
        originalStats={null}
        preprocessedStats={null}
        currentLabel="up"
        currentConfidence={0.88}
        rawConfidence={0.88}
        whiteBalanceActive={false}
        claheActive={false}
        onBack={vi.fn()}
      />,
    );

    expect(screen.getByText("Prapemrosesan nonaktif")).toBeInTheDocument();
    expect(screen.queryByText("74%")).not.toBeInTheDocument();
  });
});
