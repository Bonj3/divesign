import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  clearHistory,
  fetchConfig,
  fetchHealth,
  fetchHistory,
  fetchSampleBlob,
  fetchSamples,
  getSampleFrameUrl,
  predictFrame,
  resetMonitor,
  updateConfig,
} from "../api/client";
import type {
  DetectionRecord,
  FrameAnalysisResponse,
  HealthResponse,
  RuntimeConfig,
  SampleFrameItem,
  VideoSourceMode,
} from "../api/types";
import { createFrameGate } from "./monitorController";

const DEFAULT_CONFIG: RuntimeConfig = {
  preprocess: {
    apply_white_balance: true,
    apply_clahe: true,
    clahe_clip_limit: 2.0,
  },
  monitor: {
    confidence_threshold: 0.65,
    consecutive_frames_required: 3,
    alert_cooldown_seconds: 5.0,
    priority_classes: ["danger", "distress", "out_of_air"],
  },
};

export interface CameraDeviceOption {
  deviceId: string;
  label: string;
}

export interface VideoFileMetadata {
  name: string;
  sizeBytes: number;
  durationSec: number;
  width: number;
  height: number;
}

export function useDiveSignMonitor() {
  const [connected, setConnected] = useState<boolean>(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [config, setConfig] = useState<RuntimeConfig>(DEFAULT_CONFIG);
  const [history, setHistory] = useState<DetectionRecord[]>([]);
  const [samples, setSamples] = useState<SampleFrameItem[]>([]);

  const [sourceMode, setSourceMode] = useState<VideoSourceMode>("sample");
  const [selectedSampleId, setSelectedSampleId] = useState<string>("");
  const [autoCycleSamples, setAutoCycleSamples] = useState<boolean>(false);

  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoObjectUrl, setVideoObjectUrl] = useState<string | null>(null);
  const [videoMeta, setVideoMeta] = useState<VideoFileMetadata | null>(null);

  const [cameraDevices, setCameraDevices] = useState<CameraDeviceOption[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>("");
  const [cameraResolution, setCameraResolution] = useState<string>("1280x720");
  const [cameraStream, setCameraStream] = useState<MediaStream | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const [isMonitoring, setIsMonitoring] = useState<boolean>(false);
  const [showEnhancedFrame, setShowEnhancedFrame] = useState<boolean>(true);
  const [showComparisonView, setShowComparisonView] = useState<boolean>(false);
  const [latestAnalysis, setLatestAnalysis] = useState<FrameAnalysisResponse | null>(null);
  const [originalPreviewUrl, setOriginalPreviewUrl] = useState<string | null>(null);
  const [activePriorityAlert, setActivePriorityAlert] = useState<DetectionRecord | null>(null);
  const [lastPriorityAlert, setLastPriorityAlert] = useState<DetectionRecord | null>(null);
  const [measuredFps, setMeasuredFps] = useState<number>(0);
  const [sessionElapsedSec, setSessionElapsedSec] = useState<number>(0);
  const [sessionName, setSessionName] = useState<string>("Latihan selam 08 Des 2026");
  const [instructorName, setInstructorName] = useState<string>("Operator 01");
  const [apiError, setApiError] = useState<string | null>(null);

  const videoElementRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameGateRef = useRef(createFrameGate());
  const sampleCycleIndexRef = useRef<number>(0);
  const lastFrameDoneRef = useRef<number>(0);

  const refreshHealthAndHistory = useCallback(async () => {
    try {
      const [h, hist] = await Promise.all([
        fetchHealth(),
        fetchHistory({ limit: 200 }),
      ]);
      setHealth(h);
      setHistory(hist);
      setConnected(true);
      setApiError(null);
      const latestPrio = hist.find((item) => item.is_priority) ?? null;
      if (latestPrio) {
        setLastPriorityAlert((prev) => prev ?? latestPrio);
      }
    } catch (err) {
      setConnected(false);
      setApiError(err instanceof Error ? err.message : "Backend FastAPI tidak terjangkau");
    }
  }, []);

  useEffect(() => {
    let active = true;
    async function bootstrap() {
      try {
        const [h, cfg, hist, sampleList] = await Promise.all([
          fetchHealth(),
          fetchConfig(),
          fetchHistory({ limit: 200 }),
          fetchSamples(),
        ]);
        if (!active) return;
        setHealth(h);
        setConfig(cfg);
        setHistory(hist);
        setSamples(sampleList);
        if (sampleList.length > 0) {
          setSelectedSampleId((prev) => prev || sampleList[0].id);
          setOriginalPreviewUrl(getSampleFrameUrl(sampleList[0].id));
        }
        const latestPrio = hist.find((item) => item.is_priority) ?? null;
        if (latestPrio) {
          setLastPriorityAlert(latestPrio);
        }
        setConnected(true);
        setApiError(null);
      } catch (err) {
        if (!active) return;
        setConnected(false);
        setApiError(err instanceof Error ? err.message : "Backend FastAPI tidak terjangkau");
      }
    }
    void bootstrap();

    const healthTimer = window.setInterval(() => {
      void fetchHealth()
        .then((h) => {
          if (!active) return;
          setHealth(h);
          setConnected(true);
        })
        .catch(() => {
          if (!active) return;
          setConnected(false);
        });
    }, 6000);

    return () => {
      active = false;
      window.clearInterval(healthTimer);
    };
  }, []);

  const refreshCameraDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) {
      return;
    }
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      const cams = list
        .filter((d) => d.kind === "videoinput")
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label: d.label || `USB Camera ${idx + 1}`,
        }));
      setCameraDevices(cams);
      if (cams.length > 0 && !selectedDeviceId) {
        setSelectedDeviceId(cams[0].deviceId);
      }
    } catch {
      // Ignore enumeration errors before permission is granted
    }
  }, [selectedDeviceId]);

  useEffect(() => {
    void refreshCameraDevices();
  }, [refreshCameraDevices]);

  const stopCameraTracks = useCallback(() => {
    setCameraStream((prev) => {
      if (prev) {
        prev.getTracks().forEach((t) => t.stop());
      }
      return null;
    });
    if (videoElementRef.current && videoElementRef.current.srcObject) {
      videoElementRef.current.srcObject = null;
    }
  }, []);

  useEffect(() => {
    const gate = frameGateRef.current;
    return () => {
      gate.invalidate();
      stopCameraTracks();
    };
  }, [stopCameraTracks]);

  const changeSourceMode = useCallback(
    (nextMode: VideoSourceMode) => {
      if (nextMode === sourceMode) {
        return;
      }
      frameGateRef.current.invalidate();
      setIsMonitoring(false);
      setMeasuredFps(0);
      stopCameraTracks();
      if (videoElementRef.current) {
        videoElementRef.current.pause();
      }
      setCameraError(null);
      setLatestAnalysis(null);
      setSourceMode(nextMode);
      if (nextMode === "sample" && selectedSampleId) {
        setOriginalPreviewUrl(getSampleFrameUrl(selectedSampleId));
      }
    },
    [selectedSampleId, sourceMode, stopCameraTracks],
  );

  const selectVideoFile = useCallback((file: File | null) => {
    setVideoFile(file);
    setVideoObjectUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return file ? URL.createObjectURL(file) : null;
    });
    if (!file) {
      setVideoMeta(null);
      return;
    }
    setVideoMeta({
      name: file.name,
      sizeBytes: file.size,
      durationSec: 0,
      width: 0,
      height: 0,
    });
    changeSourceMode("file");
  }, [changeSourceMode]);

  const updateLoadedVideoMetadata = useCallback((el: HTMLVideoElement) => {
    setVideoMeta((prev) =>
      prev
        ? {
            ...prev,
            durationSec: Number.isFinite(el.duration) ? el.duration : 0,
            width: el.videoWidth,
            height: el.videoHeight,
          }
        : null,
    );
  }, []);

  const saveConfig = useCallback(async (nextConfig: RuntimeConfig) => {
    setConfig(nextConfig);
    try {
      const saved = await updateConfig(nextConfig);
      setConfig(saved);
      setConnected(true);
      setApiError(null);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Gagal menyimpan konfigurasi");
    }
  }, []);

  const applyAnalysisResponse = useCallback(
    (res: FrameAnalysisResponse) => {
      const nowMs = performance.now();
      if (lastFrameDoneRef.current > 0) {
        const deltaSec = (nowMs - lastFrameDoneRef.current) / 1000;
        if (deltaSec > 0) {
          const instFps = Math.min(30, 1 / deltaSec);
          setMeasuredFps((prev) =>
            prev > 0 ? Number((prev * 0.65 + instFps * 0.35).toFixed(1)) : Number(instFps.toFixed(1)),
          );
        }
      }
      lastFrameDoneRef.current = nowMs;

      setLatestAnalysis(res);
      setConnected(true);
      setApiError(null);

      if (res.detection.trigger_alert || (res.detection.is_priority && res.detection.id !== null)) {
        setActivePriorityAlert(res.detection);
        setLastPriorityAlert(res.detection);
      }

      if (res.detection.id !== null) {
        void fetchHistory({ limit: 200 })
          .then((rows) => {
            setHistory(rows);
            setHealth((prev) => (prev ? { ...prev, history_count: rows.length } : prev));
          })
          .catch(() => {});
      }
    },
    [],
  );

  const captureVideoBlob = useCallback(async (): Promise<Blob | null> => {
    const videoEl = videoElementRef.current;
    if (!videoEl || videoEl.readyState < 2 || videoEl.videoWidth === 0 || videoEl.videoHeight === 0) {
      return null;
    }
    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement("canvas");
    }
    const canvas = captureCanvasRef.current;
    const scale = Math.min(1, 640 / videoEl.videoWidth);
    canvas.width = Math.max(16, Math.round(videoEl.videoWidth * scale));
    canvas.height = Math.max(16, Math.round(videoEl.videoHeight * scale));
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);

    const dataUrl = canvas.toDataURL("image/jpeg", 0.85);
    setOriginalPreviewUrl(dataUrl);

    return new Promise<Blob | null>((resolve) => {
      canvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.85);
    });
  }, []);

  const analyzeSampleById = useCallback(
    async (sampleId: string): Promise<boolean> => {
      const sample = samples.find((s) => s.id === sampleId);
      if (!sample) return false;
      try {
        return await frameGateRef.current.dispatch(
          async () => {
            setOriginalPreviewUrl(getSampleFrameUrl(sample.id));
            const blob = await fetchSampleBlob(sample.id);
            const roiHint =
              sample.rois.length > 0
                ? sample.rois.map((r) => r.join(",")).join(";")
                : null;
            return predictFrame(blob, {
              includePreprocessed: true,
              includeStats: true,
              source: sample.source_name,
              simulateLabel: sample.simulate_label,
              roiHint,
            });
          },
          (res) => applyAnalysisResponse(res),
        );
      } catch (err) {
        setConnected(false);
        setApiError(err instanceof Error ? err.message : "Gagal memproses sampel frame");
        return false;
      }
    },
    [applyAnalysisResponse, samples],
  );

  const startCameraStream = useCallback(async (): Promise<boolean> => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("Browser tidak mendukung akses kamera langsung (getUserMedia).");
      return false;
    }
    try {
      stopCameraTracks();
      const [wStr, hStr] = cameraResolution.split("x");
      const constraints: MediaStreamConstraints = {
        video: {
          deviceId: selectedDeviceId ? { exact: selectedDeviceId } : undefined,
          width: { ideal: Number(wStr) || 1280 },
          height: { ideal: Number(hStr) || 720 },
        },
        audio: false,
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      setCameraStream(stream);
      setCameraError(null);
      await refreshCameraDevices();
      if (videoElementRef.current) {
        videoElementRef.current.srcObject = stream;
        await videoElementRef.current.play().catch(() => {});
      }
      return true;
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? `Aliran kamera gagal dibuka (${err.message}). Periksa izin kamera atau tutup aplikasi lain yang memakai kamera.`
          : "Gagal mengakses kamera langsung.",
      );
      return false;
    }
  }, [cameraResolution, refreshCameraDevices, selectedDeviceId, stopCameraTracks]);

  const startMonitoring = useCallback(async () => {
    setCameraError(null);
    lastFrameDoneRef.current = 0;

    if (sourceMode === "camera") {
      const ok = await startCameraStream();
      if (!ok) {
        return;
      }
    } else if (sourceMode === "file") {
      stopCameraTracks();
      if (!videoObjectUrl) {
        setApiError("Pilih berkas video rekaman terlebih dahulu pada menu Sumber Video.");
        return;
      }
      if (videoElementRef.current) {
        videoElementRef.current.srcObject = null;
        await videoElementRef.current.play().catch(() => {});
      }
    } else {
      stopCameraTracks();
      if (!selectedSampleId && samples.length > 0) {
        setSelectedSampleId(samples[0].id);
      }
    }

    setIsMonitoring(true);
  }, [samples, selectedSampleId, sourceMode, startCameraStream, stopCameraTracks, videoObjectUrl]);

  const stopMonitoring = useCallback(() => {
    frameGateRef.current.invalidate();
    setIsMonitoring(false);
    setMeasuredFps(0);
    if (videoElementRef.current) {
      videoElementRef.current.pause();
    }
    stopCameraTracks();
  }, [stopCameraTracks]);

  useEffect(() => {
    if (!isMonitoring) return;

    const durationTimer = window.setInterval(() => {
      setSessionElapsedSec((prev) => prev + 1);
    }, 1000);

    const intervalMs = sourceMode === "sample" ? 950 : 320;
    const loopTimer = window.setInterval(() => {
      if (sourceMode === "sample") {
        if (samples.length === 0) return;
        let targetId = selectedSampleId || samples[0].id;
        if (autoCycleSamples) {
          const nextItem = samples[sampleCycleIndexRef.current % samples.length];
          sampleCycleIndexRef.current += 1;
          targetId = nextItem.id;
          setSelectedSampleId(targetId);
        }
        void analyzeSampleById(targetId);
        return;
      }

      void frameGateRef.current.dispatch(
        async () => {
          const blob = await captureVideoBlob();
          if (!blob) {
            throw new Error("SKIP_EMPTY_FRAME");
          }
          const srcLabel =
            sourceMode === "file"
              ? videoFile?.name ?? "video_rekaman.mp4"
              : "Kamera langsung";
          return predictFrame(blob, {
            includePreprocessed: true,
            includeStats: true,
            source: srcLabel,
          });
        },
        (res) => applyAnalysisResponse(res),
      ).catch((err: unknown) => {
        if (err instanceof Error && err.message === "SKIP_EMPTY_FRAME") {
          return;
        }
        setApiError(err instanceof Error ? err.message : "Gagal memproses frame");
      });
    }, intervalMs);

    return () => {
      window.clearInterval(durationTimer);
      window.clearInterval(loopTimer);
    };
  }, [
    analyzeSampleById,
    applyAnalysisResponse,
    autoCycleSamples,
    captureVideoBlob,
    isMonitoring,
    samples,
    selectedSampleId,
    sourceMode,
    videoFile,
  ]);

  const triggerSampleTestOnce = useCallback(
    async (sampleId: string) => {
      frameGateRef.current.invalidate();
      const burstEpoch = frameGateRef.current.currentEpoch();
      setSelectedSampleId(sampleId);
      if (sourceMode !== "sample") {
        stopCameraTracks();
        setSourceMode("sample");
      }
      const needed = Math.max(1, config.monitor.consecutive_frames_required);
      const sample = samples.find((s) => s.id === sampleId);
      const runs = sample?.category === "priority" ? needed : 1;
      for (let i = 0; i < runs; i += 1) {
        if (frameGateRef.current.currentEpoch() !== burstEpoch) {
          break;
        }
        const delivered = await analyzeSampleById(sampleId);
        if (!delivered || frameGateRef.current.currentEpoch() !== burstEpoch) {
          break;
        }
      }
    },
    [
      analyzeSampleById,
      config.monitor.consecutive_frames_required,
      samples,
      sourceMode,
      stopCameraTracks,
    ],
  );

  const acknowledgeAlert = useCallback(() => {
    setActivePriorityAlert(null);
  }, []);

  const clearAllHistory = useCallback(async () => {
    await clearHistory();
    setHistory([]);
    setActivePriorityAlert(null);
    setLastPriorityAlert(null);
    await refreshHealthAndHistory();
  }, [refreshHealthAndHistory]);

  const handleResetMonitor = useCallback(async () => {
    await resetMonitor();
    setActivePriorityAlert(null);
    setLatestAnalysis(null);
  }, []);

  const activeSourceLabel = useMemo(() => {
    if (sourceMode === "file") {
      return videoFile?.name ?? "Belum ada berkas video";
    }
    if (sourceMode === "camera") {
      const cam = cameraDevices.find((d) => d.deviceId === selectedDeviceId);
      return cam ? `Kamera langsung (${cam.label})` : "Kamera langsung";
    }
    const sample = samples.find((s) => s.id === selectedSampleId);
    return sample ? sample.source_name : "Sampel bawah air CADDY";
  }, [cameraDevices, samples, selectedDeviceId, selectedSampleId, sourceMode, videoFile]);

  const kpiStats = useMemo(() => {
    const priorityCount = history.filter((r) => r.is_priority).length;
    const lowConfCount = history.filter((r) => r.status === "unknown_gesture").length;
    const scored = history.filter(
      (r): r is DetectionRecord & { confidence: number } =>
        r.confidence !== null && r.status !== "unknown_gesture",
    );
    const avgConfidence =
      scored.length > 0
        ? scored.reduce((acc, item) => acc + item.confidence, 0) / scored.length
        : latestAnalysis?.detection.confidence ?? null;
    return {
      totalDetections: history.length,
      priorityCount,
      lowConfCount,
      avgConfidence,
    };
  }, [history, latestAnalysis]);

  return {
    connected,
    health,
    config,
    saveConfig,
    history,
    refreshHealthAndHistory,
    clearAllHistory,
    handleResetMonitor,
    samples,
    sourceMode,
    setSourceMode: changeSourceMode,
    selectedSampleId,
    setSelectedSampleId,
    autoCycleSamples,
    setAutoCycleSamples,
    videoFile,
    videoObjectUrl,
    videoMeta,
    selectVideoFile,
    updateLoadedVideoMetadata,
    cameraDevices,
    selectedDeviceId,
    setSelectedDeviceId,
    cameraResolution,
    setCameraResolution,
    cameraStream,
    cameraError,
    setCameraError,
    refreshCameraDevices,
    isMonitoring,
    startMonitoring,
    stopMonitoring,
    triggerSampleTestOnce,
    showEnhancedFrame,
    setShowEnhancedFrame,
    showComparisonView,
    setShowComparisonView,
    latestAnalysis,
    originalPreviewUrl,
    activePriorityAlert,
    lastPriorityAlert,
    acknowledgeAlert,
    measuredFps,
    sessionElapsedSec,
    sessionName,
    setSessionName,
    instructorName,
    setInstructorName,
    activeSourceLabel,
    kpiStats,
    apiError,
    videoElementRef,
  };
}
