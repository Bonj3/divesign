export type DetectionStatus =
  | "no_hand"
  | "unknown_gesture"
  | "normal_gesture"
  | "priority_alert";

export type DashboardTab = "monitoring" | "source" | "history" | "settings";

export type VideoSourceMode = "sample" | "file" | "camera";

export interface PreprocessSettings {
  apply_white_balance: boolean;
  apply_clahe: boolean;
  clahe_clip_limit: number;
}

export interface MonitorSettings {
  confidence_threshold: number;
  consecutive_frames_required: number;
  alert_cooldown_seconds: number;
  priority_classes: string[];
}

export interface RuntimeConfig {
  preprocess: PreprocessSettings;
  monitor: MonitorSettings;
}

export interface TopPredictionItem {
  label: string;
  confidence: number;
}

export interface LuminanceStats {
  histogram: number[];
  contrast_span: number;
  spread_label: "narrow" | "wide" | string;
  mean_luminance: number;
}

export interface DetectionRecord {
  id: number | null;
  timestamp: number;
  status: DetectionStatus;
  label: string | null;
  confidence: number | null;
  is_priority: boolean;
  trigger_alert: boolean;
  message: string;
  disclaimer: string | null;
  source: string | null;
}

export interface FrameAnalysisResponse {
  detection: DetectionRecord;
  preprocessing_applied: boolean;
  model_loaded: boolean;
  model_name: string | null;
  frame_width?: number;
  frame_height?: number;
  raw_confidence?: number | null;
  bboxes: [number, number, number, number][];
  top_predictions: TopPredictionItem[];
  latency_ms: number;
  comparison_png_base64: string | null;
  preprocessed_jpeg_base64: string | null;
  original_stats: LuminanceStats | null;
  preprocessed_stats: LuminanceStats | null;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  history_count: number;
  model_name: string | null;
  supported_classes: string[];
}

export interface SampleFrameItem {
  id: string;
  title: string;
  category: "normal" | "priority" | "no_hand" | "low_confidence" | string;
  expected_label: string | null;
  source_name: string;
  simulate_label: string | null;
  rois: [number, number, number, number][];
}

export interface PredictFrameOptions {
  includeComparison?: boolean;
  includePreprocessed?: boolean;
  includeStats?: boolean;
  source?: string;
  simulateLabel?: string | null;
  roiHint?: string | null;
}

export interface HistoryQueryFilters {
  priorityOnly?: boolean;
  label?: string;
  status?: DetectionStatus;
  search?: string;
  limit?: number;
}
