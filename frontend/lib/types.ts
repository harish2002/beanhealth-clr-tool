/**
 * BeanHealth CLR Tool — Shared TypeScript Types
 *
 * These mirror the Pydantic response models in backend/models/response.py.
 * No `any` types — ever.
 */

// ─── Urgency / severity constants ───────────────────────────────────────────

export type UrgencyTier  = "URGENT" | "ROUTINE" | "MONITOR" | "NORMAL";
export type SeverityTier = "NORMAL" | "MILD"    | "MODERATE" | "SEVERE";
export type Confidence   = "HIGH"   | "MEDIUM"  | "LOW";
export type EyeDirection = "nasal"  | "temporal" | "superior" | "inferior";
export type AnalysisStatus = "SUCCESS" | "INCONCLUSIVE" | "ERROR";

// ─── Sub-types ───────────────────────────────────────────────────────────────

export interface PatientInfo {
  name:               string;
  age:                number | null;   // optional on /analyse-test
  // Optional context captured at intake — not sent to backend, display-only
  gender?:            string;
  screener_role?:     string;
  screening_location?: string;
}

export interface ClinicalResult {
  urgency_tier:            UrgencyTier;
  condition_name:          string;
  icd10_code:              string;
  /** Dominant eye absolute displacement — includes kappa angle, for reference only */
  deviation_degrees:       number;
  asymmetry_score:         number;
  /** Inter-ocular asymmetry in clinical degrees — the primary classification signal */
  asymmetry_degrees:       number;
  /** Inter-ocular asymmetry in prism dioptres (asymmetry_degrees × 15/7) */
  asymmetry_pd:            number;
  severity:                SeverityTier;
  referral_recommendation: string;
  timeframe:               string;
  narrative:               string;
}

export interface TechnicalDetail {
  left_pupil:               [number, number];
  right_pupil:              [number, number];
  left_clr:                 [number, number];
  right_clr:                [number, number];
  left_displacement_norm:   number;
  right_displacement_norm:  number;
  left_direction:           EyeDirection;
  right_direction:          EyeDirection;
  deviation_mm:             number;
  dominant_eye:             string;
  bav_nasal:                number;
  bav_vertical:             number;
  confidence:               Confidence;
  flags:                    string[];
}

// ─── Corner-alignment (CLR-free screening net) ───────────────────────────────

export type AlignmentVerdict = "ALIGNED" | "BORDERLINE" | "ASYMMETRIC" | "UNAVAILABLE";

export interface AlignmentResult {
  available:       boolean;
  verdict:         AlignmentVerdict;
  referral_flag:   boolean;
  left_h_ratio:    number | null;
  right_h_ratio:   number | null;
  left_v_ratio:    number | null;
  right_v_ratio:   number | null;
  h_asymmetry:     number | null;
  v_asymmetry:     number | null;
  interpretation:  string;
}

// ─── Top-level response shapes ───────────────────────────────────────────────

export interface IntermediateImages {
  module1_crops:  string;  // Raw eye crops
  module2_clahe:  string;  // Grayscale + CLAHE enhancement
  module3_pupil:  string;  // Pupil centre (blue dot + iris ring)
  module4_clr:    string;  // CLR bright spot (amber dot)
  module5_vector: string;  // Displacement vector + measurement
  module6_result: string;  // Final annotated image with clinical overlay
  /** Method B — canthus axis + pupil projection. Null when corners unavailable. */
  module8_alignment?: string | null;
  /** Printed report — both eyes enlarged, pupil cross + reflex ring. */
  report_eyes?: string;
  /** Printed report — enlarged Method B snapshot (corners, axis, pupil projection). */
  report_alignment?: string | null;
}

export interface SuccessResponse {
  status:                "SUCCESS";
  patient:               PatientInfo;
  result:                ClinicalResult;
  technical:             TechnicalDetail;
  alignment?:            AlignmentResult;
  intermediate_images?:  IntermediateImages;
  annotated_image_b64:   string;
  timestamp:             string;
}

export interface InconclusiveResponse {
  status:             "INCONCLUSIVE";
  reason:             string;
  reason_human:       string;
  flags:              string[];
  patient?:           PatientInfo;
  timestamp:          string;
  // Torch-free corner-alignment net — present when eye detection + pupil
  // localisation succeeded before the halt (e.g. a no-flash CLR failure).
  alignment?:         AlignmentResult;
  // Carries Method B's geometry only (module8_alignment, report_alignment).
  intermediate_images?: Pick<IntermediateImages, "module8_alignment" | "report_alignment">;
  // Present when reason = "high_variance_asymmetry" or "insufficient_frames"
  frames_total?:      number;
  frames_accepted?:   number;
  frames_rejected?:   number;
  per_frame_readings?: (number | null)[];
  // Present when reason = "high_variance_asymmetry"
  asymmetry_avg_deg?: number;
  asymmetry_std_deg?: number;
  deviation_avg_deg?: number;
  deviation_std_deg?: number;
}

export interface ErrorResponse {
  status:    "ERROR";
  message:   string;
  patient?:  PatientInfo;
  timestamp: string;
}

export type AnalyseResponse = SuccessResponse | InconclusiveResponse | ErrorResponse;

// ─── Stream (multi-frame) response shapes ────────────────────────────────────

export interface StreamClinicalResult extends ClinicalResult {
  deviation_std_deg: number;
}

export interface StreamSuccessResponse {
  status:                "SUCCESS";
  patient:               PatientInfo;
  frames_total:          number;
  frames_accepted:       number;
  frames_rejected:       number;
  per_frame_readings:    (number | null)[];
  /** Rejection reason for each frame — null = accepted, string = why rejected */
  per_frame_rejections?: (string | null)[];
  deviation_avg_deg:     number;
  deviation_std_deg:     number;
  deviation_min_deg:     number;
  deviation_max_deg:     number;
  asymmetry_avg:         number;
  /** Mean inter-ocular asymmetry in clinical degrees across accepted frames */
  asymmetry_avg_deg:     number;
  /** Std dev of inter-ocular asymmetry across accepted frames */
  asymmetry_std_deg:     number;
  aggregate_confidence:  Confidence;
  result:                StreamClinicalResult;
  technical:             TechnicalDetail;
  alignment?:            AlignmentResult;
  intermediate_images?:  IntermediateImages;
  annotated_image_b64?:  string;
  timestamp:             string;
  /** Present only when the request carried a client_measurement. */
  parity?:               ParityReport;
}

export interface StreamInconclusiveResponse {
  status:             "INCONCLUSIVE";
  reason:             string;
  reason_human:       string;
  patient?:           PatientInfo;
  frames_total:       number;
  frames_accepted:    number;
  frames_rejected:    number;
  per_frame_readings: (number | null)[];
  flags:              string[];
  timestamp:          string;
  // Present when reason === "high_variance_asymmetry"
  asymmetry_avg_deg?: number;
  asymmetry_std_deg?: number;
  deviation_avg_deg?: number;
  deviation_std_deg?: number;
  // Torch-free corner-alignment net — present when detection + pupil
  // localisation succeeded before the halt (e.g. a no-flash CLR failure).
  alignment?:         AlignmentResult;
  // Carries module8_alignment so Method B can be shown with its geometry even
  // when Method A produced nothing.
  intermediate_images?: IntermediateImages;
  /** Present only when the request carried a client_measurement. */
  parity?:            ParityReport;
}

export type StreamAnalyseResponse = StreamSuccessResponse | StreamInconclusiveResponse;

// ─── Browser / server parity (live-view comparison) ─────────────────────────

/** The browser's own measurement of the frames it sends, for side-by-side comparison. */
export interface ClientMeasurement {
  schema:                   1;
  pipeline:                 string;
  frames:                   number;
  reflex_frames:            number;
  per_frame_asymmetry_deg:  (number | null)[];
  asymmetry_deg:            number | null;
  asymmetry_std_deg:        number | null;
  tier:                     UrgencyTier | null;
  unstable:                 boolean;
  method_b: {
    h_asym:  number;
    v_asym:  number;
    verdict: "ALIGNED" | "BORDERLINE" | "ASYMMETRIC";
  } | null;
}

interface ParityPair<T> { client: T | null; server: T | null }

/** Returned by /analyse-stream when a client_measurement was sent. Never affects the result. */
export interface ParityReport {
  error?:          string;
  client_pipeline?: string;
  server_status?:  AnalysisStatus;
  asymmetry_deg?:  ParityPair<number> & { delta: number | null };
  tier?:           ParityPair<UrgencyTier> & { agree: boolean | null };
  per_frame?: {
    client:           (number | null)[];
    server:           (number | null)[];
    delta:            (number | null)[];
    median_abs_delta: number | null;
    frames_compared:  number;
  };
  method_b?: {
    verdict: ParityPair<string> & { agree: boolean | null };
    h_asym:  ParityPair<number> & { delta: number | null };
    v_asym:  ParityPair<number> & { delta: number | null };
  };
}

// ─── Batch pre-screen (school / camp) ────────────────────────────────────────

export interface BatchItemHirschberg {
  available:          boolean;
  reason?:            string;
  urgency_tier?:      UrgencyTier;
  condition_name?:    string;
  icd10_code?:        string;
  asymmetry_degrees?: number;
  deviation_degrees?: number;
  severity?:          SeverityTier;
}

export interface BatchItemAlignment {
  available:       boolean;
  verdict:         AlignmentVerdict;
  referral_flag:   boolean;
  h_asymmetry:     number | null;
  v_asymmetry:     number | null;
  left_h_ratio:    number | null;
  right_h_ratio:   number | null;
  interpretation:  string;
}

export interface BatchItemResult {
  index:         number;
  label:         string;
  status:        "SUCCESS" | "INCONCLUSIVE" | "ERROR";
  reason:        string | null;
  hirschberg:    BatchItemHirschberg | null;
  alignment:     BatchItemAlignment | null;
  referral_flag: boolean;
}

export interface BatchResponse {
  status:          "DONE" | "ERROR";
  message?:        string;
  total:           number;
  processed:       number;
  flagged:         number;
  elapsed_seconds: number;
  items:           BatchItemResult[];
  timestamp:       string;
}

// ─── Phase 3 gaze examination (/exam) ────────────────────────────────────────
// Mirrors backend/exam/capture, exam/qc and exam/calibration. "R" / "L" are the
// PATIENT's eyes; pixel coordinates are in the full, unmirrored frame.

export type ExamEye        = "R" | "L";
export type ExamProtocol   = "nine_gaze" | "five_gaze";
export type ExamConfidence = "HIGH" | "MODERATE" | "LOW";
export type XY = [number, number];

export interface ExamMeasured { value: number; error: number; confidence: ExamConfidence }

export interface ExamEllipse {
  centre_px:     XY;
  semi_major_px: number;
  semi_minor_px: number;
  angle_deg:     number;      // major axis, image coordinates, [0, 180)
}

export interface ExamEyeObservation {
  reflex_px:               XY | null;
  limbus:                  ExamEllipse | null;
  pupil_px:                XY | null;
  pupil_diameter_px:       number | null;
  iris_radius_px:          number | null;
  fissure_height_px:       number | null;
  scleral_show_px:         number | null;
  limbus_covered_fraction: number | null;
}

export interface ExamHeadPose { yaw_deg: number; pitch_deg: number; roll_deg: number }

export interface ExamFrameObservation {
  index:      number;
  t_ms:       number;
  head_pose:  ExamHeadPose | null;   // null = no face
  sharpness:  number | null;
  eyes:       Partial<Record<ExamEye, ExamEyeObservation>>;
}

export interface ExamPositionCapture { position: string; frames: ExamFrameObservation[] }

export interface ExamSessionHeader {
  session_id:       string;
  protocol_version: string;
  protocol:         ExamProtocol;
  tier:             1;
  device:           { model: string; lens: string | null; calibration_profile_id: string | null };
  settings:         { width_px: number; height_px: number; fps: number; exposure_s: number | null };
  distance_cm:      ExamMeasured | null;
  started_at:       string;
}

export interface ExamCaptureSession { header: ExamSessionHeader; captures: ExamPositionCapture[] }

export interface ExamRange { min: number; max: number }

export interface ExamPositionPlan {
  position:          string;
  kind:              "calibration" | "gaze" | "tilt";
  eye_in_orbit_deg:  XY;
  head:              { yaw_deg: number; pitch_deg: number; tolerance_deg: number; roll_deg: ExamRange | null };
  hold_s:            number;
  min_valid_frames:  number;
  instruction:       string;
  fixing_eye:        ExamEye | null;
  target_offset_cm:  number;
}

export interface ExamProtocolPlan {
  protocol_version: string;
  protocol:         ExamProtocol;
  settings: {
    distance_cm: ExamRange; distance_tolerance_cm: number; min_fps: number;
    max_exposure_s: number; recommended_frame_height_px: number;
    sharpness_canonical_iris_radius_px: number; camera: "rear"; light: string;
  };
  positions:   ExamPositionPlan[];
  conventions: string;
  kb_version:  string;
  kb_sha256:   string;
}

export interface ExamRejection { code: string; eye: ExamEye | null; detail: string }

export interface ExamPositionQC {
  position:         string;
  kind:             ExamPositionPlan["kind"];
  status:           "OK" | "INSUFFICIENT_DATA";
  reason:           "not_captured" | "too_few_valid_frames" | null;
  frames_total:     number;
  frames_valid:     number;
  min_valid_frames: number;
  reject_counts:    Record<string, number>;
  frames:           { index: number; valid: boolean; reasons: ExamRejection[] }[];
}

export interface ExamSessionQC {
  session_id:             string;
  protocol:               ExamProtocol;
  positions:              ExamPositionQC[];
  session_flags:          { code: string; detail: string }[];
  insufficient_positions: string[];
  qc_version:             string;
  kb_version:             string;
  kb_sha256:              string;
}

export interface ExamCalibration {
  session_id:       string;
  iris_diameter_mm: number;
  hirschberg: {
    pd_per_mm:       ExamMeasured;
    source:          "fitted" | "kb_default";
    fitted:          ExamMeasured | null;
    residual_rms_mm: number | null;
    points:          number;
  };
  kappa: Record<ExamEye, { temporal_mm: ExamMeasured; inferior_mm: ExamMeasured; frames: number } | null>;
  points: {
    position: string; eye: ExamEye; rotation_asked_pd: number;
    temporal_mm: ExamMeasured; inferior_mm: ExamMeasured; frames: number;
  }[];
  flags:               { code: string; eye: ExamEye | null; detail: string }[];
  calibration_version: string;
  qc_version:          string;
  kb_version:          string;
  kb_sha256:           string;
}

export type ExamGaze = "primary" | "right" | "left" | "up" | "down" | "up_right" | "up_left" | "down_right" | "down_left";
export type ExamDuction = "abduction" | "adduction" | "elevation" | "depression";

export interface ExamGazeCell {
  status:        "OK" | "INSUFFICIENT_DATA";
  horizontal_pd: ExamMeasured | null;   // + = eso, − = exo
  vertical_pd:   ExamMeasured | null;   // + = right hyper, − = left hyper
  valid_frames:  number;
}

export interface ExamEyeMeasures {
  ductions:                Partial<Record<ExamDuction, ExamMeasured>>;
  fissure_height_mm:       ExamMeasured | null;
  fissure_width_mm?:       ExamMeasured | null;   // photo exam: canthus to canthus
  fissure_ratio_adduction: ExamMeasured | null;
  pupil_diameter_mm:       ExamMeasured | null;
  scleral_show_mm:         ExamMeasured | null;
}

export interface ExamMeasurements {
  grid: { protocol: ExamProtocol; cells: Partial<Record<ExamGaze, ExamGazeCell>> };
  tilt: { right: ExamMeasured | null; left: ExamMeasured | null } | null;
  eyes: Partial<Record<ExamEye, ExamEyeMeasures>>;
}

export interface ExamPositionMeasurement {
  position:           string;
  kind:               "gaze" | "tilt";
  status:             "OK" | "INSUFFICIENT_DATA";
  reason:             "not_captured" | "too_few_valid_frames" | "kappa_not_measured" | null;
  frames_total:       number;
  frames_valid:       number;
  frames_used:        number;
  min_valid_frames:   number;
  horizontal_pd:      ExamMeasured | null;
  vertical_pd:        ExamMeasured | null;
  horizontal_deg:     number | null;
  vertical_deg:       number | null;
  head_pose:          ExamHeadPose | null;
  confidence_reasons: string[];
}

export interface ExamGridMeasurement {
  session_id:   string;
  protocol:     ExamProtocol;
  positions:    ExamPositionMeasurement[];
  measurements: ExamMeasurements;
  flags:        { code: string; position: string | null; eye: ExamEye | null; detail: string }[];
  measurement_version: string;
  kb_version:   string;
}

export interface ExamReason { code: string; detail: string; repeatable: boolean }

export interface ExamFinding {
  rule_id:      string;
  label:        string;
  kind:         "measurement" | "pattern" | "red_flag";
  affected_eye: ExamEye | null;
  status:       "REPORTED" | "INCONCLUSIVE";
  abnormal:     boolean;
  urgency:      "URGENT" | null;
  confidence:   ExamConfidence;
  margin_over_threshold: number | null;
  wording:      string;
  reasons:      ExamReason[];
  muscle:       string | null;
}

export interface ExamReferral {
  decision:           "REFER" | "REPEAT_TEST" | "NO_REFERRAL";
  urgent:             boolean;
  urgent_unconfirmed: boolean;
  because:            string[];
  advice:             string;
}

export interface ExamEngineResult {
  findings:       ExamFinding[];
  not_evaluated:  { rule_id: string; affected_eye: ExamEye | null; reasons: ExamReason[] }[];
  referral:       ExamReferral;
  positioning:    string;
  limitations:    string[];
  engine_version: string;
}

/** Printed on the clinician report only; never stored. */
export interface ExamReportPatient { label: string | null; age_years: number | null }

/** POST /exam/evaluate — QC, calibration, grid and findings, with every version. */
export interface ExamResult {
  session_id:  string;
  positioning: string;
  qc:          ExamSessionQC;
  calibration: ExamCalibration;
  measurement: ExamGridMeasurement;
  engine:      ExamEngineResult;
  versions:    Record<string, string>;
}

// ─── Nine-photo examination (POST /exam/photos/analyse) ──────────────────────
// Head still, eyes move. "right" = the patient looks to THEIR right.

// cover_R / cover_L: one eye covered (named by the covered eye), the other looking at the light.
// head_posture: the patient's own head posture, taken before the head is straightened.
export type NineGazePosition = ExamGaze | "tilt_right" | "tilt_left" | "cover_R" | "cover_L" | "head_posture" | "lids_closed" | "protrusion_view"
  | "head_turn_right" | "head_turn_left" | "head_turn_up" | "head_turn_down";

export interface NineMeasured extends ExamMeasured { shared?: Record<string, number> }

export interface NinePhotoEye {
  landmark_centre_px: XY;
  landmark_radius_px: number;
  iris_centre_px:     XY | null;
  iris_radius_px:     number | null;
  edge_points:        number;
  edge_residual_px:   number | null;
  edge_refusal:       string | null;
  reflex_px:          XY | null;
  reflex_refusal:     string | null;
  mm_per_px:          number | null;
  reflex_nasal_mm:    number | null;
  reflex_down_mm:     number | null;
  canthi_px:          [XY, XY];
  in_orbit_right_mm:  number | null;
  in_orbit_up_mm:     number | null;
  landmark_in_orbit_right_mm: number | null;   // from the face-mesh iris (no traced edge needed)
  landmark_in_orbit_up_mm:    number | null;
  fissure_height_mm:  number | null;
  scleral_show_mm:    number | null;
  pupil_px:           XY | null;
  pupil_diameter_mm:  number | null;
}

export interface NinePhotoObservation {
  position:       NineGazePosition;
  status:         "OK" | "REFUSED";
  refusal:        string | null;
  refusal_detail: string | null;
  width_px:       number;
  height_px:      number;
  head_pose:      ExamHeadPose | null;
  roll_deg:       number | null;
  eyes:           Partial<Record<ExamEye, NinePhotoEye>>;
  flags:          string[];
  take:           number;                  // which photo of this position (1-based)
  takes:          number;                  // averaged observation: photos averaged for the reflex
  orbit_takes:    number;                  // … for the iris-edge eye position
  landmark_takes: number;                  // … for the face-mesh iris position
  scatter_mm:     Record<string, number>;  // SD across the averaged photos
}

export interface NineStepImages {
  overview: string | null;
  strip:    string | null;
  zoom_raw: Partial<Record<ExamEye, string>>;
  zoom:     Partial<Record<ExamEye, string>>;
}

export interface NineCell {
  position:           NineGazePosition;
  status:             "OK" | "INSUFFICIENT_DATA";
  reason:             string | null;
  n_right_mm:         number | null;
  n_left_mm:          number | null;
  d_right_mm:         number | null;
  d_left_mm:          number | null;
  kappa_mm:           number | null;
  kappa_difference_mm?:   number | null;   // Δκ = other eye's κ − fixing eye's (cover photos); 0 when assumed
  kappa_difference_v_mm?: number | null;   // Δδ = δR − δL
  horizontal_mm:      number | null;
  vertical_mm:        number | null;
  horizontal_pd:      NineMeasured | null;   // + = eso, − = exo
  vertical_pd:        NineMeasured | null;   // + = right hyper
  error_terms_pd:     Record<string, number>;
  confidence:         ExamConfidence | null;
  confidence_reasons: string[];
  orbit_nasal_mm:     number | null;   // irises' combined nasal shift between the eye corners
  orbit_expected_mm:  number | null;   // what the reflex reading's deviation implies
  takes:              number;          // photos averaged for this position
  primary_takes:      number;          // photos averaged for the straight-ahead position
}

export interface NineEyeExcursion { right_mm: number; up_mm: number; along_mm: number; degrees: number }

export interface NineGazeExcursion {
  position:        ExamGaze;
  status:          "OK" | "NOT_READ";
  reason:          string | null;
  eyes:            Partial<Record<ExamEye, NineEyeExcursion>>;
  head_change_deg: number | null;
  source:          "iris_edge" | "face_mesh" | null;   // face_mesh: iris edge not traced → LOW confidence
  takes:           number;
  primary_takes:   number;
  error_mm:        number | null;     // one excursion's error after averaging
}

export interface NineMuscleAction {
  muscle: string;
  name:   string;
  nerve:  string;
  gaze:   ExamGaze;
  yoke:   string;
  axis:   "horizontal" | "vertical";
  ratio:  NineMeasured | null;
  state:  "UNDERACTING" | "OVERACTING" | "NORMAL" | "INCONCLUSIVE" | "NOT_READ";
  detail: string;
}

export interface NineSuspectedCause {
  label:      string;
  structure:  string;
  nerve:      string | null;
  eye:        ExamEye | null;
  basis:      string[];
  confidence: ExamConfidence;
  status:     "SUPPORTED" | "POSSIBLE";
}

export type NineReferralTier = "URGENT" | "ROUTINE" | "MONITOR" | "REPEAT" | "NORMAL";

export interface NineClassification {
  headline:           string;
  deviation_type:     string;
  deviating_eye:      ExamEye | null;
  primary_horizontal: NineMeasured | null;
  primary_vertical:   NineMeasured | null;
  size_tier:          string | null;
  comitance:          string;
  patterns:           string[];
  suspected:          NineSuspectedCause[];
  icd10:              string[];
  referral_tier:      NineReferralTier;
  referral_text:      string;
  timeframe:          string;
  draft_values_used:  string[];
  positions_measured: number;   // gaze cells with a deviation reading
  positions_total:    number;
  positions_photographed?: number;   // gaze positions with a photo (the protocol used)
  protocol?:          string;        // "nine-gaze" | "five-gaze" | "custom N-gaze"
  muscles_read:       number;
  muscles_total:      number;
  patterns_note:      string;   // shown when patterns is empty: none found / not assessed
  suspected_note:     string;   // shown when suspected is empty
}

export interface NineEvidence {
  quantity: string; value: number; error: number; unit: string; confidence: ExamConfidence;
  threshold: number | null; threshold_id: string | null; margin_sigma: number | null;
}

export interface NineFinding extends ExamFinding {
  evidence:   NineEvidence[];
  features:   { feature: string; params: Record<string, string>; role: string; state: string; detail: string }[];
  kb_entries: { id: string; value: unknown; review_status: "draft" | "needs_clinician_review" | "approved" }[];
}

export interface NineEngineResult extends Omit<ExamEngineResult, "findings"> {
  findings: NineFinding[];
}

/** One eye's own kappa from the photo with its fellow eye covered (monocular fixation). */
export interface NineEyeKappa {
  eye:       ExamEye;
  position:  NineGazePosition;            // cover_L for the right eye
  status:    "OK" | "NOT_MEASURED";
  reason:    string | null;
  nasal_mm:  NineMeasured | null;
  down_mm:   NineMeasured | null;
  takes:     number;
}

export interface NineFixingEye {
  eye:      ExamEye | null;
  kappa_mm: number | null;
  detail:   string;
  refusal:  string | null;
  eye_kappa?:               Partial<Record<ExamEye, NineEyeKappa>>;
  kappa_difference_h?:      NineMeasured | null;
  kappa_difference_v?:      NineMeasured | null;
  kappa_difference_detail?: string | null;
}

/** The patient's own head posture against the straight-ahead photo (degrees, ± the KB head-rotation error). */
export interface NineHeadPosture {
  status:        "OK" | "NOT_MEASURED";
  reason:        string | null;
  face_turn_deg: NineMeasured | null;   // + = face turned toward the patient's right
  head_tilt_deg: NineMeasured | null;   // + = toward the right shoulder
  chin_deg:      NineMeasured | null;   // + = chin up
  beyond_error:  ("face_turn" | "head_tilt" | "chin")[];
  summary:       string;
  takes:         number;
}

/** Gap left between the lids with the eyes gently closed, per eye (mm, LOW confidence). */
export interface NineEyelidClosure {
  status:       "OK" | "NOT_MEASURED";
  reason:       string | null;
  gap_mm:       Partial<Record<ExamEye, NineMeasured>>;
  beyond_error: ExamEye[];    // eyes whose gap exceeds k × error
  summary:      string;
  takes:        number;
}

/** Relative protrusion R − L from a tilted-head photo (mm, LOW confidence; no absolute exophthalmometry). */
export interface NineProtrusion {
  status:           "OK" | "NOT_MEASURED";
  reason:           string | null;
  source:           string | null;
  difference_mm:    NineMeasured | null;   // + = right eye more prominent
  pitch_change_deg: NineMeasured | null;
  beyond_error:     boolean;
  summary:          string;
}

/** An exam's measured values with their errors — no images, no name — saved for a later comparison. */
export interface NineExamSnapshot {
  kind:             "beanhealth-photo-exam-snapshot";
  snapshot_version: string;
  taken_at:         string;
  protocol:         string;
  referral_tier:    string;
  headline:         string;
  values:           Record<string, NineMeasured>;
  versions:         Record<string, string>;
}

export interface NineChange {
  key:          string;
  label:        string;
  unit:         string;
  before:       NineMeasured | null;
  after:        NineMeasured | null;
  change:       NineMeasured | null;   // after − before
  beyond_error: boolean;
}

export interface NineExamComparison {
  before_taken_at:   string;
  after_taken_at:    string;
  decision_margin_k: number;
  changes:           NineChange[];
  summary:           string;
  notes:             string[];
}

export interface NineGazeResult {
  photos:               { observation: NinePhotoObservation; images: NineStepImages }[];   // every uploaded photo
  positions:            NinePhotoObservation[];   // averaged per position — what was measured
  layout_note:          string | null;
  fixing_eye:           NineFixingEye;
  head_posture?:        NineHeadPosture | null;
  eyelid_closure?:      NineEyelidClosure | null;
  protrusion?:          NineProtrusion | null;
  snapshot?:            NineExamSnapshot | null;
  cells:                NineCell[];
  excursions:           NineGazeExcursion[];
  muscle_actions:       NineMuscleAction[];
  measurements:         ExamMeasurements;
  engine:               NineEngineResult;
  classification:       NineClassification;
  hirschberg_pd_per_mm: NineMeasured;
  limitations:          string[];
  versions:             Record<string, string>;
  eye_strip?:           EyeStripResult | null;   // method B: the eyes read without a face model
}

/** Method B, one eye in one photo (photo pixels; R / L = the patient's eye). */
export interface EyeStripEye {
  found:            boolean;
  iris_centre_px?:  XY | null;
  iris_radius_px?:  number | null;
  corners_px?:      [XY, XY] | null;
  corner_hidden:    ("image_left" | "image_right")[];
  nasal_mm?:        NineMeasured | null;
  reflex_px?:       XY | null;
  reflex_nasal_mm?: number | null;
  reaches_corner?:  boolean | null;   // side gazes: true = the iris covers the corner it moves toward; null = not judged
}

export interface EyeStripGaze {
  position:      ExamGaze;
  read:          boolean;
  note?:         string | null;
  deviation_pd?: NineMeasured | null;   // horizontal, + eso / − exo
  method?:       "reflex" | "iris_position" | "reflex_plus_iris_change" | "iris_change" | null;
  eyes:          Partial<Record<ExamEye, EyeStripEye>>;
}

export interface EyeStripResult {
  status:          "READ" | "NOT_READ";
  reason?:         string | null;
  summary:         string;
  iris_radius_px?: number | null;
  gazes:           EyeStripGaze[];
  image?:          string | null;   // annotated grid, data URL
  limitations:     string[];
  version:         string;
}

// ─── UI state ────────────────────────────────────────────────────────────────

export interface AppState {
  patientName:          string;
  patientAge:           number | null;
  capturedImageDataUrl: string | null;
  capturedImageFile:    File | null;
  analysisResult:       AnalyseResponse | null;
  isLoading:            boolean;
  errorMessage:         string | null;
}

// ─── Urgency display config (light theme) ────────────────────────────────────

export const URGENCY_CONFIG: Record<
  UrgencyTier,
  {
    label:        string;
    colour:       string;   // text colour for headings on light bg
    bgColour:     string;   // card/banner background
    borderColour: string;   // card border
    badgeColour:  string;   // pill badge background
    dotColour:    string;   // status dot
  }
> = {
  URGENT: {
    label:        "URGENT",
    colour:       "text-red-600",
    bgColour:     "bg-red-50",
    borderColour: "border-red-200",
    badgeColour:  "bg-red-600",
    dotColour:    "bg-red-500",
  },
  ROUTINE: {
    label:        "ROUTINE",
    colour:       "text-orange-600",
    bgColour:     "bg-orange-50",
    borderColour: "border-orange-200",
    badgeColour:  "bg-orange-500",
    dotColour:    "bg-orange-400",
  },
  MONITOR: {
    label:        "MONITOR",
    colour:       "text-amber-600",
    bgColour:     "bg-amber-50",
    borderColour: "border-amber-200",
    badgeColour:  "bg-amber-500",
    dotColour:    "bg-amber-400",
  },
  NORMAL: {
    label:        "NORMAL",
    colour:       "text-emerald-600",
    bgColour:     "bg-emerald-50",
    borderColour: "border-emerald-200",
    badgeColour:  "bg-emerald-600",
    dotColour:    "bg-emerald-500",
  },
};
