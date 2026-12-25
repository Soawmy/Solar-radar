import type { Vector3AU, Vector3KmPerSec } from './astronomy';

export type EngineId = 'assist' | 'rebound';

export interface PredictionRequest {
  designation: string;
  epoch_utc: string;
  horizon_days: number;
  output_step_days: number;
  engine: EngineId;
  integrator?: string;
  physics_mode?: string;
  perturbers?: string[];
}

export interface TrajectorySample {
  time_utc: string;
  jd_tdb: number;
  target_position_au: Vector3AU;
  target_velocity_km_s?: Vector3KmPerSec | null;
  planetary_positions_au?: Record<string, Vector3AU>;
}

export interface SimulationConfigSummary {
  integrator?: string | null;
  physics_mode?: string | null;
  perturbers?: string[] | null;
  ephemeris_source?: string | null;
  horizon_days: number;
  output_step_days: number;
  epoch_utc: string;
  non_gravitational_parameters?: {
    A1: number;
    A2: number;
    A3: number;
    units: string;
    provenance: {
      active?: boolean;
      designation?: string;
      epoch_jd_tdb?: number;
      source?: string;
      solution_date?: string;
      a3_applicability?: string;
      reason?: string;
    };
  };
}

export interface PredictionResult {
  prediction_id: string;
  designation: string;
  full_name?: string;
  engine: EngineId;
  status: 'running' | 'completed' | 'failed';
  created_at_utc?: string;
  coordinate_frame: string;
  origin: string;
  time_scale?: string;
  position_unit: 'AU';
  velocity_unit?: 'km/s' | null;
  data_source: string;
  configuration?: SimulationConfigSummary;
  samples: TrajectorySample[];
  warnings: string[];
  error_message?: string | null;
  is_demo?: boolean;
}

export type EncounterSourceKind = 'local_simulation' | 'jpl_cad_reference';

export interface CloseEncounter {
  encounter_id: string;
  body: string;
  epoch_utc: string;
  jd_tdb: number;
  min_distance_au: number;
  min_distance_km?: number | null;
  relative_velocity_km_s?: number | null;
  sigma_3_km?: number | null;
  source_kind: EncounterSourceKind;
  source_label: string;
  calculation_context: string;
}

export interface EncountersResponse {
  prediction_id: string;
  designation: string;
  engine: EngineId;
  local_encounters: CloseEncounter[];
  jpl_cad_reference_encounters: CloseEncounter[];
  cad_available: boolean;
  cad_note?: string | null;
  warnings: string[];
  is_demo?: boolean;
}

export interface PrincipalUncertaintyAxis {
  axis_label: string;
  sigma_1_km: number;
  unit_vector?: Vector3AU | null;
}

export interface UncertaintyPropagationPoint {
  time_utc: string;
  jd_tdb: number;
  pos_sigma_1_km: number;
  pos_sigma_3_km?: number | null;
  along_track_sigma_km?: number | null;
  cross_track_sigma_km?: number | null;
  radial_sigma_km?: number | null;
}

export interface MonteCarloSummary {
  clone_count: number;
  sampling_method: string;
  max_dispersion_km: number;
  median_dispersion_km: number;
}

export interface UncertaintyResponse {
  prediction_id: string;
  designation: string;
  available: boolean;
  unavailable_reason?: string | null;
  covariance_source?: string | null;
  covariance_epoch_utc?: string | null;
  coordinate_frame?: string | null;
  principal_axes?: PrincipalUncertaintyAxis[];
  propagation_series?: UncertaintyPropagationPoint[];
  monte_carlo?: MonteCarloSummary | null;
  warnings: string[];
  is_demo?: boolean;
}

export interface BacktestRequest {
  designation: string;
  start_epoch_utc: string;
  horizon_days: number;
  checkpoint_step_days: number;
  engine: EngineId;
  integrator?: string;
  physics_mode?: string;
  perturbers?: string[];
}

export interface BacktestCheckpoint {
  time_utc: string;
  jd_tdb: number;
  elapsed_days: number;
  position_residual_au: number;
  position_residual_km: number;
  velocity_residual_m_s?: number | null;
  predicted_position_au: Vector3AU;
  reference_position_au: Vector3AU;
}

export interface BacktestSummaryStats {
  checkpoint_count: number;
  rms_position_residual_km: number;
  max_position_residual_km: number;
  final_position_residual_km: number;
  rms_velocity_residual_m_s?: number | null;
  max_velocity_residual_m_s?: number | null;
}

export interface BacktestResult {
  backtest_id: string;
  designation: string;
  engine: EngineId;
  status: 'running' | 'completed' | 'failed';
  start_epoch_utc: string;
  horizon_days: number;
  coordinate_frame: string;
  origin: string;
  reference_source: string;
  residual_classification: string;
  summary: BacktestSummaryStats;
  checkpoints: BacktestCheckpoint[];
  configuration?: {
    integrator: string;
    physics_mode: string;
    perturbers: string[] | null;
    horizon_days: number;
    checkpoint_step_days: number;
    start_epoch_utc: string;
  };
  warnings: string[];
  is_demo?: boolean;
}
