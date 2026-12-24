import type { Vector3AU } from '../types/astronomy';
import type { BacktestResult, EncountersResponse, PredictionRequest, PredictionResult, UncertaintyResponse } from '../types/prediction';
import type { SystemHealth, SystemStatus } from '../types/api';

const API_ROOT = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_ROOT}${path}`, {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload?.detail || payload?.message || `${response.status} ${response.statusText}`;
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }
  return payload as T;
}

export interface SceneEphemeris {
  epoch_utc: string;
  epoch_jd_tdb: number;
  coordinate_frame: string;
  origin: string;
  positions_au: Record<string, Vector3AU>;
  source: string;
  warnings: string[];
  is_demo: false;
}

export interface ResolvedObject {
  designation: string;
  full_name: string;
  source: string;
  covariance_available: boolean;
  covariance_source?: string | null;
  state_vector?: {
    epoch_jd_tdb: number;
    position_au: Vector3AU;
    velocity_au_per_day: Vector3AU;
    coordinate_frame: string;
  };
  warnings: string[];
}

export interface PredictionInput extends PredictionRequest {
  physics_mode: string;
}

export interface BacktestInput {
  designation: string;
  start_epoch_utc: string;
  horizon_days: number;
  checkpoint_step_days: number;
  engine: 'assist' | 'rebound';
  integrator: string;
  physics_mode: string;
  perturbers: string[];
}

export const solarRadarApi = {
  health: () => request<SystemHealth>('/api/v1/health'),
  systemStatus: () => request<SystemStatus>('/api/v1/system/status'),
  ephemeris: (epochUtc: string) => request<SceneEphemeris>(`/api/v1/scene/ephemeris?epoch_utc=${encodeURIComponent(epochUtc)}`),
  resolveObject: (designation: string, epochUtc: string) => request<ResolvedObject>(`/api/v1/objects/resolve?designation=${encodeURIComponent(designation)}&epoch_utc=${encodeURIComponent(epochUtc)}`),
  createPrediction: (input: PredictionInput) => request<PredictionResult>('/api/v1/predictions', { method: 'POST', body: JSON.stringify(input) }),
  predictionEncounters: (id: string) => request<EncountersResponse>(`/api/v1/predictions/${encodeURIComponent(id)}/encounters`),
  predictionUncertainty: (id: string) => request<UncertaintyResponse>(`/api/v1/predictions/${encodeURIComponent(id)}/uncertainty`),
  createBacktest: (input: BacktestInput) => request<BacktestResult>('/api/v1/backtests', { method: 'POST', body: JSON.stringify(input) }),
};
