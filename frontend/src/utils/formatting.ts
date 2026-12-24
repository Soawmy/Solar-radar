import type { Vector3KmPerSec } from '../types/astronomy';
import type { EngineId } from '../types/prediction';

export function formatAU(value?: number | null, digits: number = 5): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'Unavailable';
  return `${value.toFixed(digits)} AU`;
}

export function formatKm(value?: number | null, digits: number = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'Unavailable';
  return `${value.toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })} km`;
}

export function formatDeg(value?: number | null, digits: number = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'Unavailable';
  return `${value.toFixed(digits)}°`;
}

export function formatNumber(value?: number | null, digits: number = 3, unit?: string): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'Unavailable';
  const num = value.toFixed(digits);
  return unit ? `${num} ${unit}` : num;
}

export function formatUtcTimestamp(iso?: string | null): string {
  if (!iso) return 'Unavailable';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toISOString().replace('T', ' ').replace('.000Z', ' UTC').replace('Z', ' UTC');
}

export function formatSpeedKmS(vel?: Vector3KmPerSec | null): string {
  if (!vel) return 'Unavailable';
  const mag = Math.sqrt(vel.vx * vel.vx + vel.vy * vel.vy + vel.vz * vel.vz);
  return `${mag.toFixed(3)} km/s`;
}

export interface PredictionFormValidationInput {
  designation: string;
  epochUtc: string;
  horizonDays: number;
  stepDays: number;
  engine: EngineId;
  minStepDays: number;
  maxStepDays: number;
  maxHorizonDays: number;
  perturbers?: string[];
}

export function validatePredictionForm(input: PredictionFormValidationInput): string | null {
  if (!input.designation.trim()) {
    return 'Enter a target object designation or name before running a prediction.';
  }
  const parsedDate = Date.parse(input.epochUtc);
  if (Number.isNaN(parsedDate)) {
    return 'Prediction epoch must be a valid UTC ISO-8601 timestamp.';
  }
  if (!Number.isFinite(input.horizonDays) || input.horizonDays <= 0) {
    return 'Forecast duration must be greater than 0 days.';
  }
  if (input.horizonDays > input.maxHorizonDays) {
    return `Forecast duration exceeds the backend limit of ${input.maxHorizonDays} days for ${input.engine.toUpperCase()}.`;
  }
  if (!Number.isFinite(input.stepDays) || input.stepDays < input.minStepDays) {
    return `Sampling interval must be at least ${input.minStepDays} days.`;
  }
  if (input.stepDays > input.maxStepDays) {
    return `Sampling interval cannot exceed ${input.maxStepDays} days.`;
  }
  if (input.stepDays > input.horizonDays) {
    return 'Sampling interval cannot exceed total forecast duration.';
  }
  if (input.engine === 'rebound' && input.perturbers && input.perturbers.length === 0) {
    return 'Select at least one planetary perturber for REBOUND N-body propagation.';
  }
  return null;
}
