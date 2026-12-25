import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SolarRadarWorkspace } from './SolarRadarWorkspace';
import type { BacktestResult } from '../types/prediction';

const apiMocks = vi.hoisted(() => ({
  health: vi.fn(),
  systemStatus: vi.fn(),
  ephemeris: vi.fn(),
  resolveObject: vi.fn(),
  createPrediction: vi.fn(),
  predictionEncounters: vi.fn(),
  predictionUncertainty: vi.fn(),
  createBacktest: vi.fn(),
}));

vi.mock('../services/solarRadarApi', () => ({
  solarRadarApi: apiMocks,
}));

vi.mock('./solar-system/SolarSystemCanvas', () => ({
  SolarSystemCanvas: () => <div data-testid="scene-mock" />,
}));

describe('SolarRadarWorkspace result lifecycle', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiMocks.health.mockResolvedValue({ status: 'ok' });
    apiMocks.systemStatus.mockResolvedValue({ services: [] });
    apiMocks.ephemeris.mockResolvedValue({
      epoch_utc: '2026-01-01T00:00:00Z',
      epoch_jd_tdb: 2461041.5,
      coordinate_frame: 'ecliptic J2000',
      origin: 'Sun',
      positions_au: {},
      source: 'JPL Horizons',
      warnings: [],
      is_demo: false,
    });
  });

  it('keeps a completed resolution associated with its canonical designation', async () => {
    apiMocks.resolveObject.mockResolvedValue({
      designation: '99942',
      full_name: 'Apophis (99942)',
      source: 'JPL Horizons',
      covariance_available: false,
      warnings: [],
    });
    render(<SolarRadarWorkspace />);

    fireEvent.change(screen.getByLabelText('Search an object by designation'), {
      target: { value: 'Apophis' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Resolve/ }));

    expect((await screen.findByTestId('resolved-object')).textContent).toContain('Apophis (99942)');
    expect((screen.getByLabelText('Search an object by designation') as HTMLInputElement).value).toBe('99942');
  });

  it('does not apply a late resolution response after the user changes targets', async () => {
    let resolveRequest!: (value: {
      designation: string;
      full_name: string;
      source: string;
      covariance_available: boolean;
      warnings: string[];
    }) => void;
    apiMocks.resolveObject.mockReturnValue(new Promise((resolve) => {
      resolveRequest = resolve;
    }));
    render(<SolarRadarWorkspace />);

    fireEvent.change(screen.getByLabelText('Search an object by designation'), {
      target: { value: 'Apophis' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Resolve/ }));
    fireEvent.change(screen.getByLabelText('Search an object by designation'), {
      target: { value: 'Bennu' },
    });
    resolveRequest({
      designation: '99942',
      full_name: 'Apophis (99942)',
      source: 'JPL Horizons',
      covariance_available: false,
      warnings: [],
    });

    await waitFor(() => {
      expect((screen.getByLabelText('Search an object by designation') as HTMLInputElement).value).toBe('Bennu');
      expect(screen.queryByTestId('resolved-object')).toBeNull();
    });
  });

  it('hides an old backtest immediately when its checkpoint interval changes', async () => {
    apiMocks.createBacktest.mockResolvedValue({
      backtest_id: 'bt-1',
      designation: '99942',
      engine: 'assist',
      status: 'completed',
      start_epoch_utc: '2026-01-01T00:00:00Z',
      horizon_days: 30,
      coordinate_frame: 'ecliptic J2000',
      origin: 'barycentre',
      reference_source: 'JPL Horizons',
      residual_classification: 'reference comparison',
      summary: {
        checkpoint_count: 5,
        rms_position_residual_km: 1,
        max_position_residual_km: 2,
        final_position_residual_km: 1,
      },
      checkpoints: [],
      warnings: [],
    });
    render(<SolarRadarWorkspace />);

    fireEvent.change(screen.getByLabelText('Search an object by designation'), {
      target: { value: '99942' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Analysis' }));
    fireEvent.click(screen.getByRole('button', { name: 'Run JPL backtest' }));
    expect(await screen.findByText('99942 · ASSIST')).toBeTruthy();

    fireEvent.change(screen.getByLabelText('Checkpoint interval'), {
      target: { value: '15' },
    });
    await waitFor(() => {
      expect(screen.queryByText('99942 · ASSIST')).toBeNull();
    });
  });

  it('ignores a backtest response that completes after its inputs change', async () => {
    let resolveBacktest!: (value: BacktestResult) => void;
    apiMocks.createBacktest.mockReturnValue(new Promise((resolve) => {
      resolveBacktest = resolve;
    }));
    render(<SolarRadarWorkspace />);

    fireEvent.change(screen.getByLabelText('Search an object by designation'), {
      target: { value: '99942' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Analysis' }));
    fireEvent.click(screen.getByRole('button', { name: 'Run JPL backtest' }));
    fireEvent.change(screen.getByLabelText('Checkpoint interval'), {
      target: { value: '15' },
    });
    resolveBacktest({
      backtest_id: 'bt-stale',
      designation: '99942',
      engine: 'assist',
      status: 'completed',
      start_epoch_utc: '2026-01-01T00:00:00Z',
      horizon_days: 30,
      coordinate_frame: 'ecliptic J2000',
      origin: 'barycentre',
      reference_source: 'JPL Horizons',
      residual_classification: 'reference comparison',
      summary: {
        checkpoint_count: 5,
        rms_position_residual_km: 1,
        max_position_residual_km: 2,
        final_position_residual_km: 1,
      },
      checkpoints: [],
      warnings: [],
    });

    await waitFor(() => {
      expect(screen.queryByText('99942 · ASSIST')).toBeNull();
    });
  });
});
