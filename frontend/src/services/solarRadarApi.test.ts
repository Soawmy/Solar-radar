import { afterEach, describe, expect, it, vi } from 'vitest';
import { solarRadarApi } from './solarRadarApi';

describe('Solar Radar API client', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('posts a prediction request and returns its payload', async () => {
    const payload = { prediction_id: 'p1', status: 'completed', samples: [] };
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      statusText: 'OK',
      json: async () => payload,
    });
    vi.stubGlobal('fetch', fetchMock);

    const result = await solarRadarApi.createPrediction({
      designation: '99942',
      epoch_utc: '2026-01-01T00:00:00Z',
      horizon_days: 30,
      output_step_days: 0.25,
      engine: 'assist',
      physics_mode: 'newtonian',
    });

    expect(result.prediction_id).toBe('p1');
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/v1/predictions',
      expect.objectContaining({ method: 'POST' }),
    );
  });

  it('turns backend error details into an actionable exception', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false,
      status: 422,
      statusText: 'Unprocessable Entity',
      json: async () => ({ detail: 'Invalid designation' }),
    }));

    await expect(solarRadarApi.resolveObject('bad!', '2026-01-01T00:00:00Z'))
      .rejects.toThrow('Invalid designation');
  });
});
