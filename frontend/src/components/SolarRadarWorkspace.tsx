import { useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import {
  Activity, AlertCircle, Check, ChevronDown, ChevronLeft, ChevronRight,
  CircleDot, Crosshair, Database, Eye, Layers3, LoaderCircle, Orbit,
  Pause, Play, Radar, RefreshCw, RotateCcw, Search, Server, Settings2,
  ShieldCheck, SkipBack, SkipForward, SlidersHorizontal, Target, X,
} from 'lucide-react';
import { SolarSystemCanvas } from './solar-system/SolarSystemCanvas';
import type { CameraPreset } from './solar-system/SolarSystemScene';
import { PLANET_REFERENCE_SPECS } from '../services/referenceOrbitSpecs';
import { solarRadarApi, type ResolvedObject, type SceneEphemeris } from '../services/solarRadarApi';
import type { Vector3AU } from '../types/astronomy';
import type { BacktestResult, CloseEncounter, EncountersResponse, EngineId, PredictionResult, UncertaintyResponse } from '../types/prediction';
import type { SystemHealth, SystemStatus } from '../types/api';
import { interpolateTrajectorySamples, vectorMagnitude, distanceAU, AU_TO_KM } from '../utils/trajectoryMath';

const PERTURBERS = ['Sun', 'Mercury', 'Venus', 'Earth', 'Moon', 'Mars', 'Jupiter', 'Saturn', 'Uranus', 'Neptune'];
type Section = 'tracking' | 'display' | 'encounters' | 'analysis' | 'system';

function utcInputValue() {
  return new Date().toISOString().slice(0, 16);
}

function utcInputToIso(value: string) {
  const normalized = value.length === 16 ? `${value}:00` : value;
  return `${normalized}Z`;
}

function au(value: number | null | undefined, digits = 4) {
  return value == null || !Number.isFinite(value) ? '—' : `${value.toFixed(digits)} AU`;
}

function StatusDot({ state }: { state: string }) {
  const color = state === 'connected' || state === 'available' || state === 'ok'
    ? 'good' : state === 'unknown' ? 'unknown' : 'bad';
  return <span className={`status-dot ${color}`} />;
}

function Switch({ checked, onChange, label }: { checked: boolean; onChange: (value: boolean) => void; label: string }) {
  return (
    <button className="switch-row" type="button" aria-pressed={checked} onClick={() => onChange(!checked)}>
      <span>{label}</span>
      <span className={`switch ${checked ? 'on' : ''}`}><span /></span>
    </button>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return <label className="field"><span className="field-label">{label}</span>{children}</label>;
}

export function SolarRadarWorkspace() {
  const [section, setSection] = useState<Section>('tracking');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [targetInput, setTargetInput] = useState('');
  const [epochInput, setEpochInput] = useState(utcInputValue);
  const [engine, setEngine] = useState<EngineId>('assist');
  const [horizonDays, setHorizonDays] = useState(30);
  const [stepDays, setStepDays] = useState(0.25);
  const [physicsMode, setPhysicsMode] = useState('newtonian');
  const [perturbers, setPerturbers] = useState<string[]>(PERTURBERS);
  const [selectedBodyId, setSelectedBodyId] = useState<string | null>(null);
  const [planetarySnapshot, setPlanetarySnapshot] = useState<Record<string, Vector3AU> | null>(null);
  const [sceneMetadata, setSceneMetadata] = useState<SceneEphemeris | null>(null);
  const [predictionRecord, setPredictionRecord] = useState<{ value: PredictionResult; fingerprint: string } | null>(null);
  const [resolvedObjectRecord, setResolvedObjectRecord] = useState<{ value: ResolvedObject; key: string } | null>(null);
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [isLoadingScene, setIsLoadingScene] = useState(false);
  const [isResolving, setIsResolving] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [timelineProgress, setTimelineProgress] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [showOrbits, setShowOrbits] = useState(true);
  const [showPlanets, setShowPlanets] = useState(true);
  const [showTrajectory, setShowTrajectory] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showGrid, setShowGrid] = useState(false);
  const [planetScaleMode, setPlanetScaleMode] = useState<'exaggerated' | 'compact'>('exaggerated');
  const [cameraPresetRequest, setCameraPresetRequest] = useState<{ preset: CameraPreset; nonce: number } | null>(null);
  const [encountersRecord, setEncountersRecord] = useState<{ value: EncountersResponse; fingerprint: string } | null>(null);
  const [isLoadingEncounters, setIsLoadingEncounters] = useState(false);
  const [backtestRecord, setBacktestRecord] = useState<{ value: BacktestResult; fingerprint: string } | null>(null);
  const [checkpointStepDays, setCheckpointStepDays] = useState(7);
  const [isRunningBacktest, setIsRunningBacktest] = useState(false);
  const [uncertaintyRecord, setUncertaintyRecord] = useState<{ value: UncertaintyResponse; fingerprint: string } | null>(null);
  const [isLoadingUncertainty, setIsLoadingUncertainty] = useState(false);
  const [utcNow, setUtcNow] = useState(() => new Date().toISOString().slice(11, 19));
  const [focusBodyId, setFocusBodyId] = useState<string | null>(null);
  const playbackRef = useRef<number | null>(null);
  const resolutionKey = JSON.stringify([targetInput.trim().toLocaleLowerCase(), epochInput]);
  const resolutionKeyRef = useRef(resolutionKey);
  const predictionFingerprint = JSON.stringify([
    targetInput.trim().toLocaleLowerCase(),
    epochInput,
    engine,
    horizonDays,
    stepDays,
    physicsMode,
    [...perturbers].sort(),
  ]);
  const predictionFingerprintRef = useRef(predictionFingerprint);
  const backtestFingerprint = JSON.stringify([predictionFingerprint, checkpointStepDays]);
  const backtestFingerprintRef = useRef(backtestFingerprint);
  resolutionKeyRef.current = resolutionKey;
  predictionFingerprintRef.current = predictionFingerprint;
  backtestFingerprintRef.current = backtestFingerprint;
  const prediction = predictionRecord?.fingerprint === predictionFingerprint
    ? predictionRecord.value
    : null;
  const resolvedObject = resolvedObjectRecord?.key === resolutionKey
    ? resolvedObjectRecord.value
    : null;
  const backtestResult = backtestRecord?.fingerprint === backtestFingerprint
    ? backtestRecord.value
    : null;
  const encountersResult = encountersRecord?.fingerprint === predictionFingerprint
    ? encountersRecord.value
    : null;
  const uncertaintyResult = uncertaintyRecord?.fingerprint === predictionFingerprint
    ? uncertaintyRecord.value
    : null;

  const interpolated = useMemo(
    () => prediction ? interpolateTrajectorySamples(prediction.samples, timelineProgress) : null,
    [prediction, timelineProgress],
  );

  const currentPlanetPositions = interpolated?.planetary_positions_au ?? planetarySnapshot;
  const selectedPositionAU = useMemo<Vector3AU | null>(() => {
    if (!selectedBodyId) return null;
    if (selectedBodyId === 'Sun') return { x: 0, y: 0, z: 0 };
    if (selectedBodyId === 'Target') return interpolated?.target_position_au ?? null;
    return currentPlanetPositions?.[selectedBodyId] ?? null;
  }, [selectedBodyId, interpolated, currentPlanetPositions]);
  const earthPositionAU = currentPlanetPositions?.Earth ?? null;
  const selectedVelocity = selectedBodyId === 'Target' ? interpolated?.target_velocity_km_s ?? null : null;
  const selectedReference = PLANET_REFERENCE_SPECS.find((item) => item.key === selectedBodyId) ?? null;
  const selectedDisplayName = selectedBodyId === 'Target' ? prediction?.designation ?? resolvedObject?.designation ?? 'Tracked object' : selectedBodyId;
  const distanceFromSun = selectedPositionAU ? vectorMagnitude(selectedPositionAU) : null;
  const distanceFromEarth = selectedPositionAU && earthPositionAU && selectedBodyId !== 'Earth'
    ? distanceAU(selectedPositionAU, earthPositionAU) : null;

  const refreshSystem = async () => {
    setConnectionError(null);
    try {
      const [healthData, statusData] = await Promise.all([solarRadarApi.health(), solarRadarApi.systemStatus()]);
      setHealth(healthData);
      setSystemStatus(statusData);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Solar Radar API is unavailable.';
      setConnectionError(message);
      setHealth(null);
      setSystemStatus(null);
    }
  };

  const refreshEphemeris = async (epoch = new Date().toISOString()) => {
    setIsLoadingScene(true);
    try {
      const data = await solarRadarApi.ephemeris(epoch);
      setSceneMetadata(data);
      setPlanetarySnapshot(data.positions_au);
      setConnectionError(null);
    } catch (error) {
      setConnectionError(error instanceof Error ? error.message : 'JPL planetary ephemeris could not be loaded.');
    } finally {
      setIsLoadingScene(false);
    }
  };

  useEffect(() => {
    void refreshSystem();
    void refreshEphemeris();
    const timer = window.setInterval(() => setUtcNow(new Date().toISOString().slice(11, 19)), 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    setTimelineProgress(0);
    setIsPlaying(false);
  }, [prediction?.prediction_id]);

  useEffect(() => {
    setEncountersRecord(null);
    setUncertaintyRecord(null);
  }, [prediction?.prediction_id]);

  useEffect(() => {
    setPredictionRecord(null);
    setBacktestRecord(null);
    setEncountersRecord(null);
    setUncertaintyRecord(null);
    setSelectedBodyId(null);
  }, [targetInput, epochInput, engine, horizonDays, stepDays, physicsMode, perturbers]);

  useEffect(() => {
    setBacktestRecord(null);
  }, [checkpointStepDays]);

  useEffect(() => {
    if (!isPlaying || !prediction || prediction.samples.length < 2) return;
    let last = performance.now();
    const tick = (now: number) => {
      const delta = Math.min(0.1, (now - last) / 1000);
      last = now;
      setTimelineProgress((current) => {
        const next = current + delta * 0.045 * playbackSpeed;
        if (next >= 1) {
          setIsPlaying(false);
          return 1;
        }
        return next;
      });
      playbackRef.current = window.requestAnimationFrame(tick);
    };
    playbackRef.current = window.requestAnimationFrame(tick);
    return () => {
      if (playbackRef.current !== null) window.cancelAnimationFrame(playbackRef.current);
    };
  }, [isPlaying, playbackSpeed, prediction]);

  const resolveTarget = async () => {
    const clean = targetInput.trim();
    if (!clean) {
      setErrorMessage('Enter a known object designation first.');
      return;
    }
    const requestedKey = resolutionKey;
    setIsResolving(true);
    setErrorMessage(null);
    try {
      const result = await solarRadarApi.resolveObject(clean, utcInputToIso(epochInput));
      if (resolutionKeyRef.current !== requestedKey) return;
      const canonicalKey = JSON.stringify([result.designation.trim().toLocaleLowerCase(), epochInput]);
      resolutionKeyRef.current = canonicalKey;
      setResolvedObjectRecord({ value: result, key: canonicalKey });
      setTargetInput(result.designation);
    } catch (error) {
      if (resolutionKeyRef.current === requestedKey) {
        setResolvedObjectRecord(null);
        setErrorMessage(error instanceof Error ? error.message : 'Object could not be resolved.');
      }
    } finally {
      setIsResolving(false);
    }
  };

  const generatePrediction = async () => {
    const clean = targetInput.trim();
    if (!clean) {
      setErrorMessage('Enter an object designation in the search bar.');
      setSection('tracking');
      return;
    }
    if (engine === 'rebound' && !perturbers.includes('Sun')) {
      setErrorMessage('The Sun must remain selected as a REBOUND gravitational perturber.');
      return;
    }
    const requestedFingerprint = predictionFingerprint;
    setIsPredicting(true);
    setErrorMessage(null);
    setEncountersRecord(null);
    setBacktestRecord(null);
    setUncertaintyRecord(null);
    setSelectedBodyId(null);
    try {
      const result = await solarRadarApi.createPrediction({
        designation: clean,
        epoch_utc: utcInputToIso(epochInput),
        horizon_days: horizonDays,
        output_step_days: stepDays,
        engine,
        integrator: 'ias15',
        physics_mode: physicsMode,
        perturbers: engine === 'rebound' ? perturbers : PERTURBERS,
      });
      if (result.status !== 'completed') {
        throw new Error(result.error_message || `Prediction returned status: ${result.status}.`);
      }
      if (!Array.isArray(result.samples) || result.samples.length < 2) {
        throw new Error('The backend returned no usable trajectory samples. The prediction cannot be displayed.');
      }
      const firstPoint = result.samples[0]?.target_position_au;
      const lastPoint = result.samples[result.samples.length - 1]?.target_position_au;
      if (!firstPoint || !lastPoint || ![firstPoint.x, firstPoint.y, firstPoint.z, lastPoint.x, lastPoint.y, lastPoint.z].every(Number.isFinite)) {
        throw new Error('The backend trajectory contains invalid position values.');
      }
      if (predictionFingerprintRef.current !== requestedFingerprint) return;
      setPredictionRecord({ value: result, fingerprint: requestedFingerprint });
      setSelectedBodyId('Target');
      setShowTrajectory(true);
      setSection('tracking');
      setTimelineProgress(0);
    } catch (error) {
      if (predictionFingerprintRef.current === requestedFingerprint) {
        setErrorMessage(error instanceof Error ? error.message : 'Prediction failed.');
      }
    } finally {
      setIsPredicting(false);
    }
  };

  const fetchEncounters = async () => {
    if (!prediction) {
      setErrorMessage('Generate a prediction before calculating local close approaches.');
      return;
    }
    const requestedFingerprint = predictionFingerprint;
    const requestedPredictionId = prediction.prediction_id;
    setIsLoadingEncounters(true);
    setErrorMessage(null);
    try {
      const result = await solarRadarApi.predictionEncounters(requestedPredictionId);
      if (predictionFingerprintRef.current === requestedFingerprint) {
        setEncountersRecord({ value: result, fingerprint: requestedFingerprint });
      }
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : 'Encounter calculation failed.');
    } finally {
      setIsLoadingEncounters(false);
    }
  };

  const runBacktest = async () => {
    if (!targetInput.trim()) {
      setErrorMessage('Enter a target designation first.');
      return;
    }
    const requestedFingerprint = backtestFingerprint;
    setIsRunningBacktest(true);
    setErrorMessage(null);
    setBacktestRecord(null);
    try {
      const result = await solarRadarApi.createBacktest({
        designation: targetInput.trim(),
        start_epoch_utc: utcInputToIso(epochInput),
        horizon_days: horizonDays,
        checkpoint_step_days: checkpointStepDays,
        engine,
        integrator: 'ias15',
        physics_mode: physicsMode,
        perturbers: engine === 'rebound' ? perturbers : PERTURBERS,
      });
      if (backtestFingerprintRef.current !== requestedFingerprint) return;
      setBacktestRecord({ value: result, fingerprint: requestedFingerprint });
    } catch (error) {
      if (backtestFingerprintRef.current === requestedFingerprint) {
        setErrorMessage(error instanceof Error ? error.message : 'Backtest failed.');
      }
    } finally {
      setIsRunningBacktest(false);
    }
  };

  const loadUncertainty = async () => {
    if (!prediction) {
      setErrorMessage('Generate a prediction first.');
      return;
    }
    const requestedFingerprint = predictionFingerprint;
    const requestedPredictionId = prediction.prediction_id;
    setIsLoadingUncertainty(true);
    setErrorMessage(null);
    try {
      const result = await solarRadarApi.predictionUncertainty(requestedPredictionId);
      if (predictionFingerprintRef.current === requestedFingerprint) {
        setUncertaintyRecord({ value: result, fingerprint: requestedFingerprint });
      }
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : 'Uncertainty lookup failed.');
    } finally {
      setIsLoadingUncertainty(false);
    }
  };

  const togglePerturber = (name: string) => {
    if (name === 'Sun') return;
    setPerturbers((current) => current.includes(name) ? current.filter((value) => value !== name) : [...current, name]);
  };

  const focusCamera = (preset: CameraPreset) => setCameraPresetRequest({ preset, nonce: Date.now() });
  const focusSelectedBody = () => { if (selectedBodyId) setFocusBodyId(selectedBodyId); };
  const navItems: Array<{ id: Section; label: string; icon: typeof Crosshair }> = [
    { id: 'tracking', label: 'Track', icon: Crosshair },
    { id: 'display', label: 'View', icon: Layers3 },
    { id: 'encounters', label: 'Encounters', icon: Orbit },
    { id: 'analysis', label: 'Analysis', icon: Activity },
    { id: 'system', label: 'System', icon: Server },
  ];

  const exportPredictionCsv = () => {
    if (!prediction) return;
    const header = [
      'designation','engine','integrator','physics_mode','perturbers','epoch_utc','horizon_days','output_step_days',
      'time_utc','jd_tdb','position_unit','x_au','y_au','z_au','velocity_unit','vx_km_s','vy_km_s','vz_km_s',
    ];
    const config = prediction.configuration;
    const rows = prediction.samples.map((sample) => [
      prediction.designation,
      prediction.engine,
      config?.integrator ?? '',
      config?.physics_mode ?? '',
      (config?.perturbers ?? []).join(';'),
      config?.epoch_utc ?? '',
      config?.horizon_days ?? '',
      config?.output_step_days ?? '',
      sample.time_utc,
      sample.jd_tdb,
      prediction.position_unit,
      sample.target_position_au.x,
      sample.target_position_au.y,
      sample.target_position_au.z,
      prediction.velocity_unit ?? 'km/s',
      sample.target_velocity_km_s?.vx ?? '',
      sample.target_velocity_km_s?.vy ?? '',
      sample.target_velocity_km_s?.vz ?? '',
    ]);
    const escape = (value: unknown) => `"${String(value ?? '').replace(/"/g, '""')}"`;
    const csv = [header, ...rows].map((row) => row.map(escape).join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `solar-radar-${prediction.designation.replace(/[^A-Za-z0-9_.-]/g, '_')}-prediction.csv`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const exportBacktestCsv = () => {
    if (!backtestResult) return;
    const header = [
      'designation','engine','integrator','physics_mode','perturbers','start_epoch_utc','horizon_days','checkpoint_step_days',
      'time_utc','jd_tdb','elapsed_days','position_residual_au','position_residual_km','velocity_residual_m_s',
    ];
    const config = backtestResult.configuration;
    const rows = backtestResult.checkpoints.map((checkpoint) => [
      backtestResult.designation,
      backtestResult.engine,
      config?.integrator ?? '',
      config?.physics_mode ?? '',
      (config?.perturbers ?? []).join(';'),
      backtestResult.start_epoch_utc,
      backtestResult.horizon_days,
      config?.checkpoint_step_days ?? '',
      checkpoint.time_utc,
      checkpoint.jd_tdb,
      checkpoint.elapsed_days,
      checkpoint.position_residual_au,
      checkpoint.position_residual_km,
      checkpoint.velocity_residual_m_s ?? '',
    ]);
    const escape = (value: unknown) => `"${String(value ?? '').replace(/"/g, '""')}"`;
    const csv = [header, ...rows].map((row) => row.map(escape).join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `solar-radar-${backtestResult.designation.replace(/[^A-Za-z0-9_.-]/g, '_')}-backtest.csv`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const renderEncounterRow = (row: CloseEncounter, index: number) => (
    <div className="result-row" key={row.encounter_id || `${row.body}-${index}`}>
      <div className="result-main"><span className="result-name">{row.body}</span><span className="result-meta">{new Date(row.epoch_utc).toISOString().replace('T', ' ').slice(0, 16)} UTC</span></div>
      <div className="result-value">{au(row.min_distance_au, 5)}<div className="result-meta">{row.min_distance_km ? `${row.min_distance_km.toLocaleString(undefined, { maximumFractionDigits: 1 })} km` : 'km unavailable'}</div></div>
      <div className="result-meta">{row.source_label}</div>
    </div>
  );

  return (
    <div className="solar-app">
      <header className="topbar">
        <div className="brand"><div className="brand-mark"><Orbit size={21} /></div><span>SOLAR RADAR</span></div>
        <div className="top-search">
          <Search size={16} />
          <input
            aria-label="Search an object by designation"
            value={targetInput}
            onChange={(event) => setTargetInput(event.target.value)}
            onKeyDown={(event) => { if (event.key === 'Enter') void generatePrediction(); }}
            placeholder="Object designation · e.g. 2024 YR4"
          />
          <button className="top-predict" type="button" onClick={() => void resolveTarget()} disabled={isResolving || !targetInput.trim()}>
            {isResolving ? <><LoaderCircle size={13} className="spin" /> Resolving</> : <><Database size={13} /> Resolve</>}
          </button>
          <button className="top-predict" type="button" onClick={() => void generatePrediction()} disabled={isPredicting || !targetInput.trim()}>
            {isPredicting ? <><LoaderCircle size={14} className="spin" /> Running</> : <><Target size={13} /> Predict</>}
          </button>
        </div>
        {resolvedObject && <span className="target-chip" data-testid="resolved-object" title={resolvedObject.source}>
          Resolved · {resolvedObject.full_name || resolvedObject.designation}
        </span>}
        <div className="top-right">
          <span className="target-chip"><span className="live-dot" />{prediction?.designation ?? resolvedObject?.designation ?? (targetInput.trim() || 'No target')}</span>
          <span className="utc-clock">UTC {utcNow}</span>
          <span className={`connection-pill ${health?.status === 'ok' ? 'connected' : 'disconnected'}`}><StatusDot state={health?.status === 'ok' ? 'connected' : 'error'} />{health?.status === 'ok' ? 'API connected' : 'API offline'}</span>
          <button className="icon-button mobile-menu" onClick={() => setMobileSidebarOpen((value) => !value)} aria-label="Toggle sidebar"><SlidersHorizontal size={17} /></button>
        </div>
      </header>

      <div className="workspace">
        <aside className={`sidebar ${sidebarCollapsed ? 'collapsed' : ''} ${mobileSidebarOpen ? 'mobile-open' : ''}`}>
          <div className="side-head">
            {!sidebarCollapsed && <div><div className="eyebrow">MISSION CONTROL</div><div className="side-title">Controls</div></div>}
            <button className="icon-button collapse-button" type="button" onClick={() => setSidebarCollapsed((value) => !value)} title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}>
              {sidebarCollapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
            </button>
          </div>
          <nav className="side-nav" aria-label="Solar Radar tools">
            {navItems.map((item) => {
              const Icon = item.icon;
              return <button key={item.id} type="button" className={`nav-option ${section === item.id ? 'active' : ''}`} onClick={() => { setSection(item.id); setMobileSidebarOpen(false); }} title={sidebarCollapsed ? item.label : undefined}>
                <Icon size={17} /><span>{item.label}</span>
              </button>;
            })}
          </nav>

          {!sidebarCollapsed && <div className="side-content">
            {section === 'tracking' && <>
              <div className="panel-heading">PREDICTION SETTINGS</div>
              <button className="primary-button full prediction-sidebar-action" type="button" onClick={() => void generatePrediction()} disabled={isPredicting || !targetInput.trim()}>
                {isPredicting ? <><LoaderCircle size={14} className="spin" /> Running {engine.toUpperCase()}…</> : <><Target size={14} /> Predict trajectory</>}
              </button>
              <Field label="Prediction engine">
                <div className="segmented">
                  <button type="button" className={engine === 'assist' ? 'selected' : ''} onClick={() => setEngine('assist')}>ASSIST</button>
                  <button type="button" className={engine === 'rebound' ? 'selected' : ''} onClick={() => setEngine('rebound')}>REBOUND</button>
                </div>
              </Field>
              <Field label="Forecast horizon">
                <select value={horizonDays} onChange={(e) => setHorizonDays(Number(e.target.value))}>
                  <option value={7}>7 days</option><option value={30}>30 days</option><option value={90}>90 days</option><option value={365}>1 year</option><option value={1825}>5 years</option>
                </select>
              </Field>
              <Field label="Epoch · UTC"><input type="datetime-local" step="1" value={epochInput} onChange={(e) => setEpochInput(e.target.value)} /></Field>
              <Field label="Output interval">
                <select value={stepDays} onChange={(e) => setStepDays(Number(e.target.value))}>
                  <option value={0.01}>0.01 days</option><option value={0.05}>0.05 days</option><option value={0.25}>0.25 days</option><option value={0.5}>0.5 days</option><option value={1}>1 day</option><option value={5}>5 days</option>
                </select>
              </Field>
              <Field label="Gravity model">
                <select value={physicsMode} onChange={(e) => setPhysicsMode(e.target.value)}><option value="newtonian">Newtonian</option><option value="gr_full">Newtonian + GR</option></select>
              </Field>
              {engine === 'assist' ? <div className="note-box">ASSIST uses its JPL ephemeris force model. The REBOUND perturber checklist does not configure ASSIST.</div> : <div className="perturber-block">
                <div className="field-label">N-BODY PERTURBERS</div>
                <div className="perturber-grid">{PERTURBERS.map((name) => <label key={name} className={`perturber-option ${perturbers.includes(name) ? 'checked' : ''}`}><input type="checkbox" checked={perturbers.includes(name)} disabled={name === 'Sun'} onChange={() => togglePerturber(name)} />{name}</label>)}</div>
              </div>}
              {prediction && <div className="last-run"><span className="status-dot good" /> Last run: {prediction.engine.toUpperCase()} · {prediction.samples.length.toLocaleString()} samples</div>}
              {prediction && <button className="secondary-button full" type="button" onClick={exportPredictionCsv}>Export numerical trajectory CSV</button>}
            </>}

            {section === 'display' && <>
              <div className="panel-heading">SCENE DISPLAY</div>
              <div className="field-label group-label">LAYERS</div>
              <Switch label="Planets" checked={showPlanets} onChange={setShowPlanets} />
              <Switch label="Orbit guides" checked={showOrbits} onChange={setShowOrbits} />
              <Switch label="Target trajectory" checked={showTrajectory} onChange={setShowTrajectory} />
              <Switch label="Object labels" checked={showLabels} onChange={setShowLabels} />
              <Switch label="AU reference grid" checked={showGrid} onChange={setShowGrid} />
              <Field label="Planet size"><select value={planetScaleMode} onChange={(e) => setPlanetScaleMode(e.target.value as 'exaggerated' | 'compact')}><option value="exaggerated">Visually exaggerated</option><option value="compact">Compact</option></select></Field>
              <div className="field-label group-label">CAMERA PRESETS</div>
              <div className="camera-grid">
                {([{ id: 'inner', name: 'Inner system' }, { id: 'full', name: 'Full system' }, { id: 'top', name: 'Top-down' }, { id: 'side', name: 'Edge-on' }, { id: 'target', name: 'Target focus', disabled: !prediction }, { id: 'reset', name: 'Reset view' }] as Array<{ id: CameraPreset; name: string; disabled?: boolean }>).map((item) => <button key={item.id} type="button" disabled={item.disabled} onClick={() => focusCamera(item.id)}>{item.name}</button>)}
              </div>
              <div className="note-box">Planet radii are exaggerated for visibility. Positions are JPL ephemeris or simulated values; dashed curves are visual reference guides.</div>
            </>}

            {section === 'encounters' && <>
              <div className="panel-heading">CLOSE APPROACHES</div>
              <div className="panel-description">Local encounters are calculated from the selected numerical trajectory. JPL CAD references are shown separately.</div>
              <button className="primary-button full" type="button" onClick={() => void fetchEncounters()} disabled={!prediction || isLoadingEncounters}>
                {isLoadingEncounters ? <><LoaderCircle size={15} className="spin" /> Calculating…</> : <><Orbit size={15} /> Calculate encounters</>}
              </button>
              {!prediction && <div className="empty-note">Generate a prediction to calculate encounters.</div>}
              {encountersResult && <>
                <div className="field-label group-label">LOCAL SIMULATION · {encountersResult.local_encounters.length}</div>
                {encountersResult.local_encounters.length ? encountersResult.local_encounters.map(renderEncounterRow) : <div className="empty-note">No local approaches within 0.05 AU.</div>}
                <div className="field-label group-label">JPL CAD REFERENCE · {encountersResult.jpl_cad_reference_encounters.length}</div>
                {encountersResult.jpl_cad_reference_encounters.length ? encountersResult.jpl_cad_reference_encounters.map(renderEncounterRow) : <div className="empty-note">{encountersResult.cad_note || 'No JPL CAD records returned.'}</div>}
              </>}
            </>}

            {section === 'analysis' && <>
              <div className="panel-heading">ANALYSIS TOOLS</div>
              <div className="subsection-title">JPL BACKTEST</div>
              <div className="panel-description">Compare the numerical integration with JPL Horizons reference states. This is a model-to-reference comparison, not blind observational validation.</div>
              <Field label="Checkpoint interval"><select value={checkpointStepDays} onChange={(e) => setCheckpointStepDays(Number(e.target.value))}><option value={1}>1 day</option><option value={3}>3 days</option><option value={7}>7 days</option><option value={15}>15 days</option><option value={30}>30 days</option></select></Field>
              <button className="secondary-button full" type="button" disabled={!targetInput.trim() || isRunningBacktest} onClick={() => void runBacktest()}>{isRunningBacktest ? <><LoaderCircle size={14} className="spin" /> Running backtest…</> : 'Run JPL backtest'}</button>
              {backtestResult && <div className="result-card"><div className="result-card-title">{backtestResult.designation} · {backtestResult.engine.toUpperCase()}</div><div className="result-metric"><span>RMS position residual</span><strong>{backtestResult.summary.rms_position_residual_km.toFixed(3)} km</strong></div><div className="result-metric"><span>Maximum residual</span><strong>{backtestResult.summary.max_position_residual_km.toFixed(3)} km</strong></div><div className="result-metric"><span>Checkpoints</span><strong>{backtestResult.summary.checkpoint_count}</strong></div></div>}
              {backtestResult && <button className="secondary-button full" type="button" onClick={exportBacktestCsv}>Export backtest CSV</button>}
              <div className="subsection-title space-top">ORBITAL UNCERTAINTY</div>
              <div className="panel-description">Show covariance information only when it is returned by JPL. General position-space covariance propagation is not yet integrated for arbitrary targets.</div>
              <button className="secondary-button full" type="button" disabled={!prediction || isLoadingUncertainty} onClick={() => void loadUncertainty()}>{isLoadingUncertainty ? <><LoaderCircle size={14} className="spin" /> Checking SBDB…</> : 'Check uncertainty availability'}</button>
              {uncertaintyResult && <div className="note-box">{uncertaintyResult.unavailable_reason}</div>}
            </>}

            {section === 'system' && <>
              <div className="panel-heading">SYSTEM STATUS</div>
              <div className="system-status-head"><span className="status-dot good" />{connectionError ? 'API connection issue' : health?.status === 'ok' ? 'Backend connected' : 'Checking backend'}</div>
              <button className="secondary-button full" type="button" onClick={() => { void refreshSystem(); void refreshEphemeris(); }} disabled={isLoadingScene}><RefreshCw size={14} /> Refresh status & ephemeris</button>
              {connectionError && <div className="error-inline">{connectionError}</div>}
              <div className="status-list">{(systemStatus?.services ?? []).map((service) => <div className="status-item" key={service.id}><div className="status-item-top"><span>{service.name}</span><span className="status-word"><StatusDot state={service.state} />{service.state}</span></div><p>{service.detail}</p></div>)}</div>
              <div className="note-box">JPL connectivity is marked unknown until an actual request is made. It is not assumed to be online.</div>
            </>}
          </div>}

          {sidebarCollapsed && <div className="collapsed-nav-hint">Tools</div>}
          <div className="sidebar-footer"><StatusDot state={health?.status === 'ok' ? 'connected' : 'error'} /><span>{health?.status === 'ok' ? 'Python backend' : 'API unavailable'}</span></div>
        </aside>

        <main className="scene-workspace">
          <div className="scene-canvas">
            <SolarSystemCanvas
              prediction={prediction}
              planetarySnapshot={planetarySnapshot}
              referenceSpecs={PLANET_REFERENCE_SPECS}
              referenceEpochJdTdb={
                prediction?.samples[0]?.jd_tdb
                ?? sceneMetadata?.epoch_jd_tdb
                ?? 2451545
              }
              timelineProgress={timelineProgress}
              showOrbits={showOrbits}
              showPlanets={showPlanets}
              showTrajectory={showTrajectory}
              showLabels={showLabels}
              showEclipticGrid={showGrid}
              planetScaleMode={planetScaleMode}
              selectedBodyId={selectedBodyId}
              focusBodyId={focusBodyId}
              cameraPresetRequest={cameraPresetRequest}
              onSelectBody={(id) => setSelectedBodyId(id)}
              onClearFocusRequest={() => setFocusBodyId(null)}
            />
          </div>


          {isPredicting && <div className="prediction-loading" role="status" aria-live="polite"><LoaderCircle size={16} className="spin" /><span>Running {engine.toUpperCase()} prediction for <strong>{targetInput.trim()}</strong>…</span></div>}

          <div className="scene-meta">
            <span className="scene-meta-dot" />
            {prediction ? `${prediction.designation} · ${prediction.engine.toUpperCase()} · ${prediction.samples.length.toLocaleString()} samples · radial display scale compressed` : sceneMetadata ? `JPL HORIZONS · ${sceneMetadata.coordinate_frame} · radial display scale compressed` : isLoadingScene ? 'Loading JPL planetary positions…' : 'No live ephemeris loaded'}
          </div>

          {connectionError && <div className="scene-alert"><AlertCircle size={15} /> Backend / ephemeris issue: {connectionError}</div>}
          {errorMessage && <div className="scene-error"><AlertCircle size={15} /><span>{errorMessage}</span><button type="button" onClick={() => setErrorMessage(null)} aria-label="Dismiss error"><X size={14} /></button></div>}
          {!prediction && !planetarySnapshot && !isLoadingScene && !connectionError && <div className="scene-empty">No planetary ephemeris available. Refresh from the System panel.</div>}

          {selectedBodyId && selectedPositionAU && <aside className="inspector-panel">
            <div className="inspector-top"><div><div className="eyebrow">{selectedBodyId === 'Target' ? 'SIMULATED TARGET' : selectedBodyId === 'Sun' ? 'HELIOCENTRIC ORIGIN' : 'JPL EPHEMERIS BODY'}</div><div className="inspector-name">{selectedDisplayName}</div></div><button className="icon-button" type="button" aria-label="Close inspector" onClick={() => setSelectedBodyId(null)}><X size={15} /></button></div>
            {selectedBodyId === 'Target' && prediction && <section className="prediction-result-summary" aria-label="Prediction summary">
              <div className="prediction-summary-heading">PREDICTION RESULT</div>
              <div className="prediction-summary-grid">
                <div><span>ENGINE</span><strong>{prediction.engine.toUpperCase()}</strong></div>
                <div><span>OUTPUTS</span><strong>{prediction.samples.length.toLocaleString()}</strong></div>
                <div><span>FORECAST</span><strong>{prediction.configuration?.horizon_days?.toFixed(0) ?? '—'} days</strong></div>
                <div><span>DATA SOURCE</span><strong>{prediction.data_source}</strong></div>
              </div>
              {prediction.configuration?.non_gravitational_parameters && <div className="inspector-row">
                <span>Non-gravitational model</span>
                <strong>
                  {prediction.configuration.non_gravitational_parameters.provenance.active
                    ? `ASSIST A1/A2/A3 · ${prediction.configuration.non_gravitational_parameters.provenance.source} · solution ${prediction.configuration.non_gravitational_parameters.provenance.solution_date}`
                    : prediction.configuration.non_gravitational_parameters.provenance.reason ?? 'Inactive'}
                </strong>
              </div>}
              {prediction.samples.length > 1 && <>
                <div className="prediction-summary-heading">FORECAST END</div>
                <div className="prediction-endpoint-grid">
                  <span>X <b>{prediction.samples[prediction.samples.length - 1].target_position_au.x.toFixed(5)}</b> AU</span>
                  <span>Y <b>{prediction.samples[prediction.samples.length - 1].target_position_au.y.toFixed(5)}</b> AU</span>
                  <span>Z <b>{prediction.samples[prediction.samples.length - 1].target_position_au.z.toFixed(5)}</b> AU</span>
                </div>
                <div className="prediction-end-date">{new Date(prediction.samples[prediction.samples.length - 1].time_utc).toISOString().replace('T', ' ').slice(0, 19)} UTC</div>
              </>}
            </section>}
            <div className="inspector-row"><span>Heliocentric distance</span><strong>{au(distanceFromSun)}</strong></div>
            {distanceFromEarth !== null && <div className="inspector-row"><span>Distance from Earth</span><strong>{au(distanceFromEarth)} <small>({(distanceFromEarth * AU_TO_KM).toLocaleString(undefined, { maximumFractionDigits: 0 })} km)</small></strong></div>}
            {selectedVelocity && <div className="inspector-row"><span>Speed</span><strong>{Math.hypot(selectedVelocity.vx, selectedVelocity.vy, selectedVelocity.vz).toFixed(3)} km/s</strong></div>}
            <div className="inspector-section-label">POSITION · AU</div>
            <div className="position-grid"><div><span>X</span><strong>{selectedPositionAU.x.toFixed(5)}</strong></div><div><span>Y</span><strong>{selectedPositionAU.y.toFixed(5)}</strong></div><div><span>Z</span><strong>{selectedPositionAU.z.toFixed(5)}</strong></div></div>
            {selectedReference && <div className="inspector-row"><span>Reference semi-major axis</span><strong>{selectedReference.semi_major_axis_au.toFixed(4)} AU</strong></div>}
            <div className="inspector-row"><span>Frame</span><strong className="inspector-frame">{prediction?.coordinate_frame ?? sceneMetadata?.coordinate_frame ?? 'Unavailable'}</strong></div>
            <button className="secondary-button full" type="button" onClick={focusSelectedBody}>Focus camera</button>
          </aside>}

          <div className="timeline-dock">
            <div className="timeline-buttons">
              <button className="transport-button" type="button" title="Start" disabled={!prediction} onClick={() => { setTimelineProgress(0); setIsPlaying(false); }}><SkipBack size={15} /></button>
              <button className="transport-button play" type="button" title={isPlaying ? 'Pause' : 'Play'} disabled={!prediction} onClick={() => setIsPlaying((value) => !value)}>{isPlaying ? <Pause size={15} /> : <Play size={15} />}</button>
              <button className="transport-button" type="button" title="End" disabled={!prediction} onClick={() => { setTimelineProgress(1); setIsPlaying(false); }}><SkipForward size={15} /></button>
            </div>
            <div className="timeline-content">
              <input aria-label="Prediction timeline" type="range" min="0" max="1000" value={Math.round(timelineProgress * 1000)} disabled={!prediction} onChange={(e) => { setIsPlaying(false); setTimelineProgress(Number(e.target.value) / 1000); }} />
              <div className="timeline-labels"><span>{interpolated?.time_utc ? new Date(interpolated.time_utc).toISOString().replace('T', ' ').slice(0, 19) + ' UTC' : 'No prediction loaded'}</span><span>{interpolated ? `JD TDB ${interpolated.jd_tdb.toFixed(5)}` : 'Enter a designation above, then press Predict'}</span></div>
            </div>
            <label className="speed-select"><span>Speed</span><select value={playbackSpeed} onChange={(e) => setPlaybackSpeed(Number(e.target.value))}><option value={0.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option><option value={5}>5×</option><option value={10}>10×</option></select></label>
          </div>
        </main>
      </div>
    </div>
  );
}
