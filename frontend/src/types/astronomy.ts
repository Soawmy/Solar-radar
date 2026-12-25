export interface Vector3AU {
  x: number;
  y: number;
  z: number;
}

export interface Vector3KmPerSec {
  vx: number;
  vy: number;
  vz: number;
}

export type PlanetKey =
  | 'Sun'
  | 'Mercury'
  | 'Venus'
  | 'Earth'
  | 'Mars'
  | 'Jupiter'
  | 'Saturn'
  | 'Uranus'
  | 'Neptune';

export interface OrbitalElements {
  epoch_utc: string;
  epoch_jd_tdb: number;
  semi_major_axis_au?: number | null;
  eccentricity?: number | null;
  inclination_deg?: number | null;
  longitude_ascending_node_deg?: number | null;
  argument_perihelion_deg?: number | null;
  mean_anomaly_deg?: number | null;
  perihelion_distance_au?: number | null;
  aphelion_distance_au?: number | null;
  orbital_period_days?: number | null;
  reference_frame: string;
}

export interface PhysicalProperties {
  absolute_magnitude_h?: number | null;
  diameter_km?: number | null;
  albedo?: number | null;
  spectral_type?: string | null;
  rotation_period_hr?: number | null;
  orbit_class?: string | null;
  is_neo?: boolean;
  is_pha?: boolean;
}

export interface ResolvedObject {
  designation: string;
  full_name: string;
  spkid?: string | null;
  object_kind: 'asteroid' | 'comet' | 'planet' | 'small_body' | 'unknown';
  source: string;
  resolved_at_utc: string;
  orbital_elements?: OrbitalElements | null;
  physical_properties?: PhysicalProperties | null;
  covariance_available: boolean;
  covariance_source?: string | null;
  warnings: string[];
  is_demo?: boolean;
}

export interface ReferenceOrbitSpec {
  key: PlanetKey;
  name: string;
  semi_major_axis_au: number;
  eccentricity: number;
  inclination_deg: number;
  color_hex: string;
  visual_radius_scale: number;
  physical_radius_km: number;
  has_rings?: boolean;
  longitude_ascending_node_deg?: number;
  argument_perihelion_deg?: number;
  mean_anomaly_deg?: number;
  reference_epoch_utc?: string;
  reference_frame?: string;
  element_source?: string;
}
