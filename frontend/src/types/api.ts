export interface SystemHealth {
  status: 'ok' | 'degraded' | 'unavailable';
  service_name: string;
  api_version: string;
  timestamp_utc: string;
}

export interface ServiceStatusItem {
  id: string;
  name: string;
  category: 'backend' | 'engine' | 'data_source' | 'ephemeris';
  state: 'connected' | 'available' | 'unavailable' | 'error' | 'unknown';
  version?: string | null;
  detail: string;
  endpoint_or_file?: string | null;
  last_checked_utc?: string | null;
}

export interface SystemStatus {
  backend_connection: 'connected' | 'available' | 'unavailable' | 'error' | 'unknown';
  checked_at_utc: string;
  python_version?: string | null;
  environment?: string | null;
  ephemeris_loaded?: string | null;
  services: ServiceStatusItem[];
}
