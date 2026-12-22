import type { PeqBand, PeqResult } from "./types";
import type { NetDecay } from "./peq-quality";

export interface PeqReference {
  name: string;
  kind: "axis" | "manufacturer" | "repeat";
  distance_cm?: number;
  low: number;
  high: number;
  freq: number[];
  magnitude: number[];
}
export type PeqField = Map<string, PeqReference[]>;
export interface PeqPoint {
  band: PeqBand;
  fixed: boolean;
  delta_rms_db: number | null;
  delta_min_db: number | null;
  delta_max_db: number | null;
  measured_delta_db: number | null;
  penalty_db: number | null;
  ms60: number;
  ms100: number;
  over_budget: boolean;
  decay: NetDecay | null;
  ear_ratio: number;
  net_ratio: number | null;
}
export interface PeqAudit {
  points: PeqPoint[];
  sigma_db: number;
  rms_db: number;
  max_db: number;
  score_db: number;
}
export interface JointPool { assessment:PeqAssessment; confidence:number[]; alternatives:PeqAudit[] }
export interface PeqAssessment {
  current: PeqAudit;
  classic: PeqAudit;
  selected: PeqAudit;
  rejected: PeqPoint[];
  result: PeqResult;
  passband: [number, number];
  budget_ms: number;
  phase_available: boolean;
  references: (Omit<PeqReference, "freq" | "magnitude"> & {offset_db:number; disagreement_db:number})[];
  estimates: [number, number, number, number][];
  trials: number;
}
