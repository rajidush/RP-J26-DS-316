import type {
  ActivityDay, BehaviorDay, ChildId, ChildProfile, ChildProfileInput, DateRange, EducatorSession, EmotionalAssessment,
  ParentSettings, RecordQuery, SafetyNotification,
} from "@/types";

/**
 * The only way the UI reads or changes data. Pages never import demo data or call
 * `fetch`, so replacing the provider needs no change in any page or component.
 */
export interface DashboardService {
  /** Shown to the parent, so that demo values are never mistaken for monitoring results. */
  readonly isDemo: boolean;

  /** First and last dates that can hold records. */
  getDataWindow(): Promise<DateRange>;

  getChildren(): Promise<ChildProfile[]>;
  createChild(input: ChildProfileInput): Promise<ChildProfile>;
  updateChild(id: ChildId, input: ChildProfileInput): Promise<ChildProfile>;
  removeChild(id: ChildId): Promise<void>;
  linkDevice(id: ChildId, deviceName: string): Promise<ChildProfile>;
  unlinkDevice(id: ChildId): Promise<ChildProfile>;

  getSessions(query: RecordQuery): Promise<EducatorSession[]>;
  getBehavior(query: RecordQuery): Promise<BehaviorDay[]>;
  getActivity(query: RecordQuery): Promise<ActivityDay[]>;
  /** Newest first. */
  getNotifications(query: RecordQuery): Promise<SafetyNotification[]>;
  /** The latest assessment per child. Its period is set by the model, not by the date filter. */
  getEmotionalAssessments(childIds: ChildId[]): Promise<EmotionalAssessment[]>;

  getSettings(): Promise<ParentSettings>;
  saveSettings(settings: ParentSettings): Promise<ParentSettings>;
}

export class ServiceError extends Error {
  constructor(message: string, readonly status?: number) {
    super(message);
    this.name = "ServiceError";
  }
}
