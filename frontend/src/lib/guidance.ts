import { isUrgentReason, type NamedUrgentReason } from "@/lib/labels";
import type { EducatorSession, SafetyNotification } from "@/types";

/**
 * Parent safety guidance. All wording is fixed and written in advance: nothing here is generated, and nothing is
 * inferred from emotional states, anomaly results or explanations. Only the recorded urgent reason selects a template.
 *
 * Published advice that the wording draws on (a qualified professional should review it before real use):
 * - self_harm: NIMH, 5 Action Steps to Help Someone Having Thoughts of Suicide
 *   https://www.nimh.nih.gov/health/publications/5-action-steps-to-help-someone-having-thoughts-of-suicide
 *   Oxford Health NHS, Managing Self-harm
 *   https://oxfordhealth.nhs.uk/camhs/carers/family-ambassadors/managing-self-harm/
 * - harm_to_others: AACAP, Threats by Children: When Are They Serious?
 *   https://www.aacap.org/AACAP/Families_and_Youth/Facts_for_Families/FFF-Guide/Childrens-Threats-When-Are-They-Serious-065.aspx
 * - acute_distress: NHS, Panic disorder and Anxiety in children
 *   https://www.nhs.uk/mental-health/conditions/panic-disorder/
 *   https://www.nhs.uk/mental-health/children-and-young-adults/advice-for-parents/anxiety-in-children/
 */
export interface GuidanceTemplate {
  /** Short, plain label. For a recorded reason it is also shown as the reason. */
  category: string;
  title: string;
  introduction: string;
  actions: readonly string[];
  professionalSupport: string;
  immediateDanger: string;
}

export type GuidanceCategory = NamedUrgentReason | "unknown";

export const GUIDANCE_TEMPLATES: Readonly<Record<GuidanceCategory, GuidanceTemplate>> = {
  self_harm: {
    category: "Self-harm",
    title: "Self-harm concern",
    introduction: "Please check on your child and talk to them calmly. Listen without judging or blaming.",
    actions: [
      "Talk to your child privately and listen carefully.",
      "Ask if they have hurt themselves or are thinking about suicide.",
      "Stay with them if you are concerned and keep harmful items away.",
      "Reassure them that you are there to help.",
    ],
    professionalSupport: "Contact a doctor or child mental health professional as soon as possible if your child has self-harmed or is having suicidal thoughts.",
    immediateDanger: "If your child is injured or may act on these thoughts, contact emergency services immediately. Stay with them.",
  },
  harm_to_others: {
    category: "Harm to others",
    title: "Concern about harm to others",
    introduction: "Please talk to your child calmly to understand what is going on. This alert does not mean that anyone has been hurt.",
    actions: [
      "Ask what happened, and listen before you react.",
      "Ask if they are thinking about hurting someone.",
      "Stay with them if you are concerned and keep harmful items away.",
      "Keep them apart from anyone they are in conflict with until things are calm.",
    ],
    professionalSupport: "Contact a doctor or child mental health professional as soon as possible if your child talks about hurting someone, or if you are worried about what they may do.",
    immediateDanger: "If someone is hurt or may be hurt soon, contact emergency services immediately. Keep yourself and others safe.",
  },
  acute_distress: {
    category: "Strong distress",
    title: "Strong distress concern",
    introduction: "Your child may be having a hard time and may need your support.",
    actions: [
      "Stay with your child and reassure them calmly.",
      "Listen without judging, and let them talk when they are ready.",
      "Give them time in a quiet, calm place.",
      "Check on them again later today and tomorrow.",
    ],
    professionalSupport: "Contact a doctor or child mental health professional if the distress continues or gets worse.",
    immediateDanger: "If your child talks about suicide, may hurt themselves or is not safe, contact emergency services immediately. Stay with them.",
  },
  unknown: {
    category: "General safety",
    title: "Check on your child",
    introduction: "No specific reason is shown for this alert. Please do not assume what happened.",
    actions: [
      "Talk to your child calmly and in private.",
      "Ask how they have been feeling, and listen without guessing a reason.",
      "Review this alert yourself, and ask a professional if you are unsure.",
    ],
    professionalSupport: "Contact a doctor or child mental health professional if anything your child says or does worries you.",
    immediateDanger: "If someone is in immediate danger, contact emergency services immediately.",
  },
};

/** Why the recorded reason can or cannot be shown. */
export type ReasonState = "recorded" | "hidden" | "missing" | "unrecognised";

export interface SelectedGuidance {
  key: GuidanceCategory;
  template: GuidanceTemplate;
  reasonState: ReasonState;
}

/**
 * The only place where guidance is chosen, one notification at a time. Returns null when no safety guidance applies:
 * behavior observations, and any record whose reason is "none".
 *
 * `hideReason` is the parent's "Hide sensitive details" setting. Specific guidance would reveal the reason, so
 * the general template is used instead.
 */
export function selectGuidance(item: SafetyNotification, hideReason = false): SelectedGuidance | null {
  if (item.kind === "behavior" || item.urgentReason === "none") return null;
  const reason = item.urgentReason;
  if (isUrgentReason(reason) && !hideReason) return { key: reason, template: GUIDANCE_TEMPLATES[reason], reasonState: "recorded" };
  const reasonState = isUrgentReason(reason) ? "hidden" : reason ? "unrecognised" : "missing";
  return { key: "unknown", template: GUIDANCE_TEMPLATES.unknown, reasonState };
}

/**
 * The session that a notification came from, or null. It is named only when a loaded session of the same child has
 * that ID, because the notification contract does not promise that every ID is a session ID.
 */
export function sourceSession(item: SafetyNotification, sessions?: EducatorSession[] | null): string | null {
  return sessions?.find((session) => session.sessionId === item.id && session.childId === item.childId)?.sessionId ?? null;
}

/** General suggestions, not tied to any alert. Advice about an emotional pattern comes from Component 4 with the assessment. */
export const OVERVIEW_GUIDANCE = [
  "Talk calmly with your children about their recent online activities.",
  "Ask how they are feeling and if anything is bothering them.",
  "Review and agree on healthy screen-time habits together.",
];
