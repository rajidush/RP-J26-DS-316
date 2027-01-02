import type { ChildProfile } from "@/types";

const comparable = (name: string) => name.normalize("NFKC").trim().replace(/\s+/g, " ").toLowerCase();

/** Children are told apart by name everywhere in the dashboard, so two profiles cannot share one. */
export const findByName = (children: ChildProfile[], name: string) =>
  children.find((child) => comparable(child.name) === comparable(name));
