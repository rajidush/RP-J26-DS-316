/**
 * Waits for several requests and gives null for each one that failed, so that one failure does not hide the rest.
 * Rejects only when all of them failed.
 */
export async function settleAll<T extends Record<string, unknown>>(
  requests: { [Key in keyof T]: Promise<T[Key]> },
): Promise<{ [Key in keyof T]: T[Key] | null }> {
  const keys = Object.keys(requests) as (keyof T)[];
  const results = await Promise.allSettled(keys.map((key) => requests[key]));
  const failures = results.filter((result) => result.status === "rejected");
  if (failures.length === results.length) throw failures[0].reason;
  return Object.fromEntries(
    results.map((result, index) => [keys[index], result.status === "fulfilled" ? result.value : null]),
  ) as { [Key in keyof T]: T[Key] | null };
}
