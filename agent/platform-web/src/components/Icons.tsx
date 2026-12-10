import type { Family } from "@/lib/domain";

const P: Record<Family, string> = {
  real: "M13 2 4 14h7l-1 8 9-12h-7l1-8Z",                                         // lightning: a real grid event
  data: "M3 12h4l3-7 4 14 3-7h4",                                                 // a jumpy trace: a data problem
  normal: "m5 12 5 5 9-10",                                                       // check: normal, no fault
  check: "M14.7 6.3a4 4 0 0 0-5.4 5.4L3 18l3 3 6.3-6.3a4 4 0 0 0 5.4-5.4l-2.6 2.6-2.4-.6-.6-2.4 2.6-2.6Z",   // wrench
  pending: "M12 3a9 9 0 1 0 9 9",                                                 // a turning arc: investigating
  equipment: "M7 7h9a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1Zm13 4v2M9 10v4m3-4v4",  // battery
  manip: "M12 3 5 6v6c0 4 3 7 7 9 4-2 7-5 7-9V6l-7-3Z",                          // shield: readings to verify
};

/** The symbol of a case's result, beside its words (never instead of them). */
export function FamilyIcon({ kind, className = "" }: { kind: Family; className?: string }) {
  return (
    <svg aria-hidden viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" strokeWidth="2.2"
      strokeLinecap="round" strokeLinejoin="round" className={`${kind === "pending" ? "motion-safe:animate-spin [animation-duration:1.6s]" : ""} ${className}`}>
      <path d={P[kind]} />
    </svg>
  );
}

/** A warning triangle, for a count that needs attention. */
export function AlertIcon({ className = "" }: { className?: string }) {
  return (
    <svg aria-hidden viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" className={className}>
      <path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" /><path d="M12 9v4m0 4h.01" />
    </svg>
  );
}
