/** SYPEN mark: an S drawn as a power line joining two meter points, on a blue tile. */
export function Mark({ size = 28, id = "sy" }: { size?: number; id?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden>
      <defs>
        <linearGradient id={`${id}-g`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#2563eb" /><stop offset="1" stopColor="#0ea5e9" />
        </linearGradient>
      </defs>
      <rect width="32" height="32" rx="8" fill={`url(#${id}-g)`} />
      <path d="M21.5 10.6c-.9-1.9-2.9-3.1-5.5-3.1-3.3 0-5.5 1.7-5.5 4.2 0 5.6 11 3.4 11 8.9 0 2.6-2.3 4.4-5.6 4.4-2.7 0-4.8-1.2-5.6-3.2"
        fill="none" stroke="#fff" strokeWidth="2.6" strokeLinecap="round" />
      <circle cx="21.5" cy="10.6" r="2.1" fill="#fde047" stroke="#fff" strokeWidth="1.2" />
      <circle cx="10.3" cy="21.8" r="2.1" fill="#fde047" stroke="#fff" strokeWidth="1.2" />
    </svg>
  );
}

// accent: the light blue is for dark backgrounds; pass a darker blue on white (WCAG AA)
export default function Logo({ className = "", accent = "#7dd3fc", size = 28 }: { className?: string; accent?: string; size?: number }) {
  return (
    <span className={`inline-flex items-center gap-2.5 ${className}`}>
      <Mark size={size} />
      <span className="text-[18px] font-bold tracking-[0.14em]">SY<span style={{ color: accent }}>PEN</span></span>
    </span>
  );
}
