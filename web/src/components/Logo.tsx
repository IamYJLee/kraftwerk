// The Kraftwerk mark: a power plant (Kraftwerk) - two cooling towers, a
// steam plume, a lightning bolt cut out of the big tower - in the theme's
// accent and background colors.

export const COPYRIGHT = 'Kraftwerk™ © 2026 Peter Garba';

export function Logo({ size = 18, title = COPYRIGHT }: { size?: number; title?: string }) {
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 32 32" role="img" aria-label="Kraftwerk">
      <title>{title}</title>
      <rect x="1" y="1" width="30" height="30" rx="7" fill="var(--accent)" />
      <g fill="var(--bg)">
        <g opacity="0.45">
          <circle cx="18.6" cy="9.3" r="2.1" />
          <circle cx="21.4" cy="8.3" r="2.5" />
          <circle cx="24.4" cy="6.5" r="2.1" />
          <circle cx="26.4" cy="4.6" r="1.5" />
        </g>
        <g opacity="0.3">
          <circle cx="8.2" cy="13.4" r="1.4" />
          <circle cx="9.8" cy="12.1" r="1.1" />
        </g>
        <path d="M5 15.5H11C9.8 19 9.8 21.5 12.5 25.5H3.5C6.2 21.5 6.2 19 5 15.5Z" opacity="0.65" />
        <path d="M15 11H25C23 16 23 20 28 25.5H12C17 20 17 16 15 11Z" />
        <rect x="3" y="25.4" width="26" height="1.7" rx="0.85" />
      </g>
      <path d="M21.2 13l-3.9 6.3h2.8l-1.7 4.9 4.8-6.8h-2.9l2.1-4.4z" fill="var(--accent)" />
    </svg>
  );
}

/** The start screen of an empty pane: the mark, the name, the notice. */
export function Splash({ hint }: { hint: string }) {
  return (
    <div className="splash">
      <Logo size={72} />
      <div className="splash-name">Kraftwerk <span>Studio</span><sup>™</sup></div>
      <div className="splash-hint">{hint}</div>
      <div className="splash-copy">{COPYRIGHT}</div>
    </div>
  );
}
