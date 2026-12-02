// The Kraftwerk mark: a K whose arm and leg are a lightning bolt, in the
// theme's accent and background colors.

export const COPYRIGHT = 'Kraftwerk™ © 2026 Peter Garba';

export function Logo({ size = 18, title = COPYRIGHT }: { size?: number; title?: string }) {
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 32 32" role="img" aria-label="Kraftwerk">
      <title>{title}</title>
      <rect x="1" y="1" width="30" height="30" rx="7" fill="var(--accent)" />
      <path d="M7 6.5h4.8v19H7z" fill="var(--bg)" />
      <path d="M19.2 6.5h6.4l-6.6 7.2h6.2l-0.4 1.4L26.2 25.5h-5.8l-4-7.6H11.8v-4.2z" fill="var(--bg)" />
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
