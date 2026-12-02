import type { ReactNode, Ref } from "react";

interface WinProps {
  /** Grid area and DOM id suffix: the window answers to `lp-${id}`. */
  id: string;
  /** The mnemonic that calls this window up from the command line. */
  fn: string;
  title: ReactNode;
  /** Plain-text name for assistive tech, since `title` may carry markup. */
  label: string;
  meta?: ReactNode;
  tools?: ReactNode;
  /** Briefly outlined after its mnemonic is typed, so the eye finds it. */
  called?: boolean;
  children: ReactNode;
  ref?: Ref<HTMLElement>;
}

/**
 * One window of the workspace: a charcoal title bar over a black body.
 *
 * The amber tag on the left is the window's mnemonic, and it is a real
 * one: typing it on the command line brings this window up. A tag that
 * could not be typed would be decoration pretending to be a control.
 */
export default function Win({ id, fn, title, label, meta, tools, called, children, ref }: WinProps) {
  return (
    <section
      ref={ref}
      id={`lp-${id}`}
      className={`lpw lpw--${id}${called ? " is-called" : ""}`}
      aria-label={label}
    >
      <header className="lpw__bar">
        <span className="lpw__fn">{fn}</span>
        <h2 className="lpw__title">{title}</h2>
        {tools ? <div className="lpw__tools">{tools}</div> : null}
        {meta ? <span className="lpw__meta">{meta}</span> : null}
      </header>
      <div className="lpw__body">{children}</div>
    </section>
  );
}

interface OptsProps<T extends string> {
  value: T;
  options: readonly { id: T; text: string }[];
  onChange: (id: T) => void;
  label: string;
}

/** Numbered option buttons, "1) Event  2) Intraday", the terminal's menus. */
export function Opts<T extends string>({ value, options, onChange, label }: OptsProps<T>) {
  return (
    <div className="lpo" role="group" aria-label={label}>
      {options.map((o, i) => (
        <button
          key={o.id}
          type="button"
          className="lpo__b"
          aria-pressed={o.id === value}
          onClick={() => onChange(o.id)}
        >
          <span className="lpo__n">{i + 1})</span>
          {o.text}
        </button>
      ))}
    </div>
  );
}
