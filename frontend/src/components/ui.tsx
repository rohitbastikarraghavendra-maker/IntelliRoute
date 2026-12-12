import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { AlertTriangle, Info, Lightbulb, Loader2 } from 'lucide-react';

export function Breadcrumb({ items }: { items: { label: string; to?: string }[] }) {
  return (
    <nav aria-label="Breadcrumb" className="mb-3">
      <ol className="flex flex-wrap items-center gap-1.5 text-[13.5px] text-slate-500 dark:text-slate-400">
        {items.map((item, i) => {
          const last = i === items.length - 1;
          return (
            <li key={item.label} className="inline-flex items-center gap-1.5">
              {i > 0 && <span className="text-slate-300 dark:text-slate-600">/</span>}
              {item.to && !last ? (
                <Link to={item.to} className="hover:text-primary-700 dark:hover:text-primary-300">
                  {item.label}
                </Link>
              ) : (
                <span className={last ? 'font-medium text-slate-700 dark:text-slate-200' : undefined}>
                  {item.label}
                </span>
              )}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

export function PageHeader({ eyebrow, title, children }: { eyebrow: string; title: string; children?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h1 className="page-title mt-1">{title}</h1>
      </div>
      {children}
    </div>
  );
}

/** Short plain-language "why" note, styled like RTI Navigator's side explanations. */
export function WhyBox({ title = 'Why this matters', children }: { title?: string; children: ReactNode }) {
  return (
    <div className="rounded-xl bg-primary-50 dark:bg-primary-950/50 border border-primary-100 dark:border-primary-900 p-4">
      <div className="flex items-center gap-2 text-primary-800 dark:text-primary-200">
        <Lightbulb size={16} className="shrink-0" />
        <p className="text-[13px] font-semibold uppercase tracking-[0.1em]">{title}</p>
      </div>
      <div className="mt-1.5 text-[14.5px] leading-relaxed text-slate-700 dark:text-slate-300">{children}</div>
    </div>
  );
}

export function ErrorNote({ children }: { children: ReactNode }) {
  return (
    <p
      role="alert"
      className="rounded-lg bg-red-50 dark:bg-red-950/50 border border-red-200 dark:border-red-900 px-3.5 py-2.5 text-[14.5px] text-red-700 dark:text-red-300 flex items-start gap-2"
    >
      <AlertTriangle size={16} className="shrink-0 mt-0.5" />
      <span className="min-w-0 break-words">{children}</span>
    </p>
  );
}

export function WarnNote({ children }: { children: ReactNode }) {
  return (
    <p className="rounded-lg bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-900 px-3.5 py-2.5 text-[14.5px] text-amber-900 dark:text-amber-200 flex items-start gap-2">
      <AlertTriangle size={16} className="shrink-0 mt-0.5 text-amber-600" />
      <span className="min-w-0 break-words">{children}</span>
    </p>
  );
}

export function InfoNote({ children }: { children: ReactNode }) {
  return (
    <p className="rounded-lg bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700 px-3.5 py-2.5 text-[14.5px] text-slate-700 dark:text-slate-300 flex items-start gap-2">
      <Info size={16} className="shrink-0 mt-0.5 text-primary-700 dark:text-primary-400" />
      <span className="min-w-0 break-words">{children}</span>
    </p>
  );
}

export function Loading({ label }: { label: string }) {
  return (
    <div className="panel p-6 text-[15px] text-slate-500 dark:text-slate-400 flex items-center gap-2">
      <Loader2 size={18} className="animate-spin" />
      {label}
    </div>
  );
}

export function Stat({ label, value, note, tone }: { label: string; value: ReactNode; note?: ReactNode; tone?: 'good' }) {
  return (
    <div className="panel p-5">
      <p className="section-label">{label}</p>
      <p
        className={`mt-2 text-[28px] leading-none font-extrabold tabular-nums ${
          tone === 'good' ? 'text-emerald-700 dark:text-emerald-400' : 'text-slate-900 dark:text-slate-100'
        }`}
      >
        {value}
      </p>
      {note && <p className="mt-2 text-[13.5px] text-slate-500 dark:text-slate-400">{note}</p>}
    </div>
  );
}
