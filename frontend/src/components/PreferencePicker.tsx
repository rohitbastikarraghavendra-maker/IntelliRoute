import { Check, Loader2 } from 'lucide-react';
import type { Preference } from '../lib/api';
import { PREFERENCES } from '../lib/format';

interface Props {
  value: Preference;
  onChange: (p: Preference) => void;
  busy?: Preference | null;
  layout?: 'grid' | 'list';
}

/** The "Optimise for" setting. Used on the prompt card and, live, on the analysis page. */
export function PreferencePicker({ value, onChange, busy = null, layout = 'grid' }: Props) {
  return (
    <div
      role="radiogroup"
      aria-label="Optimise for"
      className={layout === 'grid' ? 'grid gap-2 grid-cols-2 sm:grid-cols-5' : 'flex flex-col gap-2'}
    >
      {PREFERENCES.map((p) => {
        const selected = p.id === value;
        return (
          <button
            key={p.id}
            type="button"
            role="radio"
            aria-checked={selected}
            disabled={busy !== null}
            onClick={() => !selected && onChange(p.id)}
            title={p.help}
            className={`text-left rounded-lg border px-3 py-2.5 transition-colors disabled:cursor-wait ${
              selected
                ? 'border-primary-600 bg-primary-50 ring-2 ring-primary-100 dark:bg-primary-950/60 dark:border-primary-500 dark:ring-primary-900/40'
                : 'border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-primary-300 hover:bg-primary-50/50 dark:hover:bg-slate-800'
            }`}
          >
            <span className="flex items-center justify-between gap-1">
              <span
                className={`text-[14.5px] font-semibold ${
                  selected ? 'text-primary-800 dark:text-primary-200' : 'text-slate-800 dark:text-slate-200'
                }`}
              >
                {p.label}
              </span>
              {busy === p.id ? (
                <Loader2 size={14} className="animate-spin text-primary-700" />
              ) : (
                selected && <Check size={15} className="text-primary-700 dark:text-primary-300" />
              )}
            </span>
            <span className="mt-0.5 block text-[12.5px] leading-snug text-slate-500 dark:text-slate-400">
              {p.short}
            </span>
          </button>
        );
      })}
    </div>
  );
}
