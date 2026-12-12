import type { Complexity, Preference } from './api';

export const PREFERENCES: { id: Preference; label: string; short: string; help: string }[] = [
  {
    id: 'balanced',
    label: 'Balanced',
    short: 'Quality, cost and speed together',
    help: 'Weighs answer quality most, then cost, then speed.',
  },
  {
    id: 'cost',
    label: 'Lowest cost',
    short: 'Cheapest model that is good enough',
    help: 'Picks the cheapest model that still clears the quality bar.',
  },
  {
    id: 'quality',
    label: 'Best quality',
    short: 'Strongest model, any cost',
    help: 'Ignores price and speed and picks the strongest model, with a higher quality bar.',
  },
  {
    id: 'speed',
    label: 'Fastest',
    short: 'Quickest good-enough answer',
    help: 'Picks the model that usually answers fastest while staying good enough.',
  },
  {
    id: 'tokens',
    label: 'Token saver',
    short: 'Short answers, fewer tokens',
    help: 'Cheapest good-enough model, and asks it for a short, to-the-point answer.',
  },
];

export const preferenceLabel = (p: string) => PREFERENCES.find((x) => x.id === p)?.label ?? p;

// Complexity is ordered, so it uses one blue ramp (light to dark) rather than status colours.
export const COMPLEXITY: Record<Complexity, { label: string; fill: string; text: string; chip: string; meaning: string }> = {
  low: {
    label: 'Low',
    fill: '#84B9F3',
    text: '#0B0B0B',
    chip: 'bg-primary-50 border-primary-200 text-primary-800 dark:bg-primary-950/60 dark:border-primary-800 dark:text-primary-200',
    meaning: 'A simple question or a short factual lookup.',
  },
  medium: {
    label: 'Medium',
    fill: '#257DE0',
    text: '#FFFFFF',
    chip: 'bg-primary-100 border-primary-300 text-primary-900 dark:bg-primary-900/60 dark:border-primary-700 dark:text-primary-100',
    meaning: 'Needs some explanation, comparison or a few steps.',
  },
  high: {
    label: 'High',
    fill: '#0F4A96',
    text: '#FFFFFF',
    chip: 'bg-primary-800 border-primary-800 text-white dark:bg-primary-700 dark:border-primary-600',
    meaning: 'Needs deep reasoning, long code, design or analysis.',
  },
};

export const PROVIDER_LABEL: Record<string, string> = {
  ollama: 'Ollama (local)',
  openai: 'OpenAI',
  gemini: 'Google Gemini',
  '': '-',
};

export const ROUTE_REASON_LABEL: Record<string, string> = {
  initial: 'Recommended model',
  override: 'Model chosen by you',
  escalation: 'Next model after feedback',
  user_choice: 'Model chosen by you after feedback',
  fallback: 'Automatic fallback',
  cache: 'Saved answer (cache)',
};

export function usd(value: number | null | undefined): string {
  if (value === null || value === undefined) return '-';
  if (value === 0) return '$0';
  if (value < 0.01) return `$${value.toFixed(5)}`;
  return `$${value.toFixed(4)}`;
}

export function pct(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined) return '-';
  return `${(value * 100).toFixed(digits)}%`;
}

export function seconds(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return '-';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export function int(value: number | null | undefined): string {
  if (value === null || value === undefined) return '-';
  return Math.round(value).toLocaleString('en-IN');
}

export function when(iso: string): string {
  const d = new Date(iso);
  return d.toLocaleString('en-IN', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
}

export function ago(minutes: number): string {
  if (minutes < 1) return 'just now';
  if (minutes < 120) return `${Math.round(minutes)} min ago`;
  if (minutes < 48 * 60) return `${Math.round(minutes / 60)} h ago`;
  return `${Math.round(minutes / 1440)} days ago`;
}
