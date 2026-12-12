import { useState, type FormEvent } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ArrowRight, CheckCircle2, Languages, Loader2 } from 'lucide-react';
import { PromptBox } from '../components/PromptBox';
import { PreferencePicker } from '../components/PreferencePicker';
import { ErrorNote } from '../components/ui';
import { useSession } from '../context/SessionContext';
import { PREFERENCES } from '../lib/format';

const EXAMPLES = [
  { label: 'Quick fact', tag: 'Low', text: 'What is the capital of Australia?' },
  {
    label: 'Explain a concept',
    tag: 'Medium',
    text: 'Explain the difference between TCP and UDP with one real-world example of each.',
  },
  {
    label: 'Design problem',
    tag: 'High',
    text: 'Design a database schema and REST API for a car rental company with branches, bookings, payments and maintenance tracking. Explain the trade-offs.',
  },
  { label: 'Kannada question', tag: 'Translated', text: 'ಬೆಂಗಳೂರಿನ ಇತಿಹಾಸವನ್ನು ಸಂಕ್ಷಿಪ್ತವಾಗಿ ವಿವರಿಸಿ' },
];

const FLOW = [
  { num: '01', title: 'Ask', desc: 'Type or speak your prompt in English or any of 22 Indian languages.' },
  { num: '02', title: 'Understand', desc: 'We detect the language and translate it to English if needed.' },
  { num: '03', title: 'Measure', desc: 'A trained model rates how hard the prompt is: low, medium or high.' },
  { num: '04', title: 'Route', desc: 'The best-value model for that difficulty is picked. You can change it.' },
  { num: '05', title: 'Answer & learn', desc: 'Get the answer in your language, rate it, and try a stronger model if needed.' },
];

const PILLARS = [
  {
    title: 'Pay only for what a prompt needs',
    desc: 'Easy questions go to small, cheap models. Only hard ones reach the expensive model.',
  },
  {
    title: 'Quality stays protected',
    desc: 'A model is used only if it is expected to answer well. If you are unhappy, one click moves up a level.',
  },
  {
    title: 'Works in Indian languages',
    desc: 'Speak or type in your language and get the answer back in it, through Sarvam AI translation.',
  },
];

export function HomePage() {
  const navigate = useNavigate();
  const { draft, settings, setSettings, languages, analyze } = useSession();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { setDraft, setDraftFromVoice } = useSession();

  const submit = async () => {
    if (!draft.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      await analyze();
      navigate('/analysis');
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submit();
  };

  const prefHelp = PREFERENCES.find((p) => p.id === settings.preference)?.help;

  return (
    <div className="w-full">
      {/* Hero */}
      <section className="bg-primary-900 text-white py-10 sm:py-14">
        <div className="shell-wide grid gap-8 lg:gap-12 lg:grid-cols-[minmax(0,1fr)_minmax(0,720px)] items-start animate-slide-up">
          <div className="min-w-0 lg:pt-4">
            <p className="text-[12.5px] font-semibold uppercase tracking-[0.14em] text-primary-300">
              Quality-aware LLM routing
            </p>
            <h1 className="mt-3 text-[34px] sm:text-[42px] xl:text-[48px] font-extrabold tracking-tight leading-[1.08]">
              The right AI model for every question, at the lowest fair cost.
            </h1>
            <p className="mt-4 text-[16.5px] leading-relaxed text-primary-100 max-w-xl">
              IntelliRoute reads your prompt, works out how hard it is, and sends it to the cheapest model that can
              still answer it well. Simple questions stay cheap. Hard ones get a strong model.
            </p>

            <div className="mt-7 rounded-xl border border-white/15 bg-white/[0.07] p-5 max-w-xl">
              <p className="text-[12.5px] font-semibold uppercase tracking-[0.14em] text-primary-300">
                The model ladder
              </p>
              <ol className="mt-3 space-y-2.5">
                {[
                  ['Low', 'Llama 3.2 3B · Gemini Flash-Lite', 'free or almost free'],
                  ['Medium', 'GPT-4o-mini', 'low cost'],
                  ['High', 'GPT-4o', 'strongest, most expensive'],
                ].map(([level, models, cost], i) => (
                  <li key={level} className="flex items-center gap-3">
                    <span
                      className="w-[74px] shrink-0 rounded-md px-2 py-1 text-center text-[13px] font-bold"
                      style={{
                        background: ['#84B9F3', '#257DE0', '#0F4A96'][i],
                        color: i === 0 ? '#0B0B0B' : '#FFFFFF',
                      }}
                    >
                      {level}
                    </span>
                    <span className="min-w-0">
                      <span className="block text-[15px] font-semibold">{models}</span>
                      <span className="block text-[13px] text-primary-200">{cost}</span>
                    </span>
                  </li>
                ))}
              </ol>
            </div>
          </div>

          {/* Prompt card */}
          <form
            onSubmit={onSubmit}
            className="min-w-0 w-full panel p-5 sm:p-7 text-slate-900 dark:text-slate-100 shadow-[0_1px_2px_rgba(15,23,42,0.06),0_24px_56px_-24px_rgba(2,6,23,0.55)]"
          >
            <p className="eyebrow">Start with your prompt</p>
            <h2 className="section-title mt-1.5">What would you like to ask?</h2>
            <p className="mt-1.5 body-text">Type it, or press the mic and speak. Any of 22 Indian languages works.</p>

            <div className="mt-4">
              <PromptBox onSubmit={() => void submit()} disabled={busy} />
            </div>

            <div className="mt-5">
              <p className="section-label mb-2">Optimise for</p>
              <PreferencePicker value={settings.preference} onChange={(p) => setSettings({ preference: p })} />
              {prefHelp && <p className="mt-2 text-[13.5px] text-slate-500 dark:text-slate-400">{prefHelp}</p>}
            </div>

            <div className="mt-5 grid gap-3 sm:grid-cols-2">
              <label className="block">
                <span className="section-label flex items-center gap-1.5">
                  <Languages size={14} /> Prompt language
                </span>
                <select
                  value={settings.inputLanguage}
                  onChange={(e) => setSettings({ inputLanguage: e.target.value })}
                  className="input-base mt-1.5"
                >
                  <option value="auto">Detect automatically</option>
                  {languages.map((l) => (
                    <option key={l.code} value={l.code}>
                      {l.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="block">
                <span className="section-label flex items-center gap-1.5">
                  <Languages size={14} /> Answer language
                </span>
                <select
                  value={settings.outputLanguage}
                  onChange={(e) => setSettings({ outputLanguage: e.target.value })}
                  className="input-base mt-1.5"
                >
                  <option value="same">Same as my prompt</option>
                  {languages.map((l) => (
                    <option key={l.code} value={l.code}>
                      {l.name}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="mt-5">
              <p className="section-label mb-2">Try an example</p>
              <div className="grid gap-2 sm:grid-cols-2">
                {EXAMPLES.map((ex) => (
                  <button
                    key={ex.label}
                    type="button"
                    onClick={() => {
                      setDraft(ex.text);
                      setDraftFromVoice(false);
                      setError(null);
                    }}
                    className="text-left rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-800/60 hover:bg-primary-50/70 dark:hover:bg-primary-950/40 hover:border-primary-300 p-3 transition-colors"
                  >
                    <span className="flex items-center justify-between gap-2">
                      <span className="text-[14px] font-semibold text-primary-700 dark:text-primary-400">
                        {ex.label}
                      </span>
                      <span className="text-[12px] font-medium text-slate-400">{ex.tag}</span>
                    </span>
                    <span className="mt-1 block text-[13.5px] text-slate-600 dark:text-slate-300 line-clamp-2 leading-relaxed">
                      {ex.text}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {error && (
              <div className="mt-4">
                <ErrorNote>{error}</ErrorNote>
              </div>
            )}

            <div className="mt-5 pt-4 border-t border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
              <span className="text-[13.5px] text-slate-500 dark:text-slate-400">
                Nothing is sent to a model until you press Send on the next screen.
              </span>
              <button type="submit" disabled={!draft.trim() || busy} className="btn-primary">
                {busy ? (
                  <>
                    <Loader2 size={16} className="animate-spin" /> Analysing…
                  </>
                ) : (
                  <>
                    Analyse prompt <ArrowRight size={16} />
                  </>
                )}
              </button>
            </div>
          </form>
        </div>
      </section>

      {/* How it flows */}
      <section className="shell-wide py-12 sm:py-16">
        <p className="eyebrow">How it flows</p>
        <h2 className="section-title mt-1.5">From your question to the right model</h2>
        <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          {FLOW.map((s) => (
            <div key={s.num} className="panel p-5">
              <span className="text-[14px] font-bold tabular-nums text-primary-700 dark:text-primary-400">{s.num}</span>
              <h3 className="mt-2 text-[18px] font-bold">{s.title}</h3>
              <p className="mt-1.5 body-text">{s.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Why this exists */}
      <section className="border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/50 py-12 sm:py-16">
        <div className="shell-wide">
          <p className="eyebrow">Why this exists</p>
          <h2 className="section-title mt-1.5">Not every question needs the most expensive AI</h2>

          <div className="mt-6 grid gap-6 md:grid-cols-2">
            <div className="panel p-6">
              <p className="section-label">The problem</p>
              <h3 className="mt-1.5 text-[19px] font-bold">One big model for everything wastes money</h3>
              <p className="mt-2 body-text">
                Most apps send every prompt to one top model. "What is 2 + 2?" then costs as much as "design a
                banking system", even though a small model answers it just as well.
              </p>
            </div>
            <div className="panel p-6 border-primary-200 dark:border-primary-900/70">
              <p className="section-label text-primary-700 dark:text-primary-400">The fix</p>
              <h3 className="mt-1.5 text-[19px] font-bold">Match the model to the question</h3>
              <p className="mt-2 body-text">
                IntelliRoute rates each prompt and picks the cheapest model that is good enough for it. In our trial runs
                it cost about 75% less than sending everything to GPT-4o.
              </p>
            </div>
          </div>

          <div className="mt-6 grid gap-4 md:grid-cols-3">
            {PILLARS.map((p) => (
              <div key={p.title} className="panel p-5">
                <div className="flex items-center gap-2 text-emerald-600 dark:text-emerald-400">
                  <CheckCircle2 size={17} />
                  <h3 className="text-[16px] font-bold text-slate-900 dark:text-slate-100">{p.title}</h3>
                </div>
                <p className="mt-2 body-text">{p.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="shell-wide py-10 sm:py-12">
        <div className="rounded-xl bg-primary-50 dark:bg-primary-950/60 border border-primary-100 dark:border-primary-900 p-6 sm:p-8 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="text-[21px] font-bold text-primary-900 dark:text-primary-100">See the savings for yourself</h2>
            <p className="mt-1 body-text">The dashboard tracks cost, tokens, speed and feedback for every answer.</p>
          </div>
          <div className="flex flex-wrap gap-3 shrink-0">
            <Link to="/how-it-works" className="btn-secondary">
              How it works
            </Link>
            <Link to="/dashboard" className="btn-primary">
              Open dashboard <ArrowRight size={16} />
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
