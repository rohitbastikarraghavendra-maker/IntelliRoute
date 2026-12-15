import { useEffect, useMemo, useState } from 'react';
import { Link, Navigate, useNavigate } from 'react-router-dom';
import { ArrowLeft, ArrowRight, Loader2, RotateCcw, Send, Star, Zap } from 'lucide-react';
import { Breadcrumb, ErrorNote, InfoNote, PageHeader, WarnNote, WhyBox } from '../components/ui';
import { PreferencePicker } from '../components/PreferencePicker';
import { useSession } from '../context/SessionContext';
import type { Candidate, Complexity, Preference } from '../lib/api';
import { COMPLEXITY, PREFERENCES, PROVIDER_LABEL, ago, preferenceLabel, seconds, usd } from '../lib/format';

const LEVELS: Complexity[] = ['low', 'medium', 'high'];

export function AnalysisPage() {
  const navigate = useNavigate();
  const {
    analysis,
    answers,
    settings,
    changePreference,
    send,
    useCachedAnswer,
    startOver,
    languageName,
    responseLanguage,
  } = useSession();
  const [rerouting, setRerouting] = useState<Preference | null>(null);
  const [rerouteError, setRerouteError] = useState<string | null>(null);
  const [choice, setChoice] = useState<string>('');
  const [cacheBusy, setCacheBusy] = useState(false);
  const [cacheError, setCacheError] = useState<string | null>(null);

  const routing = analysis?.routing;
  const recommended = routing?.recommended_model ?? '';
  const ideal = routing?.ideal_model ? routing.candidates.find((c) => c.model_id === routing.ideal_model) : undefined;
  useEffect(() => {
    setChoice(recommended);
  }, [recommended]);

  const available = useMemo(() => routing?.candidates.filter((c) => c.available) ?? [], [routing]);

  if (!analysis || !routing) return <Navigate to="/" replace />;

  const { complexity } = analysis;
  const style = COMPLEXITY[complexity.label];
  const rec = routing.candidates.find((c) => c.model_id === recommended);
  const chosen = routing.candidates.find((c) => c.model_id === choice);
  const decisionMs = (analysis.timings.classification_ms ?? 0) + (routing.routing_ms ?? analysis.timings.routing_ms ?? 0);

  const onPreference = async (p: Preference) => {
    setRerouting(p);
    setRerouteError(null);
    try {
      await changePreference(p);
    } catch (e) {
      setRerouteError(e instanceof Error ? e.message : String(e));
    } finally {
      setRerouting(null);
    }
  };

  const onSend = () => {
    if (!chosen) return;
    void send(chosen.model_id, chosen.display_name);
    navigate('/answer');
  };

  const onUseCache = async () => {
    if (!analysis.cache) return;
    setCacheBusy(true);
    setCacheError(null);
    try {
      await useCachedAnswer(analysis.cache);
      navigate('/answer');
    } catch (e) {
      setCacheError(e instanceof Error ? e.message : String(e));
    } finally {
      setCacheBusy(false);
    }
  };

  return (
    <div className="shell py-8 w-full animate-slide-up">
      <Breadcrumb items={[{ label: 'Ask', to: '/' }, { label: 'Analysis' }]} />
      <PageHeader eyebrow="Step 1 · Analysis" title="Here is how we will answer it">
        {answers.length > 0 && (
          <Link to="/answer" className="btn-secondary">
            View answers ({answers.length}) <ArrowRight size={16} />
          </Link>
        )}
      </PageHeader>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)] items-start">
        <div className="space-y-5 min-w-0">
          {/* Prompt */}
          <div className="panel p-6">
            <p className="section-label">Your prompt{analysis.input_mode === 'voice' ? ' (spoken)' : ''}</p>
            <p className="mt-1.5 text-[16px] leading-relaxed break-words whitespace-pre-wrap">{analysis.original_text}</p>
            {analysis.translation.applied && (
              <div className="mt-4 pt-4 border-t border-slate-200 dark:border-slate-800">
                <p className="section-label">Read in English as</p>
                <p className="mt-1.5 text-[15.5px] leading-relaxed text-slate-700 dark:text-slate-300 break-words">
                  {analysis.english_text}
                </p>
                <p className="mt-1.5 text-[13px] text-slate-500">
                  Translated from {analysis.language.name}. The answer will come back in {languageName(responseLanguage)}.
                </p>
              </div>
            )}
            {analysis.warnings.length > 0 && (
              <div className="mt-4 space-y-2">
                {analysis.warnings.map((w) => (
                  <WarnNote key={w}>{w}</WarnNote>
                ))}
              </div>
            )}
          </div>

          {/* Complexity */}
          <div className="panel p-6">
            <p className="eyebrow">Prompt difficulty</p>
            <div className="mt-3 grid gap-5 sm:grid-cols-[200px_minmax(0,1fr)] items-center">
              <div className="rounded-xl p-4 text-center" style={{ background: style.fill, color: style.text }}>
                <p className="text-[13px] font-medium opacity-85">Rated as</p>
                <p className="text-[32px] font-extrabold leading-tight">{style.label}</p>
                <p className="text-[13.5px] opacity-90">{Math.round(complexity.confidence * 100)}% sure</p>
              </div>
              <div>
                <p className="body-text">{style.meaning}</p>
                <div className="mt-3 space-y-2" aria-label="How likely each level is">
                  {LEVELS.map((level) => {
                    const p = complexity.probabilities[level] ?? 0;
                    return (
                      <div key={level} className="flex items-center gap-3" title={`${COMPLEXITY[level].label}: ${(p * 100).toFixed(1)}%`}>
                        <span className="w-16 text-[14px] font-medium text-slate-600 dark:text-slate-300">
                          {COMPLEXITY[level].label}
                        </span>
                        <span className="flex-1 h-3 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                          <span
                            className="block h-full rounded-full transition-all"
                            style={{ width: `${Math.max(p * 100, 1)}%`, background: COMPLEXITY[level].fill }}
                          />
                        </span>
                        <span className="w-12 text-right text-[14px] font-semibold tabular-nums">{Math.round(p * 100)}%</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
            <p className="mt-4 text-[13.5px] text-slate-500 dark:text-slate-400">
              Decided in {Math.round(decisionMs)} ms. When unsure, we lean towards the harder level so a tough question is
              not sent to a weak model.
            </p>
          </div>

          {/* Routing */}
          <div className="panel p-6">
            <p className="eyebrow">Chosen model</p>
            {ideal && (
              <div className="mt-3 rounded-xl border-2 border-dashed border-amber-400 bg-amber-50 dark:bg-amber-950/30 p-4">
                <p className="text-[13.5px] font-semibold uppercase tracking-wide text-amber-700 dark:text-amber-300">
                  Best fit for this prompt
                </p>
                <p className="mt-0.5 text-[22px] font-extrabold text-slate-900 dark:text-slate-100">
                  {ideal.display_name}
                  <span className="ml-2 text-[14px] font-medium text-slate-500">{PROVIDER_LABEL[ideal.provider] ?? ideal.provider}</span>
                  <span className="ml-2 align-middle rounded-full bg-amber-200 dark:bg-amber-800 px-2.5 py-0.5 text-[12px] font-bold text-amber-900 dark:text-amber-100">
                    Unavailable
                  </span>
                </p>
                <p className="mt-1 text-[14px] text-slate-700 dark:text-slate-300">
                  {shortReason(routing.ideal_unavailable_reason ?? ideal.unavailable_reason).replace(/^(Offline|Off): /, 'Why: ')}.
                  {rec ? ' So we fall back to the best model that is online right now:' : ''}
                </p>
              </div>
            )}
            {rec ? (
              <div className="mt-3 rounded-xl border-2 border-primary-600 bg-primary-50/60 dark:bg-primary-950/40 p-4">
                <p className="text-[13.5px] text-slate-600 dark:text-slate-300">
                  {ideal ? 'Fallback' : <>Optimising for <b>{preferenceLabel(routing.preference)}</b>, we recommend</>}
                </p>
                <p className="mt-0.5 text-[24px] font-extrabold text-primary-900 dark:text-primary-100">
                  {rec.display_name}
                  <span className="ml-2 text-[14px] font-medium text-slate-500">{PROVIDER_LABEL[rec.provider] ?? rec.provider}</span>
                </p>
                <p className="mt-1 text-[14.5px] text-slate-700 dark:text-slate-300">{routing.reason}</p>
                <p className="mt-2 text-[14px] text-slate-600 dark:text-slate-300 tabular-nums">
                  About {usd(rec.est_cost_usd)} · about {seconds(rec.est_latency_ms)}
                </p>
              </div>
            ) : (
              <div className="mt-3">
                <ErrorNote>{routing.reason}</ErrorNote>
              </div>
            )}

            <CandidateTable candidates={routing.candidates} recommended={recommended} ideal={routing.ideal_model ?? ''} minQuality={routing.min_quality} />
            <p className="mt-2 text-[13px] text-slate-500 dark:text-slate-400">
              Score = {routing.weights.quality} × quality − {routing.weights.cost} × cost − {routing.weights.latency} × wait
              time. Only models with expected quality of at least {routing.min_quality.toFixed(2)} can be picked.
            </p>
          </div>

          {/* Cache offer */}
          {analysis.cache && answers.length === 0 && (
            <div className="panel p-6 border-l-4 border-l-emerald-600">
              <div className="flex items-start gap-3">
                <Zap size={20} className="text-emerald-600 shrink-0 mt-0.5" />
                <div className="min-w-0">
                  <p className="eyebrow text-emerald-700 dark:text-emerald-400">Saved answer available</p>
                  <h2 className="mt-1 text-[18px] font-bold">
                    {analysis.cache.kind === 'exact'
                      ? 'You asked this before'
                      : `A very similar prompt was answered (${Math.round(analysis.cache.similarity * 100)}% match)`}
                  </h2>
                  <p className="mt-1 body-text">
                    Answered by {analysis.cache.model_id} {ago(analysis.cache.age_minutes)}. Earlier prompt: “
                    {analysis.cache.source_prompt}”
                  </p>
                  <details className="mt-2">
                    <summary className="cursor-pointer text-[14px] font-semibold text-primary-700 dark:text-primary-400">
                      Preview
                    </summary>
                    <p className="mt-2 text-[14.5px] text-slate-600 dark:text-slate-300 whitespace-pre-wrap">
                      {analysis.cache.preview}
                      {analysis.cache.preview.length >= 300 ? '…' : ''}
                    </p>
                  </details>
                  {cacheError && (
                    <div className="mt-3">
                      <ErrorNote>{cacheError}</ErrorNote>
                    </div>
                  )}
                  <button type="button" onClick={() => void onUseCache()} disabled={cacheBusy} className="btn-secondary mt-3">
                    {cacheBusy ? <Loader2 size={16} className="animate-spin" /> : <Zap size={16} />}
                    Use saved answer (free, instant)
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right column */}
        <aside className="space-y-5 min-w-0 lg:sticky lg:top-24">
          <div className="panel p-6">
            <p className="eyebrow">Send it</p>
            {available.length === 0 ? (
              <div className="mt-3">
                <ErrorNote>No model is available right now. Check the API keys or the monthly budget.</ErrorNote>
              </div>
            ) : (
              <>
                <label className="block mt-3">
                  <span className="section-label">Model</span>
                  <select value={choice} onChange={(e) => setChoice(e.target.value)} className="input-base mt-1.5">
                    {available.map((c) => (
                      <option key={c.model_id} value={c.model_id}>
                        {c.display_name}
                        {c.model_id === recommended ? '  (recommended)' : ''}
                      </option>
                    ))}
                  </select>
                </label>
                {choice && choice !== recommended && (
                  <p className="mt-2 text-[13.5px] text-amber-800 dark:text-amber-300">
                    You changed the model. That is fine; it will be noted as your choice.
                  </p>
                )}
                <button type="button" onClick={onSend} disabled={!chosen} className="btn-primary w-full mt-4 py-3">
                  <Send size={16} /> Send to {chosen?.display_name ?? 'model'}
                </button>
              </>
            )}
            <div className="mt-3 flex flex-col gap-2">
              <Link to="/" className="btn-secondary w-full">
                <ArrowLeft size={15} /> Edit my prompt
              </Link>
              <button
                type="button"
                onClick={() => {
                  startOver();
                  navigate('/');
                }}
                className="btn-secondary w-full"
              >
                <RotateCcw size={15} /> New prompt
              </button>
            </div>
          </div>

          <div className="panel p-6">
            <p className="eyebrow">Optimise for</p>
            <p className="mt-1 text-[13.5px] text-slate-500 dark:text-slate-400">Changing this re-picks the model right away.</p>
            <div className="mt-3">
              <PreferencePicker value={settings.preference} onChange={(p) => void onPreference(p)} busy={rerouting} layout="list" />
            </div>
            {rerouteError && (
              <div className="mt-3">
                <ErrorNote>{rerouteError}</ErrorNote>
              </div>
            )}
            {available.length === 1 && (
              <div className="mt-3">
                <InfoNote>Only one model is reachable right now, so every option picks it. The scores still change.</InfoNote>
              </div>
            )}
            <p className="mt-3 text-[13.5px] text-slate-600 dark:text-slate-300">
              {PREFERENCES.find((p) => p.id === routing.preference)?.help}
            </p>
          </div>

          <WhyBox title="Why this model?">
            A {style.label.toLowerCase()}-difficulty prompt does not need the most powerful model. We pick the one with the
            best balance of expected quality, price and speed for what you chose above. If the answer is not good enough,
            you can move up to a stronger model on the next screen.
          </WhyBox>
        </aside>
      </div>
    </div>
  );
}

function CandidateTable({ candidates, recommended, ideal, minQuality }: { candidates: Candidate[]; recommended: string; ideal: string; minQuality: number }) {
  return (
    <div className="mt-5 overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
      <table className="w-full text-[14.5px]">
        <thead className="bg-slate-50 dark:bg-slate-800/60">
          <tr>
            <th className="table-head px-3 py-2.5">Model</th>
            <th className="table-head px-3 py-2.5 text-right">Expected quality</th>
            <th className="table-head px-3 py-2.5 text-right">Est. cost</th>
            <th className="table-head px-3 py-2.5 text-right">Est. time</th>
            <th className="table-head px-3 py-2.5 text-right">Score</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
          {candidates.map((c) => {
            const isRec = c.model_id === recommended;
            const isIdeal = c.model_id === ideal;
            return (
              <tr key={c.model_id} className={isRec ? 'bg-primary-50/60 dark:bg-primary-950/30' : isIdeal ? 'bg-amber-50 dark:bg-amber-950/20' : undefined}>
                <td className="px-3 py-2.5">
                  <span className="flex items-center gap-1.5 font-semibold">
                    {isRec && <Star size={14} className="text-primary-700 fill-primary-700" />}
                    {c.display_name}
                    {isIdeal && (
                      <span className="rounded-full bg-amber-200 dark:bg-amber-800 px-2 py-0.5 text-[11px] font-bold text-amber-900 dark:text-amber-100">
                        Best fit · offline
                      </span>
                    )}
                  </span>
                  <span className="block text-[12.5px] text-slate-500 dark:text-slate-400">
                    {c.available ? PROVIDER_LABEL[c.provider] ?? c.provider : shortReason(c.unavailable_reason)}
                  </span>
                </td>
                <td className="px-3 py-2.5 text-right tabular-nums">
                  <span className={c.expected_quality >= minQuality ? '' : 'text-slate-400'}>{c.expected_quality.toFixed(2)}</span>
                </td>
                <td className="px-3 py-2.5 text-right tabular-nums">{usd(c.est_cost_usd)}</td>
                <td className="px-3 py-2.5 text-right tabular-nums">{seconds(c.est_latency_ms)}</td>
                <td className="px-3 py-2.5 text-right tabular-nums font-semibold">
                  {c.available && c.score !== null ? c.score.toFixed(3) : <span className="text-slate-400 font-normal">off</span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function shortReason(reason: string): string {
  const r = reason.toLowerCase();
  if (r.includes('not running') || r.includes('ollama')) return 'Offline: local model not running';
  if (r.includes('credit') || r.includes('quota') || r.includes('billing')) return 'Offline: no credits or quota';
  if (r.includes('budget')) return 'Off: monthly budget reached';
  if (r.includes('key')) return 'Off: API key missing';
  return reason.length > 60 ? `Offline: ${reason.slice(0, 57)}…` : `Offline: ${reason}`;
}
