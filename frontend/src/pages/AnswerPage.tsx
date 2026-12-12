import { useEffect, useRef, useState } from 'react';
import { Link, Navigate, useNavigate } from 'react-router-dom';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { ArrowLeft, ArrowUpCircle, Check, Copy, Loader2, RotateCcw, ThumbsDown, ThumbsUp, Zap } from 'lucide-react';
import { Breadcrumb, ErrorNote, InfoNote, WarnNote, WhyBox } from '../components/ui';
import { useSession } from '../context/SessionContext';
import type { Answer } from '../lib/api';
import { COMPLEXITY, PROVIDER_LABEL, ROUTE_REASON_LABEL, int, pct, seconds, usd } from '../lib/format';

export function AnswerPage() {
  const navigate = useNavigate();
  const { analysis, answers, pending, sendError, clearSendError, startOver, languageName, responseLanguage } = useSession();
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (pending && answers.length > 0) bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [pending, answers.length]);

  if (!analysis) return <Navigate to="/" replace />;
  if (!pending && answers.length === 0 && !sendError) return <Navigate to="/analysis" replace />;

  const style = COMPLEXITY[analysis.complexity.label];

  return (
    <div className="shell py-8 w-full animate-slide-up">
      <Breadcrumb items={[{ label: 'Ask', to: '/' }, { label: 'Analysis', to: '/analysis' }, { label: 'Answer' }]} />

      <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
        <button type="button" onClick={() => navigate('/analysis')} className="btn-secondary">
          <ArrowLeft size={16} /> Back to analysis
        </button>
        <button
          type="button"
          onClick={() => {
            startOver();
            navigate('/');
          }}
          className="btn-primary"
        >
          <RotateCcw size={16} /> Ask something new
        </button>
      </div>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)] items-start">
        <div className="space-y-5 min-w-0">
          {answers.map((a, i) => (
            <AnswerCard key={a.response_id} answer={a} latest={i === answers.length - 1 && !pending} />
          ))}

          {pending && (
            <div className="panel p-6 flex items-center gap-3">
              <Loader2 size={20} className="animate-spin text-primary-700" />
              <div>
                <p className="text-[16px] font-semibold">Asking {pending}…</p>
                <p className="text-[14px] text-slate-500 dark:text-slate-400">
                  Bigger answers can take 10–20 seconds{responseLanguage !== 'en-IN' ? ', plus translation' : ''}.
                </p>
              </div>
            </div>
          )}

          {sendError && (
            <div className="space-y-3">
              <ErrorNote>{sendError}</ErrorNote>
              <div className="flex gap-2">
                <Link to="/analysis" onClick={clearSendError} className="btn-secondary">
                  <ArrowLeft size={15} /> Pick another model
                </Link>
              </div>
            </div>
          )}
          <div ref={bottom} />
        </div>

        <aside className="space-y-5 min-w-0 lg:sticky lg:top-24">
          <div className="panel p-6">
            <p className="eyebrow">Your prompt</p>
            <p className="mt-2 text-[15.5px] leading-relaxed break-words line-clamp-6">{analysis.original_text}</p>
            <div className="mt-3 flex flex-wrap gap-2">
              <span className="chip" style={{ background: style.fill, color: style.text, borderColor: style.fill }}>
                {style.label} difficulty
              </span>
              <span className="chip bg-slate-100 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300">
                Answer in {languageName(responseLanguage)}
              </span>
            </div>
          </div>
          <WhyBox title="Why we ask for feedback">
            Your rating tells us if the cheaper model was good enough. If it was not, one click sends the same prompt to the
            next stronger model, so you only pay more when it is really needed.
          </WhyBox>
        </aside>
      </div>
    </div>
  );
}

function AnswerCard({ answer: a, latest }: { answer: Answer; latest: boolean }) {
  const [copied, setCopied] = useState(false);
  const cached = a.route_reason === 'cache';
  const u = a.usage;
  const saving = !cached && u.baseline_cost_usd > 0 ? 1 - u.cost_usd / u.baseline_cost_usd : null;
  const shown = a.translated_text ?? a.text;

  const copy = async () => {
    await navigator.clipboard.writeText(shown);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  };

  return (
    <article className="panel overflow-hidden">
      <header className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <p className="section-label">
            Answer {a.attempt_no} · {ROUTE_REASON_LABEL[a.route_reason] ?? a.route_reason}
          </p>
          <h2 className="mt-0.5 text-[20px] font-bold flex items-center gap-2">
            {cached && <Zap size={18} className="text-emerald-600" />}
            {a.model.display_name}
            <span className="text-[14px] font-medium text-slate-500">{PROVIDER_LABEL[a.model.provider] ?? a.model.provider}</span>
          </h2>
        </div>
        <button type="button" onClick={() => void copy()} className="btn-secondary px-3 py-1.5 text-[14px]">
          {copied ? <Check size={15} /> : <Copy size={15} />} {copied ? 'Copied' : 'Copy'}
        </button>
      </header>

      <div className="px-6 py-5 space-y-3">
        {a.failed_attempts.map((f) => (
          <WarnNote key={f.model_id}>
            {f.display_name} could not answer, so we switched automatically. ({f.error.slice(0, 140)})
          </WarnNote>
        ))}
        {a.warnings.map((w) => (
          <WarnNote key={w}>{w}</WarnNote>
        ))}

        <div className="answer-md">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{shown}</ReactMarkdown>
        </div>
        {a.translated_text && (
          <details className="pt-2">
            <summary className="cursor-pointer text-[14px] font-semibold text-primary-700 dark:text-primary-400">
              Show the original English answer
            </summary>
            <div className="answer-md mt-3">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{a.text}</ReactMarkdown>
            </div>
          </details>
        )}
        {(a.finish_reason === 'length' || a.finish_reason === 'MAX_TOKENS') && (
          <InfoNote>This answer hit the length limit and may be cut off.</InfoNote>
        )}
      </div>

      <div className="px-6 py-4 bg-slate-50 dark:bg-slate-800/40 border-t border-slate-200 dark:border-slate-800 grid grid-cols-2 sm:grid-cols-5 gap-4">
        <Figure label="Tokens in / out" value={cached ? '0 / 0' : `${int(u.input_tokens)} / ${int(u.output_tokens)}`} />
        <Figure label="Cost" value={usd(u.cost_usd)} />
        <Figure label="Time" value={seconds(u.latency_ms)} />
        <Figure label="GPT-4o would cost" value={usd(u.baseline_cost_usd)} />
        <Figure label="Saved" value={cached ? '100%' : pct(saving)} good />
      </div>

      {latest && <FeedbackBlock answer={a} />}
    </article>
  );
}

function Figure({ label, value, good }: { label: string; value: string; good?: boolean }) {
  return (
    <div>
      <p className="text-[12px] font-semibold uppercase tracking-[0.08em] text-slate-500 dark:text-slate-400">{label}</p>
      <p className={`mt-0.5 text-[17px] font-bold tabular-nums ${good ? 'text-emerald-700 dark:text-emerald-400' : ''}`}>{value}</p>
    </div>
  );
}

function FeedbackBlock({ answer }: { answer: Answer }) {
  const { feedback, giveFeedback, send } = useSession();
  const result = feedback[answer.response_id];
  const [comment, setComment] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pick, setPick] = useState('');

  const rate = async (satisfied: boolean) => {
    setBusy(true);
    setError(null);
    try {
      const r = await giveFeedback(answer.response_id, satisfied, comment);
      setPick(r.alternatives[0]?.id ?? '');
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="px-6 py-5 border-t border-slate-200 dark:border-slate-800">
      {!result ? (
        <>
          <p className="text-[16px] font-semibold">Was this answer good enough?</p>
          <input
            value={comment}
            onChange={(e) => setComment(e.target.value)}
            placeholder="Optional comment"
            className="input-base mt-3"
            maxLength={2000}
          />
          <div className="mt-3 flex flex-wrap gap-2">
            <button type="button" disabled={busy} onClick={() => void rate(true)} className="btn-secondary">
              <ThumbsUp size={16} className="text-emerald-600" /> Yes, satisfied
            </button>
            <button type="button" disabled={busy} onClick={() => void rate(false)} className="btn-secondary">
              <ThumbsDown size={16} className="text-red-600" /> Not satisfied
            </button>
          </div>
        </>
      ) : result.feedback === 'satisfied' ? (
        <p className="text-[15.5px] font-semibold text-emerald-700 dark:text-emerald-400 flex items-center gap-2">
          <Check size={18} /> Thanks! Marked as satisfied.
        </p>
      ) : (
        <div className="space-y-3">
          <p className="text-[16px] font-semibold">Sorry it missed. What next?</p>
          {result.next_model ? (
            <button
              type="button"
              onClick={() => void send(result.next_model!.id, result.next_model!.display_name, 'escalation')}
              className="btn-primary"
            >
              <ArrowUpCircle size={17} /> Try the next stronger model: {result.next_model.display_name}
            </button>
          ) : (
            <InfoNote>This was already the strongest model available for this prompt.</InfoNote>
          )}
          {result.alternatives.length > 0 && (
            <div className="flex flex-wrap items-end gap-2">
              <label className="block min-w-[220px] flex-1">
                <span className="section-label">Or pick a model yourself</span>
                <select value={pick} onChange={(e) => setPick(e.target.value)} className="input-base mt-1.5">
                  {result.alternatives.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.display_name}
                    </option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                disabled={!pick}
                onClick={() => {
                  const m = result.alternatives.find((x) => x.id === pick);
                  if (m) void send(m.id, m.display_name, 'user_choice');
                }}
                className="btn-secondary"
              >
                Send to this model
              </button>
            </div>
          )}
        </div>
      )}
      {error && (
        <div className="mt-3">
          <ErrorNote>{error}</ErrorNote>
        </div>
      )}
    </div>
  );
}
