import { useEffect, useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { ChevronDown, Mic, Search, CornerDownLeft } from 'lucide-react';
import { Breadcrumb, ErrorNote, Loading, PageHeader, WhyBox } from '../components/ui';
import { api, type HistoryItem } from '../lib/api';
import { useSession } from '../context/SessionContext';
import { COMPLEXITY, ROUTE_REASON_LABEL, int, preferenceLabel, seconds, usd, when } from '../lib/format';

export function HistoryPage() {
  const [q, setQ] = useState('');
  const [complexity, setComplexity] = useState('');
  const [feedback, setFeedback] = useState('');
  const [results, setResults] = useState<HistoryItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const search = (query = q) => {
    setLoading(true);
    setError(null);
    api
      .history({ q: query, complexity, feedback, limit: 100 })
      .then((r) => setResults(r.results))
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    search();
  }, [complexity, feedback]);

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    search();
  };

  return (
    <div className="shell py-8 w-full animate-slide-up">
      <Breadcrumb items={[{ label: 'Ask', to: '/' }, { label: 'History' }]} />
      <PageHeader eyebrow="Search past prompts" title="History" />

      <div className="grid gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)] items-start">
        <div className="space-y-4 min-w-0">
          <form onSubmit={onSubmit} className="panel p-4 flex flex-wrap gap-3 items-end">
            <label className="flex-1 min-w-[220px]">
              <span className="section-label">Search</span>
              <span className="relative block mt-1.5">
                <Search size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
                <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. TCP, recipe, Python" className="input-base pl-9" />
              </span>
            </label>
            <label className="w-[150px]">
              <span className="section-label">Difficulty</span>
              <select value={complexity} onChange={(e) => setComplexity(e.target.value)} className="input-base mt-1.5">
                <option value="">Any</option>
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high">High</option>
              </select>
            </label>
            <label className="w-[170px]">
              <span className="section-label">Rating</span>
              <select value={feedback} onChange={(e) => setFeedback(e.target.value)} className="input-base mt-1.5">
                <option value="">Any</option>
                <option value="satisfied">Satisfied</option>
                <option value="not_satisfied">Not satisfied</option>
              </select>
            </label>
            <button type="submit" className="btn-primary">
              Search
            </button>
          </form>

          {error && <ErrorNote>{error}</ErrorNote>}
          {loading && !results && <Loading label="Searching…" />}
          {results && (
            <p className="text-[14px] text-slate-500 dark:text-slate-400">
              {results.length} {results.length === 1 ? 'prompt' : 'prompts'} found
            </p>
          )}
          {results?.length === 0 && (
            <div className="panel p-6 body-text">Nothing matches. Try a different word or clear the filters.</div>
          )}
          {results?.map((item) => <HistoryCard key={item.id} item={item} />)}
        </div>

        <aside className="space-y-5 min-w-0 lg:sticky lg:top-24">
          <WhyBox title="Why keep history?">
            Every prompt, the model it went to, its cost and your rating are saved. Repeated or very similar questions can then
            be answered from this saved history for free, instead of paying a model again.
          </WhyBox>
        </aside>
      </div>
    </div>
  );
}

function HistoryCard({ item }: { item: HistoryItem }) {
  const navigate = useNavigate();
  const { setDraft, setDraftFromVoice } = useSession();
  const [open, setOpen] = useState(false);
  const style = COMPLEXITY[item.complexity];
  const ok = item.responses.filter((r) => r.status === 'ok');
  const cost = ok.reduce((sum, r) => sum + (r.cost_usd ?? 0), 0);
  const rating = ok.find((r) => r.feedback)?.feedback;

  return (
    <div className="panel overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="w-full text-left px-5 py-4 hover:bg-slate-50 dark:hover:bg-slate-800/50 transition-colors flex items-start justify-between gap-4"
      >
        <div className="min-w-0 space-y-1.5">
          <div className="flex flex-wrap items-center gap-2 text-[13px] text-slate-500 dark:text-slate-400">
            <span className="tabular-nums">{when(item.created_at)}</span>
            <span className="chip" style={{ background: style.fill, color: style.text, borderColor: style.fill }}>
              {style.label}
            </span>
            {item.input_mode === 'voice' && (
              <span className="inline-flex items-center gap-1">
                <Mic size={13} /> spoken
              </span>
            )}
            <span>{preferenceLabel(item.preference)}</span>
            {rating && <span>{rating === 'satisfied' ? '✓ Good' : '✗ Not good'}</span>}
          </div>
          <p className="text-[16px] font-semibold break-words line-clamp-2">{item.original_text}</p>
          <p className="text-[13.5px] text-slate-500 dark:text-slate-400">
            {ok.length ? `${ok.length} answer${ok.length > 1 ? 's' : ''} · ${usd(cost)}` : 'Not sent to a model'}
            {item.recommended_model ? ` · recommended ${item.recommended_model}` : ''}
          </p>
        </div>
        <ChevronDown size={18} className={`shrink-0 mt-1 text-slate-400 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>

      {open && (
        <div className="px-5 pb-5 pt-1 border-t border-slate-200 dark:border-slate-800 space-y-4">
          {item.english_text !== item.original_text && (
            <p className="text-[14px] text-slate-600 dark:text-slate-300">
              <span className="section-label mr-2">In English</span>
              {item.english_text}
            </p>
          )}
          {ok.map((r) => (
            <div key={r.id} className="rounded-lg border border-slate-200 dark:border-slate-800 p-4">
              <p className="text-[13.5px] text-slate-500 dark:text-slate-400">
                <b className="text-slate-800 dark:text-slate-200">{r.model_id}</b> · {ROUTE_REASON_LABEL[r.route_reason] ?? r.route_reason} ·{' '}
                {int(r.input_tokens)} / {int(r.output_tokens)} tokens · {usd(r.cost_usd)} · {seconds(r.latency_ms)}
              </p>
              <div className="answer-md mt-2 max-h-[360px] overflow-y-auto">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{r.translated_text ?? r.response_text ?? ''}</ReactMarkdown>
              </div>
            </div>
          ))}
          <button
            type="button"
            onClick={() => {
              setDraft(item.original_text);
              setDraftFromVoice(false);
              navigate('/');
            }}
            className="btn-secondary"
          >
            <CornerDownLeft size={15} /> Ask this again
          </button>
        </div>
      )}
    </div>
  );
}
