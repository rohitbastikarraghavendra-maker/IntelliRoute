import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Download, Plus, RefreshCw } from 'lucide-react';
import { Breadcrumb, ErrorNote, Loading, PageHeader, Stat, WhyBox } from '../components/ui';
import { api, type Analytics, type Complexity } from '../lib/api';
import { COMPLEXITY, ROUTE_REASON_LABEL, int, pct, preferenceLabel, seconds, usd, when } from '../lib/format';

const SERIES_1 = '#257DE0';
const SERIES_2 = '#F47230';
const GOOD = '#0AAC23';
const CRITICAL = '#DC3C3D';
const AXIS = '#94A3B8';
const GRID = 'rgba(148,163,184,0.25)';

const tooltipStyle = {
  contentStyle: {
    borderRadius: 10,
    border: '1px solid #E2E8F0',
    fontSize: 14,
    boxShadow: '0 8px 24px -12px rgba(15,23,42,0.3)',
  },
  labelStyle: { fontWeight: 600, color: '#0F172A' },
  itemStyle: { color: '#334155' },
};

const axisProps = { stroke: AXIS, tick: { fill: AXIS, fontSize: 13 }, tickLine: false, axisLine: { stroke: GRID } };

export function DashboardPage() {
  const [data, setData] = useState<Analytics | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = () => {
    setLoading(true);
    setError(null);
    api
      .analytics()
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false));
  };
  useEffect(load, []);

  return (
    <div className="shell-wide py-8 w-full animate-slide-up space-y-6">
      <div>
        <Breadcrumb items={[{ label: 'Ask', to: '/' }, { label: 'Dashboard' }]} />
        <PageHeader eyebrow="Usage & savings" title="Dashboard">
          <div className="flex flex-wrap gap-2.5">
            <button type="button" onClick={load} className="btn-secondary" disabled={loading}>
              <RefreshCw size={15} className={loading ? 'animate-spin' : ''} /> Refresh
            </button>
            <Link to="/" className="btn-primary">
              <Plus size={16} /> New prompt
            </Link>
          </div>
        </PageHeader>
      </div>

      {error && <ErrorNote>{error}</ErrorNote>}
      {!data && loading && <Loading label="Loading usage data…" />}
      {data && <DashboardBody data={data} />}
    </div>
  );
}

function DashboardBody({ data }: { data: Analytics }) {
  const s = data.summary;

  const cumulative = useMemo(() => {
    let ir = 0;
    let base = 0;
    return data.timeline.map((t, i) => {
      ir += t.intelliroute_usd;
      base += t.baseline_usd;
      return { n: i + 1, label: when(t.time), IntelliRoute: ir, 'GPT-4o only': base };
    });
  }, [data.timeline]);

  const complexity = (['low', 'medium', 'high'] as Complexity[]).map((c) => ({
    name: COMPLEXITY[c].label,
    value: data.by_complexity[c] ?? 0,
    fill: COMPLEXITY[c].fill,
  }));

  const models = data.by_model.filter((m) => m.calls > 0 || m.failures > 0);
  const used = data.by_model.filter((m) => m.calls > 0);

  if (s.prompts === 0) {
    return (
      <div className="panel p-8 text-center">
        <p className="text-[18px] font-semibold">No prompts yet</p>
        <p className="mt-1 body-text">Ask something on the home page and the numbers will appear here.</p>
        <Link to="/" className="btn-primary mt-4">
          Ask a question
        </Link>
      </div>
    );
  }

  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          label="Money saved"
          value={pct(s.cost_saving)}
          note={`${usd(s.total_cost_usd)} spent vs ${usd(s.baseline_cost_usd)} with GPT-4o only`}
          tone="good"
        />
        <Stat label="Prompts" value={int(s.prompts)} note={`${int(s.answered_prompts)} answered · ${int(s.model_calls)} model calls`} />
        <Stat
          label="Average answer time"
          value={seconds(s.avg_latency_ms)}
          note={`Slowest 5%: ${seconds(s.p95_latency_ms)}`}
        />
        <Stat
          label="Routing decision"
          value={seconds((s.avg_classification_ms ?? 0) + (s.avg_routing_ms ?? 0))}
          note="Average time to rate and route a prompt"
        />
        <Stat label="Tokens" value={int(s.input_tokens + s.output_tokens)} note={`${int(s.input_tokens)} in · ${int(s.output_tokens)} out`} />
        <Stat
          label="Satisfied"
          value={pct(s.satisfaction_rate)}
          note={s.rated_answers ? `${s.rated_answers} rated answers` : 'No ratings yet'}
        />
        <Stat label="Saved answers used" value={int(s.cache_hits)} note={`Cache hit rate ${pct(s.cache_hit_rate)}`} />
        <Stat
          label="Moved up a model"
          value={pct(s.escalation_rate)}
          note={`${int(s.fallbacks)} automatic fallbacks · ${int(s.failed_calls)} failed calls`}
        />
      </div>

      <BudgetMeter budget={data.budget} />

      <div className="grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <ChartCard
          eyebrow="Cost over time"
          title="Total spend: IntelliRoute vs always using GPT-4o"
          why="The gap between the two lines is the money saved by routing easy prompts to cheaper models."
        >
          {cumulative.length < 2 ? (
            <Empty>Needs at least two answered prompts.</Empty>
          ) : (
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={cumulative} margin={{ top: 10, right: 24, bottom: 4, left: 8 }}>
                <CartesianGrid stroke={GRID} vertical={false} />
                <XAxis dataKey="n" {...axisProps} label={{ value: 'Answered prompts', position: 'insideBottom', offset: -2, fill: AXIS, fontSize: 13 }} height={40} />
                <YAxis {...axisProps} tickFormatter={(v: number) => `$${v.toFixed(3)}`} width={70} />
                <Tooltip {...tooltipStyle} formatter={(v) => usd(Number(v))} labelFormatter={(n) => `After prompt ${n}`} />
                <Legend wrapperStyle={{ fontSize: 14 }} />
                <Line isAnimationActive={false} type="monotone" dataKey="GPT-4o only" stroke={SERIES_2} strokeWidth={2} dot={{ r: 4 }} activeDot={{ r: 6 }} />
                <Line isAnimationActive={false} type="monotone" dataKey="IntelliRoute" stroke={SERIES_1} strokeWidth={2} dot={{ r: 4 }} activeDot={{ r: 6 }} />
              </LineChart>
            </ResponsiveContainer>
          )}
        </ChartCard>

        <ChartCard
          eyebrow="Prompt difficulty"
          title="How hard were the answered prompts?"
          why="Most everyday prompts are easy, which is why routing saves money."
        >
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={complexity} margin={{ top: 24, right: 8, bottom: 4, left: 0 }}>
              <CartesianGrid stroke={GRID} vertical={false} />
              <XAxis dataKey="name" {...axisProps} />
              <YAxis {...axisProps} allowDecimals={false} width={36} />
              <Tooltip {...tooltipStyle} cursor={{ fill: 'rgba(148,163,184,0.12)' }} formatter={(v) => [v, 'Prompts']} />
              <Bar isAnimationActive={false} dataKey="value" radius={[4, 4, 0, 0]} maxBarSize={64}>
                {complexity.map((c) => (
                  <Cell key={c.name} fill={c.fill} />
                ))}
                <LabelList dataKey="value" position="top" fill="#64748B" fontSize={14} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <ChartCard eyebrow="Models" title="Answers per model" why="Shows how often each level of the ladder was used.">
          {models.length === 0 ? (
            <Empty>No model calls yet.</Empty>
          ) : (
            <ResponsiveContainer width="100%" height={Math.max(160, models.length * 56)}>
              <BarChart data={models} layout="vertical" margin={{ top: 4, right: 40, bottom: 4, left: 8 }}>
                <CartesianGrid stroke={GRID} horizontal={false} />
                <XAxis type="number" {...axisProps} allowDecimals={false} />
                <YAxis type="category" dataKey="model_id" {...axisProps} width={150} />
                <Tooltip {...tooltipStyle} cursor={{ fill: 'rgba(148,163,184,0.12)' }} />
                <Bar isAnimationActive={false} dataKey="calls" name="Answers" fill={SERIES_1} radius={[0, 4, 4, 0]} maxBarSize={28}>
                  <LabelList dataKey="calls" position="right" fill="#64748B" fontSize={14} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </ChartCard>

        <ChartCard eyebrow="Speed" title="Average answer time per model" why="Smaller models usually reply faster as well as cheaper.">
          {used.length === 0 ? (
            <Empty>No answers yet.</Empty>
          ) : (
            <ResponsiveContainer width="100%" height={Math.max(160, used.length * 56)}>
              <BarChart
                data={used.map((m) => ({ model: m.model_id, seconds: (m.avg_latency_ms ?? 0) / 1000 }))}
                layout="vertical"
                margin={{ top: 4, right: 48, bottom: 4, left: 8 }}
              >
                <CartesianGrid stroke={GRID} horizontal={false} />
                <XAxis type="number" {...axisProps} tickFormatter={(v: number) => `${v}s`} />
                <YAxis type="category" dataKey="model" {...axisProps} width={150} />
                <Tooltip {...tooltipStyle} cursor={{ fill: 'rgba(148,163,184,0.12)' }} formatter={(v) => [`${Number(v).toFixed(1)} s`, 'Average']} />
                <Bar isAnimationActive={false} dataKey="seconds" fill={SERIES_1} radius={[0, 4, 4, 0]} maxBarSize={28}>
                  <LabelList dataKey="seconds" position="right" fill="#64748B" fontSize={14} formatter={(v) => `${Number(v).toFixed(1)}s`} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </ChartCard>

        <ChartCard eyebrow="Tokens" title="Tokens used per model" why="Tokens are what you pay for. Token saver mode keeps answers short.">
          {used.length === 0 ? (
            <Empty>No answers yet.</Empty>
          ) : (
            <ResponsiveContainer width="100%" height={Math.max(180, used.length * 60)}>
              <BarChart
                data={used.map((m) => ({ model: m.model_id, Input: m.input_tokens, Output: m.output_tokens }))}
                layout="vertical"
                margin={{ top: 4, right: 24, bottom: 4, left: 8 }}
              >
                <CartesianGrid stroke={GRID} horizontal={false} />
                <XAxis type="number" {...axisProps} />
                <YAxis type="category" dataKey="model" {...axisProps} width={150} />
                <Tooltip {...tooltipStyle} cursor={{ fill: 'rgba(148,163,184,0.12)' }} />
                <Legend wrapperStyle={{ fontSize: 14 }} />
                <Bar isAnimationActive={false} dataKey="Input" stackId="t" fill={SERIES_1} maxBarSize={28} stroke="#fff" strokeWidth={2} />
                <Bar isAnimationActive={false} dataKey="Output" stackId="t" fill={SERIES_2} radius={[0, 4, 4, 0]} maxBarSize={28} stroke="#fff" strokeWidth={2} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </ChartCard>

        <ChartCard eyebrow="Feedback" title="Ratings per model" why="Low satisfaction for a model means it is being given prompts that are too hard for it.">
          {used.every((m) => m.satisfied + m.not_satisfied === 0) ? (
            <Empty>No answers have been rated yet.</Empty>
          ) : (
            <ResponsiveContainer width="100%" height={Math.max(180, used.length * 60)}>
              <BarChart
                data={used.map((m) => ({ model: m.model_id, '✓ Satisfied': m.satisfied, '✗ Not satisfied': m.not_satisfied }))}
                layout="vertical"
                margin={{ top: 4, right: 24, bottom: 4, left: 8 }}
              >
                <CartesianGrid stroke={GRID} horizontal={false} />
                <XAxis type="number" {...axisProps} allowDecimals={false} />
                <YAxis type="category" dataKey="model" {...axisProps} width={150} />
                <Tooltip {...tooltipStyle} cursor={{ fill: 'rgba(148,163,184,0.12)' }} />
                <Legend wrapperStyle={{ fontSize: 14 }} />
                <Bar isAnimationActive={false} dataKey="✓ Satisfied" stackId="f" fill={GOOD} maxBarSize={28} stroke="#fff" strokeWidth={2} />
                <Bar isAnimationActive={false} dataKey="✗ Not satisfied" stackId="f" fill={CRITICAL} radius={[0, 4, 4, 0]} maxBarSize={28} stroke="#fff" strokeWidth={2} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </ChartCard>
      </div>

      <RequestTable data={data} />

      <WhyBox title="What the numbers mean">
        “Money saved” compares what you actually paid with what the same answers would have cost on GPT-4o. Prices come from
        each provider’s published per-token rates.
      </WhyBox>
    </>
  );
}

function BudgetMeter({ budget }: { budget: Analytics['budget'] }) {
  if (!budget || !budget.limit_usd) return null;
  const frac = Math.min(budget.fraction, 1);
  const color = budget.status === 'exceeded' ? CRITICAL : budget.status === 'warning' ? '#FBB315' : SERIES_1;
  return (
    <div className="panel p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="section-label">Monthly budget</p>
        <p className="text-[15px] tabular-nums">
          <b>{usd(budget.spent_usd)}</b> of ${budget.limit_usd.toFixed(2)} ({pct(budget.fraction)})
        </p>
      </div>
      <div className="mt-2 h-3 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
        <div className="h-full rounded-full" style={{ width: `${Math.max(frac * 100, 0.8)}%`, background: color }} />
      </div>
      {budget.status === 'exceeded' && (
        <p className="mt-2 text-[14px] text-red-700 dark:text-red-300">⛔ Budget reached: paid models are switched off until next month.</p>
      )}
      {budget.status === 'warning' && (
        <p className="mt-2 text-[14px] text-amber-800 dark:text-amber-300">⚠ Over {pct(budget.alert_fraction)} of this month’s budget is used.</p>
      )}
    </div>
  );
}

function ChartCard({ eyebrow, title, why, children }: { eyebrow: string; title: string; why: string; children: ReactNode }) {
  return (
    <section className="panel p-6 min-w-0">
      <p className="eyebrow">{eyebrow}</p>
      <h2 className="mt-1 text-[19px] font-bold">{title}</h2>
      <p className="mt-1 text-[14px] text-slate-500 dark:text-slate-400">{why}</p>
      <div className="mt-4">{children}</div>
    </section>
  );
}

function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="h-[160px] rounded-lg border border-dashed border-slate-200 dark:border-slate-700 flex items-center justify-center text-[14.5px] text-slate-500">
      {children}
    </div>
  );
}

function RequestTable({ data }: { data: Analytics }) {
  const rows = data.requests;

  const download = () => {
    const cols = ['created_at', 'prompt_id', 'attempt_no', 'model_id', 'route_reason', 'status', 'complexity', 'preference',
      'input_tokens', 'output_tokens', 'cost_usd', 'baseline_cost_usd', 'latency_ms', 'feedback', 'language_code',
      'input_mode', 'original_text'] as const;
    const esc = (v: unknown) => {
      const s = v === null || v === undefined ? '' : String(v);
      return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const csv = [cols.join(','), ...rows.map((r) => cols.map((c) => esc(r[c])).join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = 'intelliroute_requests.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="panel overflow-hidden">
      <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="eyebrow">Every request</p>
          <p className="text-[14px] text-slate-500 dark:text-slate-400">{rows.length} model calls, newest first</p>
        </div>
        <button type="button" onClick={download} className="btn-secondary" disabled={rows.length === 0}>
          <Download size={15} /> Download CSV
        </button>
      </div>
      <div className="overflow-x-auto max-h-[460px]">
        <table className="w-full text-[14.5px]">
          <thead className="bg-slate-50 dark:bg-slate-800/60 sticky top-0">
            <tr>
              {['When', 'Prompt', 'Difficulty', 'Model', 'Why this model', 'Tokens', 'Cost', 'Time', 'Rating'].map((h) => (
                <th key={h} className="table-head px-3 py-2.5 whitespace-nowrap">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
            {[...rows].reverse().map((r) => (
              <tr key={r.response_id} className={r.status !== 'ok' ? 'text-slate-400' : undefined}>
                <td className="px-3 py-2.5 whitespace-nowrap tabular-nums">{when(r.created_at)}</td>
                <td className="px-3 py-2.5 max-w-[280px] truncate" title={r.original_text}>
                  {r.original_text}
                </td>
                <td className="px-3 py-2.5">{COMPLEXITY[r.complexity]?.label ?? r.complexity}</td>
                <td className="px-3 py-2.5 whitespace-nowrap">{r.model_id}</td>
                <td className="px-3 py-2.5 whitespace-nowrap">
                  {r.status !== 'ok' ? 'Failed' : (ROUTE_REASON_LABEL[r.route_reason] ?? r.route_reason)}
                  <span className="block text-[12.5px] text-slate-400">{preferenceLabel(r.preference)}</span>
                </td>
                <td className="px-3 py-2.5 tabular-nums whitespace-nowrap">
                  {r.status === 'ok' ? `${int(r.input_tokens)} / ${int(r.output_tokens)}` : '-'}
                </td>
                <td className="px-3 py-2.5 tabular-nums">{r.status === 'ok' ? usd(r.cost_usd) : '-'}</td>
                <td className="px-3 py-2.5 tabular-nums whitespace-nowrap">{r.status === 'ok' ? seconds(r.latency_ms) : '-'}</td>
                <td className="px-3 py-2.5">
                  {r.feedback === 'satisfied' ? '✓ Good' : r.feedback === 'not_satisfied' ? '✗ Not good' : '-'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
