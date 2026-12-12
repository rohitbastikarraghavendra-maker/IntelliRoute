import { Link } from 'react-router-dom';
import { Breadcrumb, PageHeader } from '../components/ui';

const STEPS = [
  {
    num: '01',
    title: 'Ask',
    subtitle: 'Type or speak',
    text: 'Write your prompt or press the mic. Speech is turned into text by Sarvam AI, so you can check it before sending.',
  },
  {
    num: '02',
    title: 'Understand',
    subtitle: 'Language and translation',
    text: 'We detect which of 22 Indian languages (or English) you used and translate the prompt to English, because the models work best in English.',
  },
  {
    num: '03',
    title: 'Measure difficulty',
    subtitle: 'A trained classifier',
    text: 'A machine-learning model trained on hundreds of labelled prompts rates the prompt as low, medium or high difficulty in a few milliseconds.',
  },
  {
    num: '04',
    title: 'Pick the model',
    subtitle: 'Quality, cost and speed',
    text: 'Each available model gets a score from its expected quality, price and speed. The best score wins, following your “Optimise for” choice.',
  },
  {
    num: '05',
    title: 'Answer',
    subtitle: 'In your language',
    text: 'The chosen model answers, and the reply is translated back to your language. If a model fails, the next one takes over automatically.',
  },
  {
    num: '06',
    title: 'Learn',
    subtitle: 'Feedback and savings',
    text: 'Rate the answer. If it is not good enough, move up one model. Cost, tokens and ratings are tracked on the dashboard.',
  },
];

const OPTIONS = [
  ['Balanced', 'A sensible mix of quality, cost and speed. The default.'],
  ['Lowest cost', 'The cheapest model that is still good enough.'],
  ['Best quality', 'The strongest model, whatever it costs.'],
  ['Fastest', 'The quickest model that is still good enough.'],
  ['Token saver', 'A cheap model, told to keep the answer short.'],
];

export function HowItWorksPage() {
  return (
    <div className="shell py-8 w-full animate-slide-up">
      <Breadcrumb items={[{ label: 'Ask', to: '/' }, { label: 'How it works' }]} />
      <PageHeader eyebrow="Process guide" title="How it works" />
      <p className="-mt-3 mb-8 max-w-2xl body-text">
        From your question to the right model in six steps. Steps 2 to 4 take well under a second.
      </p>

      <div className="grid gap-5 md:grid-cols-3">
        {STEPS.map((s) => (
          <div key={s.num} className="panel p-6">
            <span className="text-[14px] font-bold tabular-nums text-primary-700 dark:text-primary-400">STEP {s.num}</span>
            <h2 className="mt-2 text-[20px] font-bold">{s.title}</h2>
            <p className="text-[14px] font-semibold text-slate-500 dark:text-slate-400">{s.subtitle}</p>
            <p className="mt-3 body-text">{s.text}</p>
          </div>
        ))}
      </div>

      <div className="mt-8 panel p-6">
        <p className="eyebrow">The “Optimise for” setting</p>
        <h2 className="mt-1 text-[20px] font-bold">Tell the router what matters most to you</h2>
        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {OPTIONS.map(([name, text]) => (
            <div key={name} className="rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 p-4">
              <p className="text-[15.5px] font-bold">{name}</p>
              <p className="mt-1 text-[14px] leading-relaxed text-slate-600 dark:text-slate-300">{text}</p>
            </div>
          ))}
        </div>
        <p className="mt-4 text-[14px] text-slate-500 dark:text-slate-400">
          You can change it after a prompt is analysed. The model choice updates straight away.
        </p>
      </div>

      <div className="mt-8 panel p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-[18px] font-bold">Ready to try it?</h2>
          <p className="mt-1 body-text">Ask a question, or see what has been saved so far.</p>
        </div>
        <div className="flex flex-wrap gap-3 shrink-0">
          <Link to="/dashboard" className="btn-secondary">
            Dashboard
          </Link>
          <Link to="/" className="btn-primary">
            Ask a question
          </Link>
        </div>
      </div>
    </div>
  );
}
