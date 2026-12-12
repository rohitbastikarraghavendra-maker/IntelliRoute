import { useEffect, useState, type ReactNode } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Moon, Sun } from 'lucide-react';

const NAV = [
  { label: 'Ask', to: '/', active: (p: string) => p === '/' || p.startsWith('/analysis') || p.startsWith('/answer') },
  { label: 'Dashboard', to: '/dashboard', active: (p: string) => p.startsWith('/dashboard') },
  { label: 'History', to: '/history', active: (p: string) => p.startsWith('/history') },
  { label: 'How it works', to: '/how-it-works', active: (p: string) => p.startsWith('/how-it-works') },
];

export function Layout({ children }: { children: ReactNode }) {
  const { pathname } = useLocation();
  const [dark, setDark] = useState(() => document.documentElement.classList.contains('dark'));

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    localStorage.setItem('ir_theme', dark ? 'dark' : 'light');
  }, [dark]);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [pathname]);

  const navLink = (item: (typeof NAV)[number], compact = false) => {
    const active = item.active(pathname);
    const size = compact ? 'text-[14px] whitespace-nowrap' : 'text-[15px]';
    return (
      <Link
        key={item.to}
        to={item.to}
        className={
          active
            ? `px-3 py-1.5 rounded-lg ${size} bg-slate-100 text-slate-900 font-semibold dark:bg-slate-800 dark:text-slate-100`
            : `px-3 py-1.5 rounded-lg ${size} font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-50 dark:text-slate-300 dark:hover:text-slate-100 dark:hover:bg-slate-800/60 transition-colors`
        }
      >
        {item.label}
      </Link>
    );
  };

  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-40 bg-white dark:bg-slate-900 border-b border-slate-200 dark:border-slate-800">
        <div className="h-1 w-full bg-primary-800" aria-hidden="true" />
        <div className="shell-wide h-16 flex items-center justify-between gap-4">
          <Link to="/" className="flex flex-col leading-none group">
            <span className="text-[20px] font-bold tracking-tight text-primary-800 dark:text-primary-300 group-hover:text-primary-700">
              IntelliRoute
            </span>
            <span className="text-[12px] font-medium text-slate-500 dark:text-slate-400 mt-1">
              Smart model routing for AI answers
            </span>
          </Link>

          <nav aria-label="Primary" className="hidden md:flex items-center gap-1">
            {NAV.map((item) => navLink(item))}
          </nav>

          <button
            type="button"
            onClick={() => setDark((d) => !d)}
            aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
            title={dark ? 'Light mode' : 'Dark mode'}
            className="w-9 h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300 flex items-center justify-center transition-colors"
          >
            {dark ? <Sun size={16} /> : <Moon size={16} />}
          </button>
        </div>
        <nav aria-label="Mobile" className="md:hidden border-t border-slate-200 dark:border-slate-800 overflow-x-auto">
          <div className="shell-wide flex items-center gap-1 py-2">{NAV.map((item) => navLink(item, true))}</div>
        </nav>
      </header>

      <main className="flex-1 flex flex-col">{children}</main>

      <footer className="mt-auto border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
        <div className="shell-wide py-5 flex flex-col sm:flex-row items-center justify-between gap-2 text-[13px] text-slate-500 dark:text-slate-400">
          <span>IntelliRoute · Quality-aware LLM routing for cost-optimised AI inference</span>
          <span>RNSIT · CSE (AI &amp; ML) · Mini Project</span>
        </div>
      </footer>
    </div>
  );
}
