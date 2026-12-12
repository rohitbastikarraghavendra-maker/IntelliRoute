import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import {
  api,
  type Analysis,
  type Answer,
  type CacheHit,
  type FeedbackResult,
  type Language,
  type Preference,
} from '../lib/api';

interface Settings {
  preference: Preference;
  inputLanguage: string; // 'auto' or a language code
  outputLanguage: string; // 'same' or a language code
}

interface SessionState {
  settings: Settings;
  setSettings: (patch: Partial<Settings>) => void;
  languages: Language[];
  languageName: (code: string) => string;

  draft: string;
  setDraft: (text: string) => void;
  draftFromVoice: boolean;
  setDraftFromVoice: (v: boolean) => void;

  analysis: Analysis | null;
  answers: Answer[];
  feedback: Record<number, FeedbackResult>;
  responseLanguage: string;

  analyze: () => Promise<void>;
  changePreference: (p: Preference) => Promise<void>;
  /** Display name of the model currently being asked, while an answer is on its way. */
  pending: string | null;
  sendError: string | null;
  clearSendError: () => void;
  send: (modelId: string, modelName: string, routeReason?: string) => Promise<Answer | null>;
  useCachedAnswer: (hit: CacheHit) => Promise<Answer>;
  giveFeedback: (responseId: number, satisfied: boolean, comment: string) => Promise<FeedbackResult>;
  startOver: () => void;
}

const SessionContext = createContext<SessionState | null>(null);

const SETTINGS_KEY = 'ir_settings';
const SESSION_KEY = 'ir_session';
const DEFAULT_SETTINGS: Settings = { preference: 'balanced', inputLanguage: 'auto', outputLanguage: 'same' };

function load<T>(storage: Storage, key: string, fallback: T): T {
  try {
    const raw = storage.getItem(key);
    return raw ? { ...fallback, ...JSON.parse(raw) } : fallback;
  } catch {
    return fallback;
  }
}

interface Saved {
  draft: string;
  draftFromVoice: boolean;
  analysis: Analysis | null;
  answers: Answer[];
  feedback: Record<number, FeedbackResult>;
}

const EMPTY: Saved = { draft: '', draftFromVoice: false, analysis: null, answers: [], feedback: {} };

export function SessionProvider({ children }: { children: ReactNode }) {
  const [settings, setSettingsState] = useState<Settings>(() => load(localStorage, SETTINGS_KEY, DEFAULT_SETTINGS));
  const [saved, setSaved] = useState<Saved>(() => load(sessionStorage, SESSION_KEY, EMPTY));
  const [pending, setPending] = useState<string | null>(null);
  const [sendError, setSendError] = useState<string | null>(null);
  const [languages, setLanguages] = useState<Language[]>([{ code: 'en-IN', name: 'English' }]);

  useEffect(() => {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  }, [settings]);
  useEffect(() => {
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(saved));
  }, [saved]);
  useEffect(() => {
    api
      .languages()
      .then((r) => setLanguages(r.languages))
      .catch(() => undefined);
  }, []);

  const setSettings = useCallback((patch: Partial<Settings>) => setSettingsState((s) => ({ ...s, ...patch })), []);
  const languageName = useCallback(
    (code: string) => languages.find((l) => l.code === code)?.name ?? code,
    [languages],
  );

  const { analysis } = saved;
  const responseLanguage =
    settings.outputLanguage === 'same' ? (analysis?.language.code ?? 'en-IN') : settings.outputLanguage;

  const analyze = useCallback(async () => {
    const result = await api.analyze(
      saved.draft,
      settings.inputLanguage,
      settings.preference,
      saved.draftFromVoice ? 'voice' : 'text',
    );
    setSaved((s) => ({ ...s, analysis: result, answers: [], feedback: {} }));
    setSendError(null);
  }, [saved.draft, saved.draftFromVoice, settings.inputLanguage, settings.preference]);

  const changePreference = useCallback(
    async (p: Preference) => {
      setSettings({ preference: p });
      if (!analysis) return;
      const { routing } = await api.reroute(analysis.prompt_id, p);
      setSaved((s) => (s.analysis ? { ...s, analysis: { ...s.analysis, routing } } : s));
    },
    [analysis, setSettings],
  );

  const send = useCallback(
    async (modelId: string, modelName: string, routeReason?: string) => {
      if (!analysis) throw new Error('Analyse a prompt first.');
      setPending(modelName);
      setSendError(null);
      try {
        const answer = await api.generate(analysis.prompt_id, modelId, responseLanguage, routeReason);
        setSaved((s) => ({ ...s, answers: [...s.answers, answer] }));
        return answer;
      } catch (e) {
        setSendError(e instanceof Error ? e.message : String(e));
        return null;
      } finally {
        setPending(null);
      }
    },
    [analysis, responseLanguage],
  );

  const useCachedAnswer = useCallback(
    async (hit: CacheHit) => {
      if (!analysis) throw new Error('Analyse a prompt first.');
      const answer = await api.useCache(analysis.prompt_id, hit, responseLanguage);
      setSaved((s) => ({ ...s, answers: [...s.answers, answer] }));
      return answer;
    },
    [analysis, responseLanguage],
  );

  const giveFeedback = useCallback(async (responseId: number, satisfied: boolean, comment: string) => {
    const result = await api.feedback(responseId, satisfied, comment);
    setSaved((s) => ({ ...s, feedback: { ...s.feedback, [responseId]: result } }));
    return result;
  }, []);

  const value = useMemo<SessionState>(
    () => ({
      settings,
      setSettings,
      languages,
      languageName,
      draft: saved.draft,
      setDraft: (text) => setSaved((s) => ({ ...s, draft: text })),
      draftFromVoice: saved.draftFromVoice,
      setDraftFromVoice: (v) => setSaved((s) => ({ ...s, draftFromVoice: v })),
      analysis,
      answers: saved.answers,
      feedback: saved.feedback,
      responseLanguage,
      pending,
      sendError,
      clearSendError: () => setSendError(null),
      analyze,
      changePreference,
      send,
      useCachedAnswer,
      giveFeedback,
      startOver: () => {
        setSaved(EMPTY);
        setSendError(null);
      },
    }),
    [settings, setSettings, languages, languageName, saved, analysis, responseLanguage, pending, sendError, analyze,
      changePreference,
      send, useCachedAnswer, giveFeedback],
  );

  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

export function useSession(): SessionState {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error('useSession must be used inside SessionProvider');
  return ctx;
}
