import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { Loader2, Mic, Square, X } from 'lucide-react';
import { api } from '../lib/api';
import { MAX_RECORDING_SECONDS, startRecording, type Recording } from '../lib/recorder';
import { useSession } from '../context/SessionContext';

const MAX_CHARS = 4000;

type MicState = 'idle' | 'recording' | 'transcribing';

/** Prompt textarea with a mic button inside it: speech is transcribed into the box for editing. */
export function PromptBox({ onSubmit, disabled }: { onSubmit: () => void; disabled?: boolean }) {
  const { draft, setDraft, setDraftFromVoice, settings } = useSession();
  const [mic, setMic] = useState<MicState>('idle');
  const [elapsed, setElapsed] = useState(0);
  const [micError, setMicError] = useState<string | null>(null);
  const [heard, setHeard] = useState<string | null>(null);
  const recording = useRef<Recording | null>(null);

  useEffect(() => {
    if (mic !== 'recording') return;
    const started = Date.now();
    const timer = window.setInterval(() => {
      const s = Math.floor((Date.now() - started) / 1000);
      setElapsed(s);
      if (s >= MAX_RECORDING_SECONDS) void stop();
    }, 250);
    return () => window.clearInterval(timer);
  }, [mic]);

  useEffect(
    () => () => {
      recording.current?.cancel();
    },
    [],
  );

  const start = async () => {
    setMicError(null);
    setHeard(null);
    try {
      recording.current = await startRecording();
      setElapsed(0);
      setMic('recording');
    } catch (e) {
      setMicError(e instanceof Error ? e.message : String(e));
    }
  };

  const stop = async () => {
    const rec = recording.current;
    if (!rec) return;
    recording.current = null;
    setMic('transcribing');
    try {
      const audio = await rec.stop();
      const lang = settings.inputLanguage === 'auto' ? 'unknown' : settings.inputLanguage;
      const result = await api.transcribe(audio, lang);
      const next = draft.trim() ? `${draft.trimEnd()} ${result.transcript}` : result.transcript;
      setDraft(next.slice(0, MAX_CHARS));
      setDraftFromVoice(true);
      setHeard(result.language_name);
    } catch (e) {
      setMicError(e instanceof Error ? e.message : String(e));
    } finally {
      setMic('idle');
    }
  };

  const cancel = () => {
    recording.current?.cancel();
    recording.current = null;
    setMic('idle');
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      onSubmit();
    }
  };

  return (
    <div>
      <label htmlFor="prompt-input" className="sr-only">
        Your prompt
      </label>
      <div className="relative">
        <textarea
          id="prompt-input"
          rows={5}
          maxLength={MAX_CHARS}
          value={draft}
          disabled={disabled || mic !== 'idle'}
          onChange={(e) => {
            setDraft(e.target.value);
            if (!e.target.value.trim()) setDraftFromVoice(false);
          }}
          onKeyDown={onKeyDown}
          placeholder="Ask anything, in English or any of 22 Indian languages. For example: ಬೆಂಗಳೂರಿನ ಇತಿಹಾಸವನ್ನು ವಿವರಿಸಿ"
          className="input-base resize-y min-h-[150px] pr-16 pb-12 leading-relaxed disabled:opacity-70"
        />

        <div className="absolute right-2.5 bottom-2.5 flex items-center gap-2">
          {mic === 'recording' && (
            <>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-red-50 dark:bg-red-950/60 border border-red-200 dark:border-red-900 px-2.5 py-1 text-[13px] font-semibold text-red-700 dark:text-red-300 tabular-nums">
                <span className="w-2 h-2 rounded-full bg-red-600 animate-pulse" />
                0:{String(elapsed).padStart(2, '0')} / 0:{MAX_RECORDING_SECONDS}
              </span>
              <button
                type="button"
                onClick={cancel}
                aria-label="Cancel recording"
                title="Cancel"
                className="w-9 h-9 rounded-full border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-500 hover:text-slate-800 flex items-center justify-center"
              >
                <X size={16} />
              </button>
            </>
          )}
          <button
            type="button"
            disabled={disabled || mic === 'transcribing'}
            onClick={() => (mic === 'recording' ? void stop() : void start())}
            aria-label={mic === 'recording' ? 'Stop and transcribe' : 'Speak your prompt'}
            title={mic === 'recording' ? 'Stop and transcribe' : 'Speak your prompt'}
            className={`w-10 h-10 rounded-full flex items-center justify-center transition-colors disabled:opacity-60 ${
              mic === 'recording'
                ? 'bg-red-600 hover:bg-red-700 text-white'
                : 'bg-primary-700 hover:bg-primary-800 text-white'
            }`}
          >
            {mic === 'transcribing' ? (
              <Loader2 size={18} className="animate-spin" />
            ) : mic === 'recording' ? (
              <Square size={14} fill="currentColor" />
            ) : (
              <Mic size={18} />
            )}
          </button>
        </div>
      </div>

      <div className="mt-2 flex items-center justify-between gap-3 text-[13px] text-slate-500 dark:text-slate-400">
        <span>
          {mic === 'transcribing'
            ? 'Turning your speech into text…'
            : mic === 'recording'
              ? 'Listening… press the square to finish.'
              : heard
                ? `Heard in ${heard}. Edit the text if needed.`
                : 'Ctrl + Enter to analyse · Mic to speak'}
        </span>
        <span className="tabular-nums font-medium">
          {draft.length}/{MAX_CHARS}
        </span>
      </div>
      {micError && <p className="mt-2 text-[14px] text-red-700 dark:text-red-300">{micError}</p>}
    </div>
  );
}
