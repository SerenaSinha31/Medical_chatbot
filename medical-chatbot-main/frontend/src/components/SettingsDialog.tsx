import React, { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import type {
  AnswerMode,
  AppSettings,
  ColorScheme,
  HealthResponse,
  Provider,
  RetrievalMode,
} from "../types/api";

interface SettingsDialogProps {
  open: boolean;
  onClose: () => void;
  settings: AppSettings;
  sessionApiKey: string;
  health: HealthResponse | null;
  onSave: (nextSettings: AppSettings, nextApiKey: string) => void;
}

export function SettingsDialog({
  open,
  onClose,
  settings,
  sessionApiKey,
  health,
  onSave,
}: SettingsDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [provider, setProvider] = useState<Provider>(settings.provider);
  const [model, setModel] = useState(settings.model);
  const [apiKey, setApiKey] = useState(sessionApiKey);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>(settings.retrievalMode);
  const [answerMode, setAnswerMode] = useState<AnswerMode>(settings.answerMode);
  const [k, setK] = useState(settings.k);
  const [colorScheme, setColorScheme] = useState<ColorScheme>(settings.colorScheme);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open && !dialog.open) {
      setProvider(settings.provider);
      setModel(settings.model);
      setApiKey(sessionApiKey);
      setRetrievalMode(settings.retrievalMode);
      setAnswerMode(settings.answerMode);
      setK(settings.k);
      setColorScheme(settings.colorScheme);
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open, settings, sessionApiKey]);

  // Modern Web Guidance: Safari fallback for <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;

    const handleClick = (event: MouseEvent) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!inside) {
        dialog.close();
      }
    };

    dialog.addEventListener("click", handleClick);
    return () => dialog.removeEventListener("click", handleClick);
  }, []);

  const configuredOnServer =
    provider === "gemini" ? health?.gemini_configured : health?.huggingface_configured;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSave(
      {
        provider,
        model:
          model.trim() ||
          (provider === "gemini" ? "gemini-3.5-flash-lite" : "mistralai/Mistral-7B-Instruct-v0.3"),
        retrievalMode,
        answerMode,
        k,
        colorScheme,
      },
      apiKey.trim(),
    );
    onClose();
  };

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: "any" } as Record<string, string>)}
      aria-labelledby="settingsTitle"
      onClose={onClose}
      className="m-auto w-[min(500px,92vw)] rounded-2xl border border-line bg-card p-0 text-ink shadow-xl"
    >
      <form onSubmit={handleSubmit} className="flex flex-col">
        <div className="flex items-center justify-between border-b border-line px-5 py-3.5">
          <h2 id="settingsTitle" className="text-base font-semibold">
            Model &amp; Retrieval Settings
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
            aria-label="Close settings"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex flex-col gap-4 p-5 text-sm">
          <div className="flex flex-col gap-1.5">
            <label htmlFor="settingProvider" className="text-xs font-semibold">
              LLM Provider
            </label>
            <select
              id="settingProvider"
              value={provider}
              onChange={(e) => {
                const nextProv = e.target.value as Provider;
                setProvider(nextProv);
                setModel(
                  nextProv === "gemini"
                    ? "gemini-3.5-flash-lite"
                    : "mistralai/Mistral-7B-Instruct-v0.3",
                );
              }}
              className="rounded-lg border border-line bg-subtle px-3 py-2 text-sm text-ink"
            >
              <option value="gemini">Google Gemini (Recommended)</option>
              <option value="huggingface">HuggingFace Inference API</option>
            </select>
          </div>

          <div className="flex flex-col gap-1.5">
            <label htmlFor="settingModel" className="text-xs font-semibold">
              Model ID
            </label>
            <input
              id="settingModel"
              type="text"
              list="geminiModelPresets"
              value={model}
              onChange={(e) => setModel(e.target.value)}
              placeholder="gemini-3.5-flash-lite"
              className="rounded-lg border border-line bg-subtle px-3 py-2 text-sm text-ink"
            />
            <datalist id="geminiModelPresets">
              <option value="gemini-3.5-flash-lite" />
              <option value="gemini-3.1-flash-lite" />
              <option value="gemini-helium" />
            </datalist>
          </div>

          <div className="flex flex-col gap-1.5">
            <label htmlFor="settingApiKey" className="text-xs font-semibold">
              API Key Override (Optional, session only)
            </label>
            <input
              id="settingApiKey"
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="Uses backend .env key when left blank"
              autoComplete="off"
              className="rounded-lg border border-line bg-subtle px-3 py-2 text-sm text-ink"
            />
            <span className="text-xs text-muted">
              {health == null
                ? "Checking backend key status…"
                : configuredOnServer
                  ? "Backend .env key detected. Leave blank to use it."
                  : "No backend .env key detected for this provider. Enter a session key above or add it to .env."}
            </span>
          </div>

          <div className="flex flex-col gap-1.5">
            <label htmlFor="settingAnswerMode" className="text-xs font-semibold">
              Answer Mode
            </label>
            <select
              id="settingAnswerMode"
              value={answerMode}
              onChange={(e) => setAnswerMode(e.target.value as AnswerMode)}
              className="rounded-lg border border-line bg-subtle px-3 py-2 text-sm text-ink"
            >
              <option value="assistant">Smart AI (Encyclopedia + Clinical Knowledge)</option>
              <option value="strict">Strict Encyclopedia Only (PDF-only)</option>
            </select>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1.5">
              <label htmlFor="settingRetrievalMode" className="text-xs font-semibold">
                Retrieval Strategy
              </label>
              <select
                id="settingRetrievalMode"
                value={retrievalMode}
                onChange={(e) => setRetrievalMode(e.target.value as RetrievalMode)}
                className="rounded-lg border border-line bg-subtle px-3 py-2 text-sm text-ink"
              >
                <option value="hybrid_rerank">Hybrid + BGE Reranker</option>
                <option value="hybrid">Hybrid (FAISS + BM25)</option>
                <option value="semantic">Semantic (FAISS only)</option>
                <option value="keyword">Keyword (BM25 only)</option>
              </select>
            </div>

            <div className="flex flex-col gap-1.5">
              <label htmlFor="settingTopK" className="text-xs font-semibold">
                Context Chunks (k): <span className="text-brand">{k}</span>
              </label>
              <input
                id="settingTopK"
                type="range"
                min={1}
                max={8}
                value={k}
                onChange={(e) => setK(Number(e.target.value))}
                className="mt-2 accent-brand"
              />
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <label htmlFor="settingTheme" className="text-xs font-semibold">
              Appearance
            </label>
            <select
              id="settingTheme"
              value={colorScheme}
              onChange={(e) => setColorScheme(e.target.value as ColorScheme)}
              className="rounded-lg border border-line bg-subtle px-3 py-2 text-sm text-ink"
            >
              <option value="light dark">System Default</option>
              <option value="light">Light</option>
              <option value="dark">Dark</option>
            </select>
          </div>
        </div>

        <div className="flex justify-end gap-2 border-t border-line px-5 py-3">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-line bg-card px-3.5 py-2 text-xs font-medium text-ink hover:bg-subtle cursor-pointer"
          >
            Cancel
          </button>
          <button
            type="submit"
            className="rounded-lg bg-brand px-4 py-2 text-xs font-semibold text-brand-ink hover:bg-brand-strong cursor-pointer"
          >
            Save Settings
          </button>
        </div>
      </form>
    </dialog>
  );
}
