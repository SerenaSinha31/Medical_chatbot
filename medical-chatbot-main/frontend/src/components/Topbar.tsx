import { ExternalLink, Menu, SlidersHorizontal } from "lucide-react";
import type { AnswerMode, RetrievalMode, WorkspaceView } from "../types/api";

interface TopbarProps {
  onOpenSidebar: () => void;
  activeView: WorkspaceView;
  chatTitle: string;
  model: string;
  retrievalMode: RetrievalMode;
  answerMode: AnswerMode;
  onOpenSettings: () => void;
}

export function Topbar({
  onOpenSidebar,
  activeView,
  chatTitle,
  model,
  retrievalMode,
  answerMode,
  onOpenSettings,
}: TopbarProps) {
  return (
    <header className="flex items-center justify-between gap-3 border-b border-line bg-card px-5 py-3">
      <div className="flex min-w-0 items-center gap-2.5">
        <button
          type="button"
          onClick={onOpenSidebar}
          className="rounded-lg p-1.5 text-muted hover:bg-subtle hover:text-ink lg:hidden cursor-pointer"
          aria-label="Open navigation"
        >
          <Menu className="h-5 w-5" />
        </button>
        <div className="min-w-0">
          <h1 className="truncate text-sm font-semibold text-ink sm:text-base">
            {activeView === "chat" ? chatTitle : "Encyclopedia Search"}
          </h1>
          <p className="truncate text-xs text-muted">
            Grounded in The Gale Encyclopedia of Medicine (2nd Ed.)
          </p>
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-2">
        <span className="hidden rounded-full border border-line bg-subtle px-2.5 py-1 font-mono text-[11px] text-muted sm:inline-block">
          {model} · {answerMode === "assistant" ? "Smart AI" : "Strict PDF"} · {retrievalMode}
        </span>

        <a
          href="/docs"
          target="_blank"
          rel="noreferrer"
          className="hidden items-center gap-1 rounded-lg border border-line bg-card px-2.5 py-1.5 text-xs font-medium text-muted hover:bg-subtle hover:text-ink sm:inline-flex"
          title="Open FastAPI Swagger Documentation"
        >
          <span>API Docs</span>
          <ExternalLink className="h-3 w-3" />
        </a>

        <button
          type="button"
          onClick={onOpenSettings}
          className="rounded-lg p-2 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
          aria-label="Open settings"
          title="Settings"
        >
          <SlidersHorizontal className="h-4 w-4" />
        </button>
      </div>
    </header>
  );
}
