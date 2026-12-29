import {
  BarChart3,
  MessageSquare,
  Plus,
  Search,
  Settings,
  Stethoscope,
  Trash2,
  X,
} from "lucide-react";
import type { ChatSession, HealthResponse, WorkspaceView } from "../types/api";

const SOURCE_SHORT_LABELS: Record<string, string> = {
  who_guidelines: "WHO",
  icmr_guidelines: "ICMR",
  medlineplus_topics: "MedlinePlus",
  pmc_open_access: "PMC",
  gale_encyclopedia: "Gale",
};

function formatSourceShortLabel(sourceId: string, fallbackTitle: string): string {
  return SOURCE_SHORT_LABELS[sourceId] ?? (fallbackTitle || sourceId);
}

interface SidebarProps {
  open: boolean;
  onClose: () => void;
  activeView: WorkspaceView;
  onSwitchView: (view: WorkspaceView) => void;
  sessions: ChatSession[];
  activeSessionId: string;
  onSelectSession: (id: string) => void;
  onNewSession: () => void;
  onDeleteSession: (id: string) => void;
  health: HealthResponse | null;
  healthError: boolean;
  onOpenSettings: () => void;
}

export function Sidebar({
  open,
  onClose,
  activeView,
  onSwitchView,
  sessions,
  activeSessionId,
  onSelectSession,
  onNewSession,
  onDeleteSession,
  health,
  healthError,
  onOpenSettings,
}: SidebarProps) {
  return (
    <>
      {open && (
        <div
          className="fixed inset-0 z-30 bg-black/45 lg:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col gap-3.5 border-r border-line bg-card p-4 transition-transform duration-200 lg:static lg:translate-x-0 ${
          open ? "translate-x-0" : "-translate-x-full"
        }`}
        aria-label="Workspace navigation"
      >
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand-soft text-brand">
              <Stethoscope className="h-5 w-5" />
            </span>
            <div>
              <div className="text-base font-bold tracking-tight text-ink">MediBot</div>
              <div className="text-xs text-muted">Clinical Reference AI</div>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-muted hover:bg-subtle hover:text-ink lg:hidden cursor-pointer"
            aria-label="Close sidebar"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <button
          type="button"
          onClick={() => {
            onNewSession();
            onClose();
          }}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-brand px-3.5 py-2.5 text-sm font-semibold text-brand-ink hover:bg-brand-strong transition-colors cursor-pointer"
        >
          <Plus className="h-4 w-4" />
          <span>New Consultation</span>
        </button>

        <nav className="grid grid-cols-3 gap-1 rounded-lg bg-subtle p-1" aria-label="Workspace mode">
          <button
            type="button"
            onClick={() => {
              onSwitchView("chat");
              onClose();
            }}
            className={`flex items-center justify-center gap-1 rounded-md px-2 py-1.5 text-xs font-medium transition-all cursor-pointer ${
              activeView === "chat"
                ? "bg-card text-ink shadow-xs"
                : "text-muted hover:text-ink"
            }`}
          >
            <MessageSquare className="h-3.5 w-3.5" />
            <span>Chat</span>
          </button>
          <button
            type="button"
            onClick={() => {
              onSwitchView("search");
              onClose();
            }}
            className={`flex items-center justify-center gap-1 rounded-md px-2 py-1.5 text-xs font-medium transition-all cursor-pointer ${
              activeView === "search"
                ? "bg-card text-ink shadow-xs"
                : "text-muted hover:text-ink"
            }`}
          >
            <Search className="h-3.5 w-3.5" />
            <span>Search</span>
          </button>
          <button
            type="button"
            onClick={() => {
              onSwitchView("eval");
              onClose();
            }}
            className={`flex items-center justify-center gap-1 rounded-md px-2 py-1.5 text-xs font-medium transition-all cursor-pointer ${
              activeView === "eval"
                ? "bg-card text-ink shadow-xs"
                : "text-muted hover:text-ink"
            }`}
          >
            <BarChart3 className="h-3.5 w-3.5" />
            <span>Eval</span>
          </button>
        </nav>

        <div className="flex min-h-0 flex-1 flex-col gap-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">
            Recent Consultations
          </div>
          <ul className="flex flex-1 flex-col gap-1 overflow-y-auto pr-0.5" aria-label="Saved consultations">
            {sessions.map((session) => {
              const isActive = session.id === activeSessionId;
              return (
                <li
                  key={session.id}
                  onClick={() => {
                    onSelectSession(session.id);
                    onSwitchView("chat");
                    onClose();
                  }}
                  className={`group flex cursor-pointer items-center gap-2 rounded-lg px-2.5 py-2 text-xs transition-colors ${
                    isActive
                      ? "bg-brand-soft font-medium text-ink"
                      : "text-muted hover:bg-subtle hover:text-ink"
                  }`}
                >
                  <span className="flex-1 truncate">{session.title}</span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteSession(session.id);
                    }}
                    className="rounded p-1 text-muted opacity-0 transition-opacity hover:bg-danger-soft hover:text-danger group-hover:opacity-100 focus:opacity-100 cursor-pointer"
                    aria-label={`Delete ${session.title}`}
                    title="Delete consultation"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </li>
              );
            })}
          </ul>
        </div>

        <div className="flex flex-col gap-2.5 border-t border-line pt-3">
          {(() => {
            const activeSources = (health?.indexed_sources ?? []).filter(
              (s) => s.chunk_count > 0,
            );
            const totalFiles = activeSources.reduce((acc, s) => acc + (s.file_count || 0), 0);
            return (
              <div className="rounded-xl border border-line/70 bg-subtle px-3 py-2.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-semibold text-ink">
                    <span
                      className={`h-2 w-2 shrink-0 rounded-full ${
                        healthError
                          ? "bg-danger"
                          : health?.index_loaded
                            ? "bg-emerald-500"
                            : "bg-amber-400"
                      }`}
                    />
                    <span>
                      {healthError
                        ? "Backend Offline"
                        : health?.index_loaded
                          ? "Knowledge Base Ready"
                          : "Connecting…"}
                    </span>
                  </div>
                  {health?.index_loaded && (
                    <span className="rounded-full bg-card px-2 py-0.5 font-mono text-[10px] font-medium text-muted shadow-2xs">
                      {health.total_chunks.toLocaleString()} chunks
                    </span>
                  )}
                </div>

                <div className="mt-1 text-[11px] text-muted">
                  {healthError
                    ? "Start server with python run.py"
                    : health?.index_loaded
                      ? activeSources.length > 0
                        ? `${activeSources.length} active sources · ${totalFiles} files`
                        : `${health.indexed_files.length} indexed source(s)`
                      : "Loading FAISS + BM25 index"}
                </div>

                {health?.index_loaded && activeSources.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1">
                    {activeSources.map((src) => (
                      <span
                        key={src.source_id}
                        title={`${src.title} (${src.file_count} file${src.file_count === 1 ? "" : "s"}, ${src.chunk_count.toLocaleString()} chunks${src.licence ? ` · ${src.licence}` : ""})`}
                        className="inline-flex items-center gap-1 rounded-md border border-line bg-card px-1.5 py-0.5 text-[10px] font-medium text-ink"
                      >
                        <span>{formatSourceShortLabel(src.source_id, src.title)}</span>
                        <span className="font-mono text-[9px] text-muted">
                          {src.chunk_count.toLocaleString()}
                        </span>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            );
          })()}

          <button
            type="button"
            onClick={onOpenSettings}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-line bg-card px-3 py-2 text-xs font-medium text-ink hover:bg-subtle transition-colors cursor-pointer"
          >
            <Settings className="h-3.5 w-3.5" />
            <span>Settings &amp; Model</span>
          </button>
        </div>
      </aside>
    </>
  );
}
