import { MessageSquare, Plus, Search, Settings, Stethoscope, Trash2, X } from "lucide-react";
import type { ChatSession, HealthResponse, WorkspaceView } from "../types/api";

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

        <nav className="grid grid-cols-2 gap-1 rounded-lg bg-subtle p-1" aria-label="Workspace mode">
          <button
            type="button"
            onClick={() => {
              onSwitchView("chat");
              onClose();
            }}
            className={`flex items-center justify-center gap-1.5 rounded-md px-2 py-1.5 text-xs font-medium transition-all cursor-pointer ${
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
            className={`flex items-center justify-center gap-1.5 rounded-md px-2 py-1.5 text-xs font-medium transition-all cursor-pointer ${
              activeView === "search"
                ? "bg-card text-ink shadow-xs"
                : "text-muted hover:text-ink"
            }`}
          >
            <Search className="h-3.5 w-3.5" />
            <span>Search</span>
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
          <div className="rounded-lg bg-subtle px-3 py-2.5 text-xs">
            <div className="flex items-center gap-2 font-semibold text-ink">
              <span
                className={`h-2 w-2 rounded-full ${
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
            <div className="mt-1 truncate text-[11px] text-muted">
              {healthError
                ? "Start server with python run.py"
                : health?.index_loaded
                  ? `${health.total_chunks.toLocaleString()} chunks · ${health.indexed_files.join(", ")}`
                  : "Loading FAISS + TF-IDF index"}
            </div>
          </div>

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
