import React, { useEffect, useRef, useState } from "react";
import { ShieldAlert, X } from "lucide-react";

interface ConsentModalProps {
  open: boolean;
  onCancel: () => void;
  onAccept: () => void;
}

export function ConsentModal({ open, onCancel, onAccept }: ConsentModalProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [checked, setChecked] = useState(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open && !dialog.open) {
      setChecked(false);
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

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

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!checked) return;
    onAccept();
  };

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: "any" } as Record<string, string>)}
      aria-labelledby="consentTitle"
      onClose={onCancel}
      className="m-auto w-[min(520px,92vw)] rounded-2xl border border-line bg-card p-0 text-ink shadow-xl"
    >
      <form onSubmit={handleSubmit} className="flex flex-col">
        <div className="flex items-center justify-between border-b border-line px-5 py-3.5">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-brand" />
            <h2 id="consentTitle" className="text-base font-semibold">
              Consent Before Uploading a Medical Report
            </h2>
          </div>
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg p-1.5 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
            aria-label="Close consent dialog"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex flex-col gap-3 p-5 text-xs leading-relaxed text-muted">
          <p className="text-ink font-medium">
            Before uploading a lab report, prescription, or PDF, please review how your file is handled:
          </p>
          <ul className="list-disc space-y-1.5 pl-4">
            <li>
              <strong>Ephemeral Server Processing:</strong> Extracted values are kept only in temporary
              server memory and can be deleted anytime using <strong>Delete Report</strong>.
            </li>
            <li>
              <strong>Gemini API (`store=false`):</strong> Extraction, generation, and verification calls
              disable Interactions API server-side interaction storage. However, please avoid uploading
              identifying personal details (name, phone, ID numbers) and review Google&apos;s Gemini API
              data-use terms for your API key tier.
            </li>
            <li>
              <strong>Mandatory Value Check:</strong> AI OCR can misread decimals or units. You will be
              asked to confirm or correct every extracted value before clinical checks run.
            </li>
          </ul>

          <label className="mt-1 flex items-start gap-2.5 rounded-lg border border-line bg-subtle p-3 text-ink cursor-pointer">
            <input
              type="checkbox"
              checked={checked}
              onChange={(e) => setChecked(e.target.checked)}
              className="mt-0.5 accent-brand"
            />
            <span>
              I understand this is an educational prototype, I have removed unnecessary personal
              identifiers, and I consent to extracting this report.
            </span>
          </label>
        </div>

        <div className="flex justify-end gap-2 border-t border-line px-5 py-3">
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg border border-line bg-card px-3.5 py-2 text-xs font-medium text-ink hover:bg-subtle cursor-pointer"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={!checked}
            className="rounded-lg bg-brand px-4 py-2 text-xs font-semibold text-brand-ink hover:bg-brand-strong disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
          >
            I Consent — Select File
          </button>
        </div>
      </form>
    </dialog>
  );
}
