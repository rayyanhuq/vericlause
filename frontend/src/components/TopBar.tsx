import { useRef } from 'react';
import { AlertTriangle, Loader2, ShieldCheck, Upload, X } from 'lucide-react';
import type { DocumentSummary } from '../types';
import type { UploadState } from '../hooks/useUpload';
import { ALL_DOCS } from '../constants';
import { primaryBtnCls } from './ui';

interface Props {
  documents: DocumentSummary[];
  selectedDocId: string;
  onSelect: (id: string) => void;
  upload: UploadState;
  onUpload: (file: File) => void;
  onDismissUpload: () => void;
}

export function TopBar({ documents, selectedDocId, onSelect, upload, onUpload, onDismissUpload }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const busy = upload.phase === 'uploading' || upload.phase === 'processing';

  return (
    <header className="flex h-14 shrink-0 items-center gap-4 border-b border-rule bg-white px-4">
      <div className="flex items-center gap-2">
        <ShieldCheck className="h-5 w-5 text-brand" aria-hidden />
        <span className="text-[15px] font-semibold tracking-tight">VeriClause</span>
      </div>

      <label className="flex min-w-0 items-center gap-2 text-sm">
        <span className="hidden text-inksoft sm:inline">Searching in</span>
        <select
          value={selectedDocId}
          onChange={(e) => onSelect(e.target.value)}
          disabled={documents.length === 0}
          className="max-w-[16rem] truncate rounded-md border border-rule bg-white px-2.5 py-1.5 text-sm focus:border-brand disabled:bg-mist"
        >
          <option value={ALL_DOCS}>All documents ({documents.length})</option>
          {documents.map((d) => (
            <option key={d.document_id} value={d.document_id}>
              {d.filename}
            </option>
          ))}
        </select>
      </label>

      <div className="ml-auto flex items-center gap-3">
        {busy && (
          <p className="flex items-center gap-2 text-sm text-inksoft" role="status">
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
            <span className="max-w-[14rem] truncate">
              {upload.phase === 'uploading' ? 'Uploading' : 'Processing'} {upload.filename}
            </span>
          </p>
        )}
        {upload.phase === 'failed' && (
          <p className="flex items-center gap-2 text-sm text-red-700" role="alert">
            <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden />
            <span className="max-w-[18rem] truncate" title={upload.error}>
              {upload.filename}: {upload.error}
            </span>
            <button type="button" onClick={onDismissUpload} aria-label="Dismiss upload error" className="rounded p-0.5 hover:bg-red-50">
              <X className="h-4 w-4" aria-hidden />
            </button>
          </p>
        )}
        <input
          ref={inputRef}
          type="file"
          accept="application/pdf,.pdf"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = '';
            if (file) onUpload(file);
          }}
        />
        <button type="button" className={primaryBtnCls} disabled={busy} onClick={() => inputRef.current?.click()}>
          <Upload className="h-4 w-4" aria-hidden />
          Upload PDF
        </button>
      </div>
    </header>
  );
}
