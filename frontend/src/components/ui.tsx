import { ChevronRight } from 'lucide-react';

export const fieldCls =
  'w-full rounded-md border border-rule bg-white px-3 py-2 text-sm text-ink shadow-sm focus:border-brand disabled:cursor-not-allowed disabled:bg-mist disabled:text-inksoft';

export const primaryBtnCls =
  'inline-flex items-center justify-center gap-2 rounded-md bg-brand px-3.5 py-2 text-sm font-semibold text-white transition-colors hover:bg-branddark disabled:cursor-not-allowed disabled:bg-rule disabled:text-inksoft';

interface PillProps {
  id: string;
  active: boolean;
  disabled?: boolean;
  title?: string;
  onClick: () => void;
}

export function EvidencePill({ id, active, disabled, title, onClick }: PillProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-pressed={active}
      title={title ?? 'Show this evidence in the contract'}
      className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
        active
          ? 'border-amber-600 bg-amber-300 text-amber-950'
          : 'border-brand/40 bg-white text-brand hover:bg-brand hover:text-white'
      }`}
    >
      [{id}]
    </button>
  );
}

export function LogitBadge({ logit, score }: { logit: number; score: number }) {
  return (
    <span
      className="rounded bg-mist px-1.5 py-0.5 text-[11px] font-medium tabular-nums text-inksoft"
      title={`Reranker logit ${logit.toFixed(3)} (relevance score ${score.toFixed(4)})`}
    >
      logit {logit.toFixed(2)}
    </span>
  );
}

export function Breadcrumb({ path }: { path: string[] }) {
  if (path.length === 0) return null;
  return (
    <ol className="flex flex-wrap items-center gap-x-1 text-xs text-inksoft" aria-label="Section path">
      {path.map((part, i) => (
        <li key={`${i}-${part}`} className="flex items-center gap-1">
          {i > 0 && <ChevronRight className="h-3 w-3 shrink-0" aria-hidden />}
          <span className={i === path.length - 1 ? 'font-medium text-ink' : ''}>{part}</span>
        </li>
      ))}
    </ol>
  );
}
