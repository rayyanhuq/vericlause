import { useCallback, useId, useRef, useState } from 'react';
import type { KeyboardEvent } from 'react';
import { AlertTriangle, CheckCircle2, ChevronDown, Loader2, Quote, SendHorizontal } from 'lucide-react';
import { askQuestion, errorMessage } from '../api';
import { ALL_DOCS } from '../constants';
import { formatMs } from '../lib/format';
import type { Citation, CitationMap, Claim, DocumentSummary, QueryResponse } from '../types';
import { Breadcrumb, EvidencePill, LogitBadge, fieldCls, primaryBtnCls } from './ui';

interface Props {
  documents: DocumentSummary[];
  selectedDocId: string;
  activeEvidenceId: string | null;
  onFocus: (evidenceId: string, citation: Citation) => void;
}

type AskState =
  | { phase: 'idle' }
  | { phase: 'loading' }
  | { phase: 'done'; data: QueryResponse }
  | { phase: 'error'; message: string };

const QUICK_PROMPTS = [
  'How can either party terminate this agreement?',
  'What are the payment terms?',
  'Is there a limitation of liability?',
  'Does the agreement renew automatically?',
  'Which law governs this contract?',
];

export function AskPanel({ documents, selectedDocId, activeEvidenceId, onFocus }: Props) {
  const [question, setQuestion] = useState('');
  const [asked, setAsked] = useState<string | null>(null);
  const [state, setState] = useState<AskState>({ phase: 'idle' });
  const seq = useRef(0);
  const noDocs = documents.length === 0;

  const submit = useCallback(
    async (q: string) => {
      const text = q.trim();
      if (!text) return;
      const id = ++seq.current;
      setAsked(text);
      setState({ phase: 'loading' });
      try {
        const data = await askQuestion({
          question: text,
          document_ids: selectedDocId === ALL_DOCS ? null : [selectedDocId],
        });
        if (id === seq.current) setState({ phase: 'done', data });
      } catch (e) {
        if (id === seq.current) setState({ phase: 'error', message: errorMessage(e) });
      }
    },
    [selectedDocId],
  );

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!noDocs && state.phase !== 'loading') void submit(question);
    }
  };

  return (
    <div className="space-y-4 p-4">
      <div className="space-y-2">
        <label htmlFor="ask-input" className="text-sm font-medium">
          Ask about this contract
        </label>
        <textarea
          id="ask-input"
          rows={2}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={onKeyDown}
          disabled={noDocs}
          placeholder={noDocs ? 'Upload a contract to start asking questions' : 'e.g. What notice is required to terminate?'}
          className={`${fieldCls} resize-none`}
        />
        <div className="flex items-start justify-between gap-3">
          <div className="flex flex-wrap gap-1.5">
            {QUICK_PROMPTS.map((p) => (
              <button
                key={p}
                type="button"
                disabled={noDocs || state.phase === 'loading'}
                onClick={() => {
                  setQuestion(p);
                  void submit(p);
                }}
                className="rounded-full border border-rule bg-white px-2.5 py-1 text-xs text-ink transition-colors hover:border-brand hover:text-brand disabled:cursor-not-allowed disabled:opacity-50"
              >
                {p}
              </button>
            ))}
          </div>
          <button
            type="button"
            className={`${primaryBtnCls} shrink-0`}
            disabled={noDocs || !question.trim() || state.phase === 'loading'}
            onClick={() => void submit(question)}
          >
            {state.phase === 'loading' ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <SendHorizontal className="h-4 w-4" aria-hidden />}
            Ask
          </button>
        </div>
      </div>

      {noDocs && (
        <p className="rounded-lg border border-dashed border-rule bg-white p-4 text-sm text-inksoft">
          No contracts yet. Use Upload PDF in the top bar, then ask a question.
        </p>
      )}

      {state.phase === 'loading' && (
        <p className="flex items-center gap-2 text-sm text-inksoft" role="status">
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> Finding evidence in the contract…
        </p>
      )}

      {state.phase === 'error' && (
        <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-900" role="alert">
          {state.message}
        </div>
      )}

      {state.phase === 'done' && (
        <ResultView data={state.data} asked={asked} activeEvidenceId={activeEvidenceId} onFocus={onFocus} />
      )}
    </div>
  );
}

function ResultView({
  data,
  asked,
  activeEvidenceId,
  onFocus,
}: {
  data: QueryResponse;
  asked: string | null;
  activeEvidenceId: string | null;
  onFocus: Props['onFocus'];
}) {
  const { status, abstention_reason, claims, resolved_citations, telemetry } = data;
  const notSupported = status === 'abstained' || status === 'partially_supported';

  return (
    <div className="space-y-3" aria-live="polite">
      {asked && <p className="text-sm text-inksoft">Answer to “{asked}”</p>}

      {notSupported && (
        <div role="status" className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-amber-950">
          <p className="flex items-center gap-2 font-semibold">
            <AlertTriangle className="h-4 w-4" aria-hidden />
            {status === 'abstained' ? 'Abstained' : 'Partially supported'}
          </p>
          <p className="mt-1 text-sm">
            {abstention_reason ??
              (status === 'abstained'
                ? 'The contract does not contain enough evidence to answer this reliably.'
                : 'Only part of this question could be answered from the contract text. The statements below are backed by evidence; the rest is not.')}
          </p>
        </div>
      )}

      {status === 'supported' && (
        <p className="flex items-center gap-1.5 text-sm text-emerald-800">
          <CheckCircle2 className="h-4 w-4" aria-hidden /> Supported by the contract text
        </p>
      )}

      {claims.map((claim, i) => (
        <ClaimCard
          key={`${i}-${claim.statement.slice(0, 24)}`}
          claim={claim}
          citations={resolved_citations}
          activeEvidenceId={activeEvidenceId}
          onFocus={onFocus}
        />
      ))}

      {claims.length === 0 && !notSupported && <p className="text-sm text-inksoft">No statements were returned.</p>}

      <p className="flex flex-wrap gap-x-4 gap-y-1 pt-1 text-[11px] tabular-nums text-inksoft">
        <span>Retrieval {formatMs(telemetry.retrieval_ms)}</span>
        <span>Rerank {formatMs(telemetry.rerank_ms)}</span>
        <span>Generation {formatMs(telemetry.generation_ms)}</span>
      </p>
    </div>
  );
}

function ClaimCard({
  claim,
  citations,
  activeEvidenceId,
  onFocus,
}: {
  claim: Claim;
  citations: CitationMap;
  activeEvidenceId: string | null;
  onFocus: Props['onFocus'];
}) {
  const [open, setOpen] = useState(false);
  const quoteId = useId();

  return (
    <article className="rounded-lg border border-rule bg-white p-4 shadow-sm">
      <p className="text-[15px] font-medium leading-snug">{claim.statement}</p>

      <ul className="mt-3 space-y-2">
        {claim.evidence_ids.map((eid) => {
          const c = citations[eid];
          return (
            <li key={eid} className="flex flex-wrap items-center gap-x-2 gap-y-1">
              <EvidencePill
                id={eid}
                active={activeEvidenceId === eid}
                disabled={!c}
                title={c ? `${c.document_name}, page ${c.page}` : 'Citation unavailable'}
                onClick={() => c && onFocus(eid, c)}
              />
              {c ? (
                <>
                  <span className="text-xs text-inksoft">
                    {c.document_name}, p. {c.page}
                  </span>
                  <LogitBadge logit={c.rerank_logit} score={c.rerank_score} />
                  <div className="basis-full pl-0.5">
                    <Breadcrumb path={c.section_path} />
                  </div>
                </>
              ) : (
                <span className="text-xs text-inksoft">Citation details unavailable</span>
              )}
            </li>
          );
        })}
      </ul>

      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-controls={quoteId}
        className="mt-3 flex items-center gap-1.5 text-xs font-medium text-brand hover:underline"
      >
        <Quote className="h-3.5 w-3.5" aria-hidden />
        {open ? 'Hide supporting quote' : 'Show supporting quote'}
        <ChevronDown className={`h-3.5 w-3.5 transition-transform ${open ? 'rotate-180' : ''}`} aria-hidden />
      </button>
      {open && (
        <blockquote id={quoteId} className="mt-2 border-l-2 border-amber-500 bg-amber-50/60 py-2 pl-3 pr-2 font-serif text-[15px] leading-relaxed text-ink">
          {claim.supporting_quote}
        </blockquote>
      )}
    </article>
  );
}
