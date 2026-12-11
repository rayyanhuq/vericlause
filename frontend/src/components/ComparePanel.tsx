import { useState } from 'react';
import { AlertTriangle, GitCompare, Loader2 } from 'lucide-react';
import { compareClauses, errorMessage } from '../api';
import { formatDays, humanize } from '../lib/format';
import type {
  Citation,
  ClauseTerms,
  ClauseType,
  CompareAbstention,
  CompareResponse,
  DocumentSummary,
  Relationship,
} from '../types';
import { Breadcrumb, EvidencePill, fieldCls, primaryBtnCls } from './ui';

interface Props {
  documents: DocumentSummary[];
  activeEvidenceId: string | null;
  onFocus: (evidenceId: string, citation: Citation) => void;
}

type CompareState =
  | { phase: 'idle' }
  | { phase: 'loading' }
  | { phase: 'ok'; data: CompareResponse }
  | { phase: 'abstained'; detail: CompareAbstention }
  | { phase: 'error'; message: string };

const CLAUSE_TYPES: { value: ClauseType; label: string }[] = [
  { value: 'termination_notice', label: 'Termination notice' },
];

const RELATIONSHIP: Record<Relationship, { label: string; cls: string }> = {
  equivalent: { label: 'Equivalent', cls: 'border-emerald-300 bg-emerald-100 text-emerald-900' },
  minor_variation: { label: 'Minor variation', cls: 'border-amber-300 bg-amber-100 text-amber-900' },
  conditional_conflict: { label: 'Conditional conflict', cls: 'border-amber-300 bg-amber-100 text-amber-900' },
  direct_conflict: { label: 'Direct conflict', cls: 'border-red-300 bg-red-100 text-red-900' },
  not_comparable: { label: 'Not comparable', cls: 'border-slate-300 bg-slate-100 text-slate-700' },
};

export function ComparePanel({ documents, activeEvidenceId, onFocus }: Props) {
  const [idA, setIdA] = useState('');
  const [idB, setIdB] = useState('');
  const [clause, setClause] = useState<ClauseType>('termination_notice');
  const [state, setState] = useState<CompareState>({ phase: 'idle' });

  const has = (id: string) => documents.some((d) => d.document_id === id);
  const a = has(idA) ? idA : documents[0]?.document_id ?? '';
  const b = has(idB) && idB !== a ? idB : documents.find((d) => d.document_id !== a)?.document_id ?? '';
  const sameDoc = a !== '' && a === b;
  const canRun = a !== '' && b !== '' && !sameDoc && state.phase !== 'loading';

  const run = async () => {
    setState({ phase: 'loading' });
    try {
      const res = await compareClauses({ document_id_a: a, document_id_b: b, clause_type: clause });
      setState(res.kind === 'ok' ? { phase: 'ok', data: res.data } : { phase: 'abstained', detail: res.detail });
    } catch (e) {
      setState({ phase: 'error', message: errorMessage(e) });
    }
  };

  const nameOf = (id: string) => documents.find((d) => d.document_id === id)?.filename ?? id;

  return (
    <div className="space-y-4 p-4">
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="space-y-1 text-sm font-medium">
          Contract A
          <select className={fieldCls} value={a} onChange={(e) => setIdA(e.target.value)} disabled={documents.length < 2}>
            {documents.map((d) => (
              <option key={d.document_id} value={d.document_id}>{d.filename}</option>
            ))}
          </select>
        </label>
        <label className="space-y-1 text-sm font-medium">
          Contract B
          <select className={fieldCls} value={b} onChange={(e) => setIdB(e.target.value)} disabled={documents.length < 2}>
            {documents.map((d) => (
              <option key={d.document_id} value={d.document_id}>{d.filename}</option>
            ))}
          </select>
        </label>
      </div>
      <div className="flex items-end gap-3">
        <label className="flex-1 space-y-1 text-sm font-medium">
          Clause
          <select className={fieldCls} value={clause} onChange={(e) => setClause(e.target.value as ClauseType)}>
            {CLAUSE_TYPES.map((c) => (
              <option key={c.value} value={c.value}>{c.label}</option>
            ))}
          </select>
        </label>
        <button type="button" className={primaryBtnCls} disabled={!canRun} onClick={() => void run()}>
          {state.phase === 'loading' ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <GitCompare className="h-4 w-4" aria-hidden />}
          Compare
        </button>
      </div>

      {documents.length < 2 && (
        <p className="rounded-lg border border-dashed border-rule bg-white p-4 text-sm text-inksoft">
          Comparing needs two contracts. Upload another PDF to get started.
        </p>
      )}
      {sameDoc && <p className="text-sm text-amber-800">Pick two different contracts to compare.</p>}

      {state.phase === 'loading' && (
        <p className="flex items-center gap-2 text-sm text-inksoft" role="status">
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> Comparing clauses…
        </p>
      )}
      {state.phase === 'error' && (
        <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-900" role="alert">{state.message}</div>
      )}
      {state.phase === 'abstained' && (
        <div role="status" className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-amber-950">
          <p className="flex items-center gap-2 font-semibold">
            <AlertTriangle className="h-4 w-4" aria-hidden /> Abstained
          </p>
          <p className="mt-1 text-sm">
            {state.detail.abstention_reason || 'There is not enough evidence in these contracts to compare this clause.'}
          </p>
        </div>
      )}
      {state.phase === 'ok' && (
        <Result data={state.data} nameOf={nameOf} activeEvidenceId={activeEvidenceId} onFocus={onFocus} />
      )}
    </div>
  );
}

function Result({
  data,
  nameOf,
  activeEvidenceId,
  onFocus,
}: {
  data: CompareResponse;
  nameOf: (id: string) => string;
  activeEvidenceId: string | null;
  onFocus: Props['onFocus'];
}) {
  const { contract_a: A, contract_b: B, resolved_citations: cites } = data;
  const rel = RELATIONSHIP[data.relationship];

  const rows: { label: string; a: string; b: string }[] = [
    { label: 'Applies to', a: humanize(A.applicable_party), b: humanize(B.applicable_party) },
    { label: 'Notice period', a: formatDays(A.notice_period_days), b: formatDays(B.notice_period_days) },
    { label: 'Condition', a: humanize(A.condition), b: humanize(B.condition) },
    {
      label: 'Exceptions',
      a: A.exceptions.length ? A.exceptions.map(humanize).join(', ') : 'None',
      b: B.exceptions.length ? B.exceptions.map(humanize).join(', ') : 'None',
    },
  ];

  const evidenceCell = (t: ClauseTerms) => {
    const c = cites[t.evidence_id];
    return (
      <div className="space-y-1">
        <EvidencePill
          id={t.evidence_id}
          active={activeEvidenceId === t.evidence_id}
          disabled={!c}
          title={c ? `${c.document_name}, page ${c.page}` : 'Citation unavailable'}
          onClick={() => c && onFocus(t.evidence_id, c)}
        />
        {c && (
          <>
            <p className="text-xs text-inksoft">Page {c.page}</p>
            <Breadcrumb path={c.section_path} />
          </>
        )}
      </div>
    );
  };

  return (
    <div className="space-y-3">
      <div className="space-y-2">
        <span className={`inline-block rounded-full border px-3 py-1 text-sm font-semibold ${rel.cls}`}>{rel.label}</span>
        <p className="text-[15px] leading-snug">{data.summary}</p>
      </div>

      <div className="overflow-hidden rounded-lg border border-rule bg-white shadow-sm">
        <table className="w-full table-fixed text-left text-sm">
          <caption className="sr-only">Side-by-side comparison of {humanize(data.clause_type)} clauses</caption>
          <thead className="bg-mist text-xs text-inksoft">
            <tr>
              <th scope="col" className="w-[22%] px-3 py-2 font-medium">Term</th>
              <th scope="col" className="px-3 py-2 font-medium"><span className="block truncate" title={nameOf(A.document_id)}>A: {nameOf(A.document_id)}</span></th>
              <th scope="col" className="px-3 py-2 font-medium"><span className="block truncate" title={nameOf(B.document_id)}>B: {nameOf(B.document_id)}</span></th>
            </tr>
          </thead>
          <tbody className="divide-y divide-rule">
            {rows.map((r) => {
              const differs = r.a !== r.b;
              return (
                <tr key={r.label} className="align-top">
                  <th scope="row" className="px-3 py-2.5 font-medium">
                    {r.label}
                    {differs && <span className="mt-0.5 block text-[11px] font-semibold text-amber-700">Differs</span>}
                  </th>
                  <td className={`px-3 py-2.5 ${differs ? 'bg-amber-50' : ''}`}>{r.a}</td>
                  <td className={`px-3 py-2.5 ${differs ? 'bg-amber-50' : ''}`}>{r.b}</td>
                </tr>
              );
            })}
            <tr className="align-top">
              <th scope="row" className="px-3 py-2.5 font-medium">Evidence</th>
              <td className="px-3 py-2.5">{evidenceCell(A)}</td>
              <td className="px-3 py-2.5">{evidenceCell(B)}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
