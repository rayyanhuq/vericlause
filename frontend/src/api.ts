import type {
  CompareAbstention,
  CompareRequest,
  CompareResponse,
  DocumentStatus,
  DocumentSummary,
  QueryRequest,
  QueryResponse,
  UploadResponse,
} from './types';

const BASE = (import.meta.env.VITE_API_BASE_URL ?? '/api').replace(/\/+$/, '');

export const apiUrl = (path: string): string => `${BASE}${path}`;

export class ApiError extends Error {
  status: number;
  body: unknown;
  constructor(status: number, body: unknown, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.body = body;
  }
}

function detailText(detail: unknown): string | null {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) =>
        typeof d === 'object' && d !== null && 'msg' in d
          ? String((d as Record<string, unknown>).msg)
          : String(d),
      )
      .join('; ');
  }
  if (typeof detail === 'object' && detail !== null && 'abstention_reason' in detail) {
    return String((detail as Record<string, unknown>).abstention_reason);
  }
  return null;
}

function messageFromBody(body: unknown, status: number): string {
  if (typeof body === 'object' && body !== null && 'detail' in body) {
    const text = detailText((body as Record<string, unknown>).detail);
    if (text) return text;
  }
  if (typeof body === 'string' && body) return body.slice(0, 200);
  return `Request failed (HTTP ${status}).`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(path), init);
  const text = await res.text();
  let body: unknown = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = text;
    }
  }
  if (!res.ok) throw new ApiError(res.status, body, messageFromBody(body, res.status));
  return body as T;
}

const postJson = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});

export function errorMessage(e: unknown): string {
  if (e instanceof ApiError) return e.message;
  if (e instanceof TypeError) {
    return 'Could not reach the VeriClause API. Check that the backend is running on port 8000.';
  }
  return e instanceof Error ? e.message : 'Something went wrong.';
}

export const listDocuments = () => request<DocumentSummary[]>('/documents');

export function uploadDocument(file: File): Promise<UploadResponse> {
  const form = new FormData();
  form.append('file', file);
  return request<UploadResponse>('/documents', { method: 'POST', body: form });
}

export const getDocumentStatus = (id: string) =>
  request<DocumentStatus>(`/documents/${encodeURIComponent(id)}`);

export const askQuestion = (body: QueryRequest) => request<QueryResponse>('/query', postJson(body));

export type CompareResult =
  | { kind: 'ok'; data: CompareResponse }
  | { kind: 'abstained'; detail: CompareAbstention };

function abstentionDetail(body: unknown): CompareAbstention | null {
  if (typeof body !== 'object' || body === null || !('detail' in body)) return null;
  const detail = (body as Record<string, unknown>).detail;
  if (typeof detail !== 'object' || detail === null) return null;
  const d = detail as Record<string, unknown>;
  if (d.status !== 'abstained') return null;
  return {
    status: 'abstained',
    abstention_reason: typeof d.abstention_reason === 'string' ? d.abstention_reason : '',
    clause_type: typeof d.clause_type === 'string' ? d.clause_type : '',
  };
}

export async function compareClauses(body: CompareRequest): Promise<CompareResult> {
  try {
    const data = await request<CompareResponse>('/compare', postJson(body));
    return { kind: 'ok', data };
  } catch (e) {
    if (e instanceof ApiError && e.status === 422) {
      const detail = abstentionDetail(e.body);
      if (detail) return { kind: 'abstained', detail };
    }
    throw e;
  }
}
