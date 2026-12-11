export interface DocumentSummary {
  document_id: string;
  filename: string;
  page_count: number;
  chunk_count: number;
  doc_sha256: string;
  ingested_at: string | null;
}

export type ProcessingStatus = 'processing' | 'completed' | 'failed';

export interface UploadResponse {
  document_id: string;
  doc_sha256: string;
  filename: string;
  status: 'processing';
}

export interface DocumentStatus {
  document_id: string;
  status: ProcessingStatus;
  filename?: string;
  page_count?: number;
  chunk_count?: number;
  error?: string;
}

/** PyMuPDF point coordinates, origin top-left, y grows downward. */
export interface BoundingBox {
  page: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface Citation {
  document_id: string;
  document_name: string;
  section_path: string[];
  page: number;
  bounding_boxes: BoundingBox[];
  rerank_score: number;
  rerank_logit: number;
}

export type CitationMap = Record<string, Citation>;

export type QueryStatus = 'supported' | 'partially_supported' | 'abstained';

export interface Claim {
  statement: string;
  evidence_ids: string[];
  supporting_quote: string;
}

export interface Telemetry {
  retrieval_ms: number;
  rerank_ms: number;
  generation_ms: number;
}

export interface QueryRequest {
  question: string;
  document_ids: string[] | null;
}

export interface QueryResponse {
  status: QueryStatus;
  abstention_reason: string | null;
  claims: Claim[];
  resolved_citations: CitationMap;
  telemetry: Telemetry;
}

export type ClauseType = 'termination_notice';

export type Relationship =
  | 'equivalent'
  | 'minor_variation'
  | 'conditional_conflict'
  | 'direct_conflict'
  | 'not_comparable';

export interface ClauseTerms {
  document_id: string;
  evidence_id: string;
  applicable_party: string;
  notice_period_days: number | null;
  condition: string;
  exceptions: string[];
}

export interface CompareRequest {
  document_id_a: string;
  document_id_b: string;
  clause_type: ClauseType;
}

export interface CompareResponse {
  clause_type: ClauseType;
  contract_a: ClauseTerms;
  contract_b: ClauseTerms;
  resolved_citations: CitationMap;
  relationship: Relationship;
  summary: string;
}

export interface CompareAbstention {
  status: 'abstained';
  abstention_reason: string;
  clause_type: string;
}

export interface ViewState {
  docId: string | null;
  page: number;
  highlights: BoundingBox[];
  evidenceId: string | null;
}
