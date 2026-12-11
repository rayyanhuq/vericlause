import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Document, Page } from 'react-pdf';
import { ChevronLeft, ChevronRight, FileText, Loader2, Maximize2, ZoomIn, ZoomOut } from 'lucide-react';
import '../pdf';
import 'react-pdf/dist/Page/TextLayer.css';
import { apiUrl } from '../api';
import type { BoundingBox } from '../types';

interface Props {
  docId: string | null;
  docName: string | null;
  page: number;
  highlights: BoundingBox[];
  onPageChange: (page: number) => void;
}

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 3;
const STEP = 0.15;
const clamp = (n: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, n));

const iconBtn =
  'rounded p-1.5 text-white/90 transition-colors hover:bg-white/10 disabled:cursor-not-allowed disabled:opacity-35 disabled:hover:bg-transparent';

export function PdfViewer({ docId, docName, page, highlights, onPageChange }: Props) {
  const [numPages, setNumPages] = useState(0);
  const [zoom, setZoom] = useState(1.1);
  const [pageSize, setPageSize] = useState<{ w: number; h: number } | null>(null);
  const fitPending = useRef(true);
  const scrollRef = useRef<HTMLDivElement>(null);
  const firstMark = useRef<HTMLDivElement | null>(null);

  const file = useMemo(
    () => (docId ? { url: apiUrl(`/documents/${encodeURIComponent(docId)}/pdf`) } : null),
    [docId],
  );

  useEffect(() => {
    setNumPages(0);
    setPageSize(null);
    fitPending.current = true;
  }, [docId]);

  const fitWidth = useCallback((width: number) => {
    const el = scrollRef.current;
    if (!el || width <= 0) return;
    setZoom(clamp((el.clientWidth - 48) / width, MIN_ZOOM, 1.8));
  }, []);

  const visible = highlights.filter((b) => b.page === page);

  useEffect(() => {
    if (!pageSize || visible.length === 0) return;
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    firstMark.current?.scrollIntoView({ block: 'center', behavior: reduce ? 'auto' : 'smooth' });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [highlights, page, docId, pageSize]);

  const safePage = numPages > 0 ? clamp(page, 1, numPages) : page;

  return (
    <section className="flex h-full min-h-0 flex-col bg-desk text-white" aria-label="Contract viewer">
      <div className="flex h-12 shrink-0 items-center gap-3 border-b border-white/10 px-4">
        <FileText className="h-4 w-4 shrink-0 text-white/70" aria-hidden />
        <span className="min-w-0 truncate text-sm font-medium">{docName ?? 'No document open'}</span>
        <div className="ml-auto flex items-center gap-1">
          <button type="button" className={iconBtn} aria-label="Previous page" disabled={!numPages || safePage <= 1} onClick={() => onPageChange(safePage - 1)}>
            <ChevronLeft className="h-4 w-4" aria-hidden />
          </button>
          <span className="min-w-[5.5rem] text-center text-sm tabular-nums" aria-live="polite">
            {numPages ? `Page ${safePage} of ${numPages}` : '–'}
          </span>
          <button type="button" className={iconBtn} aria-label="Next page" disabled={!numPages || safePage >= numPages} onClick={() => onPageChange(safePage + 1)}>
            <ChevronRight className="h-4 w-4" aria-hidden />
          </button>
          <span className="mx-1 h-5 w-px bg-white/15" aria-hidden />
          <button type="button" className={iconBtn} aria-label="Zoom out" disabled={!numPages || zoom <= MIN_ZOOM} onClick={() => setZoom((z) => clamp(z - STEP, MIN_ZOOM, MAX_ZOOM))}>
            <ZoomOut className="h-4 w-4" aria-hidden />
          </button>
          <span className="w-12 text-center text-sm tabular-nums">{Math.round(zoom * 100)}%</span>
          <button type="button" className={iconBtn} aria-label="Zoom in" disabled={!numPages || zoom >= MAX_ZOOM} onClick={() => setZoom((z) => clamp(z + STEP, MIN_ZOOM, MAX_ZOOM))}>
            <ZoomIn className="h-4 w-4" aria-hidden />
          </button>
          <button type="button" className={iconBtn} aria-label="Fit page to width" disabled={!pageSize} onClick={() => pageSize && fitWidth(pageSize.w)}>
            <Maximize2 className="h-4 w-4" aria-hidden />
          </button>
        </div>
      </div>

      <div ref={scrollRef} className="min-h-0 flex-1 overflow-auto p-6">
        {file ? (
          <Document
            key={docId}
            file={file}
            className="mx-auto w-fit"
            onLoadSuccess={({ numPages: n }: { numPages: number }) => setNumPages(n)}
            loading={
              <p className="flex items-center gap-2 py-16 text-sm text-white/70">
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> Loading contract…
              </p>
            }
            error={
              <p className="max-w-sm py-16 text-sm text-red-200" role="alert">
                The PDF could not be loaded. Check that the backend is running and the document finished processing.
              </p>
            }
            noData={<p className="py-16 text-sm text-white/70">This document has no PDF data.</p>}
          >
            {numPages > 0 && (
              <Page
                pageNumber={safePage}
                scale={zoom}
                renderAnnotationLayer={false}
                renderTextLayer
                className="shadow-2xl"
                onLoadSuccess={(p: { originalWidth: number; originalHeight: number }) => {
                  setPageSize({ w: p.originalWidth, h: p.originalHeight });
                  if (fitPending.current) {
                    fitPending.current = false;
                    fitWidth(p.originalWidth);
                  }
                }}
                loading={<div className="h-[60vh] w-[40vw] bg-white/5" />}
              >
                {pageSize &&
                  visible.map((b, i) => (
                    <div
                      key={`${safePage}-${i}-${b.x0}-${b.y0}`}
                      ref={i === 0 ? firstMark : undefined}
                      className="evidence-mark pointer-events-none absolute rounded-[2px] border border-amber-600/80 bg-amber-400/35 mix-blend-multiply"
                      style={{
                        left: `${(b.x0 / pageSize.w) * 100}%`,
                        top: `${(b.y0 / pageSize.h) * 100}%`,
                        width: `${((b.x1 - b.x0) / pageSize.w) * 100}%`,
                        height: `${((b.y1 - b.y0) / pageSize.h) * 100}%`,
                      }}
                    />
                  ))}
              </Page>
            )}
          </Document>
        ) : (
          <div className="mx-auto mt-24 max-w-xs text-center text-sm text-white/70">
            <p className="font-medium text-white">No contract open</p>
            <p className="mt-1">Upload a PDF, or click an evidence reference to open the page it came from.</p>
          </div>
        )}
      </div>
    </section>
  );
}
