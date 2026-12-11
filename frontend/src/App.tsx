import { useCallback, useEffect, useState } from 'react';
import { GitCompare, MessageSquareText } from 'lucide-react';
import { errorMessage, listDocuments } from './api';
import { ALL_DOCS } from './constants';
import { AskPanel } from './components/AskPanel';
import { ComparePanel } from './components/ComparePanel';
import { PdfViewer } from './components/PdfViewer';
import { TopBar } from './components/TopBar';
import { useUpload } from './hooks/useUpload';
import type { Citation, DocumentSummary, ViewState } from './types';

type Tab = 'ask' | 'compare';

const EMPTY_VIEW: ViewState = { docId: null, page: 1, highlights: [], evidenceId: null };

export default function App() {
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string>(ALL_DOCS);
  const [tab, setTab] = useState<Tab>('ask');
  const [view, setView] = useState<ViewState>(EMPTY_VIEW);

  const refreshDocuments = useCallback(async () => {
    try {
      const list = await listDocuments();
      setDocuments(list);
      setDocsError(null);
      return list;
    } catch (e) {
      setDocsError(errorMessage(e));
      return [] as DocumentSummary[];
    }
  }, []);

  useEffect(() => {
    void refreshDocuments();
  }, [refreshDocuments]);

  // Keep the viewer pointed at a document that exists.
  useEffect(() => {
    if (documents.length === 0) {
      if (view.docId !== null) setView(EMPTY_VIEW);
      return;
    }
    if (!view.docId || !documents.some((d) => d.document_id === view.docId)) {
      const preferred = documents.find((d) => d.document_id === selected)?.document_id;
      setView({ ...EMPTY_VIEW, docId: preferred ?? documents[0].document_id });
    }
  }, [documents, view.docId, selected]);

  const selectDoc = (id: string) => {
    setSelected(id);
    if (id !== ALL_DOCS) setView({ ...EMPTY_VIEW, docId: id });
  };

  const focusCitation = useCallback((evidenceId: string, c: Citation) => {
    setView({ docId: c.document_id, page: c.page, highlights: c.bounding_boxes, evidenceId });
  }, []);

  const upload = useUpload(async (id) => {
    await refreshDocuments();
    setSelected(id);
    setView({ ...EMPTY_VIEW, docId: id });
  });

  const activeDoc = documents.find((d) => d.document_id === view.docId) ?? null;

  const tabs: { id: Tab; label: string; icon: typeof GitCompare }[] = [
    { id: 'ask', label: 'Ask Contract', icon: MessageSquareText },
    { id: 'compare', label: 'Compare Contracts', icon: GitCompare },
  ];

  return (
    <div className="flex h-full flex-col">
      <TopBar
        documents={documents}
        selectedDocId={selected}
        onSelect={selectDoc}
        upload={upload.state}
        onUpload={(f) => void upload.start(f)}
        onDismissUpload={upload.dismiss}
      />
      {docsError && (
        <p className="shrink-0 border-b border-red-200 bg-red-50 px-4 py-2 text-sm text-red-900" role="alert">
          Could not load documents: {docsError}
        </p>
      )}

      <main className="grid min-h-0 flex-1 grid-rows-[minmax(0,1fr)_minmax(0,1fr)] lg:grid-cols-[minmax(420px,5fr)_7fr] lg:grid-rows-1">
        <div className="flex min-h-0 flex-col border-r border-rule">
          <div role="tablist" aria-label="Workspace" className="flex shrink-0 gap-1 border-b border-rule bg-white px-3">
            {tabs.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                role="tab"
                type="button"
                id={`tab-${id}`}
                aria-selected={tab === id}
                aria-controls={`panel-${id}`}
                onClick={() => setTab(id)}
                className={`-mb-px flex items-center gap-2 border-b-2 px-3 py-3 text-sm font-medium transition-colors ${
                  tab === id ? 'border-brand text-brand' : 'border-transparent text-inksoft hover:text-ink'
                }`}
              >
                <Icon className="h-4 w-4" aria-hidden />
                {label}
              </button>
            ))}
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto">
            <div role="tabpanel" id="panel-ask" aria-labelledby="tab-ask" hidden={tab !== 'ask'}>
              <AskPanel documents={documents} selectedDocId={selected} activeEvidenceId={view.evidenceId} onFocus={focusCitation} />
            </div>
            <div role="tabpanel" id="panel-compare" aria-labelledby="tab-compare" hidden={tab !== 'compare'}>
              <ComparePanel documents={documents} activeEvidenceId={view.evidenceId} onFocus={focusCitation} />
            </div>
          </div>
        </div>

        <PdfViewer
          docId={view.docId}
          docName={activeDoc?.filename ?? null}
          page={view.page}
          highlights={view.highlights}
          onPageChange={(page) => setView((v) => ({ ...v, page }))}
        />
      </main>
    </div>
  );
}
