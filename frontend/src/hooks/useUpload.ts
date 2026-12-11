import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError, errorMessage, getDocumentStatus, uploadDocument } from '../api';

export type UploadState =
  | { phase: 'idle' }
  | { phase: 'uploading'; filename: string }
  | { phase: 'processing'; filename: string }
  | { phase: 'failed'; filename: string; error: string };

const POLL_MS = 1500;

export function useUpload(onCompleted: (documentId: string) => void | Promise<void>) {
  const [state, setState] = useState<UploadState>({ phase: 'idle' });
  const alive = useRef(true);
  const timer = useRef<number | undefined>(undefined);
  const onCompletedRef = useRef(onCompleted);
  onCompletedRef.current = onCompleted;

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
      window.clearTimeout(timer.current);
    };
  }, []);

  const start = useCallback(async (file: File) => {
    window.clearTimeout(timer.current);
    setState({ phase: 'uploading', filename: file.name });
    try {
      const res = await uploadDocument(file);
      if (!alive.current) return;
      setState({ phase: 'processing', filename: res.filename });

      const poll = async (): Promise<void> => {
        if (!alive.current) return;
        try {
          const s = await getDocumentStatus(res.document_id);
          if (!alive.current) return;
          if (s.status === 'completed') {
            await onCompletedRef.current(res.document_id);
            if (alive.current) setState({ phase: 'idle' });
            return;
          }
          if (s.status === 'failed') {
            setState({
              phase: 'failed',
              filename: res.filename,
              error: s.error ?? 'The document could not be processed.',
            });
            return;
          }
        } catch (e) {
          if (e instanceof ApiError && e.status === 404) {
            if (alive.current) {
              setState({ phase: 'failed', filename: res.filename, error: 'The document was not found.' });
            }
            return;
          }
          // Transient network error: keep polling.
        }
        timer.current = window.setTimeout(() => void poll(), POLL_MS);
      };
      timer.current = window.setTimeout(() => void poll(), POLL_MS);
    } catch (e) {
      if (alive.current) setState({ phase: 'failed', filename: file.name, error: errorMessage(e) });
    }
  }, []);

  const dismiss = useCallback(() => setState({ phase: 'idle' }), []);

  return { state, start, dismiss };
}
