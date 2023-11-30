import { PageDocument, PdfAlignmentAudit, WorklistItem } from './types';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.message || msg;
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  health: () =>
    requestJson<{
      status: string;
      version: string;
      model_loaded: boolean;
      model_architecture: string | null;
      model_seed: number | null;
    }>('/api/health'),

  listPages: () => requestJson<WorklistItem[]>('/api/pages'),

  getPage: (pageId: string) => requestJson<PageDocument>(`/api/pages/${encodeURIComponent(pageId)}`),

  loadObliqueDemo: () =>
    requestJson<PageDocument>('/api/pages/demo-oblique', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ allow_duplicate: true }),
    }),

  uploadPage: async (file: File, consented: boolean, glossary: string): Promise<PageDocument> => {
    const form = new FormData();
    form.append('file', file);
    form.append('consented', consented ? 'true' : 'false');
    form.append('allow_duplicate', 'true');
    form.append('glossary', glossary);
    return requestJson<PageDocument>('/api/pages/upload', { method: 'POST', body: form });
  },

  correctWord: (pageId: string, lineId: string, wordId: string, newText: string, note = '') =>
    requestJson<PageDocument>(`/api/pages/${encodeURIComponent(pageId)}/correct`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ line_id: lineId, word_id: wordId, new_text: newText, note }),
    }),

  groupCorrect: (pageId: string, edits: { line_id: string; word_id: string; new_text: string }[]) =>
    requestJson<PageDocument>(`/api/pages/${encodeURIComponent(pageId)}/group-correct`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ edits, note: 'batch UI group edit' }),
    }),

  undo: (pageId: string) =>
    requestJson<PageDocument>(`/api/pages/${encodeURIComponent(pageId)}/undo`, { method: 'POST' }),

  redo: (pageId: string) =>
    requestJson<PageDocument>(`/api/pages/${encodeURIComponent(pageId)}/redo`, { method: 'POST' }),

  overrideQuality: (pageId: string, lineId: string, reason: string) =>
    requestJson<PageDocument>(`/api/pages/${encodeURIComponent(pageId)}/override-quality`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ line_id: lineId, override_reason: reason }),
    }),

  excludeLine: (pageId: string, lineId: string, excluded: boolean) =>
    requestJson<PageDocument>(`/api/pages/${encodeURIComponent(pageId)}/exclude-line`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ line_id: lineId, excluded }),
    }),

  markDifficult: (pageId: string, lineId: string, note: string) =>
    requestJson<PageDocument>(`/api/pages/${encodeURIComponent(pageId)}/mark-difficult`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ line_id: lineId, note }),
    }),

  verifyPdfAlignment: (pageId: string) =>
    requestJson<PdfAlignmentAudit>(`/api/pages/${encodeURIComponent(pageId)}/verify-pdf`),

  exportActiveLearning: () =>
    requestJson<{
      out_dir: string;
      exported_records: number;
      consented_pages: number;
      leakage_checked: boolean;
    }>('/api/active-learning/export', { method: 'POST' }),

  validateAlto: (pageId: string) =>
    requestJson<{
      valid: boolean;
      lines_checked: number;
      strings_checked: number;
      findings: string[];
    }>(`/api/pages/${encodeURIComponent(pageId)}/validate-alto`),

  getPageStructure: (pageId: string) =>
    requestJson<{
      page_id: string;
      paragraphs: {
        paragraph_id: string;
        column_id: string;
        kind: string;
        line_ids: string[];
      }[];
      dag_validation: { valid: boolean; error: string | null };
    }>(`/api/pages/${encodeURIComponent(pageId)}/structure`),

  listModels: () =>
    requestJson<{ models_dir: string; checkpoints: string[] }>('/api/models/list'),
};
