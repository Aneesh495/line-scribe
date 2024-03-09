import React, { useEffect, useState } from 'react';
import { api } from './api';
import { AblationDashboard } from './components/AblationDashboard';
import { BatchManager } from './components/BatchManager';
import { BatchProgressPanel } from './components/BatchProgressPanel';
import { CalibrationMetricsView } from './components/CalibrationMetricsView';
import { ConcordanceAndMetsPanel } from './components/ConcordanceAndMetsPanel';
import { DewarpDiagnostics } from './components/DewarpDiagnostics';
import { DriftAndTaxonomyModal } from './components/DriftAndTaxonomyModal';
import { EnsembleCompareView } from './components/EnsembleCompareView';
import { ErrorTaxonomyPanel } from './components/ErrorTaxonomyPanel';
import { ExclusionMaskTool } from './components/ExclusionMaskTool';
import { ExportPreviewModal } from './components/ExportPreviewModal';
import { ForcedAlignmentInspector } from './components/ForcedAlignmentInspector';
import { GlossaryManagerPanel } from './components/GlossaryManagerPanel';
import { IiifAndSearchPanel } from './components/IiifAndSearchPanel';
import { InteractiveExclusionOverlay } from './components/InteractiveExclusionOverlay';
import { KeyboardShortcutsModal } from './components/KeyboardShortcutsModal';
import { LatticeInspector } from './components/LatticeInspector';
import { LayoutGraphViewer } from './components/LayoutGraphViewer';
import { LedgerTablePreview } from './components/LedgerTablePreview';
import { PageCanvas } from './components/PageCanvas';
import { PdfAuditModal } from './components/PdfAuditModal';
import { ProvenanceLedgerPanel } from './components/ProvenanceLedgerPanel';
import { QueueAndModelProfiler } from './components/QueueAndModelProfiler';
import { RevisionHistoryDrawer } from './components/RevisionHistoryDrawer';
import { RiskCoverageChart } from './components/RiskCoverageChart';
import { ScriptGateMatrix } from './components/ScriptGateMatrix';
import { TranscriptEditor } from './components/TranscriptEditor';
import { PageDocument, PdfAlignmentAudit, WorklistItem } from './types';

export const App: React.FC = () => {
  const [health, setHealth] = useState<{
    model_loaded: boolean;
    model_architecture: string | null;
    model_seed: number | null;
  } | null>(null);
  const [pages, setPages] = useState<WorklistItem[]>([]);
  const [doc, setDoc] = useState<PageDocument | null>(null);
  const [selectedLineId, setSelectedLineId] = useState<string | null>(null);
  const [selectedWordId, setSelectedWordId] = useState<string | null>(null);
  const [groupSelection, setGroupSelection] = useState<Record<string, boolean>>({});
  const [showOriginalBoxes, setShowOriginalBoxes] = useState(true);
  const [consented, setConsented] = useState(true);
  const [glossaryInput, setGlossaryInput] = useState('Eleanor, Vance, ledger');
  const [pdfAudit, setPdfAudit] = useState<PdfAlignmentAudit | null>(null);
  const [showShortcuts, setShowShortcuts] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string>('');
  const [errorMsg, setErrorMsg] = useState<string>('');

  const refreshPages = async () => {
    const list = await api.listPages();
    setPages(list);
    return list;
  };

  useEffect(() => {
    api.health().then(setHealth).catch(() => {});
    refreshPages()
      .then((list) => {
        if (list.length > 0) {
          return api.getPage(list[0].page_id).then((d) => {
            setDoc(d);
            setSelectedLineId(d.lines[0]?.line_id ?? null);
          });
        }
        return undefined;
      })
      .catch((e) => setErrorMsg(String(e)));
  }, []);

  const handleLoadDemo = async () => {
    setErrorMsg('');
    setPdfAudit(null);
    setStatusMsg('Processing oblique 2-column cursive demo...');
    try {
      const d = await api.loadObliqueDemo();
      setDoc(d);
      setSelectedLineId(d.lines[0]?.line_id ?? null);
      setSelectedWordId(d.lines[0]?.words[0]?.id ?? null);
      setGroupSelection({});
      await refreshPages();
      setStatusMsg(
        `Loaded oblique demo: ${d.layout.columns.length} columns, ${d.layout.margin_annotations.length} margin callout, round-trip max err ${d.round_trip_audit.max_error_px.toFixed(4)} px`,
      );
    } catch (e) {
      setErrorMsg(String(e));
      setStatusMsg('');
    }
  };

  const handleUpload = async (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    setErrorMsg('');
    setPdfAudit(null);
    setStatusMsg(`Uploading and dewarping ${file.name}...`);
    try {
      const d = await api.uploadPage(file, consented, glossaryInput);
      setDoc(d);
      setSelectedLineId(d.lines[0]?.line_id ?? null);
      await refreshPages();
      setStatusMsg(`Processed ${file.name}: ${d.lines.length} lines segmented`);
    } catch (e) {
      setErrorMsg(String(e));
      setStatusMsg('');
    }
  };

  const handleCorrectWord = async (lineId: string, wordId: string, newText: string) => {
    if (!doc) return;
    setErrorMsg('');
    try {
      const updated = await api.correctWord(doc.page_id, lineId, wordId, newText, 'workbench-edit');
      setDoc(updated);
      setPdfAudit(null);
      setStatusMsg(`Updated word ${wordId} -> "${newText}" (undo stack: ${updated.undo_cursor}/${updated.revisions.length})`);
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const handleGroupEdit = async (replacementText: string) => {
    if (!doc) return;
    const edits = Object.entries(groupSelection)
      .filter(([, on]) => on)
      .map(([key]) => {
        const [line_id, word_id] = key.split('::');
        return { line_id, word_id, new_text: replacementText };
      });
    if (edits.length === 0) return;
    setErrorMsg('');
    try {
      const updated = await api.groupCorrect(doc.page_id, edits);
      setDoc(updated);
      setGroupSelection({});
      setPdfAudit(null);
      setStatusMsg(`Applied group edit to ${edits.length} words`);
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const handleVerifyPdf = async () => {
    if (!doc) return;
    setErrorMsg('');
    try {
      const audit = await api.verifyPdfAlignment(doc.page_id);
      setPdfAudit(audit);
      setStatusMsg(
        audit.passed
          ? `PDF alignment PASSED (${audit.matched_words}/${audit.expected_words} spans, min IoU=${audit.min_iou.toFixed(3)})`
          : `PDF alignment FAILED: ${audit.mismatches.join('; ')}`,
      );
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const handleExportActiveLearning = async () => {
    setErrorMsg('');
    try {
      const rep = await api.exportActiveLearning();
      setStatusMsg(
        `Exported ${rep.exported_records} consented corrections from ${rep.consented_pages} pages to ${rep.out_dir} (leakage_checked=${rep.leakage_checked})`,
      );
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const selectedLine = doc?.lines.find((l) => l.line_id === selectedLineId);

  return (
    <div className="workbench">
      <header className="topbar">
        <div className="brand">
          <h1>Line Scribe</h1>
          <span className="subtitle">
            {health?.model_loaded
              ? `${health.model_architecture} (seed ${health.model_seed})`
              : 'Heuristic fallback (load trained .lsweights)'}
          </span>
        </div>
        <div className="toolbar">
          <button className="btn-primary" onClick={handleLoadDemo}>
            Load Oblique 2-Column Demo
          </button>
          <label className="btn-upload">
            Upload Image
            <input type="file" accept="image/*" onChange={handleUpload} hidden />
          </label>
          <label className="consent-check">
            <input
              type="checkbox"
              checked={consented}
              onChange={(e) => setConsented(e.target.checked)}
            />
            Consent AL
          </label>
          <input
            className="glossary-input"
            value={glossaryInput}
            onChange={(e) => setGlossaryInput(e.target.value)}
            placeholder="Glossary terms..."
            title="Protected glossary terms (comma-separated)"
          />
          {doc && (
            <>
              <button
                onClick={() => api.undo(doc.page_id).then(setDoc).catch((e) => setErrorMsg(String(e)))}
                disabled={doc.undo_cursor === 0}
              >
                Undo ({doc.undo_cursor})
              </button>
              <button
                onClick={() => api.redo(doc.page_id).then(setDoc).catch((e) => setErrorMsg(String(e)))}
                disabled={doc.undo_cursor >= doc.revisions.length}
              >
                Redo
              </button>
              <button onClick={handleVerifyPdf}>Verify PDF Alignment</button>
              <a className="btn-link" href={`/api/pages/${encodeURIComponent(doc.page_id)}/export/txt`} download>
                TXT
              </a>
              <a className="btn-link" href={`/api/pages/${encodeURIComponent(doc.page_id)}/export/alto`} download>
                ALTO XML
              </a>
              <a className="btn-link" href={`/api/pages/${encodeURIComponent(doc.page_id)}/export/pdf`} download>
                Searchable PDF
              </a>
            </>
          )}
          <button onClick={handleExportActiveLearning}>Export Active Learning</button>
          <button onClick={() => setShowShortcuts(true)} title="Keyboard Shortcuts">
            Shortcuts (?)
          </button>
        </div>
      </header>
      <KeyboardShortcutsModal open={showShortcuts} onClose={() => setShowShortcuts(false)} />

      {(statusMsg || errorMsg) && (
        <div className={`banner ${errorMsg ? 'banner-err' : 'banner-ok'}`}>
          {errorMsg || statusMsg}
        </div>
      )}

      {pdfAudit && (
        <div className={`audit-strip ${pdfAudit.passed ? 'audit-pass' : 'audit-fail'}`}>
          <strong>Searchable PDF Alignment Audit ({pdfAudit.coordinate_space}):</strong>{' '}
          {pdfAudit.matched_words}/{pdfAudit.expected_words} words aligned | min IoU ={' '}
          {pdfAudit.min_iou.toFixed(3)} | max center error ={' '}
          {pdfAudit.max_center_error_px.toFixed(2)} px
        </div>
      )}

      <div className="workspace-grid">
        <aside className="worklist-sidebar">
          <h3>Worklist ({pages.length})</h3>
          <ul>
            {pages.map((p) => (
              <li
                key={p.page_id}
                className={doc?.page_id === p.page_id ? 'active' : ''}
                onClick={() =>
                  api.getPage(p.page_id).then((d) => {
                    setDoc(d);
                    setSelectedLineId(d.lines[0]?.line_id ?? null);
                    setPdfAudit(null);
                  })
                }
              >
                <div className="wl-name">{p.source_filename}</div>
                <div className="wl-meta">
                  <span>{p.status}</span>
                  <code>{p.page_id.slice(0, 14)}</code>
                </div>
              </li>
            ))}
          </ul>
          {doc && (
            <div className="geom-summary">
              <h4>Geometry &amp; Script Gate</h4>
              <p>Columns: {doc.layout.columns.length} | Margins: {doc.layout.margin_annotations.length}</p>
              <p>Deskew: {doc.layout.detected_rotation_deg.toFixed(2)} deg | Ruled: {String(doc.layout.ruled_lines_detected)}</p>
              <p>Round-trip max err: {doc.round_trip_audit.max_error_px.toFixed(4)} px</p>
              <p>Script: English Latin (Active)</p>
            </div>
          )}
        </aside>

        <main className="main-split">
          {doc ? (
            <>
              <section className="pane-left">
                <div className="pane-bar">
                  <span>Original Photographed Geometry ({doc.original_width}x{doc.original_height})</span>
                  <label>
                    <input
                      type="checkbox"
                      checked={showOriginalBoxes}
                      onChange={(e) => setShowOriginalBoxes(e.target.checked)}
                    />
                    Seam polygons
                  </label>
                </div>
                <PageCanvas
                  doc={doc}
                  selectedLineId={selectedLineId}
                  selectedWordId={selectedWordId}
                  showOriginalBoxes={showOriginalBoxes}
                  onSelectLine={(id) => {
                    setSelectedLineId(id);
                    setSelectedWordId(null);
                  }}
                  onSelectWord={(lid, wid) => {
                    setSelectedLineId(lid);
                    setSelectedWordId(wid);
                  }}
                />
                <LatticeInspector line={selectedLine} />
                <ForcedAlignmentInspector line={selectedLine ?? null} />
                <EnsembleCompareView doc={doc} selectedLine={selectedLine ?? null} />
                <LayoutGraphViewer doc={doc} onSelectLine={(id) => setSelectedLineId(id)} />
                <DewarpDiagnostics doc={doc} />
                <CalibrationMetricsView doc={doc} />
                <RiskCoverageChart doc={doc} />
                <ErrorTaxonomyPanel doc={doc} />
                <LedgerTablePreview doc={doc} />
                <GlossaryManagerPanel doc={doc} />
                <AblationDashboard revisionKey={doc.revisions.length} />
              </section>

              <section className="pane-right">
                <TranscriptEditor
                  doc={doc}
                  selectedLineId={selectedLineId}
                  selectedWordId={selectedWordId}
                  groupSelection={groupSelection}
                  onSelectLine={(id) => setSelectedLineId(id)}
                  onSelectWord={(lid, wid) => {
                    setSelectedLineId(lid);
                    setSelectedWordId(wid);
                  }}
                  onToggleGroupWord={(k) =>
                    setGroupSelection((prev) => ({ ...prev, [k]: !prev[k] }))
                  }
                  onCorrectWord={handleCorrectWord}
                  onApplyGroupEdit={handleGroupEdit}
                  onOverrideQuality={(lid) =>
                    api
                      .overrideQuality(doc.page_id, lid, 'operator visual confirmation')
                      .then(setDoc)
                      .catch((e) => setErrorMsg(String(e)))
                  }
                  onExcludeLine={(lid, ex) =>
                    api
                      .excludeLine(doc.page_id, lid, ex)
                      .then(setDoc)
                      .catch((e) => setErrorMsg(String(e)))
                  }
                  onMarkDifficult={(lid) =>
                    api
                      .markDifficult(doc.page_id, lid, 'flagged in workbench UI')
                      .then(setDoc)
                      .catch((e) => setErrorMsg(String(e)))
                  }
                />
                <div style={{ marginTop: 12, display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <ExclusionMaskTool
                    doc={doc}
                    onToggleLineExcluded={(lid, ex) =>
                      api
                        .excludeLine(doc.page_id, lid, ex)
                        .then(setDoc)
                        .catch((e) => setErrorMsg(String(e)))
                    }
                  />
                  <InteractiveExclusionOverlay
                    doc={doc}
                    onToggleExclude={(lid, ex) =>
                      api
                        .excludeLine(doc.page_id, lid, ex)
                        .then(setDoc)
                        .catch((e) => setErrorMsg(String(e)))
                    }
                  />
                  <BatchProgressPanel pages={pages} />
                  <QueueAndModelProfiler />
                  <DriftAndTaxonomyModal doc={doc} />
                  <ConcordanceAndMetsPanel doc={doc} />
                  <RevisionHistoryDrawer
                    doc={doc}
                    onUndo={() => api.undo(doc.page_id).then(setDoc).catch((e) => setErrorMsg(String(e)))}
                    onRedo={() => api.redo(doc.page_id).then(setDoc).catch((e) => setErrorMsg(String(e)))}
                  />
                  <BatchManager
                    pages={pages}
                    activePageId={doc.page_id}
                    onSelectPage={(pid) =>
                      api.getPage(pid).then((d) => {
                        setDoc(d);
                        setSelectedLineId(d.lines[0]?.line_id ?? null);
                        setPdfAudit(null);
                      })
                    }
                    onRefresh={() => refreshPages().catch((e) => setErrorMsg(String(e)))}
                    onExportActiveLearning={handleExportActiveLearning}
                  />
                  <ExportPreviewModal doc={doc} />
                  <PdfAuditModal audit={pdfAudit} onRunAudit={handleVerifyPdf} />
                  <IiifAndSearchPanel
                    doc={doc}
                    onSelectPageLine={(pid, lid) => {
                      if (pid === doc.page_id) {
                        setSelectedLineId(lid);
                      } else {
                        api.getPage(pid).then((d) => {
                          setDoc(d);
                          setSelectedLineId(lid);
                        });
                      }
                    }}
                  />
                  <ProvenanceLedgerPanel doc={doc} />
                  <ScriptGateMatrix />
                </div>
              </section>
            </>
          ) : (
            <div className="empty-state">
              <h2>Line Scribe Workbench</h2>
              <p>Click "Load Oblique 2-Column Demo" or upload a photographed handwritten page to begin.</p>
            </div>
          )}
        </main>
      </div>
    </div>
  );
};
