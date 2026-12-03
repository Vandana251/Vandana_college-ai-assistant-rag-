import { useRef, useState } from 'react';
import {
  UploadCloud,
  FileText,
  Trash2,
  Sparkles,
  CheckCircle2,
  AlertCircle,
  Loader2,
  GraduationCap,
  X,
} from 'lucide-react';

function formatBytes(bytes = 0) {
  if (!bytes) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${(bytes / Math.pow(k, i)).toFixed(i === 0 ? 0 : 1)} ${sizes[i]}`;
}

const SAMPLE_PROMPTS = [
  'Summarize the key rules and policies in the uploaded documents.',
  'What are the important academic dates, deadlines, or exam schedules?',
  'List the fee structure, scholarship, or attendance requirements.',
  'What are the contact details or department guidelines mentioned?',
];

export default function Sidebar({
  documents,
  uploading,
  uploadStatus,
  onUploadFiles,
  onDeleteDoc,
  onClearAll,
  onSelectPrompt,
  isOpen,
  onClose,
}) {
  const inputRef = useRef(null);
  const [dragActive, setDragActive] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);

  const handleFiles = (fileList) => {
    const pdfs = Array.from(fileList || []).filter((f) =>
      f.name.toLowerCase().endsWith('.pdf')
    );
    if (pdfs.length > 0) {
      onUploadFiles(pdfs);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    handleFiles(e.dataTransfer.files);
  };

  return (
    <>
      {isOpen && (
        <div
          className="fixed inset-0 bg-black/60 backdrop-blur-xs z-30 lg:hidden"
          onClick={onClose}
        />
      )}
      <aside
        className={`fixed lg:static inset-y-0 left-0 z-40 w-80 shrink-0 surface-card border-r border-line flex flex-col transition-transform duration-200 ${
          isOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
        }`}
      >
        {/* Brand Header */}
        <div className="px-4 py-4 border-b border-line flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-500 flex items-center justify-center shadow-lg shadow-indigo-500/25">
              <GraduationCap className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-main">
                College AI Assistant
              </h1>
              <p className="text-[11px] text-sub">RAG Knowledge Engine</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="lg:hidden p-1.5 rounded-lg text-sub hover:text-main hover:bg-white/5"
            aria-label="Close sidebar"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Upload Zone */}
        <div className="p-4 border-b border-line">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => !uploading && inputRef.current?.click()}
            className={`relative rounded-xl border-2 border-dashed p-4 text-center cursor-pointer transition-all duration-200 ${
              dragActive
                ? 'border-indigo-400 bg-indigo-500/10 scale-[1.01]'
                : 'border-line-strong hover:border-indigo-400/60 hover:bg-indigo-500/5'
            } ${uploading ? 'opacity-75 pointer-events-none' : ''}`}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".pdf"
              multiple
              className="hidden"
              onChange={(e) => {
                handleFiles(e.target.files);
                e.target.value = '';
              }}
            />
            <div className="w-10 h-10 mx-auto rounded-xl bg-indigo-500/12 border border-indigo-500/25 flex items-center justify-center mb-2">
              {uploading ? (
                <Loader2 className="w-5 h-5 text-indigo-400 animate-spin" />
              ) : (
                <UploadCloud className="w-5 h-5 text-indigo-400" />
              )}
            </div>
            <p className="text-xs font-semibold text-main">
              {uploading ? 'Indexing PDF chunks...' : 'Upload College PDFs'}
            </p>
            <p className="text-[11px] text-dim mt-1">
              Drag & drop or click to browse (multi-PDF)
            </p>
          </div>

          {uploadStatus && (
            <div
              className={`mt-2.5 px-3 py-2 rounded-lg text-xs flex items-start gap-2 border ${
                uploadStatus.type === 'error'
                  ? 'bg-rose-500/10 border-rose-500/25 text-rose-300'
                  : 'bg-emerald-500/10 border-emerald-500/25 text-emerald-300'
              }`}
            >
              {uploadStatus.type === 'error' ? (
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              ) : (
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
              )}
              <span className="leading-snug">{uploadStatus.message}</span>
            </div>
          )}
        </div>

        {/* Document Inventory */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          <div>
            <div className="flex items-center justify-between mb-2.5">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-dim">
                Knowledge Base ({documents.length})
              </span>
              {documents.length > 0 && (
                confirmClear ? (
                  <div className="flex items-center gap-1.5">
                    <button
                      onClick={() => {
                        setConfirmClear(false);
                        onClearAll();
                      }}
                      className="text-[11px] px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 hover:bg-rose-500/30 font-medium"
                    >
                      Confirm
                    </button>
                    <button
                      onClick={() => setConfirmClear(false)}
                      className="text-[11px] px-1.5 py-0.5 rounded text-sub hover:text-main"
                    >
                      Cancel
                    </button>
                  </div>
                ) : (
                  <button
                    onClick={() => setConfirmClear(true)}
                    className="text-[11px] text-rose-400 hover:text-rose-300 flex items-center gap-1 font-medium"
                  >
                    <Trash2 className="w-3 h-3" />
                    Clear All
                  </button>
                )
              )}
            </div>

            {documents.length === 0 ? (
              <div className="surface-elevated rounded-xl p-4 text-center">
                <FileText className="w-6 h-6 text-dim mx-auto mb-1.5 opacity-60" />
                <p className="text-xs text-sub">No PDFs indexed yet</p>
                <p className="text-[11px] text-dim mt-0.5">
                  Upload handbooks, circulars, or syllabi to begin.
                </p>
              </div>
            ) : (
              <div className="space-y-2">
                {documents.map((doc) => (
                  <div
                    key={doc.stored_filename}
                    className="group surface-elevated rounded-xl p-2.5 flex items-start justify-between gap-2 transition-colors hover:border-indigo-500/30"
                  >
                    <div className="flex items-start gap-2.5 min-w-0">
                      <div className="w-8 h-8 rounded-lg bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center shrink-0 mt-0.5">
                        <FileText className="w-4 h-4 text-indigo-400" />
                      </div>
                      <div className="min-w-0">
                        <p
                          className="text-xs font-medium text-main truncate"
                          title={doc.name}
                        >
                          {doc.name}
                        </p>
                        <div className="flex flex-wrap items-center gap-1.5 mt-1 text-[10px] text-dim font-mono">
                          <span>{doc.pages}p</span>
                          <span>•</span>
                          <span>{doc.chunks} chunks</span>
                          <span>•</span>
                          <span>{formatBytes(doc.size_bytes)}</span>
                        </div>
                      </div>
                    </div>
                    <button
                      onClick={() => onDeleteDoc(doc.stored_filename)}
                      title="Remove document"
                      className="opacity-60 group-hover:opacity-100 p-1.5 rounded-lg text-sub hover:text-rose-400 hover:bg-rose-500/10 transition-all shrink-0"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Quick Prompts */}
          <div>
            <div className="flex items-center gap-1.5 mb-2">
              <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
              <span className="text-[11px] font-semibold uppercase tracking-wider text-dim">
                Quick Prompts
              </span>
            </div>
            <div className="space-y-1.5">
              {SAMPLE_PROMPTS.map((prompt, idx) => (
                <button
                  key={idx}
                  onClick={() => {
                    onSelectPrompt(prompt);
                    onClose();
                  }}
                  className="w-full text-left text-[11px] leading-relaxed px-3 py-2 rounded-lg surface-elevated text-sub hover:text-main hover:border-indigo-500/35 transition-all"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        </div>
      </aside>
    </>
  );
}
