import {
  FileText,
  Scissors,
  Sparkles,
  Database,
  Cpu,
  ArrowRight,
  ExternalLink,
  CheckCircle2,
  Server,
} from 'lucide-react';

export default function PipelineView({ health, stats }) {
  const stages = [
    {
      step: '01',
      title: 'PDF Ingestion',
      tool: 'PyMuPDF (fitz)',
      desc: 'Page-by-page text extraction preserving page indices for exact citation attribution.',
      icon: FileText,
      color: 'text-indigo-400 bg-indigo-500/12 border-indigo-500/25',
    },
    {
      step: '02',
      title: 'Sliding Chunking',
      tool: `${stats?.chunk_size ?? 1000} chars / ${stats?.chunk_overlap ?? 200} overlap`,
      desc: 'Overlapping window segmentation prevents context loss across paragraph boundaries.',
      icon: Scissors,
      color: 'text-cyan-400 bg-cyan-500/12 border-cyan-500/25',
    },
    {
      step: '03',
      title: 'Dense Embeddings',
      tool: stats?.embedding_model || 'all-MiniLM-L6-v2',
      desc: `SentenceTransformers generates ${stats?.vector_dim ?? 384}-dimensional L2-normalized vectors.`,
      icon: Sparkles,
      color: 'text-emerald-400 bg-emerald-500/12 border-emerald-500/25',
    },
    {
      step: '04',
      title: 'FAISS Vector Index',
      tool: 'IndexFlatIP (Cosine)',
      desc: `Persisted locally in backend/data/vector_store (${stats?.total_chunks ?? 0} vectors ready).`,
      icon: Database,
      color: 'text-amber-400 bg-amber-500/12 border-amber-500/25',
    },
    {
      step: '05',
      title: 'Grounded Generation',
      tool: stats?.llm_model || 'openai/gpt-oss-120b',
      desc: 'Groq LPU inference answers strictly from retrieved chunks with [Page X] citations.',
      icon: Cpu,
      color: 'text-purple-400 bg-purple-500/12 border-purple-500/25',
    },
  ];

  return (
    <div className="space-y-4">
      <div className="surface-card rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
          <div>
            <h2 className="text-sm font-semibold text-main flex items-center gap-2">
              <Server className="w-4 h-4 text-indigo-400" />
              RAG Architecture & Pipeline Telemetry
            </h2>
            <p className="text-xs text-sub mt-0.5">
              End-to-end Retrieval-Augmented Generation stack powering College AI Assistant
            </p>
          </div>
          <a
            href="/docs"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl surface-elevated border border-line-strong text-xs font-medium text-indigo-300 hover:text-indigo-200 hover:border-indigo-500/40 transition-colors"
          >
            <span>Open Swagger API Docs</span>
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
          {stages.map((s, idx) => {
            const Icon = s.icon;
            return (
              <div key={s.step} className="relative flex flex-col">
                <div className="surface-elevated rounded-xl p-4 h-full flex flex-col justify-between gap-3">
                  <div>
                    <div className="flex items-center justify-between mb-3">
                      <div
                        className={`w-9 h-9 rounded-lg border flex items-center justify-center ${s.color}`}
                      >
                        <Icon className="w-4 h-4" />
                      </div>
                      <span className="text-[11px] font-mono text-dim">
                        STAGE {s.step}
                      </span>
                    </div>
                    <h3 className="text-xs font-semibold text-main">{s.title}</h3>
                    <p className="text-[11px] font-mono text-indigo-400 mt-1 break-all">
                      {s.tool}
                    </p>
                    <p className="text-[11px] text-sub mt-2 leading-relaxed">
                      {s.desc}
                    </p>
                  </div>
                </div>
                {idx < stages.length - 1 && (
                  <ArrowRight className="hidden md:block w-4 h-4 text-dim absolute -right-3.5 top-1/2 -translate-y-1/2 z-10" />
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Live API Endpoints Card */}
      <div className="surface-card rounded-2xl p-5">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-dim mb-3">
          Active FastAPI Endpoints
        </h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {[
            { method: 'GET', path: '/health', desc: 'Service & vector status' },
            { method: 'POST', path: '/upload/', desc: 'Ingest & index PDF' },
            { method: 'POST', path: '/chat/', desc: 'RAG Q&A with citations' },
            { method: 'GET', path: '/documents/', desc: 'List indexed PDFs & stats' },
          ].map((ep) => (
            <div
              key={ep.path}
              className="surface-elevated rounded-xl p-3 flex items-start justify-between gap-2"
            >
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-[10px] font-mono font-bold px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-400">
                    {ep.method}
                  </span>
                  <span className="text-xs font-mono text-main">{ep.path}</span>
                </div>
                <p className="text-[11px] text-sub mt-1.5">{ep.desc}</p>
              </div>
              <CheckCircle2
                className={`w-4 h-4 shrink-0 ${
                  health?.status === 'ok' ? 'text-emerald-400' : 'text-dim'
                }`}
              />
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
