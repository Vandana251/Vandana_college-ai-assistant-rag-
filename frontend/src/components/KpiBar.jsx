import { FileText, Database, Cpu, Zap } from 'lucide-react';

function formatBytes(bytes = 0) {
  if (!bytes) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${(bytes / Math.pow(k, i)).toFixed(i === 0 ? 0 : 1)} ${sizes[i]}`;
}

export default function KpiBar({ stats, documents, lastLatencyMs, topK }) {
  const totalBytes = documents.reduce((acc, doc) => acc + (doc.size_bytes || 0), 0);
  const totalPages = documents.reduce((acc, doc) => acc + (doc.pages || 0), 0);

  const cards = [
    {
      label: 'Indexed Documents',
      value: String(stats?.total_documents ?? documents.length ?? 0),
      sub: `${totalPages} pages • ${formatBytes(totalBytes)}`,
      icon: FileText,
      accent: 'text-indigo-400 bg-indigo-500/10 border-indigo-500/20',
    },
    {
      label: 'FAISS Vector Chunks',
      value: String(stats?.total_chunks ?? 0),
      sub: `${stats?.vector_dim ?? 384}-dim • ${stats?.embedding_model || 'all-MiniLM-L6-v2'}`,
      icon: Database,
      accent: 'text-cyan-400 bg-cyan-500/10 border-cyan-500/20',
    },
    {
      label: 'Active LLM Engine',
      value: stats?.llm_model
        ? stats.llm_model.replace('openai/', '').replace('llama-3.3-', 'LLaMA 3.3 ').toUpperCase()
        : 'GPT-OSS-120B',
      sub: 'Groq LPU Inference • Grounded RAG',
      icon: Cpu,
      accent: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20',
    },
    {
      label: 'Retrieval Telemetry',
      value: lastLatencyMs != null ? `${lastLatencyMs} ms` : `Top-${topK}`,
      sub: lastLatencyMs != null ? `Top-${topK} cosine search + LLM` : `Cosine similarity (IndexFlatIP)`,
      icon: Zap,
      accent: 'text-amber-400 bg-amber-500/10 border-amber-500/20',
    },
  ];

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
      {cards.map((card) => {
        const Icon = card.icon;
        return (
          <div
            key={card.label}
            className="surface-card rounded-xl px-4 py-3 flex items-center justify-between gap-3 transition-all duration-200 hover:border-indigo-500/35"
          >
            <div className="min-w-0">
              <p className="text-[11px] font-medium uppercase tracking-wider text-dim">
                {card.label}
              </p>
              <p className="text-lg font-semibold text-main truncate mt-0.5 tabular-nums">
                {card.value}
              </p>
              <p className="text-xs text-sub truncate mt-0.5">{card.sub}</p>
            </div>
            <div className={`w-10 h-10 rounded-lg border flex items-center justify-center shrink-0 ${card.accent}`}>
              <Icon className="w-5 h-5" />
            </div>
          </div>
        );
      })}
    </div>
  );
}
