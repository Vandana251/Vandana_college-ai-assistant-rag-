import { useState } from 'react';
import { BookOpen, Copy, Check, FileText, Sparkles } from 'lucide-react';

function highlightQuery(text, query) {
  if (!query || !query.trim()) return text;
  const words = Array.from(
    new Set(
      query
        .trim()
        .split(/\s+/)
        .filter((w) => w.length > 3)
    )
  ).slice(0, 6);

  if (words.length === 0) return text;
  const escaped = words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const regex = new RegExp(`(${escaped.join('|')})`, 'gi');
  const parts = text.split(regex);

  return parts.map((part, i) =>
    regex.test(part) ? (
      <mark
        key={i}
        className="bg-indigo-500/25 text-indigo-200 rounded px-0.5 font-medium"
      >
        {part}
      </mark>
    ) : (
      part
    )
  );
}

export default function EvidenceInspector({
  sources,
  activeQuery,
  highlightedPage,
}) {
  const [copiedIdx, setCopiedIdx] = useState(null);

  const handleCopy = (text, idx) => {
    navigator.clipboard.writeText(text);
    setCopiedIdx(idx);
    setTimeout(() => setCopiedIdx(null), 1500);
  };

  return (
    <aside className="w-full xl:w-96 shrink-0 surface-card rounded-2xl flex flex-col overflow-hidden">
      <div className="px-4 py-3.5 border-b border-line flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-cyan-500/12 border border-cyan-500/25 flex items-center justify-center">
            <BookOpen className="w-4 h-4 text-cyan-400" />
          </div>
          <div>
            <h2 className="text-xs font-semibold text-main">
              Evidence & Citations
            </h2>
            <p className="text-[11px] text-dim">
              FAISS Cosine Similarity Inspector
            </p>
          </div>
        </div>
        {sources.length > 0 && (
          <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
            {sources.length} chunks
          </span>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-3.5 space-y-3">
        {sources.length === 0 ? (
          <div className="h-full min-h-[260px] flex flex-col items-center justify-center text-center px-4">
            <div className="w-11 h-11 rounded-2xl surface-elevated flex items-center justify-center mb-3">
              <Sparkles className="w-5 h-5 text-dim" />
            </div>
            <p className="text-xs font-medium text-sub">
              No active citations selected
            </p>
            <p className="text-[11px] text-dim mt-1 leading-relaxed">
              Ask a question or click any response’s{' '}
              <span className="font-mono text-indigo-400">[Page X]</span> badge
              to inspect the exact PDF passages and similarity scores.
            </p>
          </div>
        ) : (
          sources.map((src, idx) => {
            const pct = Math.max(0, Math.min(100, Math.round((src.score || 0) * 100)));
            const isHighlighted =
              highlightedPage != null && Number(src.page) === Number(highlightedPage);

            const scoreColor =
              pct >= 65
                ? 'bg-emerald-500 text-emerald-400'
                : pct >= 45
                ? 'bg-indigo-500 text-indigo-400'
                : 'bg-amber-500 text-amber-400';

            return (
              <div
                key={idx}
                className={`surface-elevated rounded-xl p-3.5 transition-all duration-200 ${
                  isHighlighted
                    ? 'ring-2 ring-indigo-500/70 border-indigo-500/50'
                    : 'hover:border-line-strong'
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="text-[10px] font-mono font-semibold px-2 py-0.5 rounded-md bg-indigo-500/15 text-indigo-300 border border-indigo-500/25 shrink-0">
                      Page {src.page}
                    </span>
                    <span className="text-[11px] text-sub truncate flex items-center gap-1">
                      <FileText className="w-3 h-3 shrink-0 text-dim" />
                      {src.source || 'Uploaded PDF'}
                    </span>
                  </div>
                  <button
                    onClick={() => handleCopy(src.text, idx)}
                    className="p-1 rounded hover:bg-white/5 text-dim hover:text-main shrink-0"
                    title="Copy excerpt"
                  >
                    {copiedIdx === idx ? (
                      <Check className="w-3.5 h-3.5 text-emerald-400" />
                    ) : (
                      <Copy className="w-3.5 h-3.5" />
                    )}
                  </button>
                </div>

                {/* Similarity Gauge */}
                <div className="mb-2.5">
                  <div className="flex items-center justify-between text-[10px] font-mono mb-1">
                    <span className="text-dim">Rank #{idx + 1} Relevance</span>
                    <span className={scoreColor.split(' ')[1]}>
                      {pct}% ({Number(src.score || 0).toFixed(3)})
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-800/70 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${scoreColor.split(' ')[0]}`}
                      style={{ width: `${Math.max(8, pct)}%` }}
                    />
                  </div>
                </div>

                <p className="text-xs leading-relaxed text-sub whitespace-pre-wrap break-words">
                  {highlightQuery(src.text || '', activeQuery)}
                </p>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
