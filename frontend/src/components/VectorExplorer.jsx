import { useEffect, useState } from 'react';
import { Search, Layers, FileText, RefreshCw } from 'lucide-react';
import { getChunks } from '../api/client';

export default function VectorExplorer({ totalChunks }) {
  const [query, setQuery] = useState('');
  const [chunks, setChunks] = useState([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);

  const loadChunks = async (q = '') => {
    setLoading(true);
    try {
      const res = await getChunks(q, 120);
      setChunks(res.chunks || []);
      setTotal(res.total || 0);
    } catch {
      setChunks([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadChunks(query);
  }, [totalChunks]);

  const handleSearch = (e) => {
    e.preventDefault();
    loadChunks(query);
  };

  return (
    <div className="surface-card rounded-2xl flex flex-col overflow-hidden min-h-[540px]">
      <div className="px-5 py-4 border-b border-line flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-main flex items-center gap-2">
            <Layers className="w-4 h-4 text-cyan-400" />
            Vector Store Chunk Explorer
          </h2>
          <p className="text-xs text-sub mt-0.5">
            Inspect the exact overlapping text chunks indexed in FAISS ({total} total)
          </p>
        </div>

        <form onSubmit={handleSearch} className="flex items-center gap-2">
          <div className="relative">
            <Search className="w-4 h-4 text-dim absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter chunks by keyword..."
              className="pl-9 pr-3 py-1.5 rounded-xl surface-elevated border border-line-strong text-xs text-main placeholder:text-dim focus:outline-none focus:border-indigo-500 w-56 sm:w-64"
            />
          </div>
          <button
            type="submit"
            className="px-3 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium cursor-pointer"
          >
            Search
          </button>
          <button
            type="button"
            onClick={() => {
              setQuery('');
              loadChunks('');
            }}
            className="p-1.5 rounded-xl surface-elevated text-sub hover:text-main"
            title="Refresh chunks"
          >
            <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </form>
      </div>

      <div className="flex-1 overflow-y-auto p-5">
        {chunks.length === 0 ? (
          <div className="h-64 flex flex-col items-center justify-center text-center">
            <Layers className="w-8 h-8 text-dim mb-2 opacity-60" />
            <p className="text-sm font-medium text-sub">No chunks found</p>
            <p className="text-xs text-dim mt-1">
              {total === 0
                ? 'Upload a PDF document to populate the FAISS vector store.'
                : 'Try a different keyword filter.'}
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            {chunks.map((chunk) => (
              <div
                key={chunk.id}
                className="surface-elevated rounded-xl p-4 flex flex-col justify-between gap-3 hover:border-indigo-500/35 transition-colors"
              >
                <div>
                  <div className="flex items-center justify-between gap-2 mb-2.5">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/25">
                        #{chunk.id + 1}
                      </span>
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-cyan-500/12 text-cyan-300 border border-cyan-500/25">
                        Page {chunk.page}
                      </span>
                    </div>
                    <span className="text-[11px] text-dim truncate flex items-center gap-1">
                      <FileText className="w-3 h-3 shrink-0" />
                      {chunk.source}
                    </span>
                  </div>
                  <p className="text-xs leading-relaxed text-sub line-clamp-6 whitespace-pre-wrap">
                    {chunk.text}
                  </p>
                </div>
                <div className="pt-2 border-t border-line flex items-center justify-between text-[10px] font-mono text-dim">
                  <span>{chunk.text.length} chars</span>
                  <span>L2-Normalized Inner Product</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
