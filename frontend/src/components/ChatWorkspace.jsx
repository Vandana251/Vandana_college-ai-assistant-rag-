import { useEffect, useRef, useState } from 'react';
import {
  Send,
  Bot,
  User,
  SlidersHorizontal,
  Download,
  RotateCcw,
  Sparkles,
  Clock,
  Copy,
  Check,
  FileSearch,
} from 'lucide-react';

function renderFormattedText(content, onCitationClick) {
  const lines = content.split('\n');

  const renderInline = (line) => {
    // Split on bold **...** or [Page X] / 【Page X】 citations
    const tokenRegex = /(\*\*[^*]+\*\*|[\[【](?:[^\]】]*\|\s*)?Page\s+\d+[\]】])/gi;
    const parts = line.split(tokenRegex);

    return parts.map((part, idx) => {
      if (part.startsWith('**') && part.endsWith('**')) {
        return (
          <strong key={idx} className="font-semibold text-main">
            {part.slice(2, -2)}
          </strong>
        );
      }
      const pageMatch = part.match(/Page\s+(\d+)/i);
      if (
        ((part.startsWith('[') && part.endsWith(']')) ||
          (part.startsWith('【') && part.endsWith('】'))) &&
        pageMatch
      ) {
        const pageNum = Number(pageMatch[1]);
        return (
          <button
            key={idx}
            type="button"
            onClick={() => onCitationClick(pageNum)}
            className="inline-flex items-center gap-1 mx-0.5 px-1.5 py-0.5 rounded-md text-[11px] font-mono font-semibold bg-indigo-500/18 text-indigo-300 border border-indigo-500/30 hover:bg-indigo-500/30 transition-colors cursor-pointer"
            title={`Inspect Page ${pageNum} source`}
          >
            {part}
          </button>
        );
      }
      return part;
    });
  };

  return (
    <div className="space-y-1.5 text-[13.5px] leading-relaxed">
      {lines.map((line, i) => {
        const trimmed = line.trim();
        if (!trimmed) return <div key={i} className="h-1.5" />;

        if (trimmed.startsWith('### ')) {
          return (
            <h4 key={i} className="text-sm font-semibold text-main pt-1">
              {renderInline(trimmed.slice(4))}
            </h4>
          );
        }
        if (trimmed.startsWith('## ')) {
          return (
            <h3 key={i} className="text-base font-semibold text-main pt-1">
              {renderInline(trimmed.slice(3))}
            </h3>
          );
        }
        if (/^[-*•]\s+/.test(trimmed)) {
          return (
            <div key={i} className="flex items-start gap-2 pl-1">
              <span className="w-1.5 h-1.5 rounded-full bg-indigo-400 mt-2 shrink-0" />
              <span>{renderInline(trimmed.replace(/^[-*•]\s+/, ''))}</span>
            </div>
          );
        }
        if (/^\d+\.\s+/.test(trimmed)) {
          const numMatch = trimmed.match(/^(\d+\.)\s+(.*)$/);
          return (
            <div key={i} className="flex items-start gap-2 pl-1">
              <span className="font-mono text-xs text-indigo-400 mt-0.5 shrink-0">
                {numMatch[1]}
              </span>
              <span>{renderInline(numMatch[2])}</span>
            </div>
          );
        }
        return <p key={i}>{renderInline(line)}</p>;
      })}
    </div>
  );
}

export default function ChatWorkspace({
  messages,
  loading,
  input,
  setInput,
  topK,
  setTopK,
  temperature,
  setTemperature,
  hasDocuments,
  onSend,
  onClearChat,
  onSelectMessageSources,
  onCitationClick,
}) {
  const bottomRef = useRef(null);
  const [showControls, setShowControls] = useState(false);
  const [copiedMsgId, setCopiedMsgId] = useState(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!input.trim() || loading) return;
    onSend(input);
  };

  const handleExport = () => {
    if (messages.length === 0) return;
    const md = messages
      .map((m) => {
        const header = m.role === 'user' ? '### Student Question' : '### College AI Assistant Answer';
        const sourcesText =
          m.sources && m.sources.length > 0
            ? `\n\n**Sources:** ${m.sources
                .map((s) => `${s.source || 'PDF'} (Page ${s.page}, ${(s.score * 100).toFixed(1)}%)`)
                .join(' | ')}`
            : '';
        return `${header}\n\n${m.content}${sourcesText}`;
      })
      .join('\n\n---\n\n');

    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `college-ai-chat-${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopyMessage = (msg) => {
    navigator.clipboard.writeText(msg.content);
    setCopiedMsgId(msg.id);
    setTimeout(() => setCopiedMsgId(null), 1500);
  };

  return (
    <div className="flex-1 surface-card rounded-2xl flex flex-col overflow-hidden min-h-[540px]">
      {/* Chat Toolbar */}
      <div className="px-4 py-3 border-b border-line flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
          <span className="text-xs font-semibold text-main">
            Grounded Q&A Session
          </span>
          <span className="hidden sm:inline-block text-[11px] font-mono px-2 py-0.5 rounded-full surface-elevated text-sub">
            Top-{topK} • Temp {temperature.toFixed(1)}
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setShowControls((v) => !v)}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors ${
              showControls
                ? 'bg-indigo-500/15 text-indigo-300 border border-indigo-500/30'
                : 'surface-elevated text-sub hover:text-main'
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span>RAG Controls</span>
          </button>
          <button
            type="button"
            onClick={handleExport}
            disabled={messages.length === 0}
            className="p-1.5 rounded-lg surface-elevated text-sub hover:text-main disabled:opacity-40"
            title="Export chat as Markdown"
          >
            <Download className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onClearChat}
            disabled={messages.length === 0}
            className="p-1.5 rounded-lg surface-elevated text-sub hover:text-rose-400 disabled:opacity-40"
            title="Reset conversation"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Collapsible RAG Controls */}
      {showControls && (
        <div className="px-4 py-3 border-b border-line surface-elevated grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <div className="flex items-center justify-between text-xs mb-1.5">
              <span className="font-medium text-main">
                Retrieval Depth (Top-K Chunks)
              </span>
              <span className="font-mono text-indigo-400 font-semibold">
                {topK} chunks
              </span>
            </div>
            <input
              type="range"
              min="1"
              max="8"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full accent-indigo-500 cursor-pointer"
            />
          </div>

          <div>
            <div className="flex items-center justify-between text-xs mb-1.5">
              <span className="font-medium text-main">Response Precision</span>
              <span className="font-mono text-cyan-400 font-semibold">
                {temperature.toFixed(1)}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {[
                { label: 'Strict (0.1)', value: 0.1 },
                { label: 'Balanced (0.4)', value: 0.4 },
                { label: 'Detailed (0.7)', value: 0.7 },
              ].map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => setTemperature(preset.value)}
                  className={`py-1 px-2 rounded-lg text-[11px] font-medium border transition-all ${
                    Math.abs(temperature - preset.value) < 0.05
                      ? 'bg-indigo-500/20 border-indigo-500/40 text-indigo-300'
                      : 'border-line text-sub hover:text-main'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Message Stream */}
      <div className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-5">
        {messages.length === 0 ? (
          <div className="h-full min-h-[340px] flex flex-col items-center justify-center text-center max-w-lg mx-auto px-4">
            <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-indigo-500/20 to-cyan-500/20 border border-indigo-500/30 flex items-center justify-center mb-4">
              <Sparkles className="w-7 h-7 text-indigo-400" />
            </div>
            <h2 className="text-lg font-bold text-main">
              Ask Your College Knowledge Base
            </h2>
            <p className="text-xs sm:text-sm text-sub mt-2 leading-relaxed">
              {hasDocuments
                ? 'Your PDFs are indexed in FAISS. Ask any question about syllabi, rules, schedules, fees, or notices — answers are strictly grounded with page citations.'
                : 'Start by uploading one or more college PDFs in the left sidebar. Once indexed, you can query them with instant semantic search and page-level verification.'}
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 mt-6 w-full text-left">
              {[
                {
                  title: 'Semantic Vector Search',
                  desc: 'MiniLM 384-d embeddings + FAISS cosine ranking',
                },
                {
                  title: 'Zero-Hallucination Mode',
                  desc: 'Strictly grounded in uploaded PDF context only',
                },
                {
                  title: 'Interactive Citations',
                  desc: 'Click any [Page X] badge to inspect the source chunk',
                },
              ].map((feat) => (
                <div
                  key={feat.title}
                  className="surface-elevated rounded-xl p-3 border border-line"
                >
                  <p className="text-xs font-semibold text-main">{feat.title}</p>
                  <p className="text-[11px] text-dim mt-1 leading-snug">
                    {feat.desc}
                  </p>
                </div>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => {
            const isUser = msg.role === 'user';
            return (
              <div
                key={msg.id}
                className={`animate-message flex gap-3 ${
                  isUser ? 'justify-end' : 'justify-start'
                }`}
              >
                {!isUser && (
                  <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-500 flex items-center justify-center shrink-0 mt-0.5 shadow-md shadow-indigo-500/20">
                    <Bot className="w-4 h-4 text-white" />
                  </div>
                )}

                <div
                  className={`max-w-[88%] sm:max-w-[80%] rounded-2xl px-4 py-3 ${
                    isUser
                      ? 'bg-gradient-to-br from-indigo-600 to-indigo-500 text-white shadow-lg shadow-indigo-500/15'
                      : msg.isError
                      ? 'bg-rose-500/10 border border-rose-500/30 text-rose-200'
                      : 'surface-elevated text-sub'
                  }`}
                >
                  {isUser ? (
                    <p className="text-[13.5px] leading-relaxed whitespace-pre-wrap">
                      {msg.content}
                    </p>
                  ) : (
                    <>
                      {renderFormattedText(msg.content, (pageNum) =>
                        onCitationClick(msg, pageNum)
                      )}

                      {!msg.isError && (
                        <div className="mt-3 pt-2.5 border-t border-line flex flex-wrap items-center justify-between gap-2 text-[11px]">
                          <div className="flex flex-wrap items-center gap-2">
                            {msg.latencyMs != null && (
                              <span className="inline-flex items-center gap-1 text-dim font-mono">
                                <Clock className="w-3 h-3" />
                                {msg.latencyMs} ms
                              </span>
                            )}
                            {msg.sources && msg.sources.length > 0 && (
                              <button
                                type="button"
                                onClick={() => onSelectMessageSources(msg)}
                                className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300 font-medium"
                              >
                                <FileSearch className="w-3.5 h-3.5" />
                                Inspect {msg.sources.length} Sources
                              </button>
                            )}
                          </div>
                          <button
                            type="button"
                            onClick={() => handleCopyMessage(msg)}
                            className="inline-flex items-center gap-1 text-dim hover:text-main"
                          >
                            {copiedMsgId === msg.id ? (
                              <>
                                <Check className="w-3 h-3 text-emerald-400" />
                                <span className="text-emerald-400">Copied</span>
                              </>
                            ) : (
                              <>
                                <Copy className="w-3 h-3" />
                                <span>Copy</span>
                              </>
                            )}
                          </button>
                        </div>
                      )}
                    </>
                  )}
                </div>

                {isUser && (
                  <div className="w-8 h-8 rounded-xl surface-elevated border border-line-strong flex items-center justify-center shrink-0 mt-0.5">
                    <User className="w-4 h-4 text-sub" />
                  </div>
                )}
              </div>
            );
          })
        )}

        {loading && (
          <div className="animate-message flex gap-3 justify-start">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-500 flex items-center justify-center shrink-0">
              <Bot className="w-4 h-4 text-white" />
            </div>
            <div className="surface-elevated rounded-2xl px-4 py-3 flex items-center gap-3">
              <div className="flex gap-1">
                <span className="w-2 h-2 rounded-full bg-indigo-400 animate-bounce [animation-delay:-0.3s]" />
                <span className="w-2 h-2 rounded-full bg-cyan-400 animate-bounce [animation-delay:-0.15s]" />
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-bounce" />
              </div>
              <span className="text-xs text-sub font-medium">
                Retrieving FAISS context & synthesizing answer...
              </span>
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* Input Composer */}
      <form
        onSubmit={handleSubmit}
        className="p-3.5 border-t border-line surface-elevated"
      >
        <div className="flex items-end gap-2.5">
          <textarea
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                handleSubmit(e);
              }
            }}
            placeholder={
              hasDocuments
                ? 'Ask anything about your uploaded college PDFs... (Enter to send)'
                : 'Upload a PDF on the left first, then ask a question...'
            }
            className="flex-1 resize-none rounded-xl bg-transparent border border-line-strong px-3.5 py-2.5 text-sm text-main placeholder:text-dim focus:outline-none focus:border-indigo-500 transition-colors max-h-32"
          />
          <button
            type="submit"
            disabled={!input.trim() || loading}
            className="px-4 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-cyan-600 hover:from-indigo-500 hover:to-cyan-500 text-white text-sm font-semibold flex items-center gap-2 shadow-lg shadow-indigo-500/20 disabled:opacity-40 disabled:cursor-not-allowed transition-all shrink-0 cursor-pointer"
          >
            <Send className="w-4 h-4" />
            <span className="hidden sm:inline">Ask AI</span>
          </button>
        </div>
      </form>
    </div>
  );
}
