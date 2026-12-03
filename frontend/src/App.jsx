import { useCallback, useEffect, useState } from 'react';
import {
  MessageSquareText,
  Layers,
  Activity,
  Sun,
  Moon,
  Menu,
  RefreshCw,
} from 'lucide-react';
import {
  getHealth,
  getDocuments,
  uploadPdf,
  deleteDocument,
  clearAllDocuments,
  askQuestion,
} from './api/client';
import Sidebar from './components/Sidebar';
import KpiBar from './components/KpiBar';
import ChatWorkspace from './components/ChatWorkspace';
import EvidenceInspector from './components/EvidenceInspector';
import VectorExplorer from './components/VectorExplorer';
import PipelineView from './components/PipelineView';

export default function App() {
  const [theme, setTheme] = useState('dark');
  const [activeTab, setActiveTab] = useState('chat');
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [stats, setStats] = useState(null);
  const [apiOnline, setApiOnline] = useState(true);

  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState(null);

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [chatLoading, setChatLoading] = useState(false);
  const [topK, setTopK] = useState(3);
  const [temperature, setTemperature] = useState(0.4);
  const [lastLatencyMs, setLastLatencyMs] = useState(null);

  const [activeSources, setActiveSources] = useState([]);
  const [activeQuery, setActiveQuery] = useState('');
  const [highlightedPage, setHighlightedPage] = useState(null);

  useEffect(() => {
    const root = document.documentElement;
    root.classList.remove('dark', 'light');
    root.classList.add(theme);
  }, [theme]);

  const refreshState = useCallback(async () => {
    try {
      const [h, d] = await Promise.all([getHealth(), getDocuments()]);
      setHealth(h);
      setDocuments(d.documents || []);
      setStats(d.stats || null);
      setApiOnline(true);
    } catch {
      setApiOnline(false);
    }
  }, []);

  useEffect(() => {
    refreshState();
  }, [refreshState]);

  const handleUploadFiles = async (files) => {
    setUploading(true);
    setUploadStatus(null);
    let totalAddedChunks = 0;
    let uploadedNames = [];

    try {
      for (const file of files) {
        const res = await uploadPdf(file);
        totalAddedChunks += res.chunks || 0;
        uploadedNames.push(res.original_filename || file.name);
      }
      setUploadStatus({
        type: 'success',
        message: `Indexed ${uploadedNames.length} PDF${uploadedNames.length > 1 ? 's' : ''} (+${totalAddedChunks} chunks).`,
      });
      await refreshState();
    } catch (err) {
      setUploadStatus({
        type: 'error',
        message: err.message || 'Failed to upload PDF.',
      });
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDoc = async (storedFilename) => {
    try {
      await deleteDocument(storedFilename);
      setUploadStatus({
        type: 'success',
        message: 'Document removed and vector index updated.',
      });
      await refreshState();
    } catch (err) {
      setUploadStatus({
        type: 'error',
        message: err.message || 'Could not remove document.',
      });
    }
  };

  const handleClearAll = async () => {
    try {
      await clearAllDocuments();
      setActiveSources([]);
      setHighlightedPage(null);
      setUploadStatus({
        type: 'success',
        message: 'All documents and FAISS vectors cleared.',
      });
      await refreshState();
    } catch (err) {
      setUploadStatus({
        type: 'error',
        message: err.message || 'Failed to clear documents.',
      });
    }
  };

  const handleSend = async (questionText) => {
    const trimmed = questionText.trim();
    if (!trimmed) return;

    const userMsg = {
      id: `${Date.now()}-user`,
      role: 'user',
      content: trimmed,
    };

    setMessages((prev) => [...prev, userMsg]);
    setInput('');
    setChatLoading(true);
    setActiveQuery(trimmed);
    setHighlightedPage(null);

    try {
      const res = await askQuestion({
        question: trimmed,
        top_k: topK,
        temperature,
      });

      const assistantMsg = {
        id: `${Date.now()}-bot`,
        role: 'assistant',
        content: res.answer,
        sources: res.sources || [],
        latencyMs: res.latency_ms,
        query: trimmed,
      };

      setMessages((prev) => [...prev, assistantMsg]);
      setActiveSources(res.sources || []);
      setLastLatencyMs(res.latency_ms ?? null);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-err`,
          role: 'assistant',
          content: err.message || 'Unable to generate response.',
          isError: true,
        },
      ]);
    } finally {
      setChatLoading(false);
    }
  };

  const handleSelectMessageSources = (msg) => {
    setActiveSources(msg.sources || []);
    setActiveQuery(msg.query || '');
    setHighlightedPage(null);
  };

  const handleCitationClick = (msg, pageNum) => {
    setActiveSources(msg.sources || []);
    setActiveQuery(msg.query || '');
    setHighlightedPage(pageNum);
  };

  const tabs = [
    { id: 'chat', label: 'AI Chat Workspace', icon: MessageSquareText },
    { id: 'vectors', label: 'Vector Explorer', icon: Layers },
    { id: 'pipeline', label: 'System & Pipeline', icon: Activity },
  ];

  return (
    <div className="min-h-screen mesh-bg flex flex-col lg:flex-row">
      <Sidebar
        documents={documents}
        uploading={uploading}
        uploadStatus={uploadStatus}
        onUploadFiles={handleUploadFiles}
        onDeleteDoc={handleDeleteDoc}
        onClearAll={handleClearAll}
        onSelectPrompt={(prompt) => {
          setActiveTab('chat');
          setInput(prompt);
        }}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Navigation Bar */}
        <header className="surface-glass sticky top-0 z-20 border-b border-line px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setSidebarOpen(true)}
              className="lg:hidden p-2 rounded-xl surface-elevated text-sub hover:text-main"
              aria-label="Open sidebar"
            >
              <Menu className="w-4 h-4" />
            </button>

            <nav className="flex items-center gap-1 p-1 rounded-xl surface-elevated border border-line">
              {tabs.map((tab) => {
                const Icon = tab.icon;
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    onClick={() => setActiveTab(tab.id)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition-all cursor-pointer ${
                      active
                        ? 'bg-gradient-to-r from-indigo-600 to-indigo-500 text-white shadow-sm'
                        : 'text-sub hover:text-main'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    <span className="hidden sm:inline">{tab.label}</span>
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-2">
            <div
              className={`px-2.5 py-1 rounded-full text-[11px] font-medium border flex items-center gap-1.5 ${
                apiOnline
                  ? 'bg-emerald-500/10 border-emerald-500/25 text-emerald-400'
                  : 'bg-rose-500/10 border-rose-500/25 text-rose-400'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  apiOnline ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'
                }`}
              />
              <span>{apiOnline ? 'FastAPI Connected' : 'Backend Offline'}</span>
            </div>

            <button
              onClick={refreshState}
              className="p-2 rounded-xl surface-elevated text-sub hover:text-main cursor-pointer"
              title="Refresh system telemetry"
            >
              <RefreshCw className="w-4 h-4" />
            </button>

            <button
              onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              className="p-2 rounded-xl surface-elevated text-sub hover:text-main cursor-pointer"
              title="Toggle theme"
            >
              {theme === 'dark' ? (
                <Sun className="w-4 h-4 text-amber-400" />
              ) : (
                <Moon className="w-4 h-4 text-indigo-500" />
              )}
            </button>
          </div>
        </header>

        {/* Dashboard Body */}
        <main className="flex-1 p-4 sm:p-6 flex flex-col gap-4 max-w-[1600px] w-full mx-auto">
          <KpiBar
            stats={stats}
            documents={documents}
            lastLatencyMs={lastLatencyMs}
            topK={topK}
          />

          {activeTab === 'chat' && (
            <div className="flex-1 flex flex-col xl:flex-row gap-4 min-h-0">
              <ChatWorkspace
                messages={messages}
                loading={chatLoading}
                input={input}
                setInput={setInput}
                topK={topK}
                setTopK={setTopK}
                temperature={temperature}
                setTemperature={setTemperature}
                hasDocuments={documents.length > 0}
                onSend={handleSend}
                onClearChat={() => {
                  setMessages([]);
                  setActiveSources([]);
                  setHighlightedPage(null);
                  setLastLatencyMs(null);
                }}
                onSelectMessageSources={handleSelectMessageSources}
                onCitationClick={handleCitationClick}
              />
              <EvidenceInspector
                sources={activeSources}
                activeQuery={activeQuery}
                highlightedPage={highlightedPage}
              />
            </div>
          )}

          {activeTab === 'vectors' && (
            <VectorExplorer totalChunks={stats?.total_chunks ?? 0} />
          )}

          {activeTab === 'pipeline' && (
            <PipelineView health={health} stats={stats} />
          )}
        </main>
      </div>
    </div>
  );
}
