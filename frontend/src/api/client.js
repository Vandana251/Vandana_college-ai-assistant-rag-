const API_BASE = '';

async function handleResponse(res) {
  const contentType = res.headers.get('content-type') || '';
  const data = contentType.includes('application/json')
    ? await res.json()
    : { detail: await res.text() };

  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

export async function getHealth() {
  const res = await fetch(`${API_BASE}/health`);
  return handleResponse(res);
}

export async function getDocuments() {
  const res = await fetch(`${API_BASE}/documents/`);
  return handleResponse(res);
}

export async function getChunks(query = '', limit = 120) {
  const params = new URLSearchParams();
  if (query) params.set('q', query);
  params.set('limit', String(limit));
  const res = await fetch(`${API_BASE}/documents/chunks?${params.toString()}`);
  return handleResponse(res);
}

export async function uploadPdf(file) {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/upload/`, {
    method: 'POST',
    body: formData,
  });
  return handleResponse(res);
}

export async function deleteDocument(storedFilename) {
  const res = await fetch(
    `${API_BASE}/documents/file/${encodeURIComponent(storedFilename)}`,
    { method: 'DELETE' }
  );
  return handleResponse(res);
}

export async function clearAllDocuments() {
  const res = await fetch(`${API_BASE}/documents/clear`, {
    method: 'DELETE',
  });
  return handleResponse(res);
}

export async function askQuestion({ question, top_k = 3, temperature = 0.4 }) {
  const res = await fetch(`${API_BASE}/chat/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, top_k, temperature }),
  });
  return handleResponse(res);
}
