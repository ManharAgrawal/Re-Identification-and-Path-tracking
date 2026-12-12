// Thin API client — all calls go through the Vite proxy to the FastAPI backend.

async function handle(res) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.detail || `Request failed (${res.status})`);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

export async function getHealth() {
  return handle(await fetch('/health'));
}

export async function searchImage(file, topK = 10, personIndex = null) {
  const fd = new FormData();
  fd.append('file', file);
  fd.append('top_k', String(topK));
  if (personIndex !== null && personIndex !== undefined) {
    fd.append('person_index', String(personIndex));
  }
  return handle(await fetch('/search', { method: 'POST', body: fd }));
}

export async function searchImagesBatch(files, topK = 10) {
  const fd = new FormData();
  files.forEach(f => fd.append('files', f));
  fd.append('top_k', String(topK));
  return handle(await fetch('/search/batch', { method: 'POST', body: fd }));
}

export async function detectPeople(file) {
  const fd = new FormData();
  fd.append('file', file);
  return handle(await fetch('/detect', { method: 'POST', body: fd }));
}

export async function uploadToGallery(file) {
  const fd = new FormData();
  fd.append('file', file);
  return handle(await fetch('/gallery/upload', { method: 'POST', body: fd }));
}

export async function getGalleryInfo() {
  return handle(await fetch('/gallery'));
}

export async function getIdentity(id) {
  return handle(await fetch(`/identities/${id}`));
}

export async function getIdentityPath(id) {
  const res = await fetch(`/identities/${id}/path`);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.detail || `Request failed (${res.status})`);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

export async function listIdentities() {
  return handle(await fetch('/identities'));
}

export async function getMetrics() {
  return handle(await fetch('/metrics'));
}
