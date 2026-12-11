/**
 * PROJECT ATLAS — Persistent Engineering Black Box Store (Level 2)
 *
 * Works identically in Node.js (persisting to `candidate/black-box/handover.json`)
 * and in the Vite 3D browser dashboard (using `handover.json` + `localStorage`).
 */

import defaultHandover from './handover.json' with { type: 'json' };

const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
const BROWSER_STORAGE_KEY = 'atlas_black_box_handover_v1';

export const BLACK_BOX_STATUS = {
  implemented: true,
  storageFile: 'candidate/black-box/handover.json',
  summaryFile: 'candidate/black-box/handover.md',
  message: 'Persistent Level 2 Black Box handover active (verified vs outdated claims with citations).',
};

async function getNodePaths() {
  const fs = await import(/* @vite-ignore */ 'node:fs');
  const path = await import(/* @vite-ignore */ 'node:path');
  const url = await import(/* @vite-ignore */ 'node:url');
  const dir = path.dirname(url.fileURLToPath(import.meta.url));
  return { fs, storePath: path.join(dir, 'handover.json') };
}

async function loadStore() {
  if (isNode) {
    const { fs, storePath } = await getNodePaths();
    if (fs.existsSync(storePath)) {
      return JSON.parse(fs.readFileSync(storePath, 'utf8'));
    }
    return structuredClone(defaultHandover);
  }
  if (typeof globalThis.localStorage !== 'undefined') {
    const raw = globalThis.localStorage.getItem(BROWSER_STORAGE_KEY);
    if (raw) {
      try {
        return JSON.parse(raw);
      } catch {
        // fall back to bundled handover.json
      }
    }
  }
  return structuredClone(defaultHandover);
}

async function saveStore(data) {
  if (isNode) {
    const { fs, storePath } = await getNodePaths();
    fs.writeFileSync(storePath, `${JSON.stringify(data, null, 2)}\n`, 'utf8');
    return;
  }
  if (typeof globalThis.localStorage !== 'undefined') {
    globalThis.localStorage.setItem(BROWSER_STORAGE_KEY, JSON.stringify(data));
  }
}

function flattenEntries(store) {
  const verified = (store.verifiedFacts || []).map((f) => ({
    ...f,
    truthStatus: 'VERIFIED',
  }));
  const debunked = (store.outdatedOrContradictedClaims || []).map((c) => ({
    ...c,
    truthStatus: c.status || 'OUTDATED_OR_FALSE',
  }));
  const custom = (store.customEntries || []).map((e) => ({
    ...e,
    truthStatus: e.truthStatus || 'NOTE',
  }));
  return [...verified, ...debunked, ...custom];
}

/**
 * Save a contextual engineering record persistently.
 * @param {object} entry
 */
export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object') {
    return { ok: false, implemented: true, message: 'Entry must be a non-null object.' };
  }
  const store = await loadStore();
  if (!Array.isArray(store.customEntries)) store.customEntries = [];
  const record = {
    id: entry.id || `NOTE-${store.customEntries.length + 1}`,
    createdAt: new Date().toISOString(),
    ...entry,
  };
  store.customEntries.push(record);
  await saveStore(store);
  return { ok: true, implemented: true, entry: record };
}

/**
 * List all stored engineering context entries (verified facts, debunked claims, custom notes).
 */
export async function listEntries() {
  const store = await loadStore();
  const entries = flattenEntries(store);
  return {
    ok: true,
    implemented: true,
    count: entries.length,
    entries,
  };
}

/**
 * Query relevant context entries by keyword, category, or truthStatus.
 * @param {object} query
 */
export async function queryEntries(query = {}) {
  const store = await loadStore();
  let entries = flattenEntries(store);

  if (query.truthStatus) {
    const target = String(query.truthStatus).toLowerCase();
    entries = entries.filter((e) => String(e.truthStatus || '').toLowerCase().includes(target));
  }
  if (query.category) {
    const target = String(query.category).toLowerCase();
    entries = entries.filter((e) => String(e.category || '').toLowerCase().includes(target));
  }
  if (query.keyword) {
    const kw = String(query.keyword).toLowerCase();
    entries = entries.filter((e) => JSON.stringify(e).toLowerCase().includes(kw));
  }

  return { ok: true, implemented: true, count: entries.length, entries };
}

/**
 * Generate a concise shift-handover summary for a fresh engineering / AI agent session.
 */
export async function exportHandover() {
  const store = await loadStore();
  return {
    ok: true,
    implemented: true,
    summary: {
      project: store.project,
      verifiedFactsCount: (store.verifiedFacts || []).length,
      outdatedOrContradictedCount: (store.outdatedOrContradictedClaims || []).length,
      verifiedFacts: store.verifiedFacts || [],
      outdatedOrContradictedClaims: store.outdatedOrContradictedClaims || [],
      workcellAndCodeMap: store.workcellAndCodeMap || {},
      nextActions: store.nextActions || [],
    },
  };
}
