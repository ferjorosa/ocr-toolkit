'use strict';

const el = (id) => document.getElementById(id);
const svgNamespace = 'http://www.w3.org/2000/svg';
const state = {
  pages: [],
  filtered: [],
  current: null,
  scale: 1,
  request: 0,
};

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || `Request failed: ${response.status}`);
  }
  return response.json();
}

function folderNames(pages) {
  const folders = new Set();
  for (const page of pages) {
    const parts = page.split('/');
    parts.pop();
    let prefix = '';
    for (const part of parts) {
      prefix = prefix ? `${prefix}/${part}` : part;
      folders.add(prefix);
    }
  }
  return [...folders].sort();
}

function populateFolders() {
  const options = [new Option(`All pages (${state.pages.length})`, '')];
  for (const folder of folderNames(state.pages)) {
    const depth = folder.split('/').length - 1;
    options.push(new Option(`${'\u00a0\u00a0'.repeat(depth)}${folder}`, folder));
  }
  el('folder').replaceChildren(...options);
}

function pageLabel(page) {
  return page.replace(/\.xml$/i, '');
}

function resetPage() {
  state.current = null;
  el('page').replaceChildren();
  el('counter').textContent = '';
  el('scan').removeAttribute('src');
  el('paragraphs').replaceChildren();
  el('words').replaceChildren();
  el('prev').disabled = true;
  el('next').disabled = true;
}

function applyFilter() {
  const folder = el('folder').value;
  state.filtered = folder
    ? state.pages.filter((page) => page.startsWith(`${folder}/`))
    : state.pages;
  el('page').replaceChildren(
    ...state.filtered.map((page) => new Option(pageLabel(page), page)),
  );
  if (!state.filtered.length) {
    resetPage();
    el('status').textContent = 'No pages found in this folder.';
    return;
  }
  selectPage(state.filtered[0]);
}

function addRect(parent, box, className) {
  const rect = document.createElementNS(svgNamespace, 'rect');
  rect.setAttribute('x', box[0]);
  rect.setAttribute('y', box[1]);
  rect.setAttribute('width', box[2]);
  rect.setAttribute('height', box[3]);
  rect.setAttribute('class', className);
  parent.append(rect);
}

function renderPage(path, data) {
  const index = state.filtered.indexOf(path);
  el('counter').textContent = `${index + 1} / ${state.filtered.length}`;
  el('prev').disabled = state.filtered.length < 2;
  el('next').disabled = state.filtered.length < 2;
  el('scan').src = `/api/image?path=${encodeURIComponent(path)}`;
  el('canvas').style.aspectRatio = `${data.width} / ${data.height}`;
  el('overlay').setAttribute('viewBox', `0 0 ${data.width} ${data.height}`);
  const paragraphs = el('paragraphs');
  const words = el('words');
  paragraphs.replaceChildren();
  words.replaceChildren();
  for (const block of data.blocks) {
    addRect(paragraphs, block.box, 'paragraph');
    for (const word of block.words) {
      if (!word.fallback) addRect(words, word.box, 'word');
    }
  }
}

async function selectPage(path) {
  if (!path) return;
  state.current = path;
  el('page').value = path;
  el('status').textContent = 'Loading…';
  const request = ++state.request;
  try {
    const data = await fetchJson(`/api/page?path=${encodeURIComponent(path)}`);
    if (request !== state.request) return;
    renderPage(path, data);
    el('status').textContent = '';
  } catch (error) {
    if (request !== state.request) return;
    resetPage();
    el('status').textContent = error.message;
  }
}

function step(delta) {
  if (state.filtered.length < 2 || !state.current) return;
  const index = state.filtered.indexOf(state.current);
  const next = (index + delta + state.filtered.length) % state.filtered.length;
  selectPage(state.filtered[next]);
}

function zoom(value) {
  state.scale = Math.max(0.5, Math.min(5, value));
  el('canvas').style.width = `${state.scale * 100}%`;
  el('zoom-label').textContent = `${Math.round(state.scale * 100)}%`;
}

function updateToggles() {
  const overlay = el('overlay');
  overlay.classList.toggle('hide-paragraphs', !el('show-paragraphs').checked);
  overlay.classList.toggle('hide-words', !el('show-words').checked);
}

async function init() {
  el('prev').disabled = true;
  el('next').disabled = true;
  el('scan').onerror = () => {
    if (state.current) el('status').textContent = 'Scan image not found.';
  };
  el('folder').onchange = applyFilter;
  el('page').onchange = (event) => selectPage(event.target.value);
  el('prev').onclick = () => step(-1);
  el('next').onclick = () => step(1);
  el('zoom-in').onclick = () => zoom(state.scale * 1.25);
  el('zoom-out').onclick = () => zoom(state.scale * 0.8);
  el('zoom-fit').onclick = () => zoom(1);
  el('show-paragraphs').onchange = updateToggles;
  el('show-words').onchange = updateToggles;
  updateToggles();
  try {
    state.pages = await fetchJson('/api/pages');
    populateFolders();
    applyFilter();
  } catch (error) {
    el('status').textContent = error.message;
  }
}

init();
