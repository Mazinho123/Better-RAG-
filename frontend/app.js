/**
 * RAG System — Frontend Application Logic
 */

const API_BASE = '/api';

// ─── State ──────────────────────────────────────────────
let isProcessing = false;
let lastResponse = null;

// ─── DOM Elements ───────────────────────────────────────
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const uploadZone = $('#upload-zone');
const fileInput = $('#file-input');
const uploadProgress = $('#upload-progress');
const progressFill = $('#progress-fill');
const uploadStatus = $('#upload-status');
const docList = $('#doc-list');
const welcomeScreen = $('#welcome-screen');
const chatMessages = $('#chat-messages');
const queryInput = $('#query-input');
const sendBtn = $('#send-btn');
const metaPanel = $('#meta-panel');
const statsText = $('#stats-text');

// ─── Init ───────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    loadDocuments();
    loadStats();
    setupUpload();
    setupQuery();
    setupMetaPanel();
});

// ═══════════════════════════════════════════════════════
// DOCUMENT MANAGEMENT
// ═══════════════════════════════════════════════════════

function setupUpload() {
    docList.addEventListener('click', event => {
        const row = event.target.closest('.doc-delete')?.closest('.doc-item');
        if (row) deleteDocument(row.dataset.source);
    });
    // Click to browse
    uploadZone.addEventListener('click', () => fileInput.click());

    // File selected
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            uploadFile(e.target.files[0]);
        }
    });

    // Drag & Drop
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('drag-over');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('drag-over');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('drag-over');
        if (e.dataTransfer.files.length > 0) {
            uploadFile(e.dataTransfer.files[0]);
        }
    });

    // Refresh button
    $('#refresh-docs-btn').addEventListener('click', loadDocuments);
}

async function uploadFile(file) {
    uploadProgress.classList.remove('hidden');
    progressFill.style.width = '0%';
    uploadStatus.textContent = `Uploading ${file.name}...`;

    const formData = new FormData();
    formData.append('file', file);

    try {
        // Simulate progress
        progressFill.style.width = '30%';
        uploadStatus.textContent = 'Parsing & chunking...';

        const response = await fetch(`${API_BASE}/ingest`, {
            method: 'POST',
            body: formData,
        });

        progressFill.style.width = '80%';
        uploadStatus.textContent = 'Embedding & indexing...';

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Upload failed');
        }

        const data = await response.json();

        progressFill.style.width = '100%';
        uploadStatus.textContent = `✓ ${data.chunks_indexed} chunks indexed`;

        showToast(`Indexed "${data.filename}" — ${data.chunks_indexed} chunks`, 'success');

        // Reload documents
        setTimeout(() => {
            uploadProgress.classList.add('hidden');
            loadDocuments();
            loadStats();
        }, 1500);

    } catch (err) {
        progressFill.style.width = '100%';
        progressFill.style.background = 'var(--red-400)';
        uploadStatus.textContent = `✗ ${err.message}`;
        showToast(`Upload failed: ${err.message}`, 'error');

        setTimeout(() => {
            uploadProgress.classList.add('hidden');
            progressFill.style.background = '';
        }, 3000);
    }

    fileInput.value = '';
}

async function loadDocuments() {
    try {
        const response = await fetch(`${API_BASE}/documents`);
        const docs = await response.json();

        if (docs.length === 0) {
            docList.innerHTML = '<div class="doc-empty"><p>No documents indexed yet</p></div>';
            return;
        }

        docList.innerHTML = docs.map(doc => {
            const icon = getDocIcon(doc.doc_type);
            const name = doc.source.split(/[/\\]/).pop() || doc.source;
            return `
                <div class="doc-item" data-source="${escapeHtml(doc.source)}">
                    <div class="doc-icon ${doc.doc_type}">${icon}</div>
                    <div class="doc-info">
                        <div class="doc-name" title="${escapeHtml(doc.source)}">${escapeHtml(name)}</div>
                        <div class="doc-meta">${doc.chunk_count} chunks</div>
                    </div>
                    <button class="icon-btn doc-delete" title="Delete">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path></svg>
                    </button>
                </div>
            `;
        }).join('');

    } catch (err) {
        docList.innerHTML = '<div class="doc-empty"><p>Failed to load documents</p></div>';
    }
}

async function deleteDocument(source) {
    if (!confirm(`Delete "${source.split(/[/\\]/).pop()}" and all its chunks?`)) return;

    try {
        const response = await fetch(`${API_BASE}/documents/${encodeURIComponent(source)}`, {
            method: 'DELETE',
        });

        if (!response.ok) throw new Error('Delete failed');

        showToast('Document removed', 'info');
        loadDocuments();
        loadStats();

    } catch (err) {
        showToast(`Delete failed: ${err.message}`, 'error');
    }
}

async function loadStats() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        const data = await response.json();
        const stats = data.index_stats;
        statsText.textContent = `${stats.total_documents} docs • ${stats.total_chunks} chunks`;
    } catch {
        statsText.textContent = 'Offline';
    }
}

// ═══════════════════════════════════════════════════════
// QUERY & CHAT
// ═══════════════════════════════════════════════════════

function setupQuery() {
    // Send on Enter
    queryInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendQuery();
        }
    });

    // Auto-resize textarea
    queryInput.addEventListener('input', () => {
        queryInput.style.height = 'auto';
        queryInput.style.height = Math.min(queryInput.scrollHeight, 120) + 'px';
    });

    // Send button
    sendBtn.addEventListener('click', sendQuery);
}

async function sendQuery() {
    const query = queryInput.value.trim();
    if (!query || isProcessing) return;

    isProcessing = true;
    sendBtn.disabled = true;

    // Show chat area
    welcomeScreen.classList.add('hidden');
    chatMessages.classList.remove('hidden');

    // Add user message
    addMessage(query, 'user');
    queryInput.value = '';
    queryInput.style.height = 'auto';

    // Show loading
    const loadingId = addLoading();

    try {
        const response = await fetch(`${API_BASE}/query`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query }),
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Query failed');
        }

        const data = await response.json();
        lastResponse = data;

        // Remove loading
        removeLoading(loadingId);

        // Add assistant message
        addAssistantMessage(data);

        // Update metadata panel
        updateMetaPanel(data);

    } catch (err) {
        removeLoading(loadingId);
        addMessage(`⚠️ Error: ${err.message}`, 'assistant');
        showToast(`Query failed: ${err.message}`, 'error');
    }

    isProcessing = false;
    sendBtn.disabled = false;
    queryInput.focus();
}

function addMessage(text, role) {
    const div = document.createElement('div');
    div.className = `message message-${role}`;
    div.innerHTML = `<div class="message-bubble">${escapeHtml(text)}</div>`;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function addAssistantMessage(data) {
    const div = document.createElement('div');
    div.className = 'message message-assistant';

    // Format answer with citation markers
    let formattedAnswer = formatAnswer(data.answer);

    // Confidence badge
    const conf = data.confidence;
    const icon = { confident: '✓', cautious: '⚠', out_of_scope: 'ℹ' }[conf.status] || '✗';
    const confBadge = `
        <div class="msg-confidence ${escapeHtml(conf.status)}" title="${escapeHtml(conf.reasoning || '')}">
            ${icon} ${Math.round(conf.score * 100)}% ${escapeHtml(conf.status.replace('_', ' '))}
        </div>
    `;

    // When the system abstains, the low-confidence draft is available on request
    const withheld = data.withheld_answer ? `
        <details class="withheld-answer">
            <summary>Show the withheld low-confidence draft</summary>
            ${formatAnswer(data.withheld_answer)}
        </details>
    ` : '';

    div.innerHTML = `
        <div class="message-bubble">
            ${formattedAnswer}
            ${withheld}
            ${confBadge}
        </div>
    `;

    div.addEventListener('click', event => {
        const marker = event.target.closest('.citation-marker');
        if (marker) {
            updateMetaPanel(data);
            scrollToCitation(marker.dataset.number);
        }
    });
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function addLoading() {
    const id = 'loading-' + Date.now();
    const div = document.createElement('div');
    div.className = 'message message-assistant';
    div.id = id;
    div.innerHTML = `
        <div class="message-bubble message-loading">
            <div class="loading-dot"></div>
            <div class="loading-dot"></div>
            <div class="loading-dot"></div>
        </div>
    `;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return id;
}

function removeLoading(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

function formatAnswer(text) {
    // Convert [Source N] markers to clickable badges
    let formatted = escapeHtml(text);
    formatted = formatted.replace(
        /\[Source (\d+)\]/g,
        '<button type="button" class="citation-marker" title="View source $1" data-number="$1">$1</button>'
    );

    // Convert newlines to paragraphs
    formatted = formatted
        .split('\n\n')
        .map(p => `<p>${p.replace(/\n/g, '<br>')}</p>`)
        .join('');

    return formatted;
}

// ═══════════════════════════════════════════════════════
// METADATA PANEL
// ═══════════════════════════════════════════════════════

function setupMetaPanel() {
    $('#close-meta-btn').addEventListener('click', () => {
        metaPanel.classList.add('hidden');
    });
}

function updateMetaPanel(data) {
    metaPanel.classList.remove('hidden');

    // Confidence gauge
    const conf = data.confidence;
    const percentage = Math.round(conf.score * 100);
    const circumference = 2 * Math.PI * 52; // r=52
    const offset = circumference * (1 - conf.score);

    const gaugeFill = $('#gauge-fill');
    gaugeFill.style.strokeDashoffset = offset;
    gaugeFill.setAttribute('class', `gauge-fill ${conf.status}`);

    $('#gauge-value').textContent = `${percentage}%`;
    const gaugeLabel = $('#gauge-label');
    gaugeLabel.textContent = conf.status;
    gaugeLabel.className = `gauge-label ${conf.status}`;

    // Pipeline stats
    const meta = data.metadata;
    $('#stat-pipeline').textContent = meta.pipeline || '—';
    $('#stat-route').textContent = meta.route || '—';
    $('#stat-chunks').textContent = meta.chunks_used || '0';
    $('#stat-retries').textContent = meta.retries || '0';
    $('#stat-verdict').textContent = meta.judge_verdict || '—';

    const verif = data.verification;
    const verifPct = Math.round((verif.supported_ratio || 0) * 100);
    const nClaims = (verif.claims || []).length;
    $('#stat-verification').textContent = nClaims
        ? `${verifPct}% of ${nClaims} claims`
        : '—';
    const usage = meta.usage || {};
    $('#stat-usage').textContent = usage.calls !== undefined
        ? `${usage.calls} / ${(usage.total_tokens || 0).toLocaleString()}`
        : '—';

    // Set route badge color
    const routeEl = $('#stat-route');
    routeEl.style.color = {
        'simple': 'var(--green-400)',
        'complex': 'var(--yellow-400)',
        'multi_hop': 'var(--purple-400)',
        'out_of_scope': 'var(--red-400)',
    }[meta.route] || 'var(--text-primary)';

    // Citations
    const citationsList = $('#citations-list');
    if (data.citations && data.citations.length > 0) {
        citationsList.innerHTML = data.citations.map(c => `
            <div class="citation-card" id="citation-card-${c.citation_num}">
                <div class="citation-card-header">
                    <span class="citation-num">${c.citation_num}</span>
                    <span class="citation-source">${escapeHtml(c.source_file)}</span>
                    ${c.page ? `<span class="citation-page">p.${c.page}</span>` : ''}
                </div>
                <div class="citation-preview">${escapeHtml(c.text_preview)}</div>
            </div>
        `).join('');
    } else {
        citationsList.innerHTML = '<p class="meta-empty">No citations</p>';
    }
}

function scrollToCitation(num) {
    metaPanel.classList.remove('hidden');
    const card = document.getElementById(`citation-card-${num}`);
    if (card) {
        card.scrollIntoView({ behavior: 'smooth', block: 'center' });
        card.style.borderColor = 'var(--accent-400)';
        card.style.boxShadow = '0 0 12px var(--accent-glow)';
        setTimeout(() => {
            card.style.borderColor = '';
            card.style.boxShadow = '';
        }, 2000);
    }
}

// ═══════════════════════════════════════════════════════
// UTILITIES
// ═══════════════════════════════════════════════════════

function getDocIcon(type) {
    const icons = {
        'pdf': '📕',
        'txt': '📄',
        'md': '📝',
        'docx': '📘',
        'html': '🌐',
        'url': '🔗',
    };
    return icons[type] || '📄';
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML.replaceAll('"', '&quot;').replaceAll("'", '&#39;');
}

function showToast(message, type = 'info') {
    let container = document.querySelector('.toast-container');
    if (!container) {
        container = document.createElement('div');
        container.className = 'toast-container';
        document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);

    setTimeout(() => toast.remove(), 4000);
}
