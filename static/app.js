import { renderMarkdown } from './markdown.js';

const API = window.location.origin;
let activeProject = 'default';
let isLoading = false;
let currentAuthMode = 'login';
let accessToken = null;
let currentUser = null;
let abortController = null;
const MAX_HISTORY_TURNS = 50;
let capsulesByKey = new Map();
let selectedSourceIds = new Set();
let sourceFilter = '';
const pendingHistoryDeletes = new Set();

function getCurrentUser() {
  return currentUser;
}

async function readResponseJson(response) {
  try {
    return await response.json();
  } catch {
    return {};
  }
}

function apiErrorMessage(payload, fallback = 'İşlem tamamlanamadı.') {
  const detail = payload?.detail ?? payload?.error ?? payload;
  if (typeof detail === 'string' && detail.trim()) {
    const translated = {
      'A user with this email address already exists.': 'Bu e-posta adresiyle kayıtlı bir hesap zaten var.',
      'Incorrect email or password': 'E-posta veya şifre hatalı.',
    };
    return translated[detail] || detail;
  }

  if (Array.isArray(detail)) {
    const labels = { email: 'E-posta', password: 'Şifre', full_name: 'Ad soyad' };
    const messages = detail.map(item => {
      if (typeof item === 'string') return item;
      if (!item || typeof item !== 'object') return '';
      const field = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : '';
      const label = labels[field] || field || 'Alan';
      if (field === 'email' && String(item.type).includes('value_error')) {
        return 'Geçerli bir e-posta adresi girin.';
      }
      if (item.type === 'string_too_short' && item.ctx?.min_length) {
        return `${label} en az ${item.ctx.min_length} karakter olmalıdır.`;
      }
      if (item.type === 'string_too_long' && item.ctx?.max_length) {
        return `${label} en fazla ${item.ctx.max_length} karakter olabilir.`;
      }
      return item.msg ? `${label}: ${item.msg}` : '';
    }).filter(Boolean);
    if (messages.length) return messages.join(' ');
  }

  if (detail && typeof detail === 'object') {
    return detail.message || detail.msg || fallback;
  }
  return fallback;
}

// ── Auth Helpers ──────────────────────────────────────────────────────────────

function getAuthToken() {
  return accessToken;
}

function getCookie(name) {
  const prefix = `${name}=`;
  return document.cookie.split(';').map(value => value.trim()).find(value => value.startsWith(prefix))?.slice(prefix.length) || '';
}

function authHeader() {
  const token = getAuthToken();
  return token ? { 'Authorization': `Bearer ${token}` } : {};
}

function resetWorkspaceState() {
  if (abortController) abortController.abort();
  abortController = null;
  isLoading = false;
  activeProject = 'default';

  document.getElementById('active-project-label').textContent = 'default';
  document.getElementById('project-input').value = 'default';
  document.getElementById('doc-list').innerHTML = '<div style="font-size:12px;color:var(--text-muted);">Projelerinizi görmek için lütfen giriş yapın.</div>';
  document.getElementById('chat-stream').innerHTML = '';
  document.getElementById('hero').style.display = 'block';
  document.getElementById('prompt').value = '';
  document.getElementById('file-input').value = '';
  document.getElementById('selected-files-list').innerHTML = '';

  const sendBtn = document.getElementById('send-btn');
  if (sendBtn) updateSendBtnUI(false);
}

function updateAuthUI() {
  const token = getAuthToken();
  const authBtnText = document.getElementById('auth-btn-text');
  // The email is informational; clicking it must not reopen the login modal.
  authBtnText.onclick = null;

  if (token && currentUser) {
    try {
      const user = currentUser;
      authBtnText.textContent = `${user.email} [Çıkış]`;
    } catch {
      authBtnText.innerText = 'Hesabım';
    }
  } else {
    authBtnText.innerText = 'Giriş Yap';
  }
}

function handleAuthButtonClick(event) {
  // When authenticated, the button is a profile indicator. Login is only
  // available to anonymous visitors; the explicit [Çıkış] control handles logout.
  if (getAuthToken() && getCurrentUser()) {
    event.preventDefault();
    logoutUser(event);
    return;
  }
  openAuthModal();
}

function logoutUser(e) {
  if (e) e.stopPropagation();
  const csrfToken = getCookie('doc_rag_csrf');
  fetch(`${API}/auth/logout`, { method: 'POST', headers: csrfToken ? { 'X-CSRF-Token': csrfToken } : {} }).catch(() => {});
  accessToken = null;
  currentUser = null;
  resetWorkspaceState();
  toast('Çıkış yapıldı', 'info');
  updateAuthUI();
  fetchStatus();
}

let activeModalId = null;
let modalTrigger = null;
let pendingConfirmation = null;

function openModal(modalId, focusSelector = null) {
  const modal = document.getElementById(modalId);
  if (!modal) return;
  if (!activeModalId) modalTrigger = document.activeElement;
  if (activeModalId && activeModalId !== modalId) {
    document.getElementById(activeModalId)?.classList.remove('open');
  }
  activeModalId = modalId;
  modal.classList.add('open');
  document.getElementById('modal-overlay').classList.add('open');
  const focusTarget = focusSelector ? modal.querySelector(focusSelector) : modal.querySelector('button, input, textarea, [tabindex]:not([tabindex="-1"])');
  if (focusTarget) setTimeout(() => focusTarget.focus(), 0);
}

function closeModal(modalId, restoreFocus = true) {
  document.getElementById(modalId)?.classList.remove('open');
  if (activeModalId !== modalId) return;
  activeModalId = null;
  document.getElementById('modal-overlay').classList.remove('open');
  if (restoreFocus && modalTrigger instanceof HTMLElement) modalTrigger.focus();
  modalTrigger = null;
}

function closeAllModals() {
  document.querySelectorAll('.auth-modal.open, .confirm-modal.open, .file-modal.open').forEach(modal => modal.classList.remove('open'));
  activeModalId = null;
  document.getElementById('modal-overlay').classList.remove('open');
  if (modalTrigger instanceof HTMLElement) modalTrigger.focus();
  modalTrigger = null;
  pendingConfirmation = null;
  capsuleRenameTarget = null;
}

function openAuthModal() {
  document.getElementById('auth-error-banner').classList.remove('visible');
  openModal('auth-modal', '#auth-email');
}

function closeAuthModal() {
  document.getElementById('auth-error-banner').classList.remove('visible');
  closeModal('auth-modal');
}

function closeFileModal() {
  closeModal('file-modal');
}

function openResetModal() {
  if (!getAuthToken()) {
    toast('Bu işlem için lütfen önce giriş yapın', 'warning');
    openAuthModal();
    return;
  }
  document.getElementById('reset-confirm-input').value = '';
  openModal('reset-confirm-modal', '#reset-confirm-input');
}

function closeResetModal() {
  closeModal('reset-confirm-modal');
}

function switchAuthTab(mode) {
  currentAuthMode = mode;
  const nameGroup = document.getElementById('full-name-group');
  const title = document.getElementById('auth-modal-title');
  const submitBtn = document.getElementById('auth-submit-btn');
  const loginTab = document.getElementById('tab-login-btn');
  const regTab = document.getElementById('tab-reg-btn');
  const passwordInput = document.getElementById('auth-password');
  const passwordHelp = document.getElementById('auth-password-help');
  document.getElementById('auth-error-banner').classList.remove('visible');

  if (mode === 'login') {
    title.innerText = 'Giriş Yap';
    submitBtn.innerText = 'Giriş Yap';
    nameGroup.classList.add('hidden');
    loginTab.classList.add('active');
    regTab.classList.remove('active');
    passwordInput.minLength = 1;
    passwordInput.autocomplete = 'current-password';
    passwordHelp.textContent = 'Şifrenizi girin.';
  } else {
    title.innerText = 'Kayıt Ol';
    submitBtn.innerText = 'Kayıt Ol';
    nameGroup.classList.remove('hidden');
    regTab.classList.add('active');
    loginTab.classList.remove('active');
    passwordInput.minLength = 8;
    passwordInput.autocomplete = 'new-password';
    passwordHelp.textContent = 'Şifre 8–72 karakter ve en fazla 72 UTF-8 bayt olmalıdır.';
  }
}

function setAuthSubmitting(submitting) {
  const submitBtn = document.getElementById('auth-submit-btn');
  submitBtn.disabled = submitting;
  document.getElementById('tab-login-btn').disabled = submitting;
  document.getElementById('tab-reg-btn').disabled = submitting;
  submitBtn.textContent = submitting
    ? (currentAuthMode === 'register' ? 'Hesap oluşturuluyor…' : 'Giriş yapılıyor…')
    : (currentAuthMode === 'register' ? 'Kayıt Ol' : 'Giriş Yap');
}

async function handleAuthSubmit(e) {
  e.preventDefault();
  const errorBanner = document.getElementById('auth-error-banner');
  errorBanner.classList.remove('visible');

  const email = document.getElementById('auth-email').value.trim();
  const password = document.getElementById('auth-password').value;
  const fullName = document.getElementById('auth-name').value.trim();
  if (currentAuthMode === 'register' && new TextEncoder().encode(password).length > 72) {
    errorBanner.innerText = 'Şifre en fazla 72 UTF-8 bayt olabilir.';
    errorBanner.classList.add('visible');
    return;
  }
  setAuthSubmitting(true);

  try {
    if (currentAuthMode === 'register') {
      const r = await fetch(`${API}/auth/register`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password, full_name: fullName || null })
      });
      const d = await readResponseJson(r);
      if (!r.ok) {
        errorBanner.innerText = apiErrorMessage(d, 'Kayıt başarısız.');
        errorBanner.classList.add('visible');
        return;
      }
      toast('Kayıt başarılı! Giriş yapılıyor...', 'success');
    }

    const r = await fetch(`${API}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password })
    });
    const d = await readResponseJson(r);
    if (!r.ok) {
      errorBanner.innerText = apiErrorMessage(d, 'E-posta veya şifre hatalı.');
      errorBanner.classList.add('visible');
      return;
    }

    accessToken = d.access_token;
    currentUser = d.user;
    resetWorkspaceState();
    renderHistory(activeProject);
    toast('Giriş başarılı', 'success');
    closeAuthModal();
    updateAuthUI();
    fetchStatus();
  } catch (err) {
    errorBanner.innerText = 'Sunucuya bağlanılamadı.';
    errorBanner.classList.add('visible');
  } finally {
    setAuthSubmitting(false);
  }
}

// ── Sidebar Toggle ────────────────────────────────────────────────────────────

function isCompactViewport() {
  return window.matchMedia('(max-width: 900px)').matches;
}

function setSidebarCollapsed(collapsed) {
  const sidebar = document.getElementById('sidebar');
  const toggleButton = document.getElementById('toggle-sidebar-btn');
  const backdrop = document.getElementById('sidebar-backdrop');
  sidebar.classList.toggle('collapsed', collapsed);
  const isOpen = !collapsed;
  toggleButton.setAttribute('aria-expanded', String(isOpen));
  document.body.classList.toggle('sidebar-open', isCompactViewport() && isOpen);
  backdrop.setAttribute('aria-hidden', String(!isOpen));
}

function toggleSidebar() {
  const sidebar = document.getElementById('sidebar');
  setSidebarCollapsed(!sidebar.classList.contains('collapsed'));
}

function closeSidebarOnMobile() {
  if (isCompactViewport()) setSidebarCollapsed(true);
}

function syncSidebarForViewport() {
  setSidebarCollapsed(isCompactViewport());
}

function selectProject(proj) {
  closeSidebarOnMobile();
  activeProject = proj;
  const capsule = capsulesByKey.get(proj);
  const displayName = capsule?.name || proj;
  document.getElementById('active-project-label').textContent = displayName;
  document.getElementById('project-input').value = displayName;
  if (capsule) {
    selectedSourceIds = new Set(
      capsule.sources
        .filter(source => source.status === 'ready' || source.status === 'partial')
        .map(source => source.id)
    );
  }
  updateActiveSourceCount();

  document.querySelectorAll('.project-card').forEach(el => {
    if (el.dataset.proj === proj) el.classList.add('active');
    else el.classList.remove('active');
  });

  renderHistory(proj);
  hydrateHistory(proj);
}

function updateActiveSourceCount() {
  const label = document.getElementById('active-source-count');
  if (label) label.textContent = `${selectedSourceIds.size} kaynak aktif`;
}

function sourceStatusLabel(status) {
  const labels = {
    queued: 'Sırada · işleme bekliyor',
    processing: 'İşleniyor · metin ve embedding hazırlanıyor',
    ready: 'Hazır · sorgulanabilir',
    partial: 'Kısmen hazır',
    failed: 'Hata',
  };
  return labels[status] || status;
}

function sourceStatusHint(status) {
  return {
    queued: 'Kaynak işleme kuyruğunda.',
    processing: 'Metin çıkarılıyor, parçalara ayrılıyor ve embedding oluşturuluyor.',
    ready: 'Kaynak cevaplarda kullanılmaya hazır.',
    partial: 'Kaynağın bir bölümü işlendi; cevaplarda kullanılabilir.',
    failed: 'Kaynak işlenemedi. Dosyayı veya bağlantıyı kontrol edip yeniden ekleyin.',
  }[status] || '';
}

function selectReadySources() {
  const capsule = capsulesByKey.get(activeProject);
  if (!capsule) return;
  selectedSourceIds = new Set(capsule.sources.filter(source => ['ready', 'partial'].includes(source.status)).map(source => source.id));
  updateActiveSourceCount();
  fetchStatus();
}

function toggleSource(sourceId, selected) {
  if (selected) selectedSourceIds.add(sourceId);
  else selectedSourceIds.delete(sourceId);
  updateActiveSourceCount();
}

// ── Chat History (Limited to MAX_HISTORY_TURNS) ───────────────────────────────

function getStorageKey(proj) {
  const user = getCurrentUser();
  if (!user?.id) return null;
  return `doc_rag_chat_history_v2_${user.id}_${proj || 'default'}`;
}

function loadHistory(proj) {
  try {
    const key = getStorageKey(proj);
    if (!key) return [];
    const data = localStorage.getItem(key);
    return data ? JSON.parse(data) : [];
  } catch { return []; }
}

function saveHistory(proj, history) {
  try {
    const key = getStorageKey(proj);
    if (!key) return;
    const trimmed = history.slice(-MAX_HISTORY_TURNS);
    localStorage.setItem(key, JSON.stringify(trimmed));
  } catch {}
}

function pushToHistory(proj, turn) {
  const clientId = window.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`;
  const history = loadHistory(proj);
  const pendingTurn = { ...turn, client_id: clientId };
  history.push(pendingTurn);
  saveHistory(proj, history);
  void persistHistoryTurn(proj, pendingTurn);
}

async function persistHistoryTurn(proj, turn) {
  if (!getAuthToken() || !proj) return;
  try {
    const response = await fetch(`${API}/capsules/${encodeURIComponent(proj)}/history`, {
      method: 'POST', headers: { 'Content-Type': 'application/json', ...authHeader() },
      body: JSON.stringify({ role: turn.role, content: turn.content, sources: turn.sources || [], chunks: turn.chunks || [] }),
    });
    const data = await readResponseJson(response);
    if (!response.ok || !data?.id) return;
    if (pendingHistoryDeletes.delete(turn.client_id)) {
      await fetch(
        `${API}/capsules/${encodeURIComponent(proj)}/history/${encodeURIComponent(data.id)}`,
        { method: 'DELETE', headers: authHeader() },
      );
      return;
    }
    const history = loadHistory(proj).map(item =>
      item.client_id === turn.client_id ? { ...item, id: data.id } : item
    );
    saveHistory(proj, history);
  } catch {}
}

async function hydrateHistory(proj) {
  if (!getAuthToken() || !proj) return;
  try {
    const response = await fetch(`${API}/capsules/${encodeURIComponent(proj)}/history`, { headers: authHeader() });
    const history = await readResponseJson(response);
    if (!response.ok || !Array.isArray(history)) return;
    saveHistory(proj, history.map(turn => ({ ...turn, timestamp: new Date(turn.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) })));
    if (proj === activeProject) renderHistory(proj);
  } catch {}
}

function renderHistory(proj) {
  const stream = document.getElementById('chat-stream');
  stream.innerHTML = '';
  const history = loadHistory(proj);
  const hero = document.getElementById('hero');

  if (!history || history.length === 0) {
    hero.style.display = 'block';
    return;
  }

  hero.style.display = 'none';

  for (let idx = 0; idx < history.length; idx++) {
    const turn = history[idx];
    if (turn.role === 'user') {
      appendMsgStatic('user', turn.content, null, null, idx, turn.timestamp);
    } else if (turn.role === 'assistant') {
      appendMsgStatic('ai', turn.content, turn.sources, turn.chunks, idx, turn.timestamp);
    }
  }
  const consoleEl = document.getElementById('main-console');
  consoleEl.scrollTop = consoleEl.scrollHeight;
}

function newChat() {
  saveHistory(activeProject, []);
  if (getAuthToken() && activeProject) fetch(`${API}/capsules/${encodeURIComponent(activeProject)}/history`, { method: 'DELETE', headers: authHeader() }).catch(() => {});
  document.getElementById('chat-stream').innerHTML = '';
  document.getElementById('hero').style.display = 'block';
  toast('Sohbet temizlendi', 'info');
}

async function deleteMessageTurn(idx) {
  const history = loadHistory(activeProject);
  if (idx < 0 || idx >= history.length) return;
  const message = history[idx];
  if (message.id) {
    try {
      const response = await fetch(
        `${API}/capsules/${encodeURIComponent(activeProject)}/history/${encodeURIComponent(message.id)}`,
        { method: 'DELETE', headers: authHeader() },
      );
      if (!response.ok) {
        toast('Mesaj silinemedi. Lütfen tekrar deneyin.', 'error');
        return;
      }
    } catch {
      toast('Sunucuya ulaşılamadı. Mesaj silinmedi.', 'error');
      return;
    }
  } else if (message.client_id) {
    pendingHistoryDeletes.add(message.client_id);
  }
  history.splice(idx, 1);
  saveHistory(activeProject, history);
  renderHistory(activeProject);
  toast('Mesaj silindi', 'info');
}

function copyMessageText(text) {
  navigator.clipboard.writeText(text).then(() => {
    toast('Kopyalandı!', 'success');
  }).catch(() => {
    toast('Kopyalama başarısız', 'error');
  });
}

// ── Textarea Auto-Resize & Shortcuts ──────────────────────────────────────────

const promptEl = document.getElementById('prompt');
document.getElementById('project-form').addEventListener('submit', createProject);
document.getElementById('auth-form').addEventListener('submit', handleAuthSubmit);
document.getElementById('source-filter').addEventListener('input', event => {
  sourceFilter = event.target.value.trim().toLocaleLowerCase('tr-TR');
  fetchStatus();
});
document.getElementById('drop-zone').addEventListener('click', handleUploadZoneClick);
document.getElementById('drop-zone').addEventListener('keydown', event => {
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault();
    handleUploadZoneClick();
  }
});
document.addEventListener('click', event => {
  const trigger = event.target.closest('[data-action]');
  if (!trigger) return;
  switch (trigger.dataset.action) {
    case 'toggle-sidebar': toggleSidebar(); break;
    case 'auth-button': handleAuthButtonClick(event); break;
    case 'new-chat': newChat(); break;
    case 'ingest-url': ingestURL(); break;
    case 'open-trash': openTrashModal(); break;
    case 'open-reset': openResetModal(); break;
    case 'close-sidebar': closeSidebarOnMobile(); break;
    case 'set-prompt': setPrompt(trigger.dataset.prompt || ''); break;
    case 'send-or-stop': handleSendOrStop(); break;
    case 'close-modals': closeAllModals(); break;
    case 'close-auth': closeAuthModal(); break;
    case 'auth-tab': switchAuthTab(trigger.dataset.authMode); break;
    case 'close-reset': closeResetModal(); break;
    case 'confirm-reset': confirmResetCollection(); break;
    case 'close-rename': closeRenameCapsuleModal(); break;
    case 'submit-rename': submitCapsuleRename(); break;
    case 'close-confirm': closeActionConfirmModal(); break;
    case 'close-trash': closeTrashModal(); break;
    case 'close-file': closeFileModal(); break;
    case 'view-source': viewSource(trigger.dataset.capsuleId, trigger.dataset.sourceId); break;
    case 'delete-source': deleteSource(trigger.dataset.capsuleId, trigger.dataset.sourceId); break;
    case 'select-capsule': selectProject(trigger.dataset.capsuleId); break;
    case 'rename-capsule':
      event.stopPropagation();
      renameCapsule(trigger.dataset.capsuleId, trigger.dataset.capsuleName);
      break;
    case 'preview-source': openFilePreviewFromTag(trigger.dataset.sourceName); break;
    case 'toggle-citations': toggleChunks(trigger); break;
    case 'copy-message': copyMessageText(decodeURIComponent(atob(trigger.dataset.message))); break;
    case 'delete-message': deleteMessageTurn(Number(trigger.dataset.historyIndex)); break;
    case 'select-ready-sources': selectReadySources(); break;
    default: break;
  }
});
document.addEventListener('change', event => {
  const input = event.target.closest('[data-action="toggle-source"]');
  if (input) toggleSource(input.dataset.sourceId, input.checked);
});
promptEl.addEventListener('input', () => {
  promptEl.style.height = 'auto';
  promptEl.style.height = Math.min(promptEl.scrollHeight, 180) + 'px';
});

document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && activeModalId) {
    closeAllModals();
  } else if (e.key === 'Tab' && activeModalId) {
    const modal = document.getElementById(activeModalId);
    const focusable = [...modal.querySelectorAll('button:not([disabled]), input:not([disabled]), textarea:not([disabled]), [href], [tabindex]:not([tabindex="-1"])')]
      .filter(element => element.offsetParent !== null);
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  } else if (e.ctrlKey && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    newChat();
  } else if (e.ctrlKey && e.key.toLowerCase() === 'b') {
    e.preventDefault();
    toggleSidebar();
  }
});

promptEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.ctrlKey) {
    e.preventDefault();
    sendQuery();
  }
});

// ── Status & Projects Fetching ────────────────────────────────────────────────

async function fetchStatusLegacy() {
  const token = getAuthToken();
  const list = document.getElementById('doc-list');

  if (!token) {
    list.innerHTML = '<div style="font-size:12px;color:var(--text-muted);">Projelerinizi görmek için lütfen giriş yapın.</div>';
    return;
  }

  try {
    const r = await fetch(`${API}/documents`, { headers: authHeader() });
    if (r.ok) {
      const d = await r.json();
      if (d.projects && d.projects.length > 0) {
        list.innerHTML = d.projects.map(p => `
          <div class="project-card ${p.project_id === activeProject ? 'active' : ''}" data-proj="${escHtml(p.project_id)}">
            <div class="project-header-row" data-legacy-action="select-project">
              <div>
                <div class="project-name">${escHtml(p.project_name || p.project_id)}</div>
                <div class="project-meta">${p.files.length} Dosya · ${p.total_chunks} Chunk</div>
              </div>
            </div>
            <div class="project-files" style="display:${p.project_id === activeProject ? 'flex' : 'none'}">
              ${p.files.map(f => `
                <div class="file-item">
                  <span class="file-item-name" title="${escHtml(f.file_name)}">${escHtml(f.file_name)}</span>
                  <div class="file-item-actions">
                    <button class="file-btn" data-legacy-action="view-file" title="İçeriği Gör">
                      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>
                    </button>
                    <button class="file-btn" data-legacy-action="delete-file" title="Sil">
                      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
                    </button>
                  </div>
                </div>
              `).join('')}
            </div>
          </div>
        `).join('');

        if (!d.projects.find(x => x.project_id === activeProject) && d.projects.length > 0) {
          selectProject(d.projects[0].project_id);
        }
      } else {
        list.innerHTML = '<div style="font-size:12px;color:var(--text-muted);">Henüz proje bulunmuyor.</div>';
      }
    }
  } catch {}
}

async function createProjectLegacy(e) {
  e.preventDefault();
  if (!getAuthToken()) {
    toast('Proje oluşturmak için giriş yapın', 'warning');
    openAuthModal();
    return;
  }
  const idInput = document.getElementById('new-project-id');
  const nameInput = document.getElementById('new-project-name');
  const pId = idInput.value.trim();
  const pName = nameInput.value.trim();
  if (!pId) return;

  try {
    const r = await fetch(`${API}/projects`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeader() },
      body: JSON.stringify({ project_id: pId, project_name: pName })
    });
    if (r.ok) {
      toast(`Proje oluşturuldu: ${pName || pId}`, 'success');
      idInput.value = ''; nameInput.value = '';
      selectProject(pId);
      fetchStatus();
    } else {
      const err = await r.json();
      toast(err.detail || 'Proje oluşturulamadı', 'error');
    }
  } catch { toast('Sunucuya ulaşılamadı', 'error'); }
}

async function fetchStatus() {
  const token = getAuthToken();
  const list = document.getElementById('doc-list');
  if (!token) {
    capsulesByKey = new Map();
    selectedSourceIds.clear();
    updateActiveSourceCount();
    list.innerHTML = '<div style="font-size:12px;color:var(--text-muted);">Kapsüllerinizi görmek için lütfen giriş yapın.</div>';
    return;
  }

  try {
    const response = await fetch(`${API}/capsules`, { headers: authHeader() });
    const data = await readResponseJson(response);
    if (!response.ok || !data) {
      list.innerHTML = '<div style="font-size:12px;color:var(--danger);">Kapsüller yüklenemedi.</div>';
      return;
    }

    const capsules = Array.isArray(data) ? data : (data.capsules || []);
    capsulesByKey = new Map(capsules.map(capsule => [capsule.capsule_id, capsule]));
    if (!capsules.length) {
      selectedSourceIds.clear();
      updateActiveSourceCount();
      list.innerHTML = '<div style="font-size:12px;color:var(--text-muted);">Henüz Kapsül bulunmuyor. İlk Kapsülünüzü oluşturun.</div>';
      return;
    }

    if (!capsulesByKey.has(activeProject)) {
      activeProject = capsules[0].capsule_id;
      selectedSourceIds = new Set();
    }
    const activeCapsule = capsulesByKey.get(activeProject);
    if (!selectedSourceIds.size && activeCapsule) {
      selectedSourceIds = new Set(
        activeCapsule.sources
          .filter(source => source.status === 'ready' || source.status === 'partial')
          .map(source => source.id)
      );
    }
    updateActiveSourceCount();

    list.innerHTML = capsules.map(capsule => {
      const isActive = capsule.capsule_id === activeProject;
      const sources = (capsule.sources || []).filter(source => {
        if (!sourceFilter || capsule.capsule_id !== activeProject) return true;
        return (source.display_name + ' ' + sourceStatusLabel(source.status)).toLocaleLowerCase('tr-TR').includes(sourceFilter);
      }).map(source => {
        const selectable = source.status === 'ready' || source.status === 'partial';
        return `
          <div class="file-item">
            <label class="source-row" title="${escHtml(source.status)}">
              <input class="source-select" type="checkbox" ${selectable ? '' : 'disabled'}
                ${selectedSourceIds.has(source.id) ? 'checked' : ''}
                data-action="toggle-source" data-source-id="${source.id}">
              <span class="file-item-name" title="${escHtml(source.display_name)}">${escHtml(source.display_name)}</span>
              <span class="source-status ${escHtml(source.status)}" title="${escHtml(sourceStatusHint(source.status))}">${escHtml(sourceStatusLabel(source.status))}</span>
            </label>
            <div class="file-item-actions">
              <button class="file-btn" type="button" data-action="view-source" data-capsule-id="${escHtml(capsule.capsule_id)}" data-source-id="${source.id}" title="İçeriği Gör">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>
              </button>
              <button class="file-btn" type="button" data-action="delete-source" data-capsule-id="${escHtml(capsule.capsule_id)}" data-source-id="${source.id}" title="Sil">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
              </button>
            </div>
          </div>`;
      }).join('');
      return `
        <div class="project-card ${isActive ? 'active' : ''}" data-proj="${escHtml(capsule.capsule_id)}">
          <div class="project-header-row" data-action="select-capsule" data-capsule-id="${escHtml(capsule.capsule_id)}">
            <div>
              <div class="project-name">${escHtml(capsule.name)}</div>
              <div class="project-meta">${capsule.ready_source_count}/${capsule.source_count} kaynak hazır</div>
            </div>
            <button class="file-btn" type="button" data-action="rename-capsule" data-capsule-id="${escHtml(capsule.capsule_id)}" data-capsule-name="${encodeURIComponent(capsule.name)}" title="Kapsül adını değiştir">
              <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>
            </button>
          </div>
          <div class="project-files" style="display:${isActive ? 'flex' : 'none'}">${sources || '<span class="project-meta">Henüz kaynak eklenmedi.</span>'}</div>
        </div>`;
    }).join('');

    const activeCapsuleForHeader = capsulesByKey.get(activeProject);
    const activeName = activeCapsuleForHeader?.name || activeProject;
    document.getElementById('active-project-label').textContent = activeName;
    document.getElementById('project-input').value = activeName;
  } catch {
    list.innerHTML = '<div style="font-size:12px;color:var(--danger);">Sunucuya ulaşılamadı.</div>';
  }
}

let capsuleRenameTarget = null;
function renameCapsule(capsuleId, encodedName) {
  capsuleRenameTarget = capsuleId;
  document.getElementById('rename-capsule-input').value = decodeURIComponent(encodedName);
  openModal('rename-capsule-modal', '#rename-capsule-input');
}
function closeRenameCapsuleModal() {
  closeModal('rename-capsule-modal');
  capsuleRenameTarget = null;
}
async function submitCapsuleRename() {
  const capsuleId = capsuleRenameTarget;
  const name = document.getElementById('rename-capsule-input').value.trim();
  if (!capsuleId || !name) return;
  const response = await fetch(`${API}/capsules/${encodeURIComponent(capsuleId)}`, {
    method: 'PATCH', headers: { 'Content-Type': 'application/json', ...authHeader() }, body: JSON.stringify({ name: name.trim() }),
  });
  if (!response.ok) { toast('Kapsül adı değiştirilemedi', 'error'); return; }
  closeRenameCapsuleModal();
  toast('Kapsül adı güncellendi', 'success');
  await fetchStatus();
}

async function createProject(event) {
  event.preventDefault();
  if (!getAuthToken()) {
    toast('Kapsül oluşturmak için giriş yapın', 'warning');
    openAuthModal();
    return;
  }
  const nameInput = document.getElementById('new-project-name');
  const name = nameInput.value.trim();
  if (!name) {
    toast('Kapsül adı girin', 'warning');
    return;
  }
  try {
    const response = await fetch(`${API}/capsules`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeader() },
      body: JSON.stringify({ name })
    });
    const data = await readResponseJson(response);
    if (!response.ok || !data) {
      toast(apiErrorMessage(data, 'Kapsül oluşturulamadı'), 'error');
      return;
    }
    nameInput.value = '';
    activeProject = data.capsule_id;
    selectedSourceIds = new Set();
    await fetchStatus();
    toast(`Kapsül oluşturuldu: ${data.name}`, 'success');
  } catch {
    toast('Sunucuya ulaşılamadı', 'error');
  }
}

async function initializeAuth() {
  const csrfToken = getCookie('doc_rag_csrf');
  if (csrfToken) {
    try {
      const response = await fetch(`${API}/auth/refresh`, { method: 'POST', headers: { 'X-CSRF-Token': csrfToken } });
      const data = await readResponseJson(response);
      if (response.ok) {
        accessToken = data.access_token;
        currentUser = data.user;
      }
    } catch { /* Anonymous startup is expected when no session exists. */ }
  }
  updateAuthUI();
  fetchStatus();
  renderHistory(activeProject);
}

syncSidebarForViewport();
window.matchMedia('(max-width: 900px)').addEventListener('change', syncSidebarForViewport);
initializeAuth();
setInterval(fetchStatus, 20000);

// ── File & URL Upload ─────────────────────────────────────────────────────────

const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');

function handleUploadZoneClick() {
  if (!getAuthToken()) {
    toast('Belge yüklemek için lütfen önce giriş yapın', 'warning');
    openAuthModal();
    return;
  }
  fileInput.click();
}

fileInput.onchange = () => {
  displaySelectedFiles(fileInput.files);
  uploadFiles(fileInput.files);
};

dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.style.borderColor = 'var(--accent)'; });
dropZone.addEventListener('dragleave', () => { dropZone.style.borderColor = ''; });
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.style.borderColor = '';
  if (!getAuthToken()) {
    toast('Belge yüklemek için lütfen önce giriş yapın', 'warning');
    openAuthModal();
    return;
  }
  displaySelectedFiles(e.dataTransfer.files);
  uploadFiles(e.dataTransfer.files);
});

function displaySelectedFiles(files) {
  const container = document.getElementById('selected-files-list');
  container.innerHTML = '';
  if (!files || !files.length) return;

  for (let f of files) {
    const chip = document.createElement('div');
    chip.className = 'selected-file-chip';
    chip.innerHTML = `<span>${escHtml(f.name)}</span> <span style="opacity:0.6">${(f.size/1024).toFixed(1)} KB</span>`;
    container.appendChild(chip);
  }
}

async function uploadFilesLegacy(files) {
  if (!files.length) return;
  if (!getAuthToken()) {
    toast('Belge yüklemek için lütfen önce giriş yapın', 'warning');
    openAuthModal();
    return;
  }

  const bar = document.getElementById('upload-progress-bar');
  const fill = document.getElementById('upload-progress-fill');
  bar.style.display = 'block'; fill.style.width = '20%';

  const projInput = activeProject;
  const fd = new FormData();
  for (const f of files) fd.append('files', f);
  fd.append('project_id', projInput);

  try {
    fill.style.width = '50%';
    const r = await fetch(`${API}/ingest/files`, {
      method: 'POST',
      headers: authHeader(),
      body: fd
    });
    const d = await r.json();
    if (!r.ok) {
      if (r.status === 401) { openAuthModal(); toast('Lütfen önce giriş yapın', 'warning'); }
      else { toast('Yükleme başarısız', 'error'); }
      bar.style.display = 'none'; return;
    }

    fill.style.width = '70%';
    toast(`İşleniyor: ${projInput}`, 'info');
    pollJob(d.job_id, bar, fill, projInput);
  } catch { toast('Sunucuya ulaşılamadı', 'error'); bar.style.display = 'none'; }
}

async function ingestURLLegacy() {
  if (!getAuthToken()) {
    toast('URL eklemek için lütfen önce giriş yapın', 'warning');
    openAuthModal();
    return;
  }

  const urlInput = document.getElementById('url-input');
  const btn = document.getElementById('url-ingest-btn');
  const url = urlInput.value.trim();
  const projInput = activeProject;
  if (!url) return;

  btn.disabled = true;
  btn.innerText = '...';

  try {
    const r = await fetch(`${API}/ingest/urls`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeader() },
      body: JSON.stringify({ urls: [url], project_id: projInput })
    });
    const d = await r.json();
    if (!r.ok) {
      if (r.status === 401) { openAuthModal(); toast('Lütfen önce giriş yapın', 'warning'); }
      else { toast('Hata oluştu', 'error'); }
      btn.disabled = false; btn.innerText = 'Ekle';
      return;
    }
    toast('URL işleniyor', 'info');
    urlInput.value = '';
    pollJob(d.job_id, null, null, projInput);
  } catch { toast('Sunucuya ulaşılamadı', 'error'); }
  finally { btn.disabled = false; btn.innerText = 'Ekle'; }
}

function pollJobLegacy(jobId, bar, fill, projName) {
  const interval = setInterval(async () => {
    try {
      const r = await fetch(`${API}/ingest/status/${jobId}`, { headers: authHeader() });
      const d = await r.json();
      if (d.status === 'running') {
        if (fill) fill.style.width = '85%';
      } else if (d.status === 'complete') {
        clearInterval(interval);
        if (bar) { fill.style.width = '100%'; setTimeout(() => { bar.style.display = 'none'; fill.style.width = '0%'; }, 1500); }
        document.getElementById('selected-files-list').innerHTML = '';
        toast(`Başarılı: ${projName}`, 'success');
        fetchStatus();
        if (activeProject !== projName) selectProject(projName);
      } else if (d.status === 'error') {
        clearInterval(interval);
        if (bar) bar.style.display = 'none';
        toast('İşlem hatası', 'error');
      }
    } catch { clearInterval(interval); }
  }, 3000);
}

// ── Query Stream & Stop Logic ─────────────────────────────────────────────────

async function uploadFiles(files) {
  if (!files?.length) return;
  if (!getAuthToken()) {
    toast('Belge yüklemek için lütfen önce giriş yapın', 'warning');
    openAuthModal();
    return;
  }
  if (!activeProject || !capsulesByKey.has(activeProject)) {
    toast('Önce bir Kapsül oluşturun veya seçin', 'warning');
    return;
  }

  const bar = document.getElementById('upload-progress-bar');
  const fill = document.getElementById('upload-progress-fill');
  bar.style.display = 'block';
  fill.style.width = '35%';
  const formData = new FormData();
  for (const file of files) formData.append('files', file);

  try {
    const response = await fetch(`${API}/capsules/${encodeURIComponent(activeProject)}/sources/files`, {
      method: 'POST',
      headers: authHeader(),
      body: formData
    });
    const data = await readResponseJson(response);
    if (!response.ok || !data) {
      bar.style.display = 'none';
      toast(apiErrorMessage(data, 'Kaynak yüklenemedi'), 'error');
      return;
    }
    fill.style.width = '70%';
    for (const source of data.sources || []) {
      pollJob(source.job_id, bar, fill, activeProject);
    }
    toast(`${(data.sources || []).length} kaynak işleniyor`, 'info');
    await fetchStatus();
  } catch {
    bar.style.display = 'none';
    toast('Sunucuya ulaşılamadı', 'error');
  }
}

async function ingestURL() {
  if (!getAuthToken()) {
    toast('URL eklemek için lütfen önce giriş yapın', 'warning');
    openAuthModal();
    return;
  }
  if (!activeProject || !capsulesByKey.has(activeProject)) {
    toast('Önce bir Kapsül oluşturun veya seçin', 'warning');
    return;
  }
  const urlInput = document.getElementById('url-input');
  const button = document.getElementById('url-ingest-btn');
  const url = urlInput.value.trim();
  if (!url) return;
  button.disabled = true;
  button.innerText = '...';
  try {
    const response = await fetch(`${API}/capsules/${encodeURIComponent(activeProject)}/sources/urls`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeader() },
      body: JSON.stringify({ urls: [url] })
    });
    const data = await readResponseJson(response);
    if (!response.ok || !data) {
      toast(apiErrorMessage(data, 'URL eklenemedi'), 'error');
      return;
    }
    urlInput.value = '';
    for (const source of data.sources || []) {
      pollJob(source.job_id, null, null, activeProject);
    }
    toast('URL işleniyor', 'info');
    await fetchStatus();
  } catch {
    toast('Sunucuya ulaşılamadı', 'error');
  } finally {
    button.disabled = false;
    button.innerText = 'Ekle';
  }
}

function pollJob(jobId, bar, fill, capsuleId) {
  if (!jobId) return;
  const interval = setInterval(async () => {
    try {
      const response = await fetch(`${API}/ingest/status/${encodeURIComponent(jobId)}`, { headers: authHeader() });
      const data = await readResponseJson(response);
      if (!response.ok || !data || data.status === 'not_found') {
        clearInterval(interval);
        if (bar) bar.style.display = 'none';
        toast(apiErrorMessage(data, 'İş durumu alınamadı'), 'error');
        return;
      }
      updateIngestionStatus(data.progress);
      if (data.status === 'queued' || data.status === 'running') {
        if (fill) fill.style.width = `${data.progress?.percent || 85}%`;
        return;
      }
      clearInterval(interval);
      if (bar) {
        fill.style.width = '100%';
        setTimeout(() => { bar.style.display = 'none'; fill.style.width = '0%'; }, 1200);
      }
      await fetchStatus();
      if (capsulesByKey.has(capsuleId)) selectProject(capsuleId);
      document.getElementById('selected-files-list').innerHTML = '';
      if (data.status === 'complete' || data.status === 'partial') {
        toast(data.status === 'complete' ? 'Kaynak hazır' : 'Kaynak kısmen hazır', data.status === 'complete' ? 'success' : 'warning');
      } else {
        toast(data.error || 'Kaynak işlenemedi', 'error');
      }
      setTimeout(() => updateIngestionStatus(null), 3500);
    } catch {
      clearInterval(interval);
      if (bar) bar.style.display = 'none';
    }
  }, 2500);
}

function updateIngestionStatus(progress) {
  const status = document.getElementById('ingestion-status');
  if (!progress) {
    status.textContent = '';
    status.classList.remove('visible');
    return;
  }
  status.textContent = `%${progress.percent || 0} · ${progress.message || 'İşleniyor'}`;
  status.classList.add('visible');
}
function handleSendOrStop() {
  if (isLoading) {
    stopGeneration();
  } else {
    sendQuery();
  }
}

function stopGeneration() {
  if (abortController) {
    abortController.abort();
    abortController = null;
    toast('Yanıt durduruldu', 'info');
  }
}

async function sendQuery() {
  const q = promptEl.value.trim();
  if (!q || isLoading) return;
  if (!getAuthToken() || !getCurrentUser()?.id) {
    toast('Devam etmek için giriş yapın', 'warning');
    openAuthModal();
    return;
  }
  if (!activeProject || !capsulesByKey.has(activeProject)) {
    appendMsg('ai', 'Sorgu göndermek için önce bir Kapsül oluşturun veya seçin.', new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }));
    toast('Önce bir Kapsül seçin', 'warning');
    return;
  }
  if (!selectedSourceIds.size) {
    appendMsg('ai', 'Yanıtlamam için Kapsülünüzden en az bir hazır kaynak seçin.', new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }));
    toast('En az bir kaynak seçin', 'warning');
    return;
  }

  isLoading = true;
  updateSendBtnUI(true);

  document.getElementById('hero').style.display = 'none';

  const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  pushToHistory(activeProject, { role: 'user', content: q, timestamp: timeStr });
  appendMsg('user', q, timeStr);
  promptEl.value = ''; promptEl.style.height = 'auto';

  const fullHistory = loadHistory(activeProject);
  const historyToSend = fullHistory
    .slice(0, -1)
    .slice(-20)
    .map(t => ({ role: t.role, content: t.content }));

  const aiMsgId = appendStreamingMsg(timeStr);
  let fullAnswer = '';
  let finalSources = [];
  let finalChunks = [];

  abortController = new AbortController();

  try {
    const res = await fetch(`${API}/query/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeader() },
      signal: abortController.signal,
      body: JSON.stringify({
        question: q,
        capsule_id: activeProject,
        selected_source_ids: Array.from(selectedSourceIds),
        conversation_history: historyToSend,
      })
    });

    if (!res.ok) {
      if (res.status === 401) {
        openAuthModal();
        toast('Lütfen önce giriş yapın', 'warning');
      }
      throw new Error("Sunucu hatası veya yetkisiz erişim");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let lines = buffer.split('\n\n');
      buffer = lines.pop();

      for (let line of lines) {
        if (line.startsWith('data: ')) {
          try {
            const data = JSON.parse(line.substring(6));
            if (data.type === 'metadata') {
              finalSources = data.sources;
              finalChunks = data.chunks;
              updateStreamingMsgMetadata(aiMsgId, data.sources, data.chunks);
            } else if (data.type === 'token') {
              fullAnswer += data.content;
              appendStreamingToken(aiMsgId, data.content);
            } else if (data.type === 'error') {
              appendStreamingToken(aiMsgId, `\n\n[Hata: ${data.content}]`);
            }
          } catch(e) {}
        }
      }
    }

    // Final markdown render pass
    finalizeStreamingMsgMarkdown(aiMsgId, fullAnswer);

    if (fullAnswer) {
      pushToHistory(activeProject, {
        role: 'assistant',
        content: fullAnswer,
        sources: finalSources,
        chunks: finalChunks,
        timestamp: timeStr,
      });
    }

  } catch (e) {
    if (e.name === 'AbortError') {
      finalizeStreamingMsgMarkdown(aiMsgId, fullAnswer + ' [İşlem durduruldu.]');
    } else {
      appendStreamingToken(aiMsgId, '\n\n[Sunucuya bağlanılamadı.]');
    }
  } finally {
    isLoading = false;
    abortController = null;
    updateSendBtnUI(false);
    promptEl.focus();
  }
}

function updateSendBtnUI(loading) {
  const btn = document.getElementById('send-btn');
  const icon = document.getElementById('send-icon');
  if (loading) {
    btn.classList.add('stop-btn');
    btn.setAttribute('aria-label', 'Durdur');
    icon.innerHTML = '<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor"/>';
  } else {
    btn.classList.remove('stop-btn');
    btn.setAttribute('aria-label', 'Gönder');
    icon.innerHTML = '<line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/>';
  }
}

function setPrompt(txt) {
  promptEl.value = txt;
  promptEl.focus();
  sendQuery();
}

// ── DOM Helpers & Markdown Parsing ───────────────────────────────────────────

function parseMarkdown(text) {
  return renderMarkdown(text);
}

function citationLocation(chunk) {
  if (chunk.page !== null && chunk.page !== undefined && chunk.page !== '' && Number.isFinite(Number(chunk.page))) {
    return `Sayfa ${Number(chunk.page) + 1}`;
  }
  if (chunk.chunk_id !== null && chunk.chunk_id !== undefined && Number.isFinite(Number(chunk.chunk_id))) {
    return `Parça ${Number(chunk.chunk_id) + 1}`;
  }
  return 'İlgili metin parçası';
}

function renderCitationCards(chunks) {
  return chunks.map(chunk => {
    const source = (chunk.source || 'Bilinmeyen kaynak').split(/[\\/]/).pop();
    const score = Number(chunk.rerank_score ?? chunk.score ?? 0).toFixed(3);
    const excerpt = (chunk.text || '').slice(0, 360);
    return `<article class="citation-card">
      <div><span class="citation-title">${escHtml(source)}</span><span class="citation-location">${escHtml(citationLocation(chunk))} · Güven ${score}</span></div>
      <div class="citation-excerpt">${escHtml(excerpt)}${(chunk.text || '').length > 360 ? '...' : ''}</div>
    </article>`;
  }).join('');
}

function appendMsgStatic(role, text, sources, chunks, idx, timestamp) {
  const stream = document.getElementById('chat-stream');
  const div = document.createElement('div');
  div.className = 'msg-row ' + role;

  let metaHtml = '';
  if (sources && sources.length) {
    const srcChips = [...new Set(sources)].map(s => {
      const fileName = s.split(/[\\/]/).pop();
      return `<button class="source-tag" type="button" data-action="preview-source" data-source-name="${escHtml(fileName)}" title="İçeriği gör">${escHtml(fileName)}</button>`;
    }).join('');
    metaHtml += `<div class="sources-box">${srcChips}</div>`;
  }
  if (chunks && chunks.length) {
    const chunksHtml = renderCitationCards(chunks);
    metaHtml += `<button class="chunks-btn" type="button" data-action="toggle-citations">
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>
        Alıntılar ve konumlar (${chunks.length})
      </button>
      <div class="chunks-container citation-list">${chunksHtml}</div>`;
  }

  const timeHtml = timestamp ? `<span class="msg-timestamp">${timestamp}</span>` : '';
  const parsedContent = role === 'ai' ? `<div class="markdown-body">${parseMarkdown(text)}</div>` : `<span>${escHtml(text)}</span>`;

  div.innerHTML = `
    <div class="msg-avatar">${role === 'user' ? 'U' : 'AI'}</div>
    <div class="msg-content" style="${role==='ai'?'width:100%':''}">
      ${parsedContent}
      <div>${metaHtml}</div>
      <div class="msg-actions">
        <button class="action-icon-btn" type="button" data-action="copy-message" data-message="${btoa(encodeURIComponent(text))}" title="Kopyala">
          <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
          Kopyala
        </button>
        ${idx !== undefined ? `
        <button class="action-icon-btn" type="button" data-action="delete-message" data-history-index="${idx}" title="Sil">
          <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
          Sil
        </button>` : ''}
        ${timeHtml}
      </div>
    </div>`;
  stream.appendChild(div);
}

function appendMsg(role, text, timestamp) {
  const stream = document.getElementById('chat-stream');
  const div = document.createElement('div');
  div.className = 'msg-row ' + role;
  const timeHtml = timestamp ? `<span class="msg-timestamp">${timestamp}</span>` : '';
  div.innerHTML = `
    <div class="msg-avatar">${role === 'user' ? 'U' : 'AI'}</div>
    <div class="msg-content">
      <span>${escHtml(text)}</span>
      <div class="msg-actions">${timeHtml}</div>
    </div>`;
  stream.appendChild(div);

  const consoleEl = document.getElementById('main-console');
  consoleEl.scrollTop = consoleEl.scrollHeight;
}

let _msgId = 0;
function appendStreamingMsg(timestamp) {
  const id = ++_msgId;
  const stream = document.getElementById('chat-stream');
  const div = document.createElement('div');
  div.className = 'msg-row ai'; div.id = 'msg-' + id;

  div.innerHTML = `
    <div class="msg-avatar">AI</div>
    <div class="msg-content" style="width:100%">
      <div id="content-${id}">
        <div class="thinking-box" id="think-${id}">
          Yanıt düşünülüyor
          <div class="thinking-dots"><span></span><span></span><span></span></div>
        </div>
      </div>
      <div id="meta-${id}"></div>
    </div>`;
  stream.appendChild(div);

  const consoleEl = document.getElementById('main-console');
  consoleEl.scrollTop = consoleEl.scrollHeight;
  return id;
}

function appendStreamingToken(id, token) {
  const contentEl = document.getElementById('content-' + id);
  const thinkEl = document.getElementById('think-' + id);
  if (thinkEl) thinkEl.remove();

  // Safely append text during stream
  const node = document.createTextNode(token);
  contentEl.appendChild(node);

  const consoleEl = document.getElementById('main-console');
  consoleEl.scrollTop = consoleEl.scrollHeight;
}

function finalizeStreamingMsgMarkdown(id, fullText) {
  const contentEl = document.getElementById('content-' + id);
  if (contentEl) {
    contentEl.innerHTML = `<div class="markdown-body">${parseMarkdown(fullText)}</div>`;
  }
}

function updateStreamingMsgMetadata(id, sources, chunks) {
  const metaEl = document.getElementById('meta-' + id);

  const srcChips = [...new Set(sources)].map(s => {
    const fileName = s.split(/[\\/]/).pop();
    return `<button class="source-tag" type="button" data-action="preview-source" data-source-name="${escHtml(fileName)}" title="İçeriği gör">${escHtml(fileName)}</button>`;
  }).join('');

  const chunksHtml = renderCitationCards(chunks);

  metaEl.innerHTML = `
    ${sources.length ? `<div class="sources-box">${srcChips}</div>` : ''}
    ${chunks.length ? `
    <button class="chunks-btn" type="button" data-action="toggle-citations">
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>
      Alıntılar ve konumlar (${chunks.length})
    </button>
    <div class="chunks-container citation-list">${chunksHtml}</div>` : ''}`;
}

function toggleChunks(el) {
  const container = el.nextElementSibling;
  container.classList.toggle('open');
  el.classList.toggle('open', container.classList.contains('open'));
}

function openFilePreviewFromTag(fileName) {
  const source = capsulesByKey.get(activeProject)?.sources?.find(item =>
    item.display_name === fileName || item.display_name.split(/[\\/]/).pop() === fileName
  );
  if (source) viewSource(activeProject, source.id);
  else toast('Bu kaynak için içerik önizlemesi bulunamadı', 'info');
}

function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#039;');
}

function toast(msg, type = 'info') {
  const container = document.getElementById('toasts');
  const el = document.createElement('div');
  el.className = `toast-item ${type}`;
el.innerHTML = `<span>${escHtml(msg)}</span>`;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

// ── Collection & File Actions ────────────────────────────────────────────────

function openActionConfirmModal({ title, message, confirmLabel = 'Sil', onConfirm }) {
  pendingConfirmation = onConfirm;
  document.getElementById('action-confirm-title').textContent = title;
  document.getElementById('action-confirm-message').textContent = message;
  const submit = document.getElementById('action-confirm-submit');
  submit.textContent = confirmLabel;
  submit.onclick = async () => {
    const action = pendingConfirmation;
    closeActionConfirmModal();
    if (action) await action();
  };
  openModal('action-confirm-modal', '#action-confirm-submit');
}

function closeActionConfirmModal() {
  pendingConfirmation = null;
  closeModal('action-confirm-modal');
}

function closeTrashModal() {
  closeModal('trash-modal');
}

function makeTrashItem(title, detail, onRestore) {
  const item = document.createElement('article');
  item.className = 'trash-item';
  const text = document.createElement('div');
  const itemTitle = document.createElement('strong');
  itemTitle.textContent = title;
  const itemDetail = document.createElement('span');
  itemDetail.textContent = detail;
  text.append(itemTitle, itemDetail);
  const restoreButton = document.createElement('button');
  restoreButton.type = 'button';
  restoreButton.className = 'btn btn-outline trash-restore-btn';
  restoreButton.textContent = 'Geri yükle';
  restoreButton.addEventListener('click', onRestore);
  item.append(text, restoreButton);
  return item;
}

async function refreshTrash() {
  const list = document.getElementById('trash-list');
  list.textContent = 'Silinenler yükleniyor…';
  try {
    const response = await fetch(`${API}/trash`, { headers: authHeader() });
    const data = await readResponseJson(response);
    if (!response.ok) throw new Error('Trash could not be loaded');
    list.replaceChildren();
    const capsules = data.capsules || [];
    const sources = data.sources || [];
    if (!capsules.length && !sources.length) {
      list.textContent = 'Geri yüklenecek öğe yok.';
      return;
    }
    for (const capsule of capsules) {
      list.appendChild(makeTrashItem(capsule.name, 'Silinen kapsül', () => restoreCapsule(capsule.capsule_id)));
    }
    for (const source of sources) {
      list.appendChild(makeTrashItem(
        source.display_name,
        `${source.capsule_name} kapsülündeki kaynak`,
        () => restoreSource(source.capsule_id, source.source_id),
      ));
    }
  } catch {
    list.textContent = 'Silinenler yüklenemedi. Lütfen tekrar deneyin.';
  }
}

async function openTrashModal() {
  if (!getAuthToken()) {
    toast('Silinenleri görmek için önce giriş yapın', 'warning');
    openAuthModal();
    return;
  }
  openModal('trash-modal');
  await refreshTrash();
}

async function restoreCapsule(capsuleId) {
  try {
    const response = await fetch(`${API}/capsules/${encodeURIComponent(capsuleId)}/restore`, {
      method: 'POST', headers: authHeader(),
    });
    if (!response.ok) throw new Error('Capsule could not be restored');
    await fetchStatus();
    await refreshTrash();
    toast('Kapsül geri yüklendi', 'success');
  } catch {
    toast('Kapsül geri yüklenemedi', 'error');
  }
}

async function restoreSource(capsuleId, sourceId) {
  try {
    const response = await fetch(
      `${API}/capsules/${encodeURIComponent(capsuleId)}/sources/${encodeURIComponent(sourceId)}/restore`,
      { method: 'POST', headers: authHeader() },
    );
    if (!response.ok) throw new Error('Source could not be restored');
    await fetchStatus();
    await refreshTrash();
    toast('Kaynak geri yüklendi', 'success');
  } catch {
    toast('Kaynak geri yüklenemedi', 'error');
  }
}

async function confirmResetCollection() {
  const val = document.getElementById('reset-confirm-input').value.trim();
  if (val.toLocaleUpperCase('tr-TR') !== 'KALDIR') {
    toast('Lütfen onaylamak için "KALDIR" yazın', 'warning');
    return;
  }
  closeResetModal();

  try {
    const r = await fetch(`${API}/collection/reset`, { method: 'DELETE', headers: authHeader() });
    if (r.ok) {
      selectedSourceIds = new Set();
      toast('Kaynaklar kaldırıldı. Silinenleri Yönet ekranından geri yükleyebilirsiniz.', 'success');
      newChat();
      fetchStatus();
    }
    else { toast('Sıfırlama başarısız', 'error'); }
  } catch { toast('Sunucuya ulaşılamadı', 'error'); }
}

async function deleteFile(projId, b64FileId) {
  if (!getAuthToken()) {
    toast('Bu işlem için lütfen önce giriş yapın', 'warning');
    openAuthModal();
    return;
  }
  const fileId = decodeURIComponent(atob(b64FileId));
  openActionConfirmModal({
    title: 'Dosyayı sil',
    message: 'Bu eski dosya kaydı kalıcı olarak silinecek.',
    confirmLabel: 'Dosyayı sil',
    onConfirm: () => deleteFileConfirmed(projId, fileId),
  });
}

async function deleteFileConfirmed(projId, fileId) {
  try {
    const r = await fetch(`${API}/collection/delete_file?project_id=${encodeURIComponent(projId)}&file_id=${encodeURIComponent(fileId)}`, { method: 'DELETE', headers: authHeader() });
    if (r.ok) { toast('Dosya silindi', 'success'); fetchStatus(); }
    else { toast('Silme işlemi başarısız', 'error'); }
  } catch { toast('Sunucuya ulaşılamadı', 'error'); }
}

async function viewFile(projId, b64FileId) {
  const fileId = decodeURIComponent(atob(b64FileId));
  const content = document.getElementById('file-modal-content');
  const title = document.getElementById('file-modal-title');

  title.textContent = 'Yükleniyor...';
  content.textContent = 'Dosya içeriği getiriliyor...';
  openModal('file-modal');

  try {
    const r = await fetch(`${API}/documents/content?project_id=${encodeURIComponent(projId)}&file_id=${encodeURIComponent(fileId)}`, { headers: authHeader() });
    const d = await r.json();
    if (r.ok) {
      title.textContent = fileId.split(/[\\/]/).pop();
      content.textContent = d.content || 'İçerik bulunamadı veya boş.';
    } else {
      content.textContent = 'Hata: ' + (d.detail || 'Bilinmeyen hata');
    }
  } catch {
    content.textContent = 'Sunucuya ulaşılamadı.';
  }
}

async function deleteSource(capsuleId, sourceId) {
  if (!getAuthToken()) {
    toast('Bu işlem için lütfen önce giriş yapın', 'warning');
    openAuthModal();
    return;
  }
  openActionConfirmModal({
    title: 'Kaynağı kaldır',
    message: 'Bu kaynak aramadan kaldırılacak. Silinenleri Yönet ekranından geri yükleyebilirsiniz.',
    confirmLabel: 'Kaynağı kaldır',
    onConfirm: () => deleteSourceConfirmed(capsuleId, sourceId),
  });
}

async function deleteSourceConfirmed(capsuleId, sourceId) {
  try {
    const response = await fetch(
      `${API}/capsules/${encodeURIComponent(capsuleId)}/sources/${encodeURIComponent(sourceId)}`,
      { method: 'DELETE', headers: authHeader() }
    );
    const data = await readResponseJson(response);
    if (!response.ok) {
      toast(apiErrorMessage(data, 'Kaynak silinemedi'), 'error');
      return;
    }
    selectedSourceIds.delete(sourceId);
    await fetchStatus();
    if (capsulesByKey.has(capsuleId)) selectProject(capsuleId);
    toast('Kaynak silindi', 'success');
  } catch {
    toast('Sunucuya ulaşılamadı', 'error');
  }
}

async function viewSource(capsuleId, sourceId) {
  const content = document.getElementById('file-modal-content');
  const title = document.getElementById('file-modal-title');
  title.textContent = 'Yükleniyor...';
  content.textContent = 'Kaynak içeriği getiriliyor...';
  openModal('file-modal');
  try {
    const response = await fetch(
      `${API}/capsules/${encodeURIComponent(capsuleId)}/sources/${encodeURIComponent(sourceId)}/content`,
      { headers: authHeader() }
    );
    const data = await readResponseJson(response);
    if (!response.ok || !data) {
      content.textContent = 'Hata: ' + apiErrorMessage(data, 'İçerik alınamadı');
      return;
    }
    title.textContent = data.display_name || 'Kaynak';
    content.textContent = data.content || 'İçerik bulunamadı veya boş.';
  } catch {
    content.textContent = 'Sunucuya ulaşılamadı.';
  }
}

Object.assign(window, {
  closeActionConfirmModal,
  closeAllModals,
  closeAuthModal,
  closeFileModal,
  closeRenameCapsuleModal,
  closeResetModal,
  closeSidebarOnMobile,
  closeTrashModal,
  confirmResetCollection,
  createProject,
  deleteMessageTurn,
  deleteSource,
  handleAuthButtonClick,
  handleAuthSubmit,
  handleSendOrStop,
  handleUploadZoneClick,
  ingestURL,
  newChat,
  openFilePreviewFromTag,
  openResetModal,
  openTrashModal,
  renameCapsule,
  selectProject,
  setPrompt,
  submitCapsuleRename,
  switchAuthTab,
  toggleChunks,
  toggleSidebar,
  toggleSource,
  viewSource,
  copyMessageText,
  logoutUser,
});
