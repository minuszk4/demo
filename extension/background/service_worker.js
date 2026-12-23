/**
 * TrustLens AI — Service Worker (MV3)
 * Background process: quản lý tab events, badge, messaging
 */

const RELATION_GRAPH_BADGE_MAP = {
  STRUCTURAL_CONVERGENCE: {
    text: '?',
    color: '#f59e0b',
    title: 'TrustLens AI · Đồ thị DOM: có đường bằng chứng cấu trúc mạnh',
  },
  BRANCH_CONVERGENCE: {
    text: '?',
    color: '#f59e0b',
    title: 'TrustLens AI · Hai nhánh cùng có tín hiệu; chưa thấy đường DOM ảnh–CTA',
  },
  BRANCH_CONVERGENCE_NO_LINKED_ACTION: {
    text: '?',
    color: '#f59e0b',
    title: 'TrustLens AI · Hai nhánh cùng có tín hiệu; chưa thấy đường DOM ảnh–CTA',
  },
  REVIEW_RELATIONAL_SUPPORT: {
    text: '?',
    color: '#f59e0b',
    title: 'TrustLens AI · Đồ thị DOM: liên hệ ảnh–CTA cần được xem xét',
  },
  SINGLE_MODALITY_SIGNAL: {
    text: '?',
    color: '#f59e0b',
    title: 'TrustLens AI · Chỉ một nhánh có tín hiệu',
  },
};

function getBadgeSpecFromFusionState(state = {}) {
  const { fusionStatus, multimodalDecision, phishingDecision } = state;
  const decision = String(multimodalDecision || '').trim();
  if (!decision) {
    if (phishingDecision === 'PHISHING_SIGNAL') {
      return {
        text: '?',
        color: '#f59e0b',
        title: 'TrustLens AI · Nhánh Phishing ghi nhận tín hiệu rủi ro',
      };
    }
    return null;
  }
  if (decision === 'NO_CONVERGING_EVIDENCE') {
    if (fusionStatus !== 'COMPLETED') return null;
    return {
      text: '✓',
      color: '#10b981',
      title: 'TrustLens AI · Hai nhánh hoàn tất; đồ thị DOM chưa thấy tín hiệu hội tụ',
    };
  }
  return RELATION_GRAPH_BADGE_MAP[decision] || null;
}

function apiRequestHeaders(endpoint, headers = {}) {
  const result = { ...headers };
  try {
    const host = new URL(endpoint).hostname.toLowerCase();
    if (host.endsWith('.ngrok-free.dev') || host.endsWith('.ngrok.app') || host.endsWith('.ngrok.io')) {
      result['ngrok-skip-browser-warning'] = 'true';
    }
  } catch { /* The request path reports invalid endpoints. */ }
  return result;
}

function applyBadgeSpec(tabId, spec) {
  if (!tabId || typeof chrome === 'undefined' || !chrome.action) return;
  if (!spec) {
    chrome.action.setBadgeText({ tabId, text: '' });
    if (chrome.action.setTitle) chrome.action.setTitle({ tabId, title: 'TrustLens AI' });
    return;
  }
  chrome.action.setBadgeBackgroundColor({ tabId, color: spec.color });
  chrome.action.setBadgeText({ tabId, text: spec.text });
  if (chrome.action.setTitle && spec.title) {
    chrome.action.setTitle({ tabId, title: spec.title });
  }
}

// ── Tab Events ──────────────────────────────────────────
if (typeof chrome !== 'undefined' && chrome.tabs?.onActivated) {
  chrome.tabs.onActivated.addListener(({ tabId }) => {
    chrome.storage.local.get([`scan_state_${tabId}`, `result_v2_${tabId}`], (data) => {
      const scanState = data[`scan_state_${tabId}`];
      if (scanState?.status === 'scanning' && (Date.now() - Number(scanState.startedAt || 0)) < 120000) {
        applyBadgeSpec(tabId, { text: '...', color: '#256b87', title: 'TrustLens AI · Đang phân tích trang…' });
        return;
      }
      const result = data[`result_v2_${tabId}`];
      const fusion = result?.fusion;
      const phishing = result?.phishing;
      const heuristic = phishing?.heuristic_analysis;
      const phishingThreat = !fusion?.multimodal_fusion?.decision && phishing && (
        String(phishing.classification || '').toUpperCase() === 'PHISHING'
        || heuristic?.public_url_feed_match === true
        || heuristic?.risk_level === 'CRITICAL'
      );
      const spec = getBadgeSpecFromFusionState({
        fusionStatus: fusion?.status,
        multimodalDecision: fusion?.multimodal_fusion?.decision,
        phishingDecision: phishingThreat ? 'PHISHING_SIGNAL' : null,
      });
      applyBadgeSpec(tabId, spec);
    });
  });
}

if (typeof chrome !== 'undefined' && chrome.tabs?.onUpdated) {
  chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
    if (changeInfo.status === 'loading') {
      applyBadgeSpec(tabId, null);
      // Xoá cache khi navigate sang trang mới
      chrome.storage.local.remove([`result_${tabId}`, `result_v2_${tabId}`, `media_scan_v2_${tabId}`, `scan_state_${tabId}`]);
    }
  });
}

function swBranchResponse(fusion, branchName) {
  const normalized = fusion?.[branchName]?.result;
  const response = normalized?.metadata?.response;
  if (response) return response;
  return {
    success: false, status: fusion?.[branchName]?.status || 'MODEL_ERROR',
    overall_score: null, classification: null, error: fusion?.[branchName]?.error || 'Chưa nhận được phản hồi từ bộ phân tích nhánh.',
    media_count: 0, flagged_count: null, items: [], signals_count: 0, signals: [],
    url_analysis: {}, xai: { factors: [] }, model_version: '',
  };
}

function swRedactPhishing(result) {
  if (!result || typeof result !== 'object') return result;
  const copy = JSON.parse(JSON.stringify(result));
  if (copy.content_analysis) delete copy.content_analysis.title;
  return copy;
}

function swSyncWarningBanner(tabId, pageUrl, phishingResult = null, fusionResult = null, threshold = 70) {
  if (!tabId || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) return;
  const decision = fusionResult?.status === 'COMPLETED' ? String(fusionResult?.multimodal_fusion?.decision || '') : '';
  const heuristic = phishingResult?.heuristic_analysis;
  const calibrated = ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(phishingResult?.score_type);
  const phCalibratedDanger = phishingResult?.status === 'COMPLETED' && calibrated
    && String(phishingResult?.classification || '').toUpperCase() === 'PHISHING'
    && Number.isFinite(Number(phishingResult?.overall_score))
    && Number(phishingResult.overall_score) >= Number(threshold || 70);
  const feedHit = heuristic?.public_url_feed_match === true;
  const heuristicCritical = heuristic?.risk_level === 'CRITICAL';
  if (decision === 'STRUCTURAL_CONVERGENCE' || phCalibratedDanger || feedHit || heuristicCritical) {
    const level = (feedHit || phCalibratedDanger || heuristicCritical) ? 'danger' : 'warning';
    const title = decision === 'STRUCTURAL_CONVERGENCE'
      ? 'Hội tụ cấu trúc (đồ thị DOM)'
      : (feedHit ? 'URL khớp nguồn phishing công khai' : 'Cảnh báo nghi ngờ lừa đảo');
    const summary = decision === 'STRUCTURAL_CONVERGENCE'
      ? 'Đồ thị ghi nhận liên kết cấu trúc mạnh giữa ảnh có dấu hiệu giả mạo và nút/biểu mẫu nhạy cảm trên trang nghi ngờ lừa đảo.'
      : (phishingResult?.recommendation || 'Hãy thận trọng khi nhập thông tin trên trang này.');
    chrome.tabs.sendMessage(tabId, { action: 'showWarningBanner', level, title, summary, url: pageUrl }).catch(() => {});
  } else {
    chrome.tabs.sendMessage(tabId, { action: 'hideWarningBanner' }).catch(() => {});
  }
}

async function handleBackgroundScan(msg) {
  const { tabId, mode, endpoint, payload, storedUrl, urlMetrics, mediaMeta, threshold } = msg;
  if (!tabId || !endpoint || !payload) throw new Error('Thiếu thông tin để quét nền.');
  const scanKey = `scan_state_${tabId}`;
  const resultKey = `result_v2_${tabId}`;
  await chrome.storage.local.set({
    [scanKey]: {
      status: 'scanning',
      mode,
      url: storedUrl,
      url_metrics: urlMetrics,
      stageText: mode === 'phishing' ? 'Đang phân tích địa chỉ & nội dung trang…' : 'Đang phân tích trang web & ảnh/video…',
      startedAt: Date.now(),
    },
  });
  applyBadgeSpec(tabId, { text: '...', color: '#256b87', title: 'TrustLens AI · Đang phân tích trang…' });

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 65000);
    let res;
    try {
      res = await fetch(endpoint, {
        method: 'POST',
        headers: apiRequestHeaders(endpoint, { 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timer);
    }
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Lỗi HTTP ${res.status}`);
    }
    const data = await res.json();
    const existing = await chrome.storage.local.get(resultKey);
    const prev = existing[resultKey] || {};
    let nextResult;
    let phishingResult;
    let fusionResult = null;
    if (mode === 'full') {
      const deepfakeResult = swBranchResponse(data, 'deepfake');
      phishingResult = swBranchResponse(data, 'phishing');
      fusionResult = data;
      const storedPhishing = swRedactPhishing(phishingResult);
      const storedFusion = JSON.parse(JSON.stringify(fusionResult));
      if (storedFusion?.phishing?.result?.metadata?.response) {
        storedFusion.phishing.result.metadata.response = storedPhishing;
      }
      nextResult = {
        deepfake: deepfakeResult,
        phishing: storedPhishing,
        fusion: storedFusion,
        media_meta: mediaMeta || [],
        url: storedUrl,
        url_metrics: urlMetrics,
        ts: Date.now(),
      };
    } else {
      phishingResult = data;
      nextResult = {
        deepfake: prev.deepfake || null,
        phishing: swRedactPhishing(phishingResult),
        fusion: null,
        media_meta: prev.media_meta || mediaMeta || [],
        url: storedUrl,
        url_metrics: urlMetrics,
        ts: Date.now(),
      };
    }
    await chrome.storage.local.set({ [resultKey]: nextResult });
    await chrome.storage.local.remove(scanKey);

    const heuristic = phishingResult?.heuristic_analysis;
    const phishingThreat = !fusionResult && phishingResult && (
      String(phishingResult.classification || '').toUpperCase() === 'PHISHING'
      || heuristic?.public_url_feed_match === true
      || heuristic?.risk_level === 'CRITICAL'
    );
    applyBadgeSpec(tabId, getBadgeSpecFromFusionState({
      fusionStatus: fusionResult?.status,
      multimodalDecision: fusionResult?.multimodal_fusion?.decision,
      phishingDecision: phishingThreat ? 'PHISHING_SIGNAL' : null,
    }));
    swSyncWarningBanner(tabId, storedUrl, phishingResult, fusionResult, threshold);
    return { ok: true, result: nextResult };
  } catch (error) {
    const message = error?.name === 'AbortError'
      ? 'Hết thời gian chờ (65 giây). Kiểm tra lại kết nối dịch vụ phân tích.'
      : (error?.message || 'Quét trang thất bại.');
    await chrome.storage.local.set({
      [scanKey]: {
        status: 'error',
        mode,
        url: storedUrl,
        url_metrics: urlMetrics,
        error: message,
        ts: Date.now(),
      },
    });
    applyBadgeSpec(tabId, { text: '!', color: '#c33d4b', title: `TrustLens AI · Lỗi: ${message}` });
    return { ok: false, error: message };
  }
}

// ── Message Handler ─────────────────────────────────────
if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (msg.action === 'scanComplete') {
      applyBadgeSpec(msg.tabId, getBadgeSpecFromFusionState(msg));
      sendResponse({ ok: true });
      return false;
    }
    if (msg.action === 'runBackgroundScan') {
      handleBackgroundScan(msg)
        .then(res => sendResponse(res))
        .catch(err => sendResponse({ ok: false, error: err?.message || 'Lỗi không xác định.' }));
      return true;
    }
    return false;
  });
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { getBadgeSpecFromFusionState };
}
